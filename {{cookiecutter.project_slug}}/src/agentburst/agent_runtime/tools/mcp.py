"""Tools of MCP servers, and the two that read their resources."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Annotated, Any

from langchain.tools import ToolRuntime
from langchain_core.tools import InjectedToolArg, StructuredTool
from langgraph.types import interrupt

from agentburst.adapters.mcp.access import Caller
from agentburst.adapters.mcp.client import Answered, McpClient, McpServers, Pause
from agentburst.agent_runtime.tools.base import Registry, asks_through, retried, to_json
from agentburst.agent_runtime.trace import progress
from agentburst.config.settings import ActionSettings, Backoff, McpAction
from agentburst.application.actions import ActionService, Unclear, asking_run
from agentburst.application.ports import RunContext
from agentburst.domain.errors import ActionFailed

log = logging.getLogger(__name__)
NEVER = "The user did not connect an account for {}. Go on without it, or say that it is needed."
Injected = Annotated[Any, InjectedToolArg()]


async def register(tools: Registry, servers: McpServers, hitl: bool, backoff: Backoff, actions: ActionService, rules: ActionSettings) -> None:
    for name, server in servers.items():
        s = server.settings
        if s.tools and not s.read_only and not hitl:
            raise RuntimeError(f"MCP server '{name}' is not read_only, so features.hitl must be on")
        found = await retried(server.tools, 3, backoff) if s.tools else {}  # both may be starting at the same time
        if missing := set(s.tools) - set(found):
            raise RuntimeError(f"MCP server '{name}' does not offer: {', '.join(sorted(missing))}")
        for tool in s.tools:
            writes, about = not s.read_only and tool not in s.reads, s.actions.get(tool)
            hint = found[tool].annotations
            changes = writes and (about is not None or not (hint and hint.read_only_hint))  # else it is asked about, but not on the ledger
            if changes:
                about = about or McpAction()
                _checked(name, tool, tool in s.actions, about, found, rules)
                if about.lookup:
                    actions.lookup(tool, _lookup(server, about), resend=False)
            tools.add(writes=writes, source=f"mcp:{name}", target=(about.target if about else None) or None, operation=about.operation if about else "")(
                _tool(server, found[tool], actions if changes else None, about or McpAction())
            )
        if s.resources:
            for made in _reading(name, server):
                tools.add(source=f"mcp:{name}")(made)


def _checked(server: str, tool: str, described: bool, about: McpAction, found: dict[str, Any], rules: ActionSettings) -> None:
    where = f"mcp_servers.{server}.actions.{tool}"
    if not described and rules.require_for_mcp_writes:
        raise RuntimeError(f"'{tool}' of the MCP server '{server}' changes something: describe it under {where}, or name it in `reads`")
    if not about.key and rules.require_key:
        raise RuntimeError(f"{where} has no `key`, which actions.require_key asks for")
    fields = found[tool].input_schema.get("properties") or {}
    if wrong := [x for x in (*about.target, about.key) if x and x not in fields]:
        raise RuntimeError(f"{where}: the tool has no argument {', '.join(wrong)}")
    if about.lookup and (about.lookup not in found or not about.key):
        raise RuntimeError(f"{where}.lookup needs `key` and a tool that the server offers")
    if not about.key:
        log.warning("a tool of an MCP server takes no idempotency key: a call whose answer is lost waits for an operator", extra={"server": server, "tool": tool})


def _key(about: McpAction, key: str) -> dict[str, str]:
    return {about.key: about.key_prefix + hashlib.sha256(key.encode()).hexdigest()[:40]} if about.key else {}


def _says_nothing(text: str) -> bool:
    """Whether a server found nothing. It may say so inside an object, such as {"result": ""}."""

    def empty(value: Any) -> bool:
        return all(empty(v) for v in value.values()) if isinstance(value, dict) else value is False or value in (None, "", [])

    try:
        return empty(json.loads(text))
    except ValueError:
        return not text.strip()


def _lookup(server: McpClient, about: McpAction) -> Callable[[str, str], Awaitable[dict[str, Any] | None]]:
    async def find(user_id: str, key: str) -> dict[str, Any] | None:
        run = asking_run.get()
        if run is None and server.settings.forward_headers:
            return None  # nobody's headers are there, so it is found out when the user asks for something again
        text, failed = await server.call(Caller(user_id, run.client_headers if run else {}), about.lookup, _key(about, key))
        return None if failed or _says_nothing(text) else {"text": text}

    return find


def _tool(server: McpClient, about: Any, ledger: ActionService | None, action: McpAction) -> StructuredTool:
    async def call(runtime: Injected = None, **args: Any) -> str:
        ctx: RunContext = runtime.context

        async def attempt(given: Answered | None) -> str:
            report = progress(about.name, runtime.tool_call_id)

            async def send(key: str) -> dict[str, Any]:
                if ledger and ctx.changes:
                    await ctx.changes()
                text, failed = await server.call(caller(ctx), about.name, {**args, **_key(action, key)}, given=given, asks=not ctx.ephemeral, report=report)
                if failed and ledger:
                    raise ActionFailed(text) if action.errors_are_final else Unclear(text)
                return {"text": to_json({"error": "tool_failed", "message": text}) if failed else text}

            done = await ledger.run(ctx, runtime.tool_call_id or "", about.name, args, send) if ledger else await send("")
            return done["text"] if "text" in done else to_json({k: v for k, v in done.items() if k not in ("note", "settled_by")})

        return await asking(server.name, attempt)

    return StructuredTool(name=about.name, description=about.description or about.title or about.name, args_schema=_seen(about.input_schema, action), coroutine=call)


def _seen(schema: dict[str, Any], action: McpAction) -> dict[str, Any]:
    """The arguments that the model gives."""
    if not action.key:
        return schema
    return {**schema, "properties": {k: v for k, v in schema["properties"].items() if k != action.key}, "required": [x for x in schema.get("required", []) if x != action.key]}


def _reading(name: str, server: McpClient) -> list[StructuredTool]:
    async def list_resources(runtime: ToolRuntime[RunContext]) -> str:
        return to_json(await server.resources(caller(runtime.context)))

    async def read_resource(uri: str, runtime: ToolRuntime[RunContext]) -> str:
        ctx = runtime.context
        return await asking(name, lambda given: server.read(caller(ctx), uri, given=given, asks=not ctx.ephemeral))

    return [
        StructuredTool.from_function(coroutine=list_resources, name=f"{name}_list_resources", description=f"List what can be read from {name}: addresses, and patterns of addresses."),
        StructuredTool.from_function(coroutine=read_resource, name=f"{name}_read_resource", description=f"Read one resource of {name} by its address."),
    ]  # fmt: skip


def caller(ctx: RunContext) -> Caller:
    return Caller(ctx.user_id, ctx.client_headers)


async def asking(server: str, attempt: Callable[[Answered | None], Awaitable[str]]) -> str:
    """Calls the server until it needs nothing more from the user.

    LangGraph runs the tool again from its beginning once there is an answer. The answers are kept in order, so each
    one is matched with its question by `id`: should the server ask something else this time, the user is asked again.
    """
    given: Answered | None = None
    while True:
        try:
            return await attempt(given)
        except Pause as p:
            value = {
                "action_requests": [{"name": "ask_user", "args": a} for a in p.shown()],
                "review_configs": [], "asked": p.id, "pause": p.dump(),
            }  # fmt: skip
            if through := asks_through.get():  # a step of a flow, which keeps the answers itself
                said = through(value)
            else:
                while (said := interrupt(value)).get("asked") != p.id:
                    pass
            given = Pause(**said["pause"]).answered(said["decisions"])
            if given.refused:
                return NEVER.format(server)
