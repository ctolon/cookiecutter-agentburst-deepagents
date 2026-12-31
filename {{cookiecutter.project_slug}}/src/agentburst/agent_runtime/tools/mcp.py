"""Tools of MCP servers, and the two that read their resources."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Annotated, Any

from langchain.tools import ToolRuntime
from langchain_core.tools import InjectedToolArg, StructuredTool
from langgraph.types import interrupt

from agentburst.adapters.mcp.access import Caller
from agentburst.adapters.mcp.client import Answered, McpClient, McpServers, Pause
from agentburst.agent_runtime.tools.base import Registry, retried, to_json
from agentburst.agent_runtime.trace import progress
from agentburst.config.settings import Backoff
from agentburst.application.ports import RunContext

NEVER = "The user did not connect an account for {}. Go on without it, or say that it is needed."
Injected = Annotated[Any, InjectedToolArg()]


async def register(tools: Registry, servers: McpServers, hitl: bool, backoff: Backoff) -> None:
    for name, server in servers.items():
        s = server.settings
        if s.tools and not s.read_only and not hitl:
            raise RuntimeError(f"MCP server '{name}' is not read_only, so features.hitl must be on")
        found = await retried(server.tools, 3, backoff) if s.tools else {}  # both may be starting at the same time
        if missing := set(s.tools) - set(found):
            raise RuntimeError(f"MCP server '{name}' does not offer: {', '.join(sorted(missing))}")
        for tool in s.tools:
            tools.add(writes=not s.read_only, source=f"mcp:{name}")(_tool(server, found[tool], not s.read_only))
        if s.resources:
            for made in _reading(name, server):
                tools.add(source=f"mcp:{name}")(made)


def _tool(server: McpClient, about: Any, writes: bool) -> StructuredTool:
    async def call(runtime: Injected = None, **args: Any) -> str:
        ctx: RunContext = runtime.context

        async def attempt(given: Answered | None) -> str:
            report = progress(about.name, runtime.tool_call_id)
            if writes and ctx.changes:
                await ctx.changes()
            text, failed = await server.call(caller(ctx), about.name, args, given=given, asks=not ctx.ephemeral, report=report)
            return to_json({"error": "tool_failed", "message": text}) if failed else text

        return await asking(server.name, attempt)

    return StructuredTool(name=about.name, description=about.description or about.title or about.name, args_schema=about.input_schema, coroutine=call)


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
            while (said := interrupt(value)).get("asked") != p.id:
                pass
            given = Pause(**said["pause"]).answered(said["decisions"])
            if given.refused:
                return NEVER.format(server)
