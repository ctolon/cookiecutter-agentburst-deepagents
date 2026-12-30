"""Runs agents with deepagents. No other package imports it."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.base import BaseStore
from langgraph.types import Command
from pydantic import ValidationError

from agentburst.adapters.llm.factory import build_model
from agentburst.adapters.persistence.store import FolderStore
from agentburst.agent_runtime import trace
from agentburst.agent_runtime.approvals import Approvals
from agentburst.agent_runtime.approvals import CHANGES, SHELL
from agentburst.agent_runtime.config import AgentConfig, FilePermission
from agentburst.agent_runtime.budget import budget_of, current_budget
from agentburst.agent_runtime.parallel import current_slots, slots, started_subagents
from agentburst.agent_runtime.forwarding import current_run
from agentburst.agent_runtime.context import ContextBuilder
from agentburst.agent_runtime.guards import Guards, RunGuard, current_guard
from agentburst.agent_runtime.harness import MEMORY_FILE, Harness, files_namespace
from agentburst.agent_runtime.images import Images, current_images, refuse_hidden
from agentburst.agent_runtime.model import PROVIDER, GuardedChatModel, current_vault, kept_reasoning
from agentburst.agent_runtime.tools.base import Registry
from agentburst.application.ports import Decisions, PendingAction, RunContext, RunEvent, RunProbe
from agentburst.config.settings import ModelSettings, Settings
from agentburst.domain.errors import QuotaExceeded, ValidationFailed
from agentburst.domain.models import Run
from agentburst.domain.pii import Find, PiiVault

# Subagents an agent does not define would inherit every tool without our middleware.
register_harness_profile(
    PROVIDER, HarnessProfile(general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False))
)

_RUN_MESSAGE = re.compile(r"run-(.{36})-\d+")


def _passages(text: str) -> list[dict[str, Any]]:
    try:
        found = json.loads(text)
    except ValueError:
        return []
    return [x for x in found if "document_id" in x] if isinstance(found, list) else []


def _answer(message: Any, schema: dict[str, Any] | None) -> str:
    """The text of a message. With a response schema the answer is the arguments of the call that delivers it."""
    if schema and isinstance(message, AIMessage):
        for c in message.tool_calls:
            if c["name"] == schema["title"]:
                return json.dumps(c["args"], ensure_ascii=False)
    return str(message.text)


def _content(value: Any) -> str:
    return "\n".join(value) if isinstance(value, list) else str(value or "")


class DeepAgentRuntime:
    def __init__(
        self,
        settings: Settings,
        tools: Registry,
        checkpointer: BaseCheckpointSaver[Any],
        store: BaseStore,
        context: ContextBuilder,
        guards: Guards | None,
        callbacks: Callable[[Run], list[Any]],
        load_image: Callable[[str, str], Awaitable[bytes | None]],
        sandbox: Any = None,
        skills: Any = None,
    ) -> None:
        self._s, self._tools, self._checkpointer, self._store = settings, tools, checkpointer, store
        self._callbacks, self._sandbox = callbacks, sandbox
        self._guards, self._load_image = guards, load_image
        self.mcp: Any = {}  # the MCP servers, for what users do with them
        self.names: Find | None = None  # looks for names before a text is masked
        self._harness = Harness(settings, tools, context, sandbox, skills)
        self._graphs: OrderedDict[str, Any] = OrderedDict()

    @property
    def settings(self) -> Settings:
        """What is in use now; it may have changed since the start."""
        return self._s

    @property
    def approvals(self) -> Approvals:
        return self._harness.approvals

    def become(self, other: DeepAgentRuntime) -> None:
        """Take over the settings, tools and rules of `other`. Runs that are under way keep what they started with."""
        self._s, self._tools, self._guards, self._harness, self.mcp = other._s, other._tools, other._guards, other._harness, other.mcp
        self._graphs.clear()

    # --- definitions ---

    def validate(self, config: dict[str, Any]) -> dict[str, Any]:
        try:
            parsed = AgentConfig.model_validate(config)
        except ValidationError as e:
            raise ValidationFailed(
                "the agent definition is not valid",
                errors=e.errors(include_url=False, include_context=False, include_input=False),
            ) from None
        self._harness.check(parsed)
        try:
            self._build(parsed, ephemeral=False)
        except (ValueError, TypeError, NotImplementedError) as e:  # a combination deepagents does not support
            raise ValidationFailed(f"the agent cannot be built: {e}") from None
        return parsed.model_dump()

    def describe(self, config: dict[str, Any]) -> dict[str, Any]:
        """The parts an agent is made of. deepagents adds a few of its own."""
        c, h = AgentConfig.model_validate(config), self._harness
        parts = h.middleware(c, self._model(c), h.backend(c), template="")
        return {
            "model": c.model or self._s.llm.default,
            "tools": [n for n in c.tools if n in self._tools],
            "subagents": [s.name for s in c.subagents] + ["general-purpose"] * c.general_purpose_subagent,
            #% if cookiecutter.skills
            "skills": c.skills,
            #% endif
            "files": c.files,
            "guards": [*self._guards.judges(c.guards)] if self._guards else [],
            "harness": [m.name.removesuffix("Middleware") for m in parts],
        }

    def tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "description": t.tool.description,
                "writes": t.writes,
                "requires_approval": self._harness.approvals.asks(name),
            }
            for name, t in self._tools.items()
        ]

    def _model(self, config: AgentConfig, alias: str | None = None) -> GuardedChatModel:
        names = [alias or config.model or self._s.llm.default, *config.fallback_models]
        if missing := [name for name in names if name not in self._s.llm.models]:
            raise ValidationFailed(f"llm.models has no '{missing[0]}' any more")
        chosen = [self._s.llm.models[name] for name in names]
        masking = self._s.features.pii_masking
        thinking = None if alias else config.thinking  # a subagent's own model may not support it

        def options(m: ModelSettings) -> dict[str, Any]:
            # Anthropic caches the unchanged start of a request when asked to; that makes long chats cheaper.
            return {"cache_control": {"type": "ephemeral"}} if m.provider == "anthropic" and m.prompt_caching else {}

        return GuardedChatModel(
            models=[
                (build_model(m, config.temperature, thinking), masking and m.is_external, options(m)) for m in chosen
            ],
            keep_reasoning=[m.keep_reasoning for m in chosen],
            retries=chosen[0].max_retries,
            backoff=self._s.retries.model,
        )

    def _graph(self, raw: dict[str, Any], ephemeral: bool) -> Any:
        key = json.dumps([raw, ephemeral, self._harness.skills_at], sort_keys=True)
        if key in self._graphs:
            self._graphs.move_to_end(key)
            return self._graphs[key]
        graph = self._graphs[key] = self._build(AgentConfig.model_validate(raw), ephemeral)
        if len(self._graphs) > 64:
            self._graphs.popitem(last=False)
        return graph

    def _build(self, config: AgentConfig, ephemeral: bool) -> Any:
        rules, own = self._harness.approvals, config.approvals
        reads_strangers = any(rules.exposes(n) for n in (*config.tools, *(n for s in config.subagents for n in s.tools)))

        def pick(names: list[str]) -> list[Any]:
            # A one-off conversation cannot be resumed, so tools that wait for approval are left out. A tool
            # switched off since the agent was saved is left out as well.
            return [
                self._tools[n].tool
                for n in names
                if n in self._tools and not (ephemeral and rules.asks(n, own=own, exposed=reads_strangers))
            ]

        # An exact name in the rules may be another tool of deepagents.
        asking = {n for n in {*self._tools, *CHANGES, *self._s.hitl.tools, *own} if rules.asks(n, own=own)}
        if ephemeral:
            config = config.model_copy(update=self._without_questions(config, asking, reads_strangers))

        def when(request: Any) -> bool:
            call = request.tool_call
            return rules.asks(call["name"], call["args"], own, exposed=request.runtime.context.exposure.seen)

        interrupt_on: dict[str, Any] = {name: {"allowed_decisions": rules.terms(name)[0]} for name in asking}
        if SHELL in asking:
            interrupt_on[SHELL]["when"] = when
        if rules.watched and not ephemeral:  # these ask once the conversation has read text of strangers
            for name in ({n for n in self._tools if rules.asks(n, own=own, exposed=True)} | CHANGES) - asking:
                interrupt_on[name] = {"allowed_decisions": rules.terms(name)[0], "when": when}
        for name in filter(rules.waits, asking):
            interrupt_on[name] = {"allowed_decisions": ["respond", "reject"]}
        model, backend, h = self._model(config), self._harness.backend(config), self._harness
        extra: dict[str, Any] = {}
        if config.long_term_memory:
            extra["memory"] = [MEMORY_FILE]
        #% if cookiecutter.skills
        if config.skills:
            extra["skills"] = [f"/skills/{name}/" for name in config.skills]
        #% endif
        if config.response_schema:
            extra["response_format"] = ToolStrategy(config.response_schema)
        #% if cookiecutter.skills and cookiecutter.sandbox != "none"
        prompt = h.instructions.compose(config.system_prompt, h.skill_files(config, config.skills))
        #% else
        prompt = h.instructions.compose(config.system_prompt)
        #% endif
        return create_deep_agent(
            model,
            tools=pick(config.tools),
            system_prompt=prompt,
            middleware=h.middleware(config, model, backend, prompt),
            subagents=h.subagents(config, pick, lambda alias: self._model(config, alias), backend) or None,
            permissions=h.permissions(config) or None,
            backend=backend,
            interrupt_on=interrupt_on or None,
            context_schema=RunContext,
            checkpointer=self._checkpointer,
            store=self._store,
            **extra,
        )

    @staticmethod
    def _without_questions(config: AgentConfig, asking: set[str], reads_strangers: bool) -> dict[str, Any]:
        """Nobody could answer in a one-off conversation, so what would have to ask is refused or left out."""
        rules = [r.model_copy(update={"mode": "deny"}) if r.mode == "interrupt" else r for r in config.file_permissions]
        if asking & {"write_file", "edit_file", "delete"}:
            rules.insert(0, FilePermission(operations=["write"], paths=["/**"], mode="deny"))
        elif reads_strangers:
            rules.insert(0, FilePermission(operations=["write"], paths=["/memories/**"], mode="deny"))
        changed: dict[str, Any] = {"file_permissions": rules}
        #% if cookiecutter.sandbox != "none"
        if SHELL in asking or reads_strangers:
            changed["sandbox"] = False
        #% endif
        return changed

    # --- execution ---

    @staticmethod
    def _at(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    @staticmethod
    def _message_id(run_id: str, index: int) -> str:
        return f"run-{run_id}-{index}"

    async def probe(self, run: Run, config: dict[str, Any]) -> RunProbe:
        state = await self._graph(config, run.ephemeral).aget_state(self._at(run.thread_id))
        messages = state.values.get("messages", [])
        last_input = self._message_id(run.id, len(run.input) - 1)
        start = next((i for i, m in enumerate(messages) if m.id == last_input), None)
        if start is None:
            return RunProbe(False, False, [], None)
        pending = [
            PendingAction(i.id, n, a["name"], a["args"])
            for i in state.interrupts
            if isinstance(i.value, dict)
            for n, a in enumerate(i.value.get("action_requests", []))
        ]
        schema = config.get("response_schema")
        output = next(
            (text for m in reversed(messages[start:]) if isinstance(m, AIMessage) and (text := _answer(m, schema))),
            None,
        )
        # Not `state.next`: it leaves out a step whose result is stored but not yet part of a checkpoint, which is what
        # a process that dies between the two leaves behind.
        calls = ", ".join(c["name"] for c in m.tool_calls) if isinstance(m := messages[-1], AIMessage) else ""
        after = (f"tools: {calls}" if calls else "model") if state.tasks else ""
        return RunProbe(True, not state.tasks, pending, output, after)

    async def execute(
        self, run: Run, config: dict[str, Any], ctx: RunContext, decisions: Decisions | None, resume: bool, one_step: bool = False
    ) -> AsyncIterator[RunEvent]:
        data: Any
        refuse_hidden(self._s, config.get("model"), run.input)
        guard = RunGuard(self._guards, ctx, config.get("guards", ())) if self._guards else None
        budget = budget_of(run)
        if decisions:
            asked = {i.id: i.value for i in (await self._graph(config, run.ephemeral).aget_state(self._at(run.thread_id))).interrupts}
            resumed = {
                i: {"decisions": ds, "asked": asked[i]["asked"], "pause": asked[i]["pause"]}
                if "pause" in asked.get(i, {})  # a question of an MCP server, see tools/mcp.py
                else {"decisions": [self._answer(d) for d in ds]}
                for i, ds in decisions.items()
            }
            data = Command(resume=resumed)
        elif resume:
            data = None
        else:
            data = {"messages": []}
            if rubric := config.get("rubric"):
                data["rubric"] = rubric
        options: Any = {**self._at(run.thread_id), "recursion_limit": 250, "callbacks": self._callbacks(run)}
        events: asyncio.Queue[RunEvent | None] = asyncio.Queue()

        async def work() -> None:
            current_vault.set(PiiVault(self.names))
            current_images.set(Images(lambda id: self._load_image(run.user_id, id), self._s))
            current_run.set(ctx)
            current_guard.set(guard)
            current_budget.set(budget)
            current_slots.set(slots(config.get("max_parallel_delegations") or self._s.agents.max_parallel_delegations))
            kept_reasoning.set({})
            started_subagents.set([])
            trace.report.set(events.put_nowait)
            if guard:
                guard.report = events.put_nowait
            if {% if cookiecutter.playground %}self._s.features.playground or {% endif %}self._s.features.debug:
                trace.current.set(events.put_nowait)
            if not decisions and not resume:
                for i, m in enumerate(run.input):
                    text = await guard.cleaned(m["content"]) if guard and m["role"] != "assistant" else m["content"]
                    data["messages"].append(self._incoming({**m, "content": text}, self._message_id(run.id, i)))
            stream = self._graph(config, run.ephemeral).astream(
                data, options, context=ctx, stream_mode=["messages", "updates"], subgraphs=True, version="v2",
                durability="sync",  # a step is saved before the next begins, so a crash never forgets a tool call
                interrupt_after=["model", "tools"] if one_step else None,
            )  # fmt: skip
            async for part in stream:
                for event in self._events(part):
                    events.put_nowait(event)

        task = asyncio.create_task(work())
        task.add_done_callback(lambda _: events.put_nowait(None))
        try:
            while (event := await events.get()) is not None:
                yield event
            try:
                await task
            except Exception:
                if budget and budget.spent:  # the framework may have wrapped it in an error of its own
                    raise QuotaExceeded("the token limit of this answer is reached") from None
                raise
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def settle(self, run: Run, config: dict[str, Any], results: dict[str, dict[str, str]]) -> None:
        graph, at = self._graph(config, run.ephemeral), self._at(run.thread_id)
        messages = (await graph.aget_state(at)).values.get("messages", [])
        answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
        answers, run_id = [], ""
        for m in messages:
            if isinstance(m, HumanMessage) and (found := _RUN_MESSAGE.fullmatch(m.id or "")):
                run_id = found[1]
            for c in m.tool_calls if isinstance(m, AIMessage) else []:
                sent = results.get(run_id, {})  # only what this call's own run did, never another one's
                if c["id"] in answered or not sent:
                    continue
                if c["id"] in sent:
                    text = sent[c["id"]]
                elif c["name"] == "task":
                    # A subagent keeps its own messages, so its results are reported as the answer to the task.
                    text = "The task was broken off. All operations of that request: " + json.dumps(
                        list(sent.values())
                    )
                else:
                    continue
                answers.append(ToolMessage(text, tool_call_id=c["id"], name=c["name"]))
        if answers:
            await graph.aupdate_state(at, {"messages": answers}, as_node="tools")

    @staticmethod
    def _answer(decision: dict[str, str]) -> dict[str, str]:
        """What the user said becomes the result of ask_user; LangChain calls that `respond`."""
        return {**decision, "type": "respond"} if decision["type"] == "answer" else decision

    @staticmethod
    def _incoming(message: dict[str, Any], id_: str) -> Any:
        if message["role"] == "assistant":
            return AIMessage(message["content"], id=id_)
        # Beside the text and not in it, so that everything that reads messages goes on finding a string.
        more = {"images": message["images"]} if message.get("images") else {}
        return HumanMessage(message["content"], id=id_, additional_kwargs=more)

    @staticmethod
    def _events(part: dict[str, Any]) -> list[RunEvent]:
        main, data = not part["ns"], part["data"]
        if part["type"] == "messages":
            chunk, metadata = data
            if (
                main
                and isinstance(chunk, AIMessageChunk)
                and metadata.get("langgraph_node") == "model"
                and chunk.text
            ):
                return [RunEvent("message.delta", {"text": str(chunk.text)})]
            return []
        events, source = [], "main" if main else "subagent"
        for node, update in data.items():
            if node not in ("model", "tools") or not isinstance(update, dict):
                continue
            if update.get("todos"):
                events.append(RunEvent("plan", {"todos": update["todos"], "source": source}))
            for m in update.get("messages", []):
                if isinstance(m, AIMessage):
                    events += [
                        RunEvent("tool.started", {"tool": c["name"], "call_id": c["id"], "source": source})
                        for c in m.tool_calls
                    ]
                    for c in m.tool_calls if trace.current.get() else []:
                        events.append(RunEvent("trace.call", {"at": time.time(), "call_id": c["id"], "tool": c["name"], "args": c["args"], "source": source}))
                    if u := m.usage_metadata:
                        events.append(
                            RunEvent(
                                "usage",
                                {
                                    "input_tokens": u["input_tokens"],
                                    "output_tokens": u["output_tokens"],
                                    "model_calls": 1,
                                },
                            )
                        )
                elif isinstance(m, ToolMessage):
                    events.append(
                        RunEvent(
                            "tool.completed",
                            {"tool": m.name, "call_id": m.tool_call_id, "status": m.status, "source": source},
                        )
                    )
                    if trace.current.get():
                        events.append(RunEvent("trace.result", {"at": time.time(), "call_id": m.tool_call_id, "tool": m.name, "text": trace.short(str(m.text)), "source": source}))
                    if m.name == "search_knowledge" and (found := _passages(str(m.text))):
                        events.append(RunEvent("sources", {"sources": found}))
        return events

    # --- inspection ---

    def _reader(self, config: dict[str, Any]) -> Any:
        """To read a conversation: works also when the settings no longer have the models of its agent."""
        return self._graph({**config, "model": None, "fallback_models": [], "subagents": []}, False)

    async def state(self, thread_id: str, config: dict[str, Any]) -> dict[str, Any]:
        return self._snapshot(thread_id, await self._reader(config).aget_state(self._at(thread_id)))

    async def history(self, thread_id: str, config: dict[str, Any], limit: int) -> list[dict[str, Any]]:
        states = self._reader(config).aget_state_history(self._at(thread_id), limit=limit)
        return [self._snapshot(thread_id, s) async for s in states]

    async def messages(self, thread_id: str, config: dict[str, Any]) -> list[dict[str, Any]]:
        state = await self._reader(config).aget_state(self._at(thread_id))
        schema = config.get("response_schema")
        shown = [
            {**self._message(m), "content": text}
            for m in state.values.get("messages", [])
            if (isinstance(m, AIMessage) or (isinstance(m, HumanMessage) and _RUN_MESSAGE.fullmatch(m.id or "")))  # not what the harness told the model
            and ((text := _answer(m, schema)) or m.additional_kwargs.get("images"))
        ]
        out, run_id = [], None
        for m in shown:
            if m["role"] == "user" and (found := _RUN_MESSAGE.fullmatch(m["id"] or "")):
                run_id = found[1]
            out.append({**{k: m[k] for k in ("id", "role", "content", "images") if k in m}, "run_id": run_id})
        return out

    async def run_ended(self, run_id: str) -> None:
        #% if cookiecutter.sandbox != "none"
        if self._sandbox and self._s.sandbox.keep == "run":
            await self._sandbox.forget(run_id)
        #% endif
        return

    async def delete_thread(self, thread_id: str) -> None:
        await self._checkpointer.adelete_thread(thread_id)
        #% if cookiecutter.sandbox != "none"
        if self._sandbox:
            await self._sandbox.forget(thread_id)
        #% endif

    async def files(self, user_id: str) -> dict[str, str]:
        """The user's persistent files, by path."""
        found = await self._store.asearch(files_namespace(user_id), limit=1000)
        return {f"/memories{x.key}": _content(x.value.get("content")) for x in found}

    async def purge_files(self, before: datetime) -> int:
        if isinstance(self._store, FolderStore):
            return await self._store.purge(before)
        old, offset = list[tuple[tuple[str, ...], str]](), 0
        while found := await self._store.asearch(("files",), limit=100, offset=offset):
            # SQLite gives its times without a zone; they are UTC
            old += [(x.namespace, x.key) for x in found if (x.updated_at if x.updated_at.tzinfo else x.updated_at.replace(tzinfo=UTC)) < before]
            offset += len(found)
        for namespace, key in old:
            await self._store.adelete(namespace, key)
        return len(old)

    async def delete_files(self, user_id: str) -> int:
        if isinstance(self._store, FolderStore):  # also what can no longer be decrypted
            return await self._store.delete_all(files_namespace(user_id))
        namespace, count = files_namespace(user_id), 0
        while found := await self._store.asearch(namespace, limit=100):
            for x in found:
                await self._store.adelete(namespace, x.key)
            count += len(found)
        return count

    def _snapshot(self, thread_id: str, state: Any) -> dict[str, Any]:
        return {
            "thread_id": thread_id,
            "checkpoint_id": state.config.get("configurable", {}).get("checkpoint_id"),
            "created_at": state.created_at,
            "next": list(state.next),
            "messages": [self._message(m) for m in state.values.get("messages", [])],
            "pending_actions": [
                {"tool": a["name"], "args": a["args"]}
                for i in state.interrupts
                if isinstance(i.value, dict)
                for a in i.value.get("action_requests", [])
            ],
        }

    @staticmethod
    def _message(m: Any) -> dict[str, Any]:
        role = {"human": "user", "ai": "assistant"}.get(m.type, m.type)
        out: dict[str, Any] = {"id": m.id, "role": role, "content": str(m.text)}
        if images := m.additional_kwargs.get("images"):
            out["images"] = images
        if isinstance(m, AIMessage) and m.tool_calls:
            out["tool_calls"] = [{"id": c["id"], "name": c["name"], "args": c["args"]} for c in m.tool_calls]
        if isinstance(m, ToolMessage):
            out |= {"tool": m.name, "tool_call_id": m.tool_call_id}
        return out
