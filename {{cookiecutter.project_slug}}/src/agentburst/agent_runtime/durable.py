"""The parts of an agent that differ when it thinks inside a Temporal workflow, see workflows.py.

The Temporal plugin of deepagents turns requests to a model into activities and makes LangChain work in a workflow. Here is what
it leaves to us: models that belong to a run, tools that ask the user, and what the graph itself reads and writes. Tools are
local activities: they run in the process that runs the workflow, so subagents, files and questions need no other form.
"""

from __future__ import annotations

import base64
import json
import threading
from dataclasses import replace
from collections.abc import AsyncIterator, Callable, Sequence
from contextvars import ContextVar
from typing import Any

from deepagents.backends import CompositeBackend, StateBackend
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph._internal._constants import CONFIG_KEY_SEND
from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.config import get_config
from langgraph.constants import TAG_NOSTREAM
from langgraph.errors import GraphInterrupt
from langgraph.types import Interrupt
from pydantic import Field
from temporalio import workflow
from temporalio.deepagents import DeepAgentsPlugin, TemporalModel
from temporalio.deepagents._activity import _is_context_overflow
from temporalio.deepagents._serde import dump_backend_result, load_backend_result

from agentburst.agent_runtime import trace
from agentburst.agent_runtime.forwarding import current_run
from agentburst.agent_runtime.model import collected
from agentburst.agent_runtime.outside import current_reach, outside
from agentburst.agent_runtime.workflows import Live, activity_options, at_work, current_prepared, failure
from agentburst.application.ports import RunEvent

__all__ = ["Live", "activity_options", "current_prepared"]

current_use: ContextVar[dict[str, Any] | None] = ContextVar("current_use", default=None)
"""What a request to a model has to know of the run: what it has used, and what the guards have checked."""

_serde = JsonPlusSerializer()


def packed(value: Any) -> str:
    kind, data = _serde.dumps_typed(value)
    return f"{kind}:{base64.b64encode(data).decode()}"


def unpacked(text: str) -> Any:
    kind, _, data = text.partition(":")
    return _serde.loads_typed((kind, base64.b64decode(data)))


def in_thread[T](make: Callable[[], T]) -> T:
    """Workflow code may not make clients and locks; a thread of its own is outside of the workflow."""
    made, failed = list[T](), list[BaseException]()

    def work() -> None:
        try:
            made.append(make())
        except BaseException as e:
            failed.append(e)

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    if failed:
        raise failed[0]
    return made[0]


def crossing(loop: Any, call: Callable[..., None], *args: Any) -> None:
    """How LangGraph hands on what a subagent streams. A workflow has one thread and no such call; code in a tool is outside of it."""
    if workflow.in_workflow():
        loop.call_soon(call, *args)
    elif (report := trace.report.get()) and args:  # subagents that code of the agent started
        namespace, kind, data = args[0]
        for event in current_events.get()({"ns": namespace, "type": kind, "data": data}):
            report(event)


current_events: ContextVar[Callable[[dict[str, Any]], list[RunEvent]]] = ContextVar("current_events")


# --- models ---


def _count(answers: Sequence[ChatGeneration]) -> None:
    for answer in answers:
        if u := getattr(answer.message, "usage_metadata", None):
            trace.used(u["input_tokens"], u["output_tokens"])


class WorkflowModel(TemporalModel):
    """Stands for a model of the agent. In the workflow a request is an activity; a tool, which is outside of it, asks at once."""

    direct: Any = None
    about: dict[str, Any] = Field(default_factory=dict)

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        return self.direct._get_ls_params(stop, **kwargs)

    def bind_tools(self, tools: Sequence[Any], *, tool_choice: Any | None = None, **kwargs: Any) -> Any:
        if not workflow.in_workflow():
            return self.direct.bind_tools(tools, tool_choice=tool_choice, **kwargs)
        return super().bind_tools(tools, tool_choice=tool_choice, **kwargs)

    def _build_input(self, messages: Sequence[BaseMessage], streaming_topic: str | None, **kwargs: Any) -> Any:
        asked = super()._build_input(messages, streaming_topic, **kwargs)
        asked.model_name = json.dumps({**self.about, **(current_use.get() or {})})
        return asked

    async def _agenerate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        if not workflow.in_workflow():
            return await self.direct._agenerate(messages, stop, run_manager, **kwargs)
        result = await super()._agenerate(messages, stop, run_manager, **kwargs)
        _count(result.generations)
        return result

    async def _astream(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> AsyncIterator[ChatGenerationChunk]:
        asks = super()._astream if workflow.in_workflow() else self.direct._astream
        async for chunk in asks(messages, stop, run_manager, **kwargs):
            if workflow.in_workflow():
                _count([chunk])
            yield chunk


class ModelOfRun(BaseChatModel):
    """The other side: in the activity, as part of the run that it belongs to. The answer reaches the user while it is written."""

    about: dict[str, Any]

    @property
    def _llm_type(self) -> str:
        return "agentburst"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self.bind(guarded_tools=list(tools), guarded_options=kwargs)

    def _generate(self, *_: Any, **__: Any) -> ChatResult:
        raise NotImplementedError("the backend is asynchronous")

    async def _agenerate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        where, tags = (run_manager.metadata or {}, run_manager.tags or []) if run_manager else ({}, [])
        # Not what a subagent says, nor a summary.
        shown = where.get("langgraph_node") == "model" and "|" not in where.get("langgraph_checkpoint_ns", "") and TAG_NOSTREAM not in tags
        engine = at_work()
        runtime: Any = engine.runtime
        async with engine.entered() as work:
            model = runtime.model_of_run(work, self.about)

            async def told() -> AsyncIterator[ChatGenerationChunk]:
                async for chunk in model._astream(messages, stop, None, **kwargs):
                    if shown and (text := str(chunk.message.text)):
                        work.report(RunEvent("message.delta", {"text": text}))
                    yield chunk

            try:
                return await collected(told())
            except Exception as e:
                if _is_context_overflow(e):  # the plugin tells the agent, which then summarises
                    raise
                raise failure(runtime.reason(e)) from e


PLUGINS = (DeepAgentsPlugin(model_provider=lambda name: ModelOfRun(about=json.loads(name))),)


# --- tools ---


class ToolsOutside(AgentMiddleware[Any, Any, Any]):
    """Executes tools outside of the workflow, and only delegates inside of it. Goes before whatever needs the network."""

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        name = request.tool_call["name"]
        if name == "task" or current_reach.get() is None:
            return await handler(request)
        send, ran = get_config().get("configurable", {}).get(CONFIG_KEY_SEND), False
        queue = getattr(send, "__self__", None)  # where the files of the conversation are written to

        inside = request.runtime.context

        async def work() -> str:
            nonlocal ran
            real = current_run.get()  # it also has what Temporal does not keep, such as the headers of the client
            asked = request.override(runtime=replace(request.runtime, context=real)) if real else request
            ran, before = True, len(queue) if queue is not None else 0
            try:
                said = {"result": await handler(asked)}
            except GraphInterrupt as e:
                said = {"asked": [[i.value, i.id] for i in e.args[0]]}
            wrote = [*queue][before:] if queue is not None else []
            return packed(said | {"wrote": [list(w) for w in wrote], "exposed": bool(real and real.exposure.seen)})

        done = unpacked(await outside(f"tool: {name}", str, work))
        if send and done["wrote"] and not ran:
            send([tuple(w) for w in done["wrote"]])
        inside.exposure.seen = inside.exposure.seen or done["exposed"]
        if "asked" in done:
            raise GraphInterrupt([Interrupt(value=value, id=id) for value, id in done["asked"]])
        return done["result"]


def hooks_outside(middleware: Any) -> Any:
    """For a middleware that keeps something of its own in this process, such as an interpreter."""
    for name in ("abefore_agent", "aafter_agent"):
        hook = getattr(middleware, name)

        def through(hook: Any = hook, name: str = name) -> Any:
            async def call(state: Any, runtime: Any) -> Any:
                async def work() -> str:
                    return packed(await hook(state, runtime))

                return unpacked(await outside(f"{middleware.name}: {name[1:]}", str, work))

            return call

        setattr(middleware, name, through())
    return middleware


# --- what the graph reads and writes ---

_OF_FILES = ("als", "aread", "agrep", "aglob", "awrite", "aedit", "adelete", "aupload_files", "adownload_files", "aexecute")


def reached(backend: Any) -> Any:
    """Files that are kept elsewhere, as parts of deepagents read them while the agent thinks: skills, memory, large results."""
    if isinstance(backend, CompositeBackend):
        for part in (backend.default, *backend.routes.values()):
            reached(part)
        return backend
    if isinstance(backend, StateBackend):  # part of the conversation
        return backend
    for name in _OF_FILES:
        method = getattr(backend, name, None)
        if method is None or getattr(method, "is_reached", False):
            continue

        def through(found: Any = method, name: str = name) -> Any:
            async def call(*args: Any, **kwargs: Any) -> Any:
                async def work() -> Any:
                    return dump_backend_result(await found(*args, **kwargs))

                return load_backend_result(await outside(f"files: {name[1:]}", Any, work)) if current_reach.get() else await found(*args, **kwargs)

            call.is_reached = True  # type: ignore[attr-defined]
            return call

        setattr(backend, name, through())
    return backend


def _plain(config: Any) -> Any:
    """Some stores give back the configuration they were asked with, and that has live objects in it."""
    return {"configurable": {k: v for k, v in config["configurable"].items() if not k.startswith("__")}} if config else None


class SaverOutside(BaseCheckpointSaver[Any]):
    """The checkpoints of a conversation, read and written from inside a workflow."""

    def __init__(self, saver: BaseCheckpointSaver[Any]) -> None:
        super().__init__(serde=saver.serde)
        self._saver = saver

    @property
    def config_specs(self) -> list[Any]:
        return self._saver.config_specs

    def get_next_version(self, current: Any, channel: None) -> Any:
        return self._saver.get_next_version(current, channel)

    async def aget_tuple(self, config: Any) -> CheckpointTuple | None:
        async def work() -> str:
            found = await self._saver.aget_tuple(config)
            return packed([_plain(found.config), found.checkpoint, found.metadata, _plain(found.parent_config), found.pending_writes] if found else None)

        found = unpacked(await outside("checkpoint: read", str, work))
        return CheckpointTuple(*found) if found else None

    async def aget_delta_channel_history(self, *, config: Any, channels: Sequence[str]) -> Any:
        async def work() -> str:
            return packed(dict(await self._saver.aget_delta_channel_history(config=config, channels=channels)))

        return unpacked(await outside("checkpoint: read changes", str, work))

    async def aput(self, config: Any, checkpoint: Any, metadata: Any, new_versions: Any) -> Any:
        async def work() -> str:
            return packed(_plain(await self._saver.aput(config, checkpoint, metadata, new_versions)))

        return unpacked(await outside("checkpoint: save", str, work))

    async def aput_writes(self, config: Any, writes: Any, task_id: str, task_path: str = "") -> None:
        await outside("checkpoint: save part", None, lambda: self._saver.aput_writes(config, writes, task_id, task_path))
