"""Graph flows: steps in an order that code decides, built with LangGraph's StateGraph.

A flow is a tool, so approvals, the ledger, cancelling and the audit log work for it as for any other. An agent with
`flow` calls it without asking a model. LangGraph saves the steps with the conversation, or not, see `flows.save`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any

from langchain.tools import ToolRuntime
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import var_child_runnable_config
from langchain_core.tools import StructuredTool
from langgraph._internal._constants import CONFIG_KEY_SCRATCHPAD
from langgraph.config import get_config
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt
from pydantic import BaseModel, ValidationError

from agentburst.agent_runtime import trace
from agentburst.agent_runtime.approvals import Approvals
from agentburst.agent_runtime.model import GuardedChatModel, tool_name
from agentburst.agent_runtime.tools.base import Registry, to_json
from agentburst.application.ports import RunContext, RunEvent
from agentburst.config.settings import Settings
from agentburst.domain.models import args_hash, new_id

log = logging.getLogger(__name__)

FLOW = "flow"  # the source of a tool that is a flow
NOT_WITH_FLOW = ("tools", "subagents", "general_purpose_subagent", "response_schema", "rubric", "routes")
NO_QUESTIONS = "This needs the approval of the user, so it works only in a conversation."


@dataclass(frozen=True)
class Asking:
    """The model that `Steps.ask` uses: the one of the agent, with its limits, masking and guardrails."""

    model: Any
    instructions: str
    most: int


current_asking: ContextVar[Asking | None] = ContextVar("current_asking", default=None)


class StepFailed(Exception):
    """A tool refused or failed. A step may catch it; else the flow ends, and this text is its result."""


class Rejected(StepFailed):
    """The user did not approve the call."""


def _read(text: str) -> Any:
    """The result of a tool as a value. An error becomes an exception."""
    try:
        found = json.loads(text)
    except ValueError:
        return text
    if isinstance(found, dict) and found.keys() == {"error", "message"}:
        raise StepFailed(found["message"])
    return found



@dataclass
class Steps:
    """What a step may use. A step gets it from `steps()`."""

    run: RunContext
    _call: str
    _tools: Registry
    _approvals: Approvals
    _uses: tuple[str, ...]
    _outer: RunnableConfig | None  # of the call of the flow, where a question is kept if steps are not saved
    _asked: int = 0  # questions to the model
    _thought: dict[str, Any] = field(default_factory=dict)  # what it answered
    _again: dict[str, int] = field(default_factory=dict)  # how often the same was asked

    def _earlier(self) -> dict[str, Any]:
        """What the model said before the user was asked. It comes back with their answer, see `_data` in runtime.py."""
        with self._kept_outside():
            waited = get_config().get("configurable", {}).get(CONFIG_KEY_SCRATCHPAD)
        for said in waited.resume if waited else ():
            self._thought = {**(said.get("thought") or {}), **self._thought}
        return self._thought

    @contextmanager
    def _kept_outside(self) -> Generator[None]:
        if self._outer is None:
            yield
            return
        token = var_child_runnable_config.set(self._outer)
        try:
            yield
        finally:
            var_child_runnable_config.reset(token)

    async def call(self, tool: str, **args: Any) -> Any:
        """Calls a tool as an agent would: the user is asked first where the settings say so, and what it does is on the ledger.

        If the user is asked, the flow stops here. The step then runs again from its beginning, so a step should
        have one such call, and nothing before it that may not happen twice.
        """
        if tool not in self._uses:
            raise RuntimeError(f"'{tool}' is not in `uses` of this flow")
        step = get_config().get("metadata", {}).get("langgraph_node", "")
        digest = args_hash(tool, args)
        call = f"{self._call}.{step}.{digest[:16]}"  # the same after a restart
        with self._kept_outside():
            if self._approvals.asks(tool, args, self.run.approvals, exposed=self.run.exposure.seen):
                asked = {
                    "action_requests": [{"name": tool, "args": args}],
                    "review_configs": [{"action_name": tool, "allowed_decisions": self._approvals.terms(tool)[0]}],
                    "asked": digest,
                    "thought": self._thought,
                }
                while (said := interrupt(asked)).get("asked") != digest:
                    pass  # an answer to another question: after a restart the model may have written something else
                decision = said["decisions"][0]
                if decision["type"] == "reject":
                    raise Rejected(decision["message"])
                if decision["type"] == "respond":
                    return decision["message"]
            _report("tool.started", {"tool": tool, "call_id": call, "source": "subagent"})
            if self._approvals.exposes(tool):
                await self.run.exposure.note()
            status = "error"
            try:
                node = ToolNode([self._tools[tool].tool])
                done = (await node.ainvoke({"messages": [AIMessage("", tool_calls=[{"name": tool, "args": args, "id": call, "type": "tool_call"}])]}))["messages"][-1]
                if done.status == "error":
                    raise StepFailed(str(done.text))
                found, status = _read(str(done.text)), "success"
            finally:
                _report("tool.completed", {"tool": tool, "call_id": call, "status": status, "source": "subagent"})
        return found

    async def ask[T: BaseModel](self, prompt: str, answer: type[T] | None = None, instructions: str | None = None, tools: Sequence[str] = ()) -> Any:
        """Asks the model of the agent. With `answer`, the result is an object of that class.

        With `tools`, the model works as an agent inside this step: it calls them as often as it needs, then answers.
        They have to be in `uses`, and none may need an approval, because a step that waits begins again.

        When the flow begins again after a question to the user, the model is not asked again: what they approved stays as it was.
        """
        about = args_hash("ask", {"prompt": prompt, "instructions": instructions, "answer": answer and answer.__name__, "tools": list(tools)})
        n = self._again[about] = self._again.get(about, 0) + 1
        if (key := f"{about}.{n}") in (earlier := self._earlier()):
            return answer.model_validate(earlier[key]) if answer else earlier[key]
        found = await self._think(prompt, answer, instructions, tools)
        self._thought[key] = found.model_dump(mode="json") if isinstance(found, BaseModel) else found
        return found

    async def _think(self, prompt: str, answer: type[BaseModel] | None, instructions: str | None, tools: Sequence[str]) -> Any:
        asking = current_asking.get()
        if asking is None:
            raise RuntimeError("no run is under way")
        about = instructions or asking.instructions
        sent: list[BaseMessage] = [*([SystemMessage(about)] if about else []), HumanMessage(prompt)]
        lent = [self._tools[name].tool for name in self._lent(tools)]
        model = asking.model
        if answer or lent:
            model = model.bind_tools([*lent, *([answer] if answer else [])], tool_choice="any" if answer else None)
        for _ in range(asking.most if tools else 3):
            self._asked += 1
            if self._asked > asking.most:
                raise StepFailed("The flow asked the model too often.")
            reply = await model.ainvoke(sent)
            if any(c["name"] in tools for c in reply.tool_calls):
                sent.append(reply)
                for c in reply.tool_calls:  # each one needs a result
                    text = await self._lend(c["name"], c["args"]) if c["name"] in tools else "Answer once you have the other results."
                    sent.append(ToolMessage(text, tool_call_id=c["id"], name=c["name"]))
                continue
            if answer is None:
                return str(reply.text)
            if not reply.tool_calls:
                sent += [reply, HumanMessage(f"Answer by calling {answer.__name__}.")]
                continue
            try:
                return answer.model_validate(reply.tool_calls[0]["args"])
            except ValidationError as e:
                wrong = json.dumps(e.errors(include_url=False, include_context=False, include_input=False))
                sent += [reply, *(ToolMessage(wrong, tool_call_id=c["id"], name=c["name"]) for c in reply.tool_calls)]
        raise StepFailed("The model gave no answer of the kind that was asked for.")

    def _lent(self, tools: Sequence[str]) -> Sequence[str]:
        """The tools for a step that works as an agent."""
        for name in tools:
            if name not in self._uses:
                raise RuntimeError(f"'{name}' is not in `uses` of this flow")
            if self._approvals.asks(name, None, self.run.approvals, exposed=self.run.exposure.seen):
                raise RuntimeError(f"'{name}' may need an approval, so a step has to call it itself")
        return tools

    async def _lend(self, name: str, args: dict[str, Any]) -> str:
        try:
            found = await self.call(name, **args)
        except StepFailed as e:
            return to_json({"error": "failed", "message": str(e)})
        return found if isinstance(found, str) else to_json(found)


def _report(kind: str, data: dict[str, Any]) -> None:
    if send := trace.report.get():
        send(RunEvent(kind, data))


_current: ContextVar[Steps] = ContextVar("current_steps")


def steps() -> Steps:
    return _current.get()


@dataclass(frozen=True)
class Flow:
    name: str
    description: str
    """For the model that may call it."""
    graph: StateGraph[Any, Any, Any, Any]
    """Its state has `request`, what the user wrote or the agent passed on, and `answer`, the result."""
    uses: tuple[str, ...] = ()
    """The tools it calls."""


class Flows(dict[str, Flow]):
    def add(self, flow: Flow) -> None:
        if flow.name in self:
            raise RuntimeError(f"two flows are called '{flow.name}'")
        self[flow.name] = flow

    def join(self, tools: Registry, settings: Settings, approvals: Approvals) -> None:
        """Offer them as tools. A flow whose tools are not all switched on is left out."""
        for flow in self.values():
            if missing := [x for x in flow.uses if x not in tools]:
                log.warning("a flow is left out, because tools it uses are off", extra={"flow": flow.name, "missing": missing})
                continue
            # Inside a workflow a tool is one step of Temporal, so there a flow begins again after a crash.
            saves = settings.flows.of(flow.name) == "steps" and not settings.runs_in_workflows
            graph = flow.graph.compile(checkpointer=None if saves else False, name=flow.name)
            tools.add(source=FLOW)(_tool(flow, graph, tools, approvals, saves))
            tools[flow.name] = replace(tools[flow.name], uses=flow.uses, diagram=graph.get_graph().draw_mermaid())


def _tool(flow: Flow, graph: Any, tools: Registry, approvals: Approvals, saves: bool) -> StructuredTool:
    async def run(request: str, runtime: ToolRuntime[RunContext]) -> str:
        outer = None if saves else get_config()
        token = _current.set(Steps(runtime.context, runtime.tool_call_id or "", tools, approvals, flow.uses, outer))
        answer, at = "", 0
        try:
            how: Any = {} if saves else {"durability": "exit"}
            async for part in graph.astream({"request": request}, stream_mode="updates", context=runtime.context, **how):
                for step, update in part.items():
                    if step.startswith("__"):
                        continue
                    at += 1
                    _report("tool.progress", {"tool": flow.name, "call_id": runtime.tool_call_id, "progress": at, "total": None, "message": step})
                    answer = (update or {}).get("answer") or answer
        except StepFailed as e:
            return str(e)
        finally:
            _current.reset(token)
        return answer

    return StructuredTool.from_function(coroutine=run, name=flow.name, description=flow.description)


class FlowModel(GuardedChatModel):
    """Stands where the model of an agent stands: calls the flow with the message of the user, and says what it returned."""

    flow: str

    async def _astream(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> AsyncIterator[ChatGenerationChunk]:
        last = messages[-1]
        if isinstance(last, ToolMessage) and last.name == self.flow:
            yield _chunk(str(last.text))
        elif self.flow not in {tool_name(t) for t in kwargs.get("guarded_tools", [])}:
            yield _chunk(NO_QUESTIONS)
        else:
            asked = next((str(m.text) for m in reversed(messages) if isinstance(m, HumanMessage) and (m.id or "").startswith("run-")), "")
            yield _chunk("", [{"name": self.flow, "args": json.dumps({"request": asked}), "id": f"call_{new_id()}", "index": 0, "type": "tool_call_chunk"}])


def _chunk(text: str, calls: list[Any] | None = None) -> ChatGenerationChunk:
    return ChatGenerationChunk(message=AIMessageChunk(content=text, tool_call_chunks=calls or []))
