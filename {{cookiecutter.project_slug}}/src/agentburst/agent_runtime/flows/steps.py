"""Where flows meet deepagents: how a step calls a tool and asks the model, and how an agent calls a flow."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from langchain.tools import ToolRuntime
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import StructuredTool
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt
from pydantic import BaseModel, ValidationError

from agentburst.agent_runtime import trace
from agentburst.agent_runtime.flows.base import FLOW, NO_QUESTIONS, BaseSteps, Kept, Runner, StepFailed, shown
from agentburst.agent_runtime.model import GuardedChatModel, call_chunk, tool_name
from agentburst.agent_runtime.tools.base import asks_through
from agentburst.application.ports import RunContext, RunEvent
from agentburst.domain.models import new_id

__all__ = ["FLOW", "Asking", "FlowModel", "Steps", "current_asking", "flow_tool"]


@dataclass(frozen=True)
class Asking:
    """The model that `Steps.ask` uses: the one of the agent, with its limits, masking and guardrails."""

    model: Any
    instructions: str
    most: int


current_asking: ContextVar[Asking | None] = ContextVar("current_asking", default=None)


class Steps(BaseSteps):
    def _report(self, kind: str, data: dict[str, Any]) -> None:
        if send := trace.report.get():
            send(RunEvent(kind, data))

    async def _invoke(self, tool: str, args: dict[str, Any], call: str, digest: str, said: dict[str, Any] | None) -> str:
        def ask(value: dict[str, Any]) -> dict[str, Any]:  # an MCP server wants to know something, see tools/mcp.py
            id = value["asked"]
            if id not in (answers := (said or {}).get("answers", {})):
                questions = [r["args"] for r in value["action_requests"]]
                self._pause({"call": call, "digest": digest, "pause": {**value["pause"], "id": id, "shown": questions}})
            return {"decisions": answers[id], "asked": id, "pause": value["pause"]}

        token = asks_through.set(ask)
        try:
            node = ToolNode([self._flow.tools[tool].tool])
            done = (await node.ainvoke({"messages": [AIMessage("", tool_calls=[{"name": tool, "args": args, "id": call, "type": "tool_call"}])]}))["messages"][-1]
        finally:
            asks_through.reset(token)
        if done.status == "error":
            raise StepFailed(str(done.text))
        return str(done.text)

    async def _think(self, prompt: str, answer: type[BaseModel] | None, instructions: str | None, tools: Sequence[str]) -> Any:
        asking = current_asking.get()
        if asking is None:
            raise RuntimeError("no run is under way")
        about = instructions or asking.instructions
        sent: list[BaseMessage] = [*([SystemMessage(about)] if about else []), HumanMessage(prompt)]
        lent = [self._flow.tools[name].tool for name in self._lent(tools)]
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


def flow_tool(runner: Runner) -> StructuredTool:
    """The flow as a tool of an agent."""

    async def run(request: str, runtime: ToolRuntime[RunContext]) -> str:
        def steps(kind: type[Steps], kept: Kept, runner: Runner, place: Callable[[], str]) -> Steps:
            return kind(request, runtime.context, kept, runner, place)

        def pause(waiting: dict[str, Any]) -> list[dict[str, str]]:
            actions = shown(waiting)
            value = {
                "action_requests": [{"name": tool, "args": args} for _, tool, args in actions],
                "review_configs": [{"action_name": tool, "allowed_decisions": runner.approvals.terms(tool)[0]} for _, tool, _ in actions],
                "asked": f"{runner.name}.{waiting['n']}", "flow": waiting["n"], "first": actions[0][0],
            }  # fmt: skip
            while (said := interrupt(value)).get("asked") != value["asked"]:
                pass  # the answer to an earlier question
            return said["decisions"]

        return await runner.run(runtime.context, runtime.tool_call_id or "", request, steps, pause)

    return StructuredTool.from_function(coroutine=run, name=runner.name, description=runner.description)


class FlowModel(GuardedChatModel):
    """Stands where the model of an agent stands: calls the flow with the message of the user, and says what it returned."""

    flow: str

    async def _astream(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> AsyncIterator[ChatGenerationChunk]:
        last = messages[-1]
        if isinstance(last, ToolMessage) and last.name == self.flow:
            yield ChatGenerationChunk(message=AIMessageChunk(content=str(last.text)))
        elif self.flow not in {tool_name(t) for t in kwargs.get("guarded_tools", [])}:
            yield ChatGenerationChunk(message=AIMessageChunk(content=NO_QUESTIONS))
        elif resumed := self._resumed(messages, kwargs):
            yield resumed
        else:
            asked = next((str(m.text) for m in reversed(messages) if isinstance(m, HumanMessage) and (m.id or "").startswith("run-")), "")
            yield call_chunk(self.flow, {"request": asked}, f"call_{new_id()}")
