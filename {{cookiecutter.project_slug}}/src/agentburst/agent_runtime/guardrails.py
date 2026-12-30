"""Puts the guards of `guards/` around deepagents. Answers are checked where they are made, in model.py."""

from __future__ import annotations

from itertools import takewhile
from typing import Any

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agentburst.agent_runtime.guards import Refused, current_guard


class GuardrailMiddleware(AgentMiddleware[Any, Any, Any]):
    @hook_config(can_jump_to=["end"])
    async def abefore_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        guard = current_guard.get()
        if guard is None:
            return None
        try:
            for m in takewhile(lambda m: not isinstance(m, AIMessage), reversed(state["messages"])):
                if isinstance(m, HumanMessage):  # a run may bring several
                    await guard.incoming(str(m.text))
        except Refused as e:
            return {"messages": [AIMessage(guard.answer(e))], "jump_to": "end"}
        return None

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        result, guard = await handler(request), current_guard.get()
        if not guard or not isinstance(result, ToolMessage):
            return result
        if isinstance(result.content, str):
            return result.model_copy(update={"content": await guard.result(result.content)})
        blocks = list[Any]()  # how MCP servers answer
        for block in result.content:
            if isinstance(block, str):
                blocks.append(await guard.result(block))
            else:
                blocks.append({**block, "text": await guard.result(block["text"])} if isinstance(block.get("text"), str) else block)
        return result.model_copy(update={"content": blocks})
