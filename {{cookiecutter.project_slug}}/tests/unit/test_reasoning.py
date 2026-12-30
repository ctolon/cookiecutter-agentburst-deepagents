"""A model gets its own thinking back within one answer, if llm.models says so."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult

from agentburst.agent_runtime.model import GuardedChatModel, kept_reasoning


class Thinker(BaseChatModel):
    asked: list[list[BaseMessage]] = []  # noqa: RUF012

    @property
    def _llm_type(self) -> str:
        return "thinker"

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        raise NotImplementedError

    async def _astream(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> AsyncIterator[ChatGenerationChunk]:
        self.asked.append(messages)
        for block in ({"thinking": "The user "}, {"thinking": "wants a look"}, {"signature": "s1"}):
            yield ChatGenerationChunk(message=AIMessageChunk(content=[{"type": "thinking", "index": 0, **block}]))
        call: Any = {"name": "look", "args": "{}", "id": "c1", "index": 1, "type": "tool_call_chunk"}
        yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[call]))


@pytest.mark.parametrize("keep", [True, False])
async def test_thinking_comes_back_after_a_tool_call(keep: bool) -> None:
    inner = Thinker(asked=[])
    model = GuardedChatModel(models=[(inner, False, {})], keep_reasoning=[keep])
    kept_reasoning.set({})
    first = await model.ainvoke([HumanMessage("hi")])
    assert first.content == "" and first.tool_calls[0]["id"] == "c1"  # what is saved has none
    history = [HumanMessage("hi"), first, ToolMessage("seen", tool_call_id="c1")]

    async def thoughts() -> Any:
        await model.ainvoke(history)
        said = inner.asked[-1][1]
        assert isinstance(said, AIMessage) and said.tool_calls[0]["id"] == "c1"
        return said.content

    expected = [{"type": "thinking", "index": 0, "thinking": "The user wants a look", "signature": "s1"}]
    assert await thoughts() == (expected if keep else "")
    kept_reasoning.set({("another-model", "c1"): expected})
    assert await thoughts() == ""  # that of another model stays away
