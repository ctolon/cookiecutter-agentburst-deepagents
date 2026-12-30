"""One question to a model from outside an agent: no tools, no history, no guardrails, and nothing of it in the stream of the run."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from agentburst.adapters.llm.factory import build_model
from agentburst.config.settings import ModelSettings



@dataclass(frozen=True)
class Said:
    text: str
    input_tokens: int
    output_tokens: int


Ask = Callable[[str, list[tuple[Literal["user", "assistant"], str]]], Awaitable[Said]]
"""The instructions, which may be empty, and the messages."""


def asker(settings: ModelSettings) -> Ask:
    model = build_model(settings)

    async def ask(instructions: str, messages: list[tuple[Literal["user", "assistant"], str]]) -> Said:
        sent: list[BaseMessage] = [SystemMessage(instructions)] if instructions else []
        sent += [HumanMessage(text) if role == "user" else AIMessage(text) for role, text in messages]
        text, tokens = "", [0, 0]
        # Not `ainvoke`: LangGraph would show the user what this model writes.
        async for chunk in model._astream(sent):
            text += str(chunk.message.text)
            if usage := getattr(chunk.message, "usage_metadata", None):
                tokens = [tokens[0] + usage["input_tokens"], tokens[1] + usage["output_tokens"]]
        return Said(text, *tokens)

    return ask
