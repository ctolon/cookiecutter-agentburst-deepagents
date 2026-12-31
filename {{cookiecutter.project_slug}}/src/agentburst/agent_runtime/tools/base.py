"""How tools are registered. Descriptions are for the model; user identity comes from the run context."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from functools import wraps
from contextvars import ContextVar
from typing import Any

import httpx
from langchain_core.tools import BaseTool

from agentburst.config.settings import Backoff
from agentburst.application.actions import ActionService, Target, current_flow_call, tool_error
from agentburst.application.ports import UowFactory
from agentburst.config.settings import Settings
from agentburst.domain.errors import ActionUnresolved, AgentburstError, ArgumentsChanged, NeedsOperator, OutcomeUnknown, Unavailable

log = logging.getLogger(__name__)
FAILURES = (Unavailable, OSError, TimeoutError, httpx.TransportError)  # technical ones, that may be over soon
_again: ContextVar[bool] = ContextVar("another_attempt_follows", default=False)
asks_through: ContextVar[Callable[[dict[str, Any]], dict[str, Any]] | None] = ContextVar("asks_through", default=None)
"""Inside a step of a flow: asks the user what a tool wants to know, or gives the answer once it is there."""


@dataclass
class RegisteredTool:
    tool: BaseTool
    writes: bool = False
    source: str = ""  # such as mcp:github
    uses: tuple[str, ...] = ()  # the tools that a graph flow calls
    diagram: str = ""  # of a graph flow, in Mermaid
    runner: Any = None  # of a graph flow, see flows/base.py
    operation: str = ""  # what it does, if several tools do the same
    target: Target | None = None


@dataclass(frozen=True)
class Toolbox:
    """What the application lends to tools. Connections of your own go through `closing`, which ends them with the application."""

    settings: Settings
    actions: ActionService
    uow: UowFactory
    closing: Callable[[Any], Any]


async def retried(call: Callable[[], Awaitable[Any]], retries: int, backoff: Backoff) -> Any:
    """`tool_retries`. The model hears of a technical failure only after the last attempt."""
    for attempt in range(1, retries + 1):
        token = _again.set(True)
        try:
            return await call()
        except FAILURES as e:
            log.warning("a tool failed, trying again", extra={"attempt": attempt, "reason": type(e).__name__})
        finally:
            _again.reset(token)
        await asyncio.sleep(backoff.wait(attempt))
    return await call()


def _failed(e: Exception) -> str:
    if isinstance(e, AgentburstError):
        return tool_error(e)
    log.warning("a tool failed", exc_info=e)
    return tool_error(Unavailable(f"the tool did not answer ({type(e).__name__})"))


def for_the_step(e: Exception) -> bool:
    """A step of a flow has to tell these from a refusal, so they reach it as they are."""
    return isinstance(e, NeedsOperator) or (current_flow_call.get() is not None and isinstance(e, OutcomeUnknown | ActionUnresolved | ArgumentsChanged))


def to_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


class Registry(dict[str, RegisteredTool]):
    def __init__(self, given: dict[str, RegisteredTool] | None = None) -> None:
        super().__init__(given or {})
        self.instead: dict[str, list[str]] = {}
        """Tools that an agent gets in place of the one it names."""
        self.actions: ActionService | None = getattr(given, "actions", None)

    def named(self, names: list[str]) -> list[str]:
        """The tools behind the names in an agent. One that is switched off since the agent was saved is left out."""
        return list(dict.fromkeys(x for n in names for x in self.instead.get(n, [n]) if x in self))

    def reach(self, names: Iterable[str]) -> set[str]:
        """These tools and the ones they call themselves."""
        return {x for n in names for x in (n, *(self[n].uses if n in self else ()))}

    def acts(self, name: str) -> bool:
        """Whether a call can change something."""
        return any(self[n].writes for n in self.reach([name]) if n in self)

    def add[T: BaseTool](self, *, writes: bool = False, source: str = "", target: Target | None = None, operation: str = "") -> Callable[[T], T]:
        """`writes` means the tool changes something: with features.hitl on, the user approves each call.

        `target` names the arguments that say whom or what it is aimed at, or is a function that finds the lasting id behind
        them. While the result of a call is not known, no other one with the same target is sent. Never name what may differ
        from one attempt to the next, such as a text or an amount. Without `target` the whole tool waits. Tools that do the
        same thing in different ways share an `operation`.
        """

        def register(tool: T) -> T:
            if tool.name in self:
                raise RuntimeError(f"two tools are called '{tool.name}'")
            _report_errors(tool)
            self[tool.name] = RegisteredTool(tool, writes, source, operation=operation, target=target)
            return tool

        return register


def _report_errors(tool: Any) -> None:
    """Tell the model about expected failures instead of ending the run."""
    call = getattr(tool, "coroutine", None)
    if call is None:
        return

    @wraps(call)  # LangGraph reads there whether the tool wants to know its run
    async def reported(*args: Any, **kwargs: Any) -> Any:
        try:
            return await call(*args, **kwargs)
        except (AgentburstError, *FAILURES) as e:
            if (_again.get() and isinstance(e, FAILURES)) or for_the_step(e):
                raise
            text = _failed(e)
            return (text, None) if tool.response_format == "content_and_artifact" else text

    tool.coroutine = reported
