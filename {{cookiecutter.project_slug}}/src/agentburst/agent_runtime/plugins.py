"""Your own middleware. Register it here by name; an agent switches it on with `plugins: [name]`.

LangChain's ready-made middleware fits as well: return e.g. `LLMToolSelectorMiddleware(...)` from a factory.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware

log = logging.getLogger(__name__)

PLUGINS: dict[str, Callable[[], AgentMiddleware[Any, Any, Any]]] = {}


def plugin(name: str) -> Callable[[Callable[[], Any]], Callable[[], Any]]:
    def register(factory: Callable[[], Any]) -> Callable[[], Any]:
        PLUGINS[name] = factory
        return factory

    return register


@plugin("log_tool_times")
class LogToolTimes(AgentMiddleware[Any, Any, Any]):
    """An example: writes the duration of every tool call to the log."""

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        started = time.perf_counter()
        try:
            return await handler(request)
        finally:
            seconds = round(time.perf_counter() - started, 3)
            log.info("tool call", extra={"tool": request.tool_call["name"], "seconds": seconds})
