"""Python for calculations: Monty, an interpreter in Rust. It has no way to the host, its files or the network."""

from __future__ import annotations

import asyncio
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.tools import StructuredTool

from agentburst.config.settings import AgentSettings


def _evaluate(code: str, limits: AgentSettings) -> str:
    from pydantic_monty import CollectString, Monty, MontyError

    seconds, most = limits.code_seconds, limits.code_output
    printed = CollectString(max_bytes=most * 4)
    try:
        # A process of its own for every call, so nothing is left for the next user.
        with (
            Monty(max_processes=1, request_timeout=seconds + 5) as pool,
            pool.checkout(limits={"max_memory": limits.code_memory_mb * 2**20, "max_feed_duration_secs": float(seconds)}) as session,
        ):
            value = session.feed_run(code, print_callback=printed)
            result = "" if value is None else str(value)
    except MontyError as e:
        result = str(e) if ":" in str(e) else f"{type(e).__name__.removeprefix('Monty')}: {e}"
    return "\n".join(x for x in (printed.output.rstrip("\n"), result) if x)[:most] or "(no output)"


class PythonCode(AgentMiddleware):
    def __init__(self, limits: AgentSettings) -> None:
        super().__init__()

        async def run_python(code: str) -> str:
            """Run Python and get what it prints, and the value of its last expression.

            Use it for calculations and for transforming data. It knows the language and a small part of the standard
            library, such as math, re, json and datetime. There is no network, no file access and no other package, and
            nothing is kept between calls. It stops after a few seconds.
            """
            return await asyncio.to_thread(_evaluate, code, limits)

        self.tools: list[Any] = [StructuredTool.from_function(coroutine=run_python, name="run_python")]
