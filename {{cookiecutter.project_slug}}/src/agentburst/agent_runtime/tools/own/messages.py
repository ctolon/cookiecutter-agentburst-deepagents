"""A tool that changes something: the user approves it, and it happens once. Copy this file, then delete it."""

from __future__ import annotations

from langchain.tools import ToolRuntime
from langchain_core.tools import tool

from agentburst.adapters.demo.messenger import MockMessenger
from agentburst.agent_runtime.tools.base import Registry, Toolbox, to_json
from agentburst.application.ports import Messenger, RunContext


def register(tools: Registry, box: Toolbox) -> None:
    messenger: Messenger = MockMessenger()

    # What the user is asked to approve must be exactly what is sent, so every argument is a tool parameter.
    @tools.add(writes=True, target=("to",))
    @tool
    async def send_message(to: str, text: str, runtime: ToolRuntime[RunContext]) -> str:
        """Send a message to somebody on the user's behalf.

        The user confirms on their own screen, so do not ask for confirmation in chat. Call it once per
        message and never repeat it after an error that says the outcome is unknown.
        """
        # The user's identity comes from the run, never from the model.
        ctx = runtime.context
        result = await box.actions.run(
            ctx,
            runtime.tool_call_id or "",
            "send_message",
            {"to": to, "text": text},
            lambda key: messenger.send(ctx.user_id, to, text, key),
        )
        return to_json(result)

    box.actions.lookup("send_message", messenger.find)
