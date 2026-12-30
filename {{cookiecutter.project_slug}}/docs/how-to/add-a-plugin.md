#% set p = cookiecutter
# Add a plugin

A plugin is your own code around the calls of an agent: it can measure, change, refuse or repeat them. For checks of text use a [guard](add-a-guard.md), for more information in the prompt a [context source](add-a-context-source.md).

```mermaid
flowchart LR
  subgraph first [First plugin of the list]
    subgraph second [Second plugin]
      call[Model or tool call]
    end
  end
  request[Request] --> first --> result[Result, through both again]
```

A plugin is a LangChain `AgentMiddleware` in `src/agentburst/agent_runtime/plugins.py`, registered by name:

```python
from datetime import UTC, datetime

from langchain_core.messages import ToolMessage


@plugin("office_hours_only")
class OfficeHoursOnly(AgentMiddleware[Any, Any, Any]):
    """No messages at night."""

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        call = request.tool_call
        if call["name"] == "send_message" and not 8 <= datetime.now(UTC).hour < 18:
            text = "Messages can only be sent between 8 and 18 UTC."
            return ToolMessage(text, tool_call_id=call["id"], name=call["name"], status="error")
        return await handler(request)
```

| Method | Around |
|---|---|
| `awrap_model_call(request, handler)` | A request to the model. `request.override(...)` changes messages, prompt, tools or model |
| `awrap_tool_call(request, handler)` | One tool call. Not calling `handler` skips it |
| `abefore_agent`, `aafter_agent` | The run |
| `abefore_model`, `aafter_model` | A step. They return changes to the state |

Ready-made middleware of LangChain fits as well:

```python
@plugin("select_tools")
def select_tools() -> Any:
    from langchain.agents.middleware import LLMToolSelectorMiddleware

    return LLMToolSelectorMiddleware(max_tools=5)
```

Switch it on for an agent, and for its subagents: `"plugins": ["office_hours_only"]`. The order of the list counts; the first is the outermost.

- The factory runs when an agent is built. One object then serves many runs at the same time, so keep nothing about a run in its attributes.
- Use only the async methods.
- A plugin sits inside the approval: what it refuses may already have been approved by the user.
- Never call a tool that writes yourself, and never call `handler` twice for one. The ledger catches the repetition, but the model gets a confusing answer.

A part that should have fields of its own in the definition of an agent is more than a plugin: [build-a-custom-harness.md](build-a-custom-harness.md) shows one.
