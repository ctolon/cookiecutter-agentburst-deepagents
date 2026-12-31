#% set p = cookiecutter
# Graph flows

An agent decides itself what to do next. A flow does not: code says which step follows, and the model is asked only inside a step. This page helps to choose, and then to write one.

- [Flow or agent](#flow-or-agent)
- [Write one](#write-one)
- [What a step may do](#what-a-step-may-do)
- [Use it](#use-it)
- [When it waits or its process dies](#when-it-waits-or-its-process-dies)
- [Limits](#limits)

## Flow or agent

| | Agent | Flow |
|---|---|---|
| Order of the steps | the model decides | code decides |
| Good for | questions nobody can foresee | a process with rules: a payment, an application, a report |
| Model calls | one for each step and more | only where a step asks for one |
| A step can be left out | yes, the model may forget it | no |
| Changing it | the definition, without a deployment | code, with a deployment |

Take a flow when a missing step would be a mistake. Take an agent when you cannot draw the way.

Both together work in two directions, also at once:

| | Who leads | Example |
|---|---|---|
| Agent with a flow as a tool | the agent talks to the user and hands over the part with rules | a chat in which money can be sent |
| Flow with an agent in a step | code says what happens when, and one step looks around by itself: `ask(…, tools=[…])` | an application: check, let the agent research, decide, ask for approval |

```mermaid
flowchart LR
  q([Task]) --> a{Can you draw<br/>the way?}
  a -- no --> agent[Agent]
  a -- yes --> b{Must every step<br/>happen?}
  b -- no --> agent
  b -- yes --> c{Does it begin with<br/>a free conversation?}
  c -- yes --> both[Agent with the<br/>flow as a tool]
  c -- no --> flow[Agent with `flow`]
```

## Write one

One file in `src/agentburst/agent_runtime/flows/own/`, found by itself. The example there, `announcement.py`, writes a message, asks the user, and sends it:

```mermaid
stateDiagram-v2
  [*] --> Write
  Write --> Send: fits
  Write --> Refuse: too long
  Send --> [*]: sent
  Send --> Refuse: not approved
  Refuse --> [*]
```

It is a [`StateGraph`](https://docs.langchain.com/oss/python/langgraph/graph-api) of LangGraph. The state has `request`, what the user wrote, and `answer`, the result:

```python
async def write(state: State) -> dict[str, Any]:
    message = await steps().ask(f"Write the message this request asks for: {state.get('request')}", Message)
    return message.model_dump()


async def send(state: State) -> dict[str, Any]:
    try:
        sent = await steps().call("send_message", to=state["to"], text=state["text"])
    except Rejected:
        return {"why": "You did not approve it."}
    return {"answer": f"Sent. Reference: {sent['reference']}"}


def register(flows: Flows) -> None:
    graph = StateGraph(State)
    graph.add_node("write", write)
    ...
    flows.add(Flow("announce", "Write a message and send it once approved.", graph, uses=("send_message",)))
```

Add the graph as it is, without `compile`: the application decides where its steps are saved.

`agentburst-admin flows announce` draws it from the code, so the picture in your documentation can be made again after a change. Switch flows on:

```yaml
features:
  graph_flows: true
```

## What a step may do

| | |
|---|---|
| `call("send_message", to=…, text=…)` | Calls a registered tool. Approval rules, the action ledger, the audit log and the metrics are the same as for an agent. The result comes back as a value |
| `ask("…", Message)` | Asks the model of the agent once. With a class, the answer is an object of it. Masking, fallback models, guardrails and quotas count |
| `ask("…", Report, tools=["search_knowledge"])` | The same as an agent of its own: the model calls these tools as often as it needs, then answers. They have to be in `uses`, and none may need an approval |
| `call("ask_user", question=…)` | Asks the user and returns what they write. Put `ask_user` into `uses` |

- A tool that is not in `uses` is refused. If one in `uses` is switched off, the flow is left out and the log says so.
- When the user does not approve, `call` raises `Rejected`; when a tool fails, `StepFailed`. A step can catch them. If none does, the flow ends and the message is its answer.
- Independent reading calls can run at the same time inside one step with `asyncio.gather`.

## Use it

**In place of the model.** The agent then has every way in that others have: `invoke`, `stream`, `runs`{% if p.openai_api %}, the OpenAI API{% endif %}{% if p.schedules %}, schedules{% endif %}.

```json
{"slug": "announce", "name": "Announcements", "config": {"system_prompt": "You write short, friendly messages.", "flow": "announce"}}
```

`system_prompt`, `model` and the other model settings count for the steps that use `ask`. `tools`, `subagents`, `response_schema`, `rubric` and `routes` are refused, because nothing would use them. The flow gets the last message of the user, not the conversation before it.

**As a tool.** Name it in `tools` of an agent or a subagent, like any other tool. It gets one text, `request`.

Clients see each step as `tool.progress` and each call as `tool.started` and `tool.completed`.

## When it waits or its process dies

```mermaid
sequenceDiagram
  participant A as Process 1
  participant DB as Database
  participant U as User
  participant B as Process 2
  A->>DB: step 1 done, step 2 begins
  A->>DB: waits for approval
  Note over A: may end now
  U->>B: approve
  B->>DB: read step and state
  B->>B: step 2 again, now with the approval
  B->>DB: ledger: sent once
```

| `flows.save` | Kept | After a crash or an approval |
|---|---|---|
| `steps`, the default | the step and the state before each step | goes on with the step it was in |
| `restart` | what the user decided, and what the model answered up to then | starts again from the first step |

`flows.save_by_name` sets it for single flows. With `queue.temporal_mode: workflow` a flow is one step of Temporal, so there only `restart` is possible, and it is the default. With `restart` the steps run again after an approval, but the model is not asked again: they get the answers it gave before the flow waited. After a crash it is asked again and may write something else; then the user is asked again as well, because an approval counts for exactly the arguments they saw.

A step that was interrupted runs again from its beginning. So:

- one changing call for each step, and nothing before it that may not happen twice;
- values the next step needs go into the state, not into variables of the module.

A call that is on the ledger is not sent again, whichever mode is set.

## Limits

- A flow cannot ask for approval in a one-off request without a conversation. It says so instead of running.
- `max_model_calls` of the agent also limits `ask`.
- Changing the steps of a flow while one is waiting: a removed or renamed step cannot be continued, and that run fails. Let waiting runs end first, or keep the old step.
#% if p.queue == "temporal" or p.all_adapters
- In Temporal a flow is one activity, however many steps it has. See [temporal.md](temporal.md).
#% endif
