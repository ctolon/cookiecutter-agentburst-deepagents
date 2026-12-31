"""Turns an agent definition into deepagents' building blocks: middleware, file backend, permissions, subagents."""

from __future__ import annotations

import hashlib
#% if cookiecutter.rag and cookiecutter.sandbox != "none"
import posixpath
#% endif
from collections.abc import Callable
from typing import Any, cast

from deepagents.backends.protocol import WriteResult
from deepagents import FilesystemMiddleware, FilesystemPermission, SubAgent
#% if cookiecutter.async_subagents
from deepagents import AsyncSubAgent
#% endif
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend, StoreBackend
from deepagents.middleware.rubric import RubricMiddleware
from deepagents.middleware.summarization import (
    SummarizationMiddleware,
    SummarizationToolMiddleware,
    compute_summarization_defaults,
    create_summarization_tool_middleware,
)
from langchain.agents.middleware import (
    AgentMiddleware,
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    ModelResponse,
    ModelCallLimitMiddleware,
    TodoListMiddleware,
    ToolCallLimitMiddleware,
    ToolSearchMiddleware,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
#% if cookiecutter.rag and cookiecutter.sandbox != "none"
from langchain_core.tools import StructuredTool
#% endif
#% if cookiecutter.rag
from langgraph.runtime import get_runtime
#% endif

#% if cookiecutter.sandbox != "none"
from agentburst.agent_runtime.commands import refusal
#% endif
#% if cookiecutter.code_interpreter in ["javascript", "both"]
from agentburst.agent_runtime.approvals import LASTING, Approvals
#% else
from agentburst.agent_runtime.approvals import Approvals
#% endif
from agentburst.agent_runtime.config import AgentConfig
from agentburst.agent_runtime.context import KNOWLEDGE, NOTES, ContextBuilder, Wanted
from agentburst.agent_runtime.decisions import ChatDecisions
#% if cookiecutter.rag
from agentburst.agent_runtime.folders import KeptFolder
#% endif
from agentburst.agent_runtime.guardrails import GuardrailMiddleware
from agentburst.agent_runtime.flows.base import FLOW, NOT_WITH_FLOW, begun
from agentburst.agent_runtime.instructions import Instructions
from agentburst.agent_runtime.outside import outside
from agentburst.agent_runtime.parallel import slot
#% if cookiecutter.code_interpreter in ["javascript", "both"]
from agentburst.agent_runtime.parallel import started_subagents
#% endif
from agentburst.agent_runtime.plugins import PLUGINS
#% if cookiecutter.code_interpreter in ["python", "both"]
from agentburst.agent_runtime.python_code import PythonCode
#% endif
#% if cookiecutter.skills and cookiecutter.sandbox != "none"
#% endif
from agentburst.agent_runtime.tools.base import Registry, retried, to_json
#% if cookiecutter.rag
from agentburst.application.artifacts import ARTIFACTS
from agentburst.application.artifacts import KNOWLEDGE as KNOWLEDGE_FILES
from agentburst.application.ports import RunContext
#% endif
from agentburst.config.settings import Backoff, Settings
from agentburst.domain.errors import ValidationFailed
from agentburst.domain.schemas import misfit

MEMORY_FILE = "/memories/AGENTS.md"
READ_TOOLS = ["ls", "read_file", "glob", "grep"]
WRITE_TOOLS = ["write_file", "edit_file", "delete"]
HARNESS_TOOLS = frozenset({*READ_TOOLS, *WRITE_TOOLS, "execute", "task", "write_todos", "run_python", "eval", "start_async_task"})
"""What an agent may have besides the registered tools."""

SAME_CALL = "You already made this call several times with the same arguments. Change your approach, or tell the user what is blocking you."

#% if cookiecutter.skills and cookiecutter.sandbox != "none"
SKILL_FILES = "- The files of your skills are also in the sandbox, in %s/<skill>/. Run their scripts from there.\n"

#% endif


def files_namespace(user_id: str) -> tuple[str, str]:
    """Where a user's persistent files are in the store. Hashed: ids may contain characters the store refuses."""
    return ("files", hashlib.sha256(user_id.encode()).hexdigest())


class MemoryFiles(StoreBackend):
    """Tells the agent about a name that cannot be used, instead of ending the run."""

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        try:
            return await super().awrite(file_path, content)
        except ValueError as e:
            return WriteResult(error=f"Error: {e}")


#% if cookiecutter.rag and cookiecutter.sandbox != "none"
class KeepFiles(AgentMiddleware[Any, Any, Any]):
    """The tool `keep_file`, which hands files from the sandbox to the user."""

    def __init__(self, backend: Any) -> None:
        super().__init__()

        async def keep_file(path: str, name: str = "") -> str:
            """Give the user a file from the sandbox, such as a chart or a document: copies it to /artifacts, where they can download it.
            `name` is what it is called there; its own name when empty.
            """
            target = posixpath.join(ARTIFACTS, posixpath.normpath(f"/{name or posixpath.basename(path)}").lstrip("/"))
            found = (await backend.adownload_files([path]))[0]
            if found.error or found.content is None:
                return f"Not kept: {found.error}"
            done = (await backend.aupload_files([(target, found.content)]))[0]
            return f"Not kept: {done.error}" if done.error else f"Kept as {target}"

        self.tools = [StructuredTool.from_function(coroutine=keep_file)]


#% endif
class PromptMiddleware(AgentMiddleware[Any, Any, Any]):
    """Fills in the agent's prompt. Done for every request, because a graph outlives the day and serves many users."""

    def __init__(self, instructions: Instructions, template: str) -> None:
        super().__init__()
        self._instructions, self._template = instructions, template

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        filled = self._instructions.render(self._template, request.runtime.context.user_id)
        # Only our part is a template, not what deepagents adds to it.
        text = request.system_message.text.replace(self._template, filled, 1)
        return await handler(request.override(system_message=SystemMessage(text)))


class TakeTurns(AgentMiddleware[Any, Any, Any]):
    """Lets only so many subagents of an answer work at the same time."""

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        if request.tool_call["name"] != "task":
            return await handler(request)
        async with slot():
            return await handler(request)


#% if cookiecutter.code_interpreter in ["javascript", "both"]
class CountDelegations(AgentMiddleware[Any, Any, Any]):
    """Ends a script that starts too many subagents. It calls them itself, so the limit of the tool `task` does not see them."""

    def __init__(self, most: int) -> None:
        super().__init__()
        self._most = most

    async def abefore_agent(self, state: Any, runtime: Any) -> None:
        if (started := started_subagents.get()) is not None:
            started.append(1)
            if len(started) > self._most:
                raise RuntimeError(f"the limit of {self._most} subagents is reached; go on with what there is")


#% endif
class ContextMiddleware(AgentMiddleware[Any, Any, Any]):
    """Adds the context sources of the agent to the system prompt, after the prompt of the agent. Skills and files of memory follow it."""

    def __init__(self, builder: ContextBuilder, names: list[str]) -> None:
        super().__init__()
        self._builder, self._names = builder, names

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        question = next((m.text for m in reversed(request.messages) if isinstance(m, HumanMessage)), "")
        wanted = Wanted(request.runtime.context, question)
        added = await outside("context", str, lambda: self._builder.build(self._names, wanted))
        if added:
            current = request.system_message.text if request.system_message else ""
            request = request.override(system_message=SystemMessage(f"{current}\n\n{added}"))
        return await handler(request)


class FollowSchema(AgentMiddleware[Any, Any, Any]):
    """Sends an answer back that does not follow the schema of the request. LangChain takes any arguments for a JSON Schema."""

    def __init__(self, schema: dict[str, Any]) -> None:
        super().__init__()
        self._schema = schema

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        response = await handler(request)
        if response.structured_response is None or not (wrong := misfit(self._schema, response.structured_response)):
            return response
        text = f"The answer does not follow the schema. {wrong}"
        told: list[Any] = [m.model_copy(update={"content": text, "status": "error"}) if isinstance(m, ToolMessage) else m for m in response.result]
        return ModelResponse(result=told, structured_response=None)


class RetryTools(AgentMiddleware[Any, Any, Any]):
    """Repeats a tool that only reads when it fails for a technical reason."""

    def __init__(self, names: list[str], retries: int, backoff: Backoff) -> None:
        super().__init__()
        self._names, self._retries = set(names), retries
        self._backoff = backoff

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        return await retried(lambda: handler(request), self._retries if request.tool_call["name"] in self._names else 0, self._backoff)


REFUSED = "refused_calls"


class AskLess(AgentMiddleware[Any, Any]):
    """Does not ask the user about a call that would be refused, because an earlier one with the same target is not settled."""

    def __init__(self, approvals: Approvals) -> None:
        super().__init__()
        self._approvals = approvals

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        response = await handler(request)
        for m in response.result:
            if isinstance(m, AIMessage) and (refused := await self._approvals.hopeless((c["id"] or "", c["name"], c["args"]) for c in m.tool_calls)):
                m.additional_kwargs[REFUSED] = refused  # with the message, so that another process knows it too
        return response


def refused(state: Any, call_id: str) -> bool:
    last = next((m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None)
    return last is not None and call_id in last.additional_kwargs.get(REFUSED, ())


class NoteStrangers(AgentMiddleware[Any, Any, Any]):
    """Writes down that a conversation reads text of strangers, before it does. Subagents share the note."""

    def __init__(self, approvals: Approvals) -> None:
        super().__init__()
        self._approvals = approvals

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        if self._approvals.exposes(request.tool_call["name"]):
            await request.runtime.context.exposure.note()
        return await handler(request)


def _this_answer(state: Any) -> list[Any]:
    """What the model said since the user's last message."""
    messages = state.get("messages", [])
    start = next((i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], HumanMessage)), 0)
    return [m for m in messages[start:] if isinstance(m, AIMessage)]


class ModelCalls(ModelCallLimitMiddleware):
    """Goes on counting when an answer is taken up again, after an approval, a lost process or a step of its own."""

    async def abefore_model(self, state: Any, runtime: Any) -> Any:
        seen = max(state.get("run_model_call_count", 0), len(_this_answer(state)))
        return await super().abefore_model(cast(Any, {**state, "run_model_call_count": seen}), runtime)


class ToolCalls(ToolCallLimitMiddleware):
    """The same for calls of tools."""

    async def aafter_model(self, state: Any, runtime: Any) -> Any:
        key, counts = self.tool_name or "__all__", state.get("run_tool_call_count", {})
        earlier = sum(self.tool_name in (None, c["name"]) for m in _this_answer(state)[:-1] for c in m.tool_calls)
        counts = {**counts, key: max(counts.get(key, 0), earlier)}
        return await super().aafter_model(cast(Any, {**state, "run_tool_call_count": counts}), runtime)


class StopLoopsMiddleware(AgentMiddleware[Any, Any, Any]):
    """Ends the repetition of one and the same call, which costs money and leads nowhere."""

    def __init__(self, limit: int) -> None:
        super().__init__()
        self._limit = limit

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        call, count = request.tool_call, 0
        for m in reversed(request.state["messages"]):
            if isinstance(m, HumanMessage):
                break
            if isinstance(m, AIMessage):
                count += sum((c["name"], c["args"]) == (call["name"], call["args"]) for c in m.tool_calls)
        if count > self._limit:
            return ToolMessage(SAME_CALL, tool_call_id=call["id"], name=call["name"], status="error")
        return await handler(request)


#% if cookiecutter.sandbox != "none"
class CommandRulesMiddleware(AgentMiddleware[Any, Any, Any]):
    """`allowed_commands` and `denied_commands`; file_permissions cover the file tools, not the shell."""

    def __init__(self, allowed: list[str], denied: list[str]) -> None:
        super().__init__()
        self._allowed, self._denied = allowed, denied

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        call = request.tool_call
        if call["name"] == "execute" and (no := refusal(str(call["args"].get("command", "")), self._allowed, self._denied)):
            return ToolMessage(no, tool_call_id=call["id"], name=call["name"], status="error")
        return await handler(request)


#% endif
class Harness:
    def __init__(
        self, settings: Settings, tools: Registry, model: Callable[[AgentConfig, str], Any], context: ContextBuilder, sandbox: Any = None, skills: Any = None
    ) -> None:
        self._s, self._tools, self._model, self.context = settings, tools, model, context
        self._sandbox, self._library = sandbox, skills
        self.folders: Any = None  # those kept elsewhere, see application/artifacts.py
        self.kept_here: Callable[[Any], Any] = lambda middleware: middleware  # for one that keeps something in this process
        self.last: Callable[[], list[Any]] = list  # goes around the guards, see durable.py
        self.approvals = Approvals(settings.features.hitl, settings.hitl, tools)
        self.instructions = Instructions(settings.agents)

    @property
    def skills_at(self) -> str:
        """Changes when the skills do."""
        return str(self._library.folder) if self._library else ""

    def check(self, c: AgentConfig) -> None:
        """Refuse names that do not exist here, with the ones that do."""
        used = {t for ts in [c.tools, *(s.tools for s in c.subagents)] for t in ts}
        models = {x for x in [c.model, c.summary_model, c.judge_model, *c.routes, *c.fallback_models, *(s.model for s in c.subagents)] if x}
        known: list[tuple[str, set[str], Any]] = [
            ("tools", used | {*c.judge_calls} - HARNESS_TOOLS, self._tools),
            ("models", models, self._s.llm.models),
            ("plugins", set(c.plugins), PLUGINS),
            ("context sources", set(c.context), self.context.names),
            ("guards", set(c.guards), self._s.guardrails.models if self._s.features.guardrails else ()),
        ]
        #% if cookiecutter.skills
        skills = self._library.names
        known.append(("skills", {x for xs in [c.skills, *(s.skills for s in c.subagents)] for x in xs}, skills))
        #% endif
        #% if cookiecutter.async_subagents
        known.append(("remote agents", set(c.remote_agents), self._s.remote_agents))
        #% endif
        for kind, wanted, offered in known:
            if unknown := wanted - set(offered):
                raise ValidationFailed(
                    f"unknown or disabled {kind}: {', '.join(sorted(unknown))}", available=sorted(offered)
                )
        for text in (c.system_prompt, *(s.system_prompt for s in c.subagents)):
            self.instructions.check(text)
        if no := self.approvals.refused(c.approvals):
            raise ValidationFailed(no)
        #% if cookiecutter.code_interpreter in ["javascript", "both"]
        if c.delegation_scripts:
            # A script starts them again after a crash, and nobody can be asked in the middle of it.
            theirs = {t for s in c.subagents for t in s.tools} | (set(c.tools) if c.general_purpose_subagent else set())
            if no_good := sorted(t for t in theirs if self.approvals.asks(t, own=c.approvals, exposed=True) or self._tools.acts(t) or self._tools.reach([t]) & LASTING):
                raise ValidationFailed(f"with delegation_scripts, subagents cannot have tools that write or ask: {', '.join(no_good)}")
        #% endif
        if c.flow:
            if c.flow not in self._tools or self._tools[c.flow].source != FLOW:
                raise ValidationFailed(f"unknown or disabled flow: {c.flow}", available=sorted(n for n, t in self._tools.items() if t.source == FLOW))
            if no_good := [k for k in NOT_WITH_FLOW if getattr(c, k)]:
                raise ValidationFailed(f"an agent that is a flow decides nothing itself, so it cannot have: {', '.join(no_good)}")
        names = [s.name for s in c.subagents] + ["general-purpose"] * c.general_purpose_subagent
        if len(set(names)) != len(names):
            raise ValidationFailed("subagent names must be unique")

    def rendered(self, prompt: str, user_id: str) -> str:
        text = self.instructions.compose(prompt)
        return self.instructions.render(text, user_id) if self.instructions.is_template(text) else text

    # --- files ---

    def backend(self, c: AgentConfig, ephemeral: bool = False) -> Any:
        default: Any = StateBackend()
        #% if cookiecutter.sandbox != "none"
        if c.sandbox:
            default = self._sandbox
            #% if cookiecutter.skills
            default = self._sandbox.with_skills([self._library.path(x) for x in self._skills(c)])
            #% endif
        #% endif
        routes: dict[str, Any] = {}
        #% if cookiecutter.rag
        if folders := self.folders:
            strangers = self.approvals.watched and self.approvals.exposes("search_knowledge")

            def kept(name: str) -> KeptFolder:
                return KeptFolder(name, lambda: folders(c, get_runtime(RunContext).context, strangers)[name])

            routes |= {f"{name}/": kept(name) for name, on in ((ARTIFACTS, c.artifacts and not ephemeral), (KNOWLEDGE_FILES, c.knowledge_files)) if on}
        #% endif
        if c.files == "persistent":
            routes["/memories/"] = MemoryFiles(namespace=lambda rt: files_namespace(rt.context.user_id))
        #% if cookiecutter.skills
        if self._skills(c):
            routes["/skills/"] = FilesystemBackend(root_dir=self._library.folder, virtual_mode=True)
        #% endif
        return CompositeBackend(default=default, routes=routes) if routes else default

    @staticmethod
    def permissions(c: AgentConfig) -> list[FilesystemPermission]:
        rules = [FilesystemPermission(list(p.operations), p.paths, p.mode) for p in c.file_permissions]
        #% if cookiecutter.rag
        if c.knowledge_files:
            rules.insert(0, FilesystemPermission(["write"], [f"{KNOWLEDGE_FILES}/**"], "deny"))
        #% endif
        #% if cookiecutter.skills
        if Harness._skills(c):
            rules.insert(0, FilesystemPermission(["write"], ["/skills/**"], "deny"))
        #% endif
        return rules

    #% if cookiecutter.skills
    @staticmethod
    def _skills(c: AgentConfig) -> list[str]:
        return sorted({x for xs in [c.skills, *(s.skills for s in c.subagents)] for x in xs})

    #% endif
    #% if cookiecutter.skills and cookiecutter.sandbox != "none"
    def skill_files(self, c: AgentConfig, skills: list[str]) -> str:
        return SKILL_FILES % self._s.sandbox.skills_at if c.sandbox and skills else ""

    #% endif
    # --- middleware ---

    def middleware(self, c: AgentConfig, model: Any, backend: Any, template: str, *, main: bool = True, ephemeral: bool = False) -> list[Any]:
        """The first entry is the outermost. An entry with the name of a deepagents default replaces that default."""
        file_tools: list[Any] = ["read_file"] if c.files == "none" else [*READ_TOOLS, *WRITE_TOOLS]
        #% if cookiecutter.sandbox != "none"
        if c.sandbox:
            file_tools = [*READ_TOOLS, *WRITE_TOOLS, "execute"]
        #% endif
        shared = self._s.agents
        stack: list[Any] = [
            *([PromptMiddleware(self.instructions, template)] if self.instructions.is_template(template) else []),
            # read_file cannot be removed. Without files it only reaches the conversation's own scratch space.
            FilesystemMiddleware(backend=backend, tools=file_tools),
            ModelCalls(run_limit=c.max_model_calls),
            ToolCalls(run_limit=c.max_tool_calls),
            StopLoopsMiddleware(c.max_same_calls),
        ]
        if not ephemeral:
            stack.append(AskLess(self.approvals))
        if self.approvals.watched:
            stack.append(NoteStrangers(self.approvals))
        #% if cookiecutter.rag and cookiecutter.sandbox != "none"
        if c.sandbox and c.artifacts and not ephemeral:
            stack.append(KeepFiles(backend))
        #% endif
        #% if cookiecutter.sandbox != "none"
        if c.allowed_commands or c.denied_commands:
            stack.append(CommandRulesMiddleware(c.allowed_commands, c.denied_commands))
        #% endif
        if told := [*c.context, *([NOTES] if self._s.features.memory else []), *([KNOWLEDGE] if c.knowledge_base_ids else [])]:
            stack.append(ContextMiddleware(self.context, told))
        summarize = self._summaries(c, model, backend)
        if summarize:
            stack.append(summarize)
        if c.clear_tool_results_at_tokens:
            edit = ClearToolUsesEdit(trigger=c.clear_tool_results_at_tokens, keep=shared.keep_tool_results)
            stack.append(ContextEditingMiddleware(edits=[edit]))
        reading = [n for n in self._tools if not self._tools.acts(n)]
        if c.tool_retries and reading:
            stack.append(RetryTools(reading, c.tool_retries, self._s.retries.tools))
        if c.planning:
            stack.append(TodoListMiddleware())
        #% if cookiecutter.code_interpreter in ["python", "both"]
        if "python" in c.code_interpreter:
            stack.append(PythonCode(shared))
        #% endif
        #% if cookiecutter.code_interpreter in ["javascript", "both"]
        if "javascript" in c.code_interpreter:
            from langchain_quickjs import CodeInterpreterMiddleware

            # Code may not call tools: that would get around the user's approval. With delegation_scripts it may start
            # subagents, and `check` lets none of those have a tool that needs one.
            most = c.max_parallel_delegations or shared.max_parallel_delegations or c.max_delegations
            code = CodeInterpreterMiddleware(
                ptc=None, subagents=main and c.delegation_scripts, max_subagent_concurrency=most,
                timeout=shared.code_seconds, memory_limit=shared.code_memory_mb * 2**20, max_result_chars=shared.code_output
            )
            stack.append(self.kept_here(code))
        if c.delegation_scripts and not main:
            stack.append(CountDelegations(c.max_delegations))
        #% endif
        if c.tool_search:
            stack.append(ToolSearchMiddleware(searchable_tools=self._tool_names(c)))
        if main:
            delegations = {"tool_name": "task", "run_limit": c.max_delegations}
            if c.subagents or c.general_purpose_subagent:
                stack += [ToolCalls(**delegations), TakeTurns()]  # type: ignore[arg-type]
            if c.compact_tool:
                asked = SummarizationToolMiddleware(summarize) if summarize else create_summarization_tool_middleware(model, backend)
                stack.append(asked)
            if c.rubric:
                stack.append(RubricMiddleware(model=model, max_iterations=c.max_revisions))
        if c.judge_calls or (main and c.routes):
            from langchain.agents.middleware import AutoModeMiddleware, ModelChoice, ModelRouterMiddleware

            decide = ChatDecisions(model=c.judge_model or c.model or "default", chat=self._model(c, c.judge_model) if c.judge_model else model)
            if c.judge_calls:
                own: dict[str, Any] = {"instructions": c.judge_question} if c.judge_question else {}
                tools = self._tools

                class Judge(AutoModeMiddleware):
                    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
                        call = request.tool_call
                        if await begun(tools, request.runtime.context, call["name"], call["id"]):
                            return await handler(request)
                        return await super().awrap_tool_call(request, handler)

                stack.append(Judge(tools=c.judge_calls, classifier=decide, **own))
            if main and c.routes:
                choices = {name: ModelChoice(model=self._model(c, name), criteria=about) for name, about in c.routes.items()}
                stack.append(ModelRouterMiddleware(choices=choices, instructions="Choose the least costly model that suits the task.", classifier=decide))
        stack += [PLUGINS[name]() for name in c.plugins]
        stack += self.last()
        if self._s.features.guardrails:
            # Innermost: nobody else sees unredacted results, and a refused request still ends the others properly.
            stack.append(GuardrailMiddleware())
        return stack

    def _summaries(self, c: AgentConfig, model: Any, backend: Any) -> Any:
        """None leaves it to deepagents, which knows the context of many models."""
        shared = self._s.agents
        at = c.summarize_at_tokens or shared.summarize_at_tokens
        cheaper = c.summary_model or shared.summary_model
        said = shared.summary_prompt or shared.keep_tokens or shared.keep_percent or "keep_messages" in shared.model_fields_set
        if not (at or cheaper or said):
            return None
        trigger: Any = ("tokens", at) if at else compute_summarization_defaults(model)["trigger"]
        keep: Any = ("messages", shared.keep_messages)
        if shared.keep_tokens:
            keep = ("tokens", shared.keep_tokens)
        elif shared.keep_percent:
            unit, length = trigger
            keep = (unit, type(length)(length * shared.keep_percent / 100))
        own: dict[str, Any] = {"summary_prompt": shared.summary_prompt} if shared.summary_prompt else {}
        if cheaper:
            own["summarizer"] = self._model(c, cheaper)
        return SummarizationMiddleware(model, backend=backend, trigger=trigger, keep=keep, **own)

    def _tool_names(self, c: AgentConfig) -> list[str]:
        return self._tools.named(c.tools)

    # --- subagents ---

    def subagents(self, c: AgentConfig, pick: Callable[[list[str]], list[Any]], model: Any, backend: Any) -> list[Any]:
        #% if cookiecutter.code_interpreter in ["javascript", "both"]
        if c.delegation_scripts:  # the settings may have changed since `check`
            given = pick
            pick = lambda names: given([n for n in names if not self.approvals.asks(n, own=c.approvals)])  # noqa: E731

        #% endif
        out: list[Any] = []
        for s in c.subagents:
            tools = pick(s.tools)
            if s.tools and not tools:
                continue  # everything it could do is switched off
            own = model(s.model) if s.model else model(None)
            #% if cookiecutter.skills and cookiecutter.sandbox != "none"
            prompt = self.instructions.compose(s.system_prompt, self.skill_files(c, s.skills))
            #% else
            prompt = self.instructions.compose(s.system_prompt)
            #% endif
            sub = SubAgent(
                name=s.name,
                description=s.description,
                system_prompt=prompt,
                tools=tools,
                model=own,
                middleware=self.middleware(c, own, backend, prompt, main=False),
            )
            #% if cookiecutter.skills
            if s.skills:
                sub["skills"] = [f"/skills/{x}/" for x in s.skills]
            #% endif
            out.append(sub)
        if c.general_purpose_subagent:
            prompt = self.instructions.compose(c.system_prompt)
            out.append(
                SubAgent(
                    name="general-purpose",
                    description="Handles a long or complex side task on its own and returns only the result.",
                    system_prompt=prompt,
                    tools=pick(c.tools),
                    model=model(None),
                    middleware=self.middleware(c, model(None), backend, prompt, main=False),
                )
            )
        #% if cookiecutter.async_subagents
        for name in c.remote_agents:
            r = self._s.remote_agents[name]
            headers = {k: v.get_secret_value() for k, v in r.headers.items()}
            out.append(
                AsyncSubAgent(
                    name=name, description=r.description, graph_id=r.graph_id, url=r.url, headers=headers
                )
            )
        #% endif
        return out
