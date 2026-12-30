"""A scripted model for development and tests. It follows keywords, needs no network, and never leaves the process."""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import AsyncIterator
from typing import Any, ClassVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

from agentburst.domain.models import new_id

_TO = re.compile(r"<EMAIL_\d+>|[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_QUOTED = re.compile(r'"([^"]+)"')
_USE = re.compile(r"\buse (\w+)\s*(.*)", re.S)
_NAME = re.compile(r"\b(?:hello world|hello)\s+(?:to\s+)?([A-Z]\w+)", re.I)


def _readable(text: str) -> str:
    """Tool results as a model would put them, for the ones that users see most."""
    try:
        data = json.loads(text)
    except ValueError:
        return text
    if isinstance(data, list) and data and isinstance(data[0], dict) and "document_id" in data[0]:
        return str(data[0]["text"])
    if isinstance(data, dict) and "greeting" in data:
        return str(data["greeting"])
    if isinstance(data, dict) and "reference" in data:
        return f"Done. Reference: **{data['reference']}**"
    return text


def _sample(schema: dict[str, Any], text: str) -> Any:
    """A value that fits a JSON Schema."""
    if "enum" in schema:
        return schema["enum"][0]
    match schema.get("type"):
        case "object":
            return {k: _sample(v, text) for k, v in schema.get("properties", {}).items()}
        case "array":
            return []
        case "integer" | "number":
            return 1
        case "boolean":
            return True
    return text


def _verdict(asked: str, text: str) -> str:
    """What a guard of guardrails.models hears."""
    if "talk nonsense" in text:
        return "I would rather not say."
    blocked = "pick a lock" in text
    return json.dumps({"id": re.findall(r"<text-(\w+)>", asked)[0], "verdict": "block" if blocked else "allow", "category": "crime" if blocked else "", "reason": "scripted"})


class ScriptedChatModel(BaseChatModel):
    # What the model was sent, newest last. Tests use it to prove what leaves the system.
    seen: ClassVar[deque[list[BaseMessage]]] = deque(maxlen=200)
    offered: ClassVar[deque[list[str]]] = deque(maxlen=200)  # names of the tools in each request

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, *, tool_choice: Any = None, **kwargs: Any) -> Any:
        offered = [t if isinstance(t, dict) and "function" in t else convert_to_openai_tool(t) for t in tools]
        return self.bind(tools=[t["function"] for t in offered], forced=tool_choice in ("any", "required"))

    def _reply(self, messages: list[BaseMessage], tools: list[dict[str, Any]], forced: bool) -> AIMessage:
        self.seen.append(list(messages))
        names = [t["name"] for t in tools]
        self.offered.append(names)
        last, text = messages[-1], str(messages[-1].text)
        question = next((str(m.text) for m in reversed(messages) if isinstance(m, HumanMessage)), "")
        lower = question.lower()

        def call(tool: str, **args: Any) -> AIMessage:
            return AIMessage(
                "", tool_calls=[{"name": tool, "args": args, "id": f"call_{new_id()}", "type": "tool_call"}]
            )

        def wants(*words: str) -> bool:
            return any(w in lower for w in words)

        if (frame := str(messages[0].text)).startswith("You are a safety check"):
            return AIMessage(_verdict(frame, text))
        if "GraderResponse" in names:  # the rubric's grader: satisfied unless the answer admits a mistake
            good = "first draft" not in question or "revised" in question
            verdict = {"name": "rubric", "passed": True} if good else {"name": "rubric", "passed": False, "gap": "it is a draft"}
            result = "satisfied" if good else "needs_revision"
            return call("GraderResponse", result=result, explanation="scripted", criteria=[verdict])
        if "repeat the call" in lower and "hello_world" in names and "Change your approach" not in text:
            return call("hello_world", name="again")
        if not isinstance(last, ToolMessage):
            if (use := _USE.search(question)) and use[1] in names:  # "use <tool> <text>" calls any tool
                schema = next(t for t in tools if t["name"] == use[1]).get("parameters", {})
                given = json.loads(use[2]) if use[2].startswith("{") else {}  # or "use <tool> {"argument": "value"}"
                return call(use[1], **(given or _sample({"type": "object", **schema}, use[2])))
            if chosen := self._choose(question, names, wants, call):
                return chosen
        seen = [b["mime_type"] for b in last.content if isinstance(b, dict) and b.get("type") == "image"]
        answer = _readable(text) if isinstance(last, ToolMessage) else f"Echo: {text}" + "".join(f" [{x}]" for x in seen)
        if forced and tools:  # an answer has to follow a schema, which is the tool added last
            return call(names[-1], **_sample(tools[-1].get("parameters", {}), answer))
        return AIMessage(answer)

    @staticmethod
    def _choose(question: str, names: list[str], wants: Any, call: Any) -> AIMessage | None:
        if wants("crash the model"):
            raise RuntimeError("scripted failure")
        if wants("ask me") and "ask_user" in names:
            return call("ask_user", question="Which colour?", options=["red", "blue"])
        if wants("message"):
            to, quoted = _TO.search(question), _QUOTED.search(question)
            if "send_message" in names and to and quoted:
                return call("send_message", to=to[0], text=quoted[1])
            if "task" in names and to:
                return call("task", description=question, subagent_type="writer")
        if wants("hello world") and "hello_world" in names:
            name = _NAME.search(question)
            return call("hello_world", name=name[1] if name else "world")
        if wants("recall") and "search_conversations" in names:
            return call("search_conversations", query=question)
        if wants("remember") and "save_memory" in names:
            return call("save_memory", text=question)
        if wants("plan") and "write_todos" in names:
            return call("write_todos", todos=[{"content": question, "status": "in_progress"}])
        if wants("write file", "dosya yaz") and "write_file" in names:
            path = next((w for w in question.split() if w.startswith("/")), "/note.txt")
            return call("write_file", file_path=path, content=question)
        if wants("read file", "dosya oku") and "read_file" in names:
            return call("read_file", file_path=next((w for w in question.split() if w.startswith("/")), "/note.txt"))
        if wants("run python") and "run_python" in names:
            return call("run_python", code=question.split("run python", 1)[1].strip())
        if wants("run code") and "eval" in names:
            return call("eval", code=question.split("run code", 1)[1].strip())
        if wants("run command") and "execute" in names:
            return call("execute", command=question.split("run command", 1)[1].strip())
        peer = next((n for n in names if n.startswith("ask_") and n != "ask_user"), None)
        if peer and wants("ask peer"):
            return call(peer, message=question.replace("ask peer", "").strip())
        if wants("background") and "start_async_task" in names:
            return call("start_async_task", description=question, subagent_type="researcher")
        if "?" in question and "search_knowledge" in names:
            return call("search_knowledge", query=question)
        return None

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        reply = self._reply(messages, kwargs.get("tools", []), kwargs.get("forced", False))
        reply.usage_metadata = self._usage(messages, reply)
        return ChatResult(generations=[ChatGeneration(message=reply)])

    @staticmethod
    def _usage(messages: list[BaseMessage], reply: AIMessage) -> Any:
        i, o = sum(len(str(m.text)) for m in messages) // 4 + 1, len(str(reply.text)) // 4 + 1
        return {"input_tokens": i, "output_tokens": o, "total_tokens": i + o}

    async def _astream(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        reply = self._reply(messages, kwargs.get("tools", []), kwargs.get("forced", False))
        text = str(reply.text)
        if "think" in str(messages[-1].text).lower():
            for word in ("The user ", "wants ", "an answer."):
                yield ChatGenerationChunk(message=AIMessageChunk(content=[{"type": "reasoning", "reasoning": word}]))
        for i in range(0, len(text), 5):  # small pieces, so tokens such as <EMAIL_1> arrive split
            yield ChatGenerationChunk(message=AIMessageChunk(content=text[i : i + 5]))

        def part(index: int, name: str | None, id_: str | None, args: str) -> ChatGenerationChunk:
            piece: Any = {"name": name, "args": args, "id": id_, "index": index, "type": "tool_call_chunk"}
            return ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[piece]))

        for index, c in enumerate(reply.tool_calls):
            args = json.dumps(c["args"], ensure_ascii=False)
            yield part(index, c["name"], c["id"], "")
            for i in range(0, len(args), 7):
                yield part(index, None, None, args[i : i + 7])
        yield ChatGenerationChunk(
            message=AIMessageChunk(content="", usage_metadata=self._usage(messages, reply))
        )
