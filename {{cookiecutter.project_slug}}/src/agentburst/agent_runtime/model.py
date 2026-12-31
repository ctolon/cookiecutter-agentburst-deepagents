"""The only model object agents see.

It masks personal data on the way out, restores it on the way back and falls back to the next model on
failure. This sits in the model rather than in middleware because deepagents also calls the model directly
(for example to summarise), which would bypass middleware.
"""

from __future__ import annotations

import base64
import asyncio
import json
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from contextvars import ContextVar
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, BaseMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableBinding

from agentburst.config.settings import Backoff
from agentburst.agent_runtime.budget import current_budget
from agentburst.agent_runtime.forwarding import current_run
from agentburst.agent_runtime.guards import StreamGuard, current_guard
from agentburst.agent_runtime import trace
from agentburst.agent_runtime.images import Shown, current_images
from agentburst.domain.pii import PiiVault, StreamUnmasker

log = logging.getLogger(__name__)


def _thought(message: AIMessageChunk) -> str:
    """Readable reasoning, however the provider delivers it."""
    if isinstance(message.content, str) and not message.additional_kwargs:
        return ""
    return "".join(str(b.get("reasoning") or "") for b in message.content_blocks if b["type"] == "reasoning")


def tool_name(tool: Any) -> str:
    return str(getattr(tool, "name", None) or (tool.get("function", tool).get("name", "") if isinstance(tool, dict) else getattr(tool, "__name__", "")))


PROVIDER = "agentburst"
current_vault: ContextVar[PiiVault | None] = ContextVar("current_vault", default=None)
REASONING = ("thinking", "redacted_thinking", "reasoning", "reasoning_content")
kept_reasoning: ContextVar[dict[tuple[str, str], list[Any]] | None] = ContextVar("kept_reasoning", default=None)
"""What a model thought before a tool call, as its provider sent it, by model and call. Only for the answer being written: a
model writes masked text, so this holds nothing that it may not see, but no other model may get it."""


def _outgoing(message: BaseMessage, vault: PiiVault | None, thoughts: Mapping[tuple[str, str], list[Any]] | None = None, model: str = "") -> BaseMessage:
    fix = vault.mask if vault else str
    if isinstance(message, AIMessage):
        # Rebuilt from text and tool calls only: provider-specific blocks would leak the originals and
        # break a fallback to another provider.
        calls: Any = [
            {**c, "args": vault.map(c["args"], vault.mask) if vault else c["args"]}
            for c in message.tool_calls
        ]
        # A call the model wrote wrongly was answered with an error, and providers refuse an answer without its call.
        calls += [{"name": c["name"] or "unknown", "args": {}, "id": c["id"], "type": "tool_call"} for c in message.invalid_tool_calls if c["id"]]
        text = fix(str(message.text))
        if thoughts and (before := [t for c in message.tool_calls for t in thoughts.get((model, c["id"] or ""), [])]):
            said = [*before, *([{"type": "text", "text": text}] if text else [])]
            return AIMessage(said, tool_calls=calls, id=message.id)  # type: ignore[arg-type]
        return AIMessage(text, tool_calls=calls, id=message.id)
    if not vault:
        return message
    content = message.content
    if isinstance(content, str):
        return message.model_copy(update={"content": vault.mask(content)})
    blocks = [
        vault.mask(b)
        if isinstance(b, str)
        else {**b, "text": vault.mask(b["text"])}
        if isinstance(b.get("text"), str)
        else b
        for b in content
    ]
    return message.model_copy(update={"content": blocks})


class _Listening(PiiVault):
    """Notes which texts would be masked, so that names can be looked for in them first."""

    def __init__(self) -> None:
        super().__init__()
        self.heard: list[str] = []

    def mask(self, text: str) -> str:
        self.heard.append(text)
        return text


def _with_images(message: BaseMessage, shown: Shown) -> BaseMessage:
    """What the runtime noted beside the text becomes part of the message."""
    if not (refs := message.additional_kwargs.get("images")):
        return message
    blocks: list[Any] = [{"type": "text", "text": message.content}] if message.content else []
    for ref in refs:
        image = shown.get(ref["id"], "")
        blocks.append(
            {"type": "text", "text": image}
            if isinstance(image, str)
            else {"type": "image", "base64": base64.b64encode(image).decode(), "mime_type": ref["content_type"]}
        )
    return message.model_copy(update={"content": blocks, "additional_kwargs": {}})


_ROLES = {"human": "user", "ai": "assistant"}


def _readable(message: BaseMessage) -> str:
    calls = [f"{c['name']}({json.dumps(c['args'], ensure_ascii=False)})" for c in message.tool_calls] if isinstance(message, AIMessage) else []
    images = [f"[{b['mime_type']}]" for b in message.content if isinstance(b, dict) and b.get("type") == "image"]
    return "\n".join(x for x in (str(message.text), *images, *calls) if x)


class _Unmasker:
    """Restores personal data in a stream, for the text and for each tool call's arguments."""

    def __init__(self, vault: PiiVault) -> None:
        self._vault = vault
        self._text = StreamUnmasker(vault)
        self._args: dict[Any, StreamUnmasker] = {}

    def feed(self, chunk: AIMessageChunk) -> AIMessageChunk:
        calls = []
        for c in chunk.tool_call_chunks:
            args = c.get("args")
            if args and c.get("index") is None:  # complete, as from Gemini
                args = self._vault.unmask(args)
            elif args:
                args = self._args.setdefault(c.get("index"), StreamUnmasker(self._vault)).feed(args)
            calls.append({**c, "args": args})
        return chunk.model_copy(
            update={"content": self._text.feed(str(chunk.text)), "tool_call_chunks": calls}
        )

    def flush(self) -> AIMessageChunk | None:
        text = self._text.flush()
        calls: Any = [
            {"name": None, "args": rest, "id": None, "index": index, "type": "tool_call_chunk"}
            for index, u in self._args.items()
            if (rest := u.flush())
        ]
        return AIMessageChunk(content=text, tool_call_chunks=calls) if text or calls else None


async def _checked(guard: StreamGuard, chunk: AIMessageChunk) -> AIMessageChunk:
    text = await guard.feed(str(chunk.text))
    if chunk.tool_call_chunks and not guard.refused:
        text += await guard.flush()  # all of the text belongs before the call
    # An answer that was refused does nothing any more either.
    calls: dict[str, Any] = {"tool_call_chunks": [], "tool_calls": [], "invalid_tool_calls": []} if guard.refused else {}
    return chunk.model_copy(update={"content": text, **calls})


def _broken(e: Exception) -> bool:
    """The connection was lost after the request was accepted. The clients of the providers repeat only what fails before that."""
    return any(c.__name__ == "TransportError" and c.__module__.startswith("httpx") for c in type(e).__mro__)  # httpx or httpx2


async def collected(chunks: AsyncIterator[ChatGenerationChunk]) -> ChatResult:
    total: BaseMessageChunk | None = None
    async for chunk in chunks:
        total = chunk.message if total is None else total + chunk.message  # type: ignore[operator, assignment]
    if not isinstance(total, AIMessageChunk):
        raise RuntimeError("the model returned nothing")
    message = AIMessage(
        total.content,
        tool_calls=total.tool_calls,
        invalid_tool_calls=total.invalid_tool_calls,
        usage_metadata=total.usage_metadata,
    )
    return ChatResult(generations=[ChatGeneration(message=message)])


def call_chunk(tool: str, args: dict[str, Any], id: str) -> ChatGenerationChunk:
    return ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[{"name": tool, "args": json.dumps(args), "id": id, "index": 0, "type": "tool_call_chunk"}]))


class GuardedChatModel(BaseChatModel):
    models: list[tuple[BaseChatModel, bool, dict[str, Any]]]
    """Models in order of preference, each with whether its input must be masked and extra request options."""
    keep_reasoning: Sequence[bool] = ()
    """For each of them, whether it gets its own thinking back."""
    retries: int = 0
    backoff: Backoff = Backoff(first_seconds=0.5, max_seconds=8)

    @property
    def _llm_type(self) -> str:
        return PROVIDER

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        # deepagents finds the harness profile through this name, so one profile covers every provider.
        return {"ls_provider": PROVIDER, "ls_model_name": "guarded", "ls_model_type": "chat"}

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        # Kept as given: each underlying provider formats tools its own way.
        return self.bind(guarded_tools=list(tools), guarded_options=kwargs)

    @staticmethod
    def _bound(model: BaseChatModel, kwargs: dict[str, Any]) -> dict[str, Any]:
        rest = {k: v for k, v in kwargs.items() if not k.startswith("guarded_")}
        if tools := kwargs.get("guarded_tools"):
            binding = model.bind_tools(
                tools, **{k: v for k, v in kwargs.get("guarded_options", {}).items() if v is not None}
            )
            if not isinstance(binding, RunnableBinding):
                raise TypeError(f"{type(model).__name__}.bind_tools returned an unexpected object")
            rest |= binding.kwargs
        return rest

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        raise NotImplementedError("the backend is asynchronous; use ainvoke or astream")

    async def _agenerate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        return await collected(self._astream(messages, stop, None, **kwargs))

    @staticmethod
    def _resumed(messages: list[BaseMessage], kwargs: dict[str, Any]) -> ChatGenerationChunk | None:
        """The call of a flow that an operator lets go on, once, before the model is asked."""
        run = current_run.get()
        if run is None or run.flow is None or run.flow["name"] not in {tool_name(t) for t in kwargs.get("guarded_tools", [])}:
            return None
        if any(c["id"] == run.flow["call"] for m in messages if isinstance(m, AIMessage) for c in m.tool_calls):
            return None
        return call_chunk(run.flow["name"], {"request": run.flow["request"]}, run.flow["call"])

    async def _astream(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        if resumed := self._resumed(messages, kwargs):
            yield resumed
            return
        refs = [ref for m in messages for ref in m.additional_kwargs.get("images", [])]
        position = tries = 0
        budget = current_budget.get()
        while True:
            model, mask, options = self.models[position]
            vault = (current_vault.get() or PiiVault()) if mask else None
            if vault:
                listening = _Listening()
                for m in messages:
                    _outgoing(m, listening)
                await vault.learn(listening.heard)
            unmasker = _Unmasker(vault) if vault else None
            guard = run_guard.stream() if (run_guard := current_guard.get()) else None
            started, call = False, None
            try:
                images = current_images.get()
                shown = await images.shown(refs, mask) if images and refs else {}
                name = str(getattr(model, "model_name", None) or getattr(model, "model", None) or model._llm_type)
                keep = kept_reasoning.get() if self.keep_reasoning and self.keep_reasoning[position] else None
                whole: AIMessageChunk | None = None
                outgoing = [_with_images(_outgoing(m, vault, keep, name), shown) for m in messages]
                if budget:
                    tools = [f"{tool_name(t)}{getattr(t, 'description', '')}{getattr(t, 'args', t)}" for t in kwargs.get("guarded_tools", [])]
                    budget.ask([*(_readable(m) for m in outgoing), *tools])
                call = trace.ModelCall(
                    name,
                    lambda sent=outgoing: ((_ROLES.get(m.type, m.type), _readable(m)) for m in sent),
                    lambda: [tool_name(t) for t in kwargs.get("guarded_tools", [])],
                    mask,
                )
                thoughts, used = StreamUnmasker(vault) if vault else None, [0, 0]
                async for chunk in model._astream(outgoing, stop, None, **options, **self._bound(model, kwargs)):
                    started = True
                    message = chunk.message
                    if not isinstance(message, AIMessageChunk):
                        continue
                    if keep is not None:
                        whole = message if whole is None else whole + message  # type: ignore[assignment]
                    if budget:
                        budget.wrote(_thought(message) + str(message.text) + "".join(c["args"] or "" for c in message.tool_call_chunks))
                    if text := _thought(message):
                        call.thought(thoughts.feed(text) if thoughts else text)
                    if u := message.usage_metadata:
                        used = [used[0] + u["input_tokens"], used[1] + u["output_tokens"]]
                    # Plain text and tool calls only, for the same reasons as in `_outgoing`.
                    message = (
                        unmasker.feed(message)
                        if unmasker
                        else message.model_copy(update={"content": str(message.text)})
                    )
                    if guard:
                        message = await _checked(guard, message)
                    yield ChatGenerationChunk(message=message, generation_info=chunk.generation_info)
                if unmasker and (rest := unmasker.flush()):
                    yield ChatGenerationChunk(message=await _checked(guard, rest) if guard else rest)
                if guard and (last := await guard.flush()):
                    yield ChatGenerationChunk(message=AIMessageChunk(content=last))
                call.finished(*used)
                trace.used(*used)
                if keep is not None and whole and whole.tool_calls and isinstance(whole.content, list):
                    keep[name, whole.tool_calls[0]["id"] or ""] = [b for b in whole.content if isinstance(b, dict) and b.get("type") in REASONING]
                if budget:
                    budget.done(*used)
                return
            except Exception as e:
                if call:
                    call.failed(e)
                # Once text has been sent, switching models would show the user two answers.
                if started:
                    raise
                if _broken(e) and tries < self.retries:
                    tries += 1
                    log.warning("the answer of the model broke off, trying again", extra={"attempt": tries, "reason": type(e).__name__})
                    await asyncio.sleep(self.backoff.wait(tries))
                    continue
                if position == len(self.models) - 1:
                    raise
                log.warning(
                    "model failed, using the fallback",
                    extra={"model_position": position, "reason": type(e).__name__},
                )
                position, tries = position + 1, 0
