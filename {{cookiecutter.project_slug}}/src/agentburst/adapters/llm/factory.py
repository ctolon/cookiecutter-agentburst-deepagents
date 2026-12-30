"""Builds LangChain chat models from configuration.

Addresses are always explicit: otherwise variables such as OPENAI_BASE_URL could redirect user data.
Packages load on first use, so only the ones of the configured providers have to be installed.
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from agentburst.adapters.extras import needs
from agentburst.config.settings import OPENAI_COMPATIBLE, ModelSettings

EXTRAS = {"google_genai": "google", "bedrock": "bedrock", "ollama": "ollama", "anthropic": "anthropic"}


def build_model(s: ModelSettings, temperature: float | None = None, thinking: str | None = None) -> BaseChatModel:
    # Some models reject the parameter, so it is only sent when configured.
    options: dict[str, Any] = {} if temperature is None else {"temperature": temperature}
    if thinking:
        options["reasoning" if s.provider == "ollama" else "reasoning_effort"] = thinking
    with needs(f"the {s.provider} provider", EXTRAS.get(s.provider)):
        if s.provider == "fake":
            from agentburst.adapters.llm.fake import ScriptedChatModel

            return ScriptedChatModel()
        if s.provider == "anthropic":
            return _anthropic(s, options)
        if s.provider == "google_genai":
            return _google(s, options)
        if s.provider == "bedrock":
            return _bedrock(s, options)
        if s.provider == "ollama":
            return _ollama(s, options)
        if s.provider == "azure_openai":
            return _azure(s, options)
        return _openai(s, options)


def _openai(s: ModelSettings, options: dict[str, Any]) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    if s.uses_responses_api:
        options |= {"max_completion_tokens": s.max_tokens, "store": False}  # OpenAI keeps nothing
    elif s.provider == "openai":
        options["max_completion_tokens"] = s.max_tokens
    else:  # vLLM, LiteLLM, Groq and others speak the chat completions API with its older parameter
        options["extra_body"] = {"max_tokens": s.max_tokens}
    key = s.api_key if s.provider == "openai" else s.api_key or SecretStr("not-needed")
    if key:
        options["api_key"] = key
    kind = ChatOpenAI if s.provider == "openai" else _with_reasoning(ChatOpenAI)
    return kind(
        model=s.model,
        base_url=s.base_url or OPENAI_COMPATIBLE.get(s.provider, "https://api.openai.com/v1"),
        stream_usage=True,
        use_responses_api=s.uses_responses_api,
        timeout=s.timeout,
        max_retries=s.max_retries,
        **options,
    )


def _with_reasoning(base: Any) -> Any:
    """vLLM, LiteLLM, DeepSeek and others stream reasoning in a field of their own, which LangChain leaves out."""

    class Chat(base):
        def _convert_chunk_to_generation_chunk(self, chunk: dict[str, Any], *args: Any) -> Any:
            made = super()._convert_chunk_to_generation_chunk(chunk, *args)
            delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
            if made and (text := delta.get("reasoning_content") or delta.get("reasoning")):
                made.message.additional_kwargs["reasoning_content"] = text
            return made

    return Chat


def _azure(s: ModelSettings, options: dict[str, Any]) -> BaseChatModel:
    from langchain_openai import AzureChatOpenAI

    return AzureChatOpenAI(
        azure_deployment=s.model,
        azure_endpoint=s.base_url,
        api_version=s.api_version or "2024-10-21",
        api_key=s.api_key,
        max_completion_tokens=s.max_tokens,
        stream_usage=True,
        use_responses_api=s.uses_responses_api,
        timeout=s.timeout,
        max_retries=s.max_retries,
        **options,
        store=False if s.uses_responses_api else None,
    )


def _anthropic(s: ModelSettings, options: dict[str, Any]) -> BaseChatModel:
    from langchain_anthropic import ChatAnthropic  # pyright: ignore[reportMissingImports]

    if s.api_key:
        options["api_key"] = s.api_key
    return ChatAnthropic(
        model_name=s.model,
        base_url=s.base_url or "https://api.anthropic.com",
        max_tokens_to_sample=s.max_tokens,
        stop=None,
        timeout=s.timeout,
        max_retries=s.max_retries,
        **options,
    )


def _google(s: ModelSettings, options: dict[str, Any]) -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI  # pyright: ignore[reportMissingImports]

    return ChatGoogleGenerativeAI(
        model=s.model,
        api_key=s.api_key,
        base_url=s.base_url or "https://generativelanguage.googleapis.com",
        max_output_tokens=s.max_tokens,
        timeout=s.timeout,
        max_retries=s.max_retries,
        **options,
    )


def _bedrock(s: ModelSettings, options: dict[str, Any]) -> BaseChatModel:
    """Credentials come from the usual AWS places: environment, profile or role."""
    from botocore.config import Config  # pyright: ignore[reportMissingImports]
    from langchain_aws import ChatBedrockConverse  # pyright: ignore[reportMissingImports]

    return ChatBedrockConverse(
        model=s.model,
        region_name=s.region,
        base_url=s.base_url,
        max_tokens=s.max_tokens,
        config=Config(read_timeout=s.timeout, retries={"max_attempts": s.max_retries + 1}),
        **options,
    )


def _ollama(s: ModelSettings, options: dict[str, Any]) -> BaseChatModel:
    from langchain_ollama import ChatOllama  # pyright: ignore[reportMissingImports]

    return ChatOllama(
        model=s.model,
        base_url=s.base_url or "http://localhost:11434",
        num_predict=s.max_tokens,
        client_kwargs={"timeout": s.timeout},
        **options,
    )
