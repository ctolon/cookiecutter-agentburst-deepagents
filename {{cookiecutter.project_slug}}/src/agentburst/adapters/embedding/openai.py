from __future__ import annotations

from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from agentburst.adapters.embedding.texts import outgoing, sized
from agentburst.config.settings import EmbeddingSettings


class OpenAIEmbedder:
    """OpenAI, or any server that speaks its embeddings API (vLLM, LiteLLM)."""

    def __init__(self, settings: EmbeddingSettings) -> None:
        self._s, self.dimensions = settings, settings.dimensions
        self._client = OpenAIEmbeddings(
            model=settings.model,
            base_url=settings.base_url or "https://api.openai.com/v1",
            api_key=settings.api_key or SecretStr("not-needed"),
            dimensions=settings.dimensions if sized(settings) else None,
            check_embedding_ctx_length=False,  # other servers do not accept OpenAI token ids
        )

    async def embed(self, texts: list[str], query: bool = False) -> list[list[float]]:
        sent, out = outgoing(self._s, texts, query), list[list[float]]()
        for i in range(0, len(sent), self._s.batch):
            out += await self._client.aembed_documents(sent[i : i + self._s.batch])
        return out
