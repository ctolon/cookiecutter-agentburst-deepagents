"""Embedding services other than the OpenAI-compatible ones."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from agentburst.adapters.embedding.texts import outgoing, sized
from agentburst.adapters.extras import needs
from agentburst.config.settings import EmbeddingSettings

EXTRAS = {"google_genai": "google", "bedrock": "bedrock", "cohere": "cohere", "voyageai": "voyageai", "ollama": "ollama"}


class LangChainEmbedder:
    def __init__(self, settings: EmbeddingSettings) -> None:
        self._s, self.dimensions = settings, settings.dimensions
        with needs(f"the {settings.provider} embedding", EXTRAS.get(settings.provider)):
            self._client = _client(settings)

    async def embed(self, texts: list[str], query: bool = False) -> list[list[float]]:
        sent = outgoing(self._s, texts, query)
        if query:
            return [await self._client.aembed_query(t) for t in sent]
        out: list[list[float]] = []
        for i in range(0, len(sent), self._s.batch):
            out += await self._client.aembed_documents(sent[i : i + self._s.batch])
        return out


def _client(s: EmbeddingSettings) -> Embeddings:
    length = s.dimensions if sized(s, "google_genai", "bedrock", "voyageai") else None
    if s.provider == "ollama":
        from langchain_ollama import OllamaEmbeddings  # pyright: ignore[reportMissingImports]

        return OllamaEmbeddings(model=s.model, dimensions=length, base_url=s.base_url or "http://localhost:11434")
    if s.provider == "google_genai":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings  # pyright: ignore[reportMissingImports]

        return GoogleGenerativeAIEmbeddings(
            model=s.model, api_key=s.api_key, output_dimensionality=length
        )
    if s.provider == "bedrock":
        from langchain_aws import BedrockEmbeddings  # pyright: ignore[reportMissingImports]

        return BedrockEmbeddings(model_id=s.model, region_name=s.region, dimensions=length)
    if s.provider == "cohere":
        from langchain_cohere import CohereEmbeddings  # pyright: ignore[reportMissingImports]

        if s.send_dimensions:
            raise ValueError("the library for cohere cannot ask for a length; leave embedding.send_dimensions empty")
        return CohereEmbeddings(model=s.model, cohere_api_key=s.api_key)  # pyright: ignore[reportCallIssue]
    if s.provider == "voyageai":
        from langchain_voyageai import VoyageAIEmbeddings  # pyright: ignore[reportMissingImports]

        return VoyageAIEmbeddings(model=s.model, voyage_api_key=s.api_key, output_dimension=length)  # pyright: ignore[reportCallIssue]
    from langchain_openai import AzureOpenAIEmbeddings

    return AzureOpenAIEmbeddings(
        azure_deployment=s.model,
        azure_endpoint=s.base_url,
        api_version=s.api_version or "2024-10-21",
        api_key=s.api_key,
        dimensions=length,
    )
