from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from semantic_rag.embeddings import EmbeddingModel
from semantic_rag.types import DocumentChunk, SearchResult
from semantic_rag.vector_store import InMemoryVectorStore


@dataclass(frozen=True)
class StrategyComparison:
    query: str
    expanded_query: str
    raw_results: list[SearchResult]
    expanded_results: list[SearchResult]


class QueryExpander:
    """Uses a mocked generative model to rewrite a query before vector search."""

    def __init__(self, generative_model: object) -> None:
        self.generative_model = generative_model

    def expand(self, query: str) -> str:
        prompt = (
            "Rewrite this retrieval query into embedding-friendly technical terms. "
            f"Keep it concise. Query: {query}"
        )
        response = self.generative_model.generate_content(prompt)
        return getattr(response, "text", str(response)).strip()


class RetrievalEngine:
    """Coordinates ingestion, embedding, vector search, and strategy comparison."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: InMemoryVectorStore | None = None,
        query_expander: QueryExpander | None = None,
    ) -> None:
        self.embedding_model = embedding_model
        self.vector_store = vector_store or InMemoryVectorStore()
        self.query_expander = query_expander

    def ingest(self, chunks: Iterable[DocumentChunk]) -> None:
        chunk_list = list(chunks)
        if not chunk_list:
            return
        vectors = self.embedding_model.embed(chunk.text for chunk in chunk_list)
        self.vector_store.add(chunk_list, vectors)

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        query_vector = self.embedding_model.embed([query])[0]
        return self.vector_store.search(query_vector, top_k=top_k)

    def search_with_expansion(self, query: str, top_k: int = 3) -> tuple[str, list[SearchResult]]:
        if self.query_expander is None:
            raise RuntimeError("query_expander is required for enhanced retrieval")
        expanded_query = self.query_expander.expand(query)
        return expanded_query, self.search(expanded_query, top_k=top_k)

    def compare_strategies(self, query: str, top_k: int = 3) -> StrategyComparison:
        raw_results = self.search(query, top_k=top_k)
        expanded_query, expanded_results = self.search_with_expansion(query, top_k=top_k)
        return StrategyComparison(
            query=query,
            expanded_query=expanded_query,
            raw_results=raw_results,
            expanded_results=expanded_results,
        )
