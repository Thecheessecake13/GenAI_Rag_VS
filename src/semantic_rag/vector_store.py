from __future__ import annotations

import numpy as np

from semantic_rag.types import DocumentChunk, SearchResult


class InMemoryVectorStore:
    """Small NumPy vector store using cosine similarity over normalized vectors."""

    def __init__(self) -> None:
        self._chunks: list[DocumentChunk] = []
        self._vectors: np.ndarray | None = None

    @property
    def count(self) -> int:
        return len(self._chunks)

    def add(self, chunks: list[DocumentChunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")

        normalized = self._normalize(vectors)
        self._chunks.extend(chunks)
        if self._vectors is None:
            self._vectors = normalized
        else:
            self._vectors = np.vstack([self._vectors, normalized])

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> list[SearchResult]:
        if self._vectors is None or not self._chunks:
            return []
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query = self._normalize(np.asarray(query_vector, dtype=np.float32).reshape(1, -1))[0]
        scores = self._vectors @ query
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            SearchResult(chunk=self._chunks[index], score=float(scores[index]), rank=rank)
            for rank, index in enumerate(top_indices, start=1)
        ]

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        array = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(array, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return array / norms
