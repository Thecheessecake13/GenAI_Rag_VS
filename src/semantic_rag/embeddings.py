from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize


class EmbeddingModel(ABC):
    """Common interface for local and mocked embedding providers."""

    @abstractmethod
    def embed(self, texts: Iterable[str]) -> np.ndarray:
        """Return one embedding row per input text."""


class HashingEmbeddingModel(EmbeddingModel):
    """Deterministic local embedding model used for repeatable offline runs."""

    def __init__(self, dimensions: int = 768) -> None:
        self.dimensions = dimensions
        self._vectorizer = HashingVectorizer(
            n_features=dimensions,
            alternate_sign=False,
            norm=None,
            ngram_range=(1, 2),
            stop_words="english",
        )

    def embed(self, texts: Iterable[str]) -> np.ndarray:
        matrix = self._vectorizer.transform(list(texts)).astype(np.float32)
        vectors = normalize(matrix, norm="l2", axis=1, copy=False)
        return vectors.toarray().astype(np.float32)


class SentenceTransformerEmbeddingModel(EmbeddingModel):
    """Local sentence-transformers adapter that simulates Vertex textembedding-gecko."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: Iterable[str]) -> np.ndarray:
        vectors = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class VertexTextEmbeddingAdapter(EmbeddingModel):
    """Adapter for an object shaped like vertexai.language_models.TextEmbeddingModel."""

    def __init__(self, vertex_model: object) -> None:
        self.vertex_model = vertex_model

    def embed(self, texts: Iterable[str]) -> np.ndarray:
        embeddings = self.vertex_model.get_embeddings(list(texts))
        values = [getattr(item, "values", item) for item in embeddings]
        return np.asarray(values, dtype=np.float32)


def create_embedding_model(backend: str) -> EmbeddingModel:
    if backend == "hashing":
        return HashingEmbeddingModel()
    if backend == "sentence-transformers":
        return SentenceTransformerEmbeddingModel()
    raise ValueError(f"Unsupported embedding backend: {backend}")
