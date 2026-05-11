from __future__ import annotations

from dataclasses import dataclass

from semantic_rag.embeddings import HashingEmbeddingModel


@dataclass(frozen=True)
class MockEmbedding:
    values: list[float]


class TextEmbeddingModel:
    """Mock of vertexai.language_models.TextEmbeddingModel."""

    def __init__(self) -> None:
        self._embedding_model = HashingEmbeddingModel()

    @classmethod
    def from_pretrained(cls, model_name: str) -> "TextEmbeddingModel":
        if not model_name:
            raise ValueError("model_name is required")
        return cls()

    def get_embeddings(self, texts: list[str]) -> list[MockEmbedding]:
        vectors = self._embedding_model.embed(texts)
        return [MockEmbedding(values=vector.tolist()) for vector in vectors]


class MockGenerationResponse:
    def __init__(self, text: str) -> None:
        self.text = text


class GenerativeModel:
    """Mock of vertexai.generative_models.GenerativeModel for query rewriting."""

    EXPANSIONS = {
        "peak load": (
            "traffic spikes peak load horizontal autoscaling queue backpressure circuit breaker "
            "rate limiting throttling cached retrieval warm workers interactive requests"
        ),
        "vague production questions": (
            "ambiguous user question query rewrite expansion semantic recall domain terms ranking quality "
            "autoscaling throttling backpressure retries cache hits index freshness"
        ),
        "data kept current": (
            "document freshness ingestion source version normalized content hash re-embed changed chunks "
            "tombstone deleted chunks vector index compaction"
        ),
    }

    def __init__(self, model_name: str = "gemini-mock") -> None:
        self.model_name = model_name

    def generate_content(self, prompt: str) -> MockGenerationResponse:
        lower_prompt = prompt.lower()
        for phrase, expansion in self.EXPANSIONS.items():
            if phrase in lower_prompt:
                return MockGenerationResponse(expansion)
        return MockGenerationResponse(prompt)
