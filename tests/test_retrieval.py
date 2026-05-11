from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest

from semantic_rag.dataset import TECHNICAL_PARAGRAPHS
from semantic_rag.embeddings import HashingEmbeddingModel, VertexTextEmbeddingAdapter
from semantic_rag.retrieval import QueryExpander, RetrievalEngine
from semantic_rag.vertex_mocks import GenerativeModel, MockEmbedding, TextEmbeddingModel


def build_engine() -> RetrievalEngine:
    engine = RetrievalEngine(
        embedding_model=HashingEmbeddingModel(dimensions=256),
        query_expander=QueryExpander(GenerativeModel()),
    )
    engine.ingest(TECHNICAL_PARAGRAPHS)
    return engine


def test_ingest_and_raw_search_returns_ranked_chunks() -> None:
    engine = build_engine()

    results = engine.search("tenant isolation metadata filters classification scopes", top_k=3)

    assert [result.rank for result in results] == [1, 2, 3]
    assert results[0].chunk.chunk_id == "security"
    assert results[0].score >= results[1].score >= results[2].score


def test_query_expansion_changes_peak_load_retrieval() -> None:
    engine = build_engine()

    comparison = engine.compare_strategies("How does the system handle peak load?", top_k=3)

    raw_ids = [result.chunk.chunk_id for result in comparison.raw_results]
    expanded_ids = [result.chunk.chunk_id for result in comparison.expanded_results]
    assert "autoscaling" in comparison.expanded_query
    assert raw_ids != expanded_ids
    assert expanded_ids[0] == "peak-load"


def test_vertex_text_embedding_adapter_uses_gcp_shaped_mock() -> None:
    vertex_model = Mock()
    vertex_model.get_embeddings.return_value = [
        MockEmbedding(values=[1.0, 0.0, 0.0]),
        MockEmbedding(values=[0.0, 1.0, 0.0]),
    ]
    adapter = VertexTextEmbeddingAdapter(vertex_model)

    vectors = adapter.embed(["alpha", "beta"])

    vertex_model.get_embeddings.assert_called_once_with(["alpha", "beta"])
    np.testing.assert_array_equal(vectors, np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32))


def test_mock_text_embedding_model_matches_vertex_factory_shape() -> None:
    model = TextEmbeddingModel.from_pretrained("textembedding-gecko")

    embeddings = model.get_embeddings(["peak load", "tenant security"])

    assert len(embeddings) == 2
    assert len(embeddings[0].values) == 768


def test_expander_calls_generative_model() -> None:
    model = Mock()
    model.generate_content.return_value = Mock(text="expanded query")
    expander = QueryExpander(model)

    assert expander.expand("raw query") == "expanded query"
    model.generate_content.assert_called_once()


def test_search_rejects_non_positive_top_k() -> None:
    engine = build_engine()

    with pytest.raises(ValueError, match="top_k"):
        engine.search("anything", top_k=0)
