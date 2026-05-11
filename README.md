# Semantic RAG Assessment

Local retrieval-augmented generation pipeline demonstrating ingestion, embeddings, vector search, mocked query expansion, and benchmarking.

## Quick Start

```bash
python3 -m pip install -e ".[test]"
python3 -m semantic_rag.benchmark --backend hashing --output retrieval_benchmark.md
pytest
```

The default benchmark backend is `hashing`, which is deterministic and does not require a model download. To use a local sentence-transformers model:

```bash
python3 -m semantic_rag.benchmark --backend sentence-transformers
```

## Design Notes

- `semantic_rag.embeddings` contains a Vertex-style embedding adapter. `SentenceTransformerEmbeddingModel` simulates `textembedding-gecko` with a local sentence-transformers model, while `HashingEmbeddingModel` keeps tests and benchmark runs deterministic.
- `semantic_rag.vector_store` is an in-memory NumPy vector store using cosine similarity.
- `semantic_rag.retrieval` orchestrates ingestion, raw vector search, query expansion, and benchmark comparison.
- `semantic_rag.vertex_mocks` provides mocked `TextEmbeddingModel` and `GenerativeModel` classes with Vertex-like method names.

## Similarity Metric

This project uses cosine similarity. Text embedding search usually cares more about semantic direction than vector magnitude. Cosine also maps cleanly to production systems that support normalized dot product search: L2-normalize all vectors at ingestion and query time, then use dot product or cosine ranking.

Euclidean distance can work for models trained around L2 geometry, but it is more sensitive to vector norm. For a RAG retrieval layer where chunk length and phrasing vary, cosine is the safer default.

## Production Migration to Vertex AI Vector Search

1. Replace the local embedding adapter with `vertexai.language_models.TextEmbeddingModel.from_pretrained("textembedding-gecko")`.
2. Keep chunking, metadata, and deterministic document IDs from this repo so index updates remain traceable.
3. Normalize vectors before upsert if using dot-product distance, or configure the index for cosine-equivalent scoring where available.
4. Create a Vertex AI Vector Search index with dimensions matching the embedding model output, then deploy it to an index endpoint.
5. Replace `InMemoryVectorStore.search` with Matching Engine nearest-neighbor calls, passing query embeddings and requesting top-k IDs.
6. Store chunk text and metadata in a durable document store keyed by vector ID. Matching Engine returns IDs and scores; the application hydrates the final context from storage.
7. Add batch ingestion, index update jobs, monitoring for recall and latency, and an evaluation set with expected chunk IDs.
