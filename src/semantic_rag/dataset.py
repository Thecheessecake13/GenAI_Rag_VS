from __future__ import annotations

from semantic_rag.types import DocumentChunk


TECHNICAL_PARAGRAPHS: list[DocumentChunk] = [
    DocumentChunk(
        chunk_id="arch-overview",
        text=(
            "The retrieval service is deployed as stateless API workers behind a regional load balancer. "
            "Each request is assigned a trace id, validated, embedded, and sent to the nearest-neighbor index "
            "before the top chunks are assembled into the generation prompt."
        ),
        metadata={"topic": "architecture"},
    ),
    DocumentChunk(
        chunk_id="peak-load",
        text=(
            "During traffic spikes the system absorbs peak load with horizontal autoscaling, queue-based "
            "backpressure, and a circuit breaker around downstream model calls. The API sheds low-priority "
            "batch requests first, preserves interactive requests, and uses cached retrieval results for repeated "
            "questions while new workers warm up."
        ),
        metadata={"topic": "scalability"},
    ),
    DocumentChunk(
        chunk_id="embedding-index",
        text=(
            "Documents are split into 300 to 500 token chunks with stable ids. A local embedding model converts "
            "each chunk into a dense vector, and the vector store ranks candidates by cosine similarity against "
            "the embedded user query."
        ),
        metadata={"topic": "embeddings"},
    ),
    DocumentChunk(
        chunk_id="query-expansion",
        text=(
            "For ambiguous questions, the retrieval layer can rewrite the query before embedding it. The rewrite "
            "adds likely domain terms such as autoscaling, throttling, backpressure, retries, cache hits, index "
            "freshness, or ranking quality, which improves semantic recall without changing stored documents."
        ),
        metadata={"topic": "query-rewriting"},
    ),
    DocumentChunk(
        chunk_id="freshness",
        text=(
            "The ingestion job watches source document versions and only re-embeds chunks whose normalized content "
            "hash changed. Deleted chunks are tombstoned from metadata storage and removed from the vector index "
            "during the next compaction cycle."
        ),
        metadata={"topic": "freshness"},
    ),
    DocumentChunk(
        chunk_id="observability",
        text=(
            "Production monitoring records retrieval latency, embedding latency, empty-result rates, top-k score "
            "distribution, cache hit ratio, and answer acceptance. Alerts fire when p95 latency rises or recall "
            "on the evaluation set drops below the release threshold."
        ),
        metadata={"topic": "observability"},
    ),
    DocumentChunk(
        chunk_id="security",
        text=(
            "Tenant isolation is enforced at retrieval time by metadata filters. Access-control labels are copied "
            "from source documents into chunk metadata, and every vector-search request includes the caller's "
            "allowed tenant and classification scopes."
        ),
        metadata={"topic": "security"},
    ),
    DocumentChunk(
        chunk_id="evaluation",
        text=(
            "Offline evaluation uses curated queries with expected relevant chunk ids. The benchmark reports top-k "
            "overlap, mean reciprocal rank, and qualitative differences between raw vector search and rewritten "
            "query search."
        ),
        metadata={"topic": "evaluation"},
    ),
]
