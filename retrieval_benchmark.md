# Retrieval Benchmark

Embedding backend: `hashing`

Strategy A is direct embedding similarity search. Strategy B first sends the query through a mocked generative model that rewrites it into embedding-friendly technical terms.

## Query: How does the system handle peak load?

Expanded query: `traffic spikes peak load horizontal autoscaling queue backpressure circuit breaker rate limiting throttling cached retrieval warm workers interactive requests`

| Rank | Strategy A chunk | A score | Strategy B chunk | B score |
| --- | --- | ---: | --- | ---: |
| 1 | `peak-load` | 0.1327 | `peak-load` | 0.5435 |
| 2 | `freshness` | 0.0563 | `query-expansion` | 0.1697 |
| 3 | `arch-overview` | 0.054 | `arch-overview` | 0.1601 |

## Query: What protects retrieval quality when users ask vague production questions?

Expanded query: `ambiguous user question query rewrite expansion semantic recall domain terms ranking quality autoscaling throttling backpressure retries cache hits index freshness`

| Rank | Strategy A chunk | A score | Strategy B chunk | B score |
| --- | --- | ---: | --- | ---: |
| 1 | `query-expansion` | 0.2052 | `query-expansion` | 0.5999 |
| 2 | `peak-load` | 0.1209 | `freshness` | 0.1164 |
| 3 | `observability` | 0.0992 | `embedding-index` | 0.1093 |

## Query: How is data kept current after documents change?

Expanded query: `document freshness ingestion source version normalized content hash re-embed changed chunks tombstone deleted chunks vector index compaction`

| Rank | Strategy A chunk | A score | Strategy B chunk | B score |
| --- | --- | ---: | --- | ---: |
| 1 | `freshness` | 0.0497 | `freshness` | 0.5292 |
| 2 | `security` | 0.0467 | `arch-overview` | 0.169 |
| 3 | `embedding-index` | 0.0467 | `embedding-index` | 0.1183 |

## Structured JSON

```json
[
  {
    "query": "How does the system handle peak load?",
    "expanded_query": "traffic spikes peak load horizontal autoscaling queue backpressure circuit breaker rate limiting throttling cached retrieval warm workers interactive requests",
    "strategy_a_raw_vector_search": [
      {
        "rank": 1,
        "chunk_id": "peak-load",
        "score": 0.1327,
        "topic": "scalability",
        "preview": "During traffic spikes the system absorbs peak load with horizontal autoscaling, queue-based backpressure, and a circuit breaker around downstream mode..."
      },
      {
        "rank": 2,
        "chunk_id": "freshness",
        "score": 0.0563,
        "topic": "freshness",
        "preview": "The ingestion job watches source document versions and only re-embeds chunks whose normalized content hash changed. Deleted chunks are tombstoned from..."
      },
      {
        "rank": 3,
        "chunk_id": "arch-overview",
        "score": 0.054,
        "topic": "architecture",
        "preview": "The retrieval service is deployed as stateless API workers behind a regional load balancer. Each request is assigned a trace id, validated, embedded, ..."
      }
    ],
    "strategy_b_ai_enhanced_retrieval": [
      {
        "rank": 1,
        "chunk_id": "peak-load",
        "score": 0.5435,
        "topic": "scalability",
        "preview": "During traffic spikes the system absorbs peak load with horizontal autoscaling, queue-based backpressure, and a circuit breaker around downstream mode..."
      },
      {
        "rank": 2,
        "chunk_id": "query-expansion",
        "score": 0.1697,
        "topic": "query-rewriting",
        "preview": "For ambiguous questions, the retrieval layer can rewrite the query before embedding it. The rewrite adds likely domain terms such as autoscaling, thro..."
      },
      {
        "rank": 3,
        "chunk_id": "arch-overview",
        "score": 0.1601,
        "topic": "architecture",
        "preview": "The retrieval service is deployed as stateless API workers behind a regional load balancer. Each request is assigned a trace id, validated, embedded, ..."
      }
    ]
  },
  {
    "query": "What protects retrieval quality when users ask vague production questions?",
    "expanded_query": "ambiguous user question query rewrite expansion semantic recall domain terms ranking quality autoscaling throttling backpressure retries cache hits index freshness",
    "strategy_a_raw_vector_search": [
      {
        "rank": 1,
        "chunk_id": "query-expansion",
        "score": 0.2052,
        "topic": "query-rewriting",
        "preview": "For ambiguous questions, the retrieval layer can rewrite the query before embedding it. The rewrite adds likely domain terms such as autoscaling, thro..."
      },
      {
        "rank": 2,
        "chunk_id": "peak-load",
        "score": 0.1209,
        "topic": "scalability",
        "preview": "During traffic spikes the system absorbs peak load with horizontal autoscaling, queue-based backpressure, and a circuit breaker around downstream mode..."
      },
      {
        "rank": 3,
        "chunk_id": "observability",
        "score": 0.0992,
        "topic": "observability",
        "preview": "Production monitoring records retrieval latency, embedding latency, empty-result rates, top-k score distribution, cache hit ratio, and answer acceptan..."
      }
    ],
    "strategy_b_ai_enhanced_retrieval": [
      {
        "rank": 1,
        "chunk_id": "query-expansion",
        "score": 0.5999,
        "topic": "query-rewriting",
        "preview": "For ambiguous questions, the retrieval layer can rewrite the query before embedding it. The rewrite adds likely domain terms such as autoscaling, thro..."
      },
      {
        "rank": 2,
        "chunk_id": "freshness",
        "score": 0.1164,
        "topic": "freshness",
        "preview": "The ingestion job watches source document versions and only re-embeds chunks whose normalized content hash changed. Deleted chunks are tombstoned from..."
      },
      {
        "rank": 3,
        "chunk_id": "embedding-index",
        "score": 0.1093,
        "topic": "embeddings",
        "preview": "Documents are split into 300 to 500 token chunks with stable ids. A local embedding model converts each chunk into a dense vector, and the vector stor..."
      }
    ]
  },
  {
    "query": "How is data kept current after documents change?",
    "expanded_query": "document freshness ingestion source version normalized content hash re-embed changed chunks tombstone deleted chunks vector index compaction",
    "strategy_a_raw_vector_search": [
      {
        "rank": 1,
        "chunk_id": "freshness",
        "score": 0.0497,
        "topic": "freshness",
        "preview": "The ingestion job watches source document versions and only re-embeds chunks whose normalized content hash changed. Deleted chunks are tombstoned from..."
      },
      {
        "rank": 2,
        "chunk_id": "security",
        "score": 0.0467,
        "topic": "security",
        "preview": "Tenant isolation is enforced at retrieval time by metadata filters. Access-control labels are copied from source documents into chunk metadata, and ev..."
      },
      {
        "rank": 3,
        "chunk_id": "embedding-index",
        "score": 0.0467,
        "topic": "embeddings",
        "preview": "Documents are split into 300 to 500 token chunks with stable ids. A local embedding model converts each chunk into a dense vector, and the vector stor..."
      }
    ],
    "strategy_b_ai_enhanced_retrieval": [
      {
        "rank": 1,
        "chunk_id": "freshness",
        "score": 0.5292,
        "topic": "freshness",
        "preview": "The ingestion job watches source document versions and only re-embeds chunks whose normalized content hash changed. Deleted chunks are tombstoned from..."
      },
      {
        "rank": 2,
        "chunk_id": "arch-overview",
        "score": 0.169,
        "topic": "architecture",
        "preview": "The retrieval service is deployed as stateless API workers behind a regional load balancer. Each request is assigned a trace id, validated, embedded, ..."
      },
      {
        "rank": 3,
        "chunk_id": "embedding-index",
        "score": 0.1183,
        "topic": "embeddings",
        "preview": "Documents are split into 300 to 500 token chunks with stable ids. A local embedding model converts each chunk into a dense vector, and the vector stor..."
      }
    ]
  }
]
```
