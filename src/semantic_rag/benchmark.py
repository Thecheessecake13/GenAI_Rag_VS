from __future__ import annotations

import argparse
import json
from pathlib import Path

from semantic_rag.dataset import TECHNICAL_PARAGRAPHS
from semantic_rag.embeddings import create_embedding_model
from semantic_rag.retrieval import QueryExpander, RetrievalEngine, StrategyComparison
from semantic_rag.types import SearchResult
from semantic_rag.vertex_mocks import GenerativeModel


BENCHMARK_QUERIES = [
    "How does the system handle peak load?",
    "What protects retrieval quality when users ask vague production questions?",
    "How is data kept current after documents change?",
]


def result_to_dict(result: SearchResult) -> dict[str, object]:
    return {
        "rank": result.rank,
        "chunk_id": result.chunk.chunk_id,
        "score": round(result.score, 4),
        "topic": result.chunk.metadata.get("topic"),
        "preview": result.chunk.text[:150] + ("..." if len(result.chunk.text) > 150 else ""),
    }


def comparison_to_dict(comparison: StrategyComparison) -> dict[str, object]:
    return {
        "query": comparison.query,
        "expanded_query": comparison.expanded_query,
        "strategy_a_raw_vector_search": [result_to_dict(item) for item in comparison.raw_results],
        "strategy_b_ai_enhanced_retrieval": [result_to_dict(item) for item in comparison.expanded_results],
    }


def run_benchmark(backend: str = "hashing") -> list[dict[str, object]]:
    embedding_model = create_embedding_model(backend)
    engine = RetrievalEngine(
        embedding_model=embedding_model,
        query_expander=QueryExpander(GenerativeModel()),
    )
    engine.ingest(TECHNICAL_PARAGRAPHS)
    return [comparison_to_dict(engine.compare_strategies(query)) for query in BENCHMARK_QUERIES]


def render_markdown(report: list[dict[str, object]], backend: str) -> str:
    lines = [
        "# Retrieval Benchmark",
        "",
        f"Embedding backend: `{backend}`",
        "",
        "Strategy A is direct embedding similarity search. Strategy B first sends the query through a mocked generative model that rewrites it into embedding-friendly technical terms.",
        "",
    ]

    for item in report:
        lines.extend(
            [
                f"## Query: {item['query']}",
                "",
                f"Expanded query: `{item['expanded_query']}`",
                "",
                "| Rank | Strategy A chunk | A score | Strategy B chunk | B score |",
                "| --- | --- | ---: | --- | ---: |",
            ]
        )
        raw_results = item["strategy_a_raw_vector_search"]
        expanded_results = item["strategy_b_ai_enhanced_retrieval"]
        for index in range(max(len(raw_results), len(expanded_results))):
            raw = raw_results[index] if index < len(raw_results) else {}
            expanded = expanded_results[index] if index < len(expanded_results) else {}
            lines.append(
                "| {rank} | `{raw_chunk}` | {raw_score} | `{expanded_chunk}` | {expanded_score} |".format(
                    rank=index + 1,
                    raw_chunk=raw.get("chunk_id", ""),
                    raw_score=raw.get("score", ""),
                    expanded_chunk=expanded.get("chunk_id", ""),
                    expanded_score=expanded.get("score", ""),
                )
            )
        lines.append("")

    lines.extend(["## Structured JSON", "", "```json", json.dumps(report, indent=2), "```", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Strategy A vs Strategy B retrieval benchmark.")
    parser.add_argument("--backend", choices=["hashing", "sentence-transformers"], default="hashing")
    parser.add_argument("--output", type=Path, default=Path("retrieval_benchmark.md"))
    args = parser.parse_args()

    report = run_benchmark(args.backend)
    markdown = render_markdown(report, args.backend)
    args.output.write_text(markdown, encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
