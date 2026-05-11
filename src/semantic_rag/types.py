from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DocumentChunk:
    """A retrievable unit of text plus metadata."""

    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchResult:
    """Vector-search result with chunk payload and similarity score."""

    chunk: DocumentChunk
    score: float
    rank: int
