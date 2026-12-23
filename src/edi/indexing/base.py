"""Core protocols, records, and query/response schemas for EDI indexing."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable

FilterPredicate = Callable[[Mapping[str, Any]], bool]


class IndexingError(Exception):
    """Base exception for indexing and retrieval failures."""


class DimensionMismatchError(IndexingError):
    """Raised when a vector dimension does not match the index schema."""

    def __init__(self, expected: int, actual: int) -> None:
        self.expected = expected
        self.actual = actual
        super().__init__(f"Expected vector dimension {expected}, got {actual}")


class RecordNotFoundError(IndexingError):
    """Raised when attempting to access a missing index record."""


class DistanceMetric(str, Enum):
    """Similarity / distance metrics supported by vector stores."""

    COSINE = "cosine"
    DOT = "dot"
    EUCLIDEAN = "euclidean"


@dataclass(frozen=True, slots=True)
class IndexRecord:
    """Canonical document or chunk record stored in vector/lexical indexes."""

    record_id: str
    text: str
    vector: tuple[float, ...] | None = None
    doc_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.record_id:
            raise ValueError("record_id must be non-empty")

    @property
    def parent_doc_id(self) -> str:
        """Return parent ``doc_id`` if set, otherwise fall back to ``record_id``."""
        return self.doc_id if self.doc_id is not None else self.record_id


@dataclass(frozen=True, slots=True)
class SearchQuery:
    """Unified query contract supporting lexical, dense, and hybrid retrieval."""

    text: str = ""
    vector: tuple[float, ...] | None = None
    top_k: int = 10
    min_score: float | None = None
    metadata_filter: dict[str, Any] | None = None
    include_text: bool = True
    namespace: str = "default"

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")


@dataclass(frozen=True, slots=True)
class SearchHit:
    """Single ranked retrieval result with provenance and score breakdown."""

    record_id: str
    score: float
    text: str = ""
    doc_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    score_components: dict[str, float] = field(default_factory=dict)
    source: str = "unknown"


@dataclass(frozen=True, slots=True)
class SearchResponse:
    """Container returned by retrieval backends."""

    hits: tuple[SearchHit, ...]
    total_candidates: int = 0
    took_ms: float = 0.0
    facets: dict[str, dict[str, int]] = field(default_factory=dict)
    query_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def record_ids(self) -> list[str]:
        """Return hit record IDs in rank order."""
        return [hit.record_id for hit in self.hits]


@dataclass(frozen=True, slots=True)
class IndexStats:
    """Operational telemetry describing an index instance."""

    name: str
    record_count: int
    tombstone_count: int = 0
    dimension: int | None = None
    vocab_size: int = 0
    avg_doc_length: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class VectorIndex(Protocol):
    """Protocol implemented by dense vector similarity stores."""

    @property
    def dimension(self) -> int:
        ...

    def upsert(self, records: Sequence[IndexRecord]) -> int:
        ...

    def delete(self, record_ids: Sequence[str]) -> int:
        ...

    def search(
        self,
        vector: Sequence[float],
        *,
        top_k: int = 10,
        predicate: FilterPredicate | None = None,
    ) -> list[SearchHit]:
        ...

    def stats(self) -> IndexStats:
        ...


@runtime_checkable
class LexicalIndex(Protocol):
    """Protocol implemented by inverted-index lexical retrievers."""

    def upsert(self, records: Sequence[IndexRecord]) -> int:
        ...

    def delete(self, record_ids: Sequence[str]) -> int:
        ...

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        predicate: FilterPredicate | None = None,
    ) -> list[SearchHit]:
        ...

    def stats(self) -> IndexStats:
        ...


@runtime_checkable
class HybridSearchEngine(Protocol):
    """Protocol implemented by fused vector + lexical search engines."""

    def search(self, query: SearchQuery) -> SearchResponse:
        ...


def normalize_hit_scores(hits: Sequence[SearchHit]) -> dict[str, float]:
    """Min-max normalize hit scores into ``[0, 1]`` keyed by ``record_id``."""
    if not hits:
        return {}
    scores = [h.score for h in hits]
    low = min(scores)
    high = max(scores)
    span = high - low
    if span == 0.0:
        return {h.record_id: 1.0 for h in hits}
    return {h.record_id: (h.score - low) / span for h in hits}
