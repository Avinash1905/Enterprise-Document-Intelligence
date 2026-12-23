"""Thread-safe in-memory flat vector store supporting cosine, dot, and L2 metrics."""

from __future__ import annotations

import heapq
import json
import math
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from edi.indexing.base import (
    DimensionMismatchError,
    DistanceMetric,
    FilterPredicate,
    IndexRecord,
    IndexStats,
    RecordNotFoundError,
    SearchHit,
)


def _l2_norm(vec: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


def _normalize(vec: Sequence[float]) -> tuple[float, ...]:
    norm = _l2_norm(vec)
    if norm == 0.0:
        return tuple(0.0 for _ in vec)
    return tuple(x / norm for x in vec)


def score_vectors(
    query: Sequence[float],
    target: Sequence[float],
    metric: DistanceMetric,
) -> float:
    """Compute similarity score where higher values always indicate closer vectors."""
    if len(query) != len(target):
        raise DimensionMismatchError(expected=len(query), actual=len(target))
    if metric is DistanceMetric.DOT:
        return sum(a * b for a, b in zip(query, target))
    if metric is DistanceMetric.COSINE:
        dot = sum(a * b for a, b in zip(query, target))
        nq = _l2_norm(query)
        nt = _l2_norm(target)
        return 0.0 if (nq == 0.0 or nt == 0.0) else dot / (nq * nt)
    if metric is DistanceMetric.EUCLIDEAN:
        sq_dist = sum((a - b) ** 2 for a, b in zip(query, target))
        return -math.sqrt(sq_dist)
    raise ValueError(f"Unsupported distance metric: {metric}")


class FlatVectorStore:
    """Exact-scan in-memory vector index with thread safety and JSON snapshots."""

    def __init__(
        self,
        dimension: int,
        *,
        metric: DistanceMetric = DistanceMetric.COSINE,
        name: str = "flat_vector_store",
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self._dimension = dimension
        self._metric = metric
        self._name = name
        self._lock = threading.RLock()
        self._records: dict[str, IndexRecord] = {}
        self._stored_vectors: dict[str, tuple[float, ...]] = {}

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def metric(self) -> DistanceMetric:
        return self._metric

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)

    def _prepare_vector(self, vector: Sequence[float]) -> tuple[float, ...]:
        if len(vector) != self._dimension:
            raise DimensionMismatchError(expected=self._dimension, actual=len(vector))
        if self._metric is DistanceMetric.COSINE:
            return _normalize(vector)
        return tuple(float(x) for x in vector)

    def upsert(self, records: Sequence[IndexRecord]) -> int:
        """Insert or update records containing dense vectors."""
        written = 0
        with self._lock:
            for record in records:
                if record.vector is None:
                    raise ValueError(f"Record '{record.record_id}' is missing vector data")
                prepared = self._prepare_vector(record.vector)
                self._records[record.record_id] = record
                self._stored_vectors[record.record_id] = prepared
                written += 1
        return written

    def get(self, record_id: str) -> IndexRecord:
        """Retrieve a stored record by ID or raise :class:`RecordNotFoundError`."""
        with self._lock:
            record = self._records.get(record_id)
            if record is None:
                raise RecordNotFoundError(f"Vector record not found: {record_id}")
            return record

    def delete(self, record_ids: Sequence[str]) -> int:
        """Remove records by ID and return the count actually deleted."""
        removed = 0
        with self._lock:
            for rid in record_ids:
                if rid in self._records:
                    del self._records[rid]
                    self._stored_vectors.pop(rid, None)
                    removed += 1
        return removed

    def search(
        self,
        vector: Sequence[float],
        *,
        top_k: int = 10,
        predicate: FilterPredicate | None = None,
    ) -> list[SearchHit]:
        """Return exact top-k nearest records matching the optional predicate."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query_vec = self._prepare_vector(vector)
        scored: list[tuple[float, str, IndexRecord]] = []

        with self._lock:
            for rid, stored_vec in self._stored_vectors.items():
                record = self._records[rid]
                if predicate is not None and not predicate(record.metadata):
                    continue
                if self._metric is DistanceMetric.COSINE:
                    # Vectors are already L2-normalized, so dot product equals cosine.
                    score = sum(a * b for a, b in zip(query_vec, stored_vec))
                elif self._metric is DistanceMetric.DOT:
                    score = sum(a * b for a, b in zip(query_vec, stored_vec))
                else:
                    score = -math.sqrt(sum((a - b) ** 2 for a, b in zip(query_vec, stored_vec)))
                scored.append((score, rid, record))

        top = heapq.nlargest(top_k, scored, key=lambda item: (item[0], item[1]))
        return [
            SearchHit(
                record_id=rid,
                score=round(score, 6),
                text=record.text,
                doc_id=record.doc_id,
                metadata=dict(record.metadata),
                score_components={"vector": round(score, 6)},
                source=self._name,
            )
            for score, rid, record in top
        ]

    def stats(self) -> IndexStats:
        with self._lock:
            return IndexStats(
                name=self._name,
                record_count=len(self._records),
                dimension=self._dimension,
                metadata={"metric": self._metric.value},
            )

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
            self._stored_vectors.clear()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the vector store into a JSON-compatible dictionary."""
        with self._lock:
            return {
                "name": self._name,
                "dimension": self._dimension,
                "metric": self._metric.value,
                "records": [
                    {
                        "record_id": rec.record_id,
                        "doc_id": rec.doc_id,
                        "text": rec.text,
                        "vector": list(rec.vector) if rec.vector is not None else [],
                        "metadata": dict(rec.metadata),
                    }
                    for rec in self._records.values()
                ],
            }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FlatVectorStore:
        """Reconstruct a :class:`FlatVectorStore` from a snapshot dict."""
        store = cls(
            dimension=int(payload["dimension"]),
            metric=DistanceMetric(payload.get("metric", "cosine")),
            name=str(payload.get("name", "flat_vector_store")),
        )
        records = [
            IndexRecord(
                record_id=item["record_id"],
                doc_id=item.get("doc_id"),
                text=item.get("text", ""),
                vector=tuple(float(x) for x in item["vector"]),
                metadata=dict(item.get("metadata", {})),
            )
            for item in payload.get("records", [])
        ]
        store.upsert(records)
        return store

    def save_json(self, path: str | Path) -> None:
        """Persist store state to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> FlatVectorStore:
        """Load a :class:`FlatVectorStore` from a JSON snapshot."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)
