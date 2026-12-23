"""Search analytics telemetry, LRU cache warming, and metadata facet aggregation."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from edi.indexing.base import SearchHit, SearchQuery, SearchResponse


@dataclass(frozen=True, slots=True)
class QueryEvent:
    """Single logged search invocation event."""

    query_text: str
    latency_ms: float
    hit_count: int
    timestamp: float = field(default_factory=time.time)
    cache_hit: bool = False
    tenant_id: str = ""
    clicked_record_id: str | None = None


@dataclass(frozen=True, slots=True)
class AnalyticsSnapshot:
    """Aggregated operational snapshot over recorded search events."""

    total_queries: int
    zero_result_rate: float
    cache_hit_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    top_queries: tuple[tuple[str, int], ...]
    zero_result_queries: tuple[tuple[str, int], ...]


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 3)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(sorted_values[low], 3)
    frac = rank - low
    interpolated = sorted_values[low] * (1.0 - frac) + sorted_values[high] * frac
    return round(interpolated, 3)


def _normalize_query(text: str) -> str:
    return " ".join(text.lower().split())


class SearchAnalyticsTracker:
    """Thread-safe ring-buffered tracker for search KPIs and query trends."""

    def __init__(self, *, max_events: int = 50_000) -> None:
        if max_events <= 0:
            raise ValueError("max_events must be positive")
        self._max_events = max_events
        self._lock = threading.RLock()
        self._events: list[QueryEvent] = []
        self._query_counts: Counter[str] = Counter()
        self._zero_counts: Counter[str] = Counter()
        self._clicks: Counter[str] = Counter()

    def record(self, event: QueryEvent) -> None:
        norm = _normalize_query(event.query_text)
        with self._lock:
            if len(self._events) >= self._max_events:
                self._events.pop(0)
            self._events.append(event)
            if norm:
                self._query_counts[norm] += 1
                if event.hit_count == 0:
                    self._zero_counts[norm] += 1
            if event.clicked_record_id is not None:
                self._clicks[event.clicked_record_id] += 1

    def top_queries(self, limit: int = 20) -> list[tuple[str, int]]:
        with self._lock:
            return self._query_counts.most_common(limit)

    def zero_result_queries(self, limit: int = 20) -> list[tuple[str, int]]:
        with self._lock:
            return self._zero_counts.most_common(limit)

    def snapshot(self, *, top_k: int = 10) -> AnalyticsSnapshot:
        with self._lock:
            total = len(self._events)
            if total == 0:
                return AnalyticsSnapshot(
                    total_queries=0,
                    zero_result_rate=0.0,
                    cache_hit_rate=0.0,
                    p50_latency_ms=0.0,
                    p95_latency_ms=0.0,
                    p99_latency_ms=0.0,
                    top_queries=(),
                    zero_result_queries=(),
                )
            latencies = sorted(e.latency_ms for e in self._events)
            zero_total = sum(1 for e in self._events if e.hit_count == 0)
            cache_total = sum(1 for e in self._events if e.cache_hit)
            return AnalyticsSnapshot(
                total_queries=total,
                zero_result_rate=round(zero_total / total, 4),
                cache_hit_rate=round(cache_total / total, 4),
                p50_latency_ms=_percentile(latencies, 50.0),
                p95_latency_ms=_percentile(latencies, 95.0),
                p99_latency_ms=_percentile(latencies, 99.0),
                top_queries=tuple(self._query_counts.most_common(top_k)),
                zero_result_queries=tuple(self._zero_counts.most_common(top_k)),
            )


class QueryResponseCache:
    """TTL-aware LRU cache for serialized :class:`SearchResponse` objects."""

    def __init__(self, *, max_entries: int = 1024, ttl_seconds: float = 300.0) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        if ttl_seconds <= 0.0:
            raise ValueError("ttl_seconds must be positive")
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, tuple[float, SearchResponse]] = OrderedDict()

    @staticmethod
    def build_key(query: SearchQuery) -> str:
        payload = {
            "text": _normalize_query(query.text),
            "top_k": query.top_k,
            "namespace": query.namespace,
            "filter": query.metadata_filter or {},
            "min_score": query.min_score,
            "include_text": query.include_text,
            "has_vec": query.vector is not None,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, query: SearchQuery) -> SearchResponse | None:
        key = self.build_key(query)
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            expires_at, response = entry
            if now >= expires_at:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return response

    def put(self, query: SearchQuery, response: SearchResponse) -> None:
        key = self.build_key(query)
        expires_at = time.monotonic() + self._ttl_seconds
        with self._lock:
            self._entries[key] = (expires_at, response)
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def invalidate_all(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


class CacheWarmer:
    """Pre-warms :class:`QueryResponseCache` with top historical queries."""

    def __init__(
        self,
        cache: QueryResponseCache,
        search_fn: Callable[[SearchQuery], SearchResponse],
    ) -> None:
        self._cache = cache
        self._search_fn = search_fn

    def warm(
        self,
        queries: Sequence[str],
        *,
        top_k: int = 10,
        namespace: str = "default",
    ) -> int:
        warmed = 0
        seen: set[str] = set()
        for raw_text in queries:
            norm = _normalize_query(raw_text)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            query = SearchQuery(text=raw_text.strip(), top_k=top_k, namespace=namespace)
            response = self._search_fn(query)
            self._cache.put(query, response)
            warmed += 1
        return warmed

    def warm_from_analytics(
        self,
        tracker: SearchAnalyticsTracker,
        *,
        limit: int = 25,
        top_k: int = 10,
        namespace: str = "default",
    ) -> int:
        top = [text for text, _ in tracker.top_queries(limit=limit)]
        return self.warm(top, top_k=top_k, namespace=namespace)


class FacetAggregator:
    """Aggregates metadata value counts across retrieval hits for faceted filtering."""

    def aggregate(
        self,
        hits: Sequence[SearchHit],
        fields: Sequence[str],
        *,
        max_values_per_field: int = 15,
    ) -> dict[str, dict[str, int]]:
        buckets: dict[str, Counter[str]] = {field_name: Counter() for field_name in fields}
        for hit in hits:
            meta = hit.metadata
            for field_name in fields:
                value = meta.get(field_name)
                if value is None:
                    continue
                if isinstance(value, (list, tuple, set, frozenset)):
                    for item in value:
                        if item is not None:
                            buckets[field_name][str(item)] += 1
                else:
                    buckets[field_name][str(value)] += 1

        return {
            field_name: dict(counter.most_common(max_values_per_field))
            for field_name, counter in buckets.items()
            if counter
        }
