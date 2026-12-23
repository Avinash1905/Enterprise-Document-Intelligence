"""Metrics collection and lightweight distributed tracing spans for EDI."""

from __future__ import annotations

from collections import deque
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
import threading
import time
from typing import Any
from uuid import uuid4

__all__ = [
    "Counter",
    "Gauge",
    "Histogram",
    "HistogramSnapshot",
    "MetricType",
    "MetricsRegistry",
    "Span",
    "SpanEvent",
    "SpanKind",
    "SpanStatus",
    "TelemetryManager",
    "TraceContext",
    "Tracer",
    "configure_telemetry",
    "get_current_span",
    "get_telemetry",
]

_DEFAULT_BUCKETS: tuple[float, ...] = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
)

LabelTuple = tuple[tuple[str, str], ...]


def _normalize_labels(labels: Mapping[str, Any] | None) -> LabelTuple:
    if not labels:
        return ()
    return tuple(sorted((str(k), str(v)) for k, v in labels.items()))


def _labels_to_dict(label_key: LabelTuple) -> dict[str, str]:
    return dict(label_key)


class MetricType(StrEnum):
    """Supported metric instrument types."""

    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"


class SpanKind(StrEnum):
    """Role of a tracing span within a distributed call graph."""

    INTERNAL = "internal"
    SERVER = "server"
    CLIENT = "client"
    PRODUCER = "producer"
    CONSUMER = "consumer"


class SpanStatus(StrEnum):
    """Terminal status of a tracing span."""

    UNSET = "unset"
    OK = "ok"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class SpanEvent:
    """Timestamped annotation recorded inside a tracing span."""

    name: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(tz=UTC))
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "timestamp": self.timestamp.isoformat(),
            "attributes": dict(self.attributes),
        }


@dataclass(frozen=True, slots=True)
class TraceContext:
    """W3C-compatible trace/span propagation context."""

    trace_id: str
    span_id: str
    sampled: bool = True

    def to_traceparent(self) -> str:
        flags = "01" if self.sampled else "00"
        return f"00-{self.trace_id}-{self.span_id}-{flags}"

    @classmethod
    def from_traceparent(cls, header: str) -> TraceContext | None:
        parts = header.strip().split("-")
        if len(parts) != 4 or parts[0] != "00":
            return None
        trace_id, span_id, flags = parts[1], parts[2], parts[3]
        if len(trace_id) != 32 or len(span_id) != 16:
            return None
        try:
            int(trace_id, 16)
            int(span_id, 16)
            flag_val = int(flags, 16)
        except ValueError:
            return None
        return cls(trace_id=trace_id, span_id=span_id, sampled=bool(flag_val & 1))


@dataclass(slots=True)
class Span:
    """In-memory tracing span capturing timing, attributes, and events."""

    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    kind: SpanKind = SpanKind.INTERNAL
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[SpanEvent] = field(default_factory=list)
    status: SpanStatus = SpanStatus.UNSET
    error_message: str | None = None
    started_at: datetime = field(default_factory=lambda: datetime.now(tz=UTC))
    ended_at: datetime | None = None
    _start_mono: float = field(default_factory=time.perf_counter, repr=False)
    duration_ms: float | None = None

    @property
    def context(self) -> TraceContext:
        return TraceContext(trace_id=self.trace_id, span_id=self.span_id)

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, **attributes: Any) -> None:
        self.events.append(SpanEvent(name=name, attributes=attributes))

    def record_exception(self, exc: BaseException) -> None:
        self.status = SpanStatus.ERROR
        self.error_message = f"{type(exc).__name__}: {exc}"
        self.add_event(
            "exception",
            exception_type=type(exc).__name__,
            exception_message=str(exc),
        )

    def end(self, *, status: SpanStatus | None = None) -> None:
        if self.ended_at is not None:
            return
        self.ended_at = datetime.now(tz=UTC)
        self.duration_ms = round((time.perf_counter() - self._start_mono) * 1000.0, 3)
        if status is not None:
            self.status = status
        elif self.status is SpanStatus.UNSET:
            self.status = SpanStatus.OK

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "kind": self.kind.value,
            "status": self.status.value,
            "error_message": self.error_message,
            "started_at": self.started_at.isoformat(),
            "ended_at": self.ended_at.isoformat() if self.ended_at else None,
            "duration_ms": self.duration_ms,
            "attributes": dict(self.attributes),
            "events": [e.to_dict() for e in self.events],
        }


_current_span: ContextVar[Span | None] = ContextVar("edi_current_span", default=None)


def get_current_span() -> Span | None:
    """Return the active span in the current execution context."""
    return _current_span.get()


class Tracer:
    """Thread-safe tracer with bounded in-memory ring buffer for completed spans."""

    def __init__(self, service_name: str = "edi", *, max_retained_spans: int = 1000) -> None:
        self.service_name = service_name
        self._lock = threading.Lock()
        self._spans: deque[Span] = deque(maxlen=max(1, max_retained_spans))

    @contextmanager
    def start_span(
        self,
        name: str,
        *,
        kind: SpanKind = SpanKind.INTERNAL,
        parent: TraceContext | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> Generator[Span, None, None]:
        active = get_current_span()
        if parent is not None:
            trace_id = parent.trace_id
            parent_span_id = parent.span_id
        elif active is not None:
            trace_id = active.trace_id
            parent_span_id = active.span_id
        else:
            trace_id = uuid4().hex
            parent_span_id = None

        span = Span(
            name=name,
            trace_id=trace_id,
            span_id=uuid4().hex[:16],
            parent_span_id=parent_span_id,
            kind=kind,
            attributes=dict(attributes) if attributes else {},
        )
        span.attributes.setdefault("service.name", self.service_name)
        token = _current_span.set(span)
        try:
            yield span
        except BaseException as exc:
            span.record_exception(exc)
            span.end(status=SpanStatus.ERROR)
            raise
        else:
            span.end(status=SpanStatus.OK)
        finally:
            _current_span.reset(token)
            with self._lock:
                self._spans.append(span)

    def recent_spans(self) -> list[Span]:
        with self._lock:
            return list(self._spans)

    def clear(self) -> None:
        with self._lock:
            self._spans.clear()


class Counter:
    """Monotonically increasing labeled counter."""

    def __init__(self, name: str, description: str = "") -> None:
        self.name = name
        self.description = description
        self._lock = threading.Lock()
        self._values: dict[LabelTuple, float] = {}

    def inc(self, amount: float = 1.0, labels: Mapping[str, Any] | None = None) -> float:
        if amount < 0:
            raise ValueError("Counter increment must be non-negative")
        key = _normalize_labels(labels)
        with self._lock:
            updated = self._values.get(key, 0.0) + amount
            self._values[key] = updated
            return updated

    def get(self, labels: Mapping[str, Any] | None = None) -> float:
        key = _normalize_labels(labels)
        with self._lock:
            return self._values.get(key, 0.0)

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [{"labels": _labels_to_dict(k), "value": v} for k, v in self._values.items()]


class Gauge:
    """Labeled gauge representing an instantaneous measurement."""

    def __init__(self, name: str, description: str = "") -> None:
        self.name = name
        self.description = description
        self._lock = threading.Lock()
        self._values: dict[LabelTuple, float] = {}

    def set(self, value: float, labels: Mapping[str, Any] | None = None) -> None:
        key = _normalize_labels(labels)
        with self._lock:
            self._values[key] = value

    def inc(self, amount: float = 1.0, labels: Mapping[str, Any] | None = None) -> float:
        key = _normalize_labels(labels)
        with self._lock:
            updated = self._values.get(key, 0.0) + amount
            self._values[key] = updated
            return updated

    def dec(self, amount: float = 1.0, labels: Mapping[str, Any] | None = None) -> float:
        return self.inc(-amount, labels=labels)

    def get(self, labels: Mapping[str, Any] | None = None) -> float:
        key = _normalize_labels(labels)
        with self._lock:
            return self._values.get(key, 0.0)

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [{"labels": _labels_to_dict(k), "value": v} for k, v in self._values.items()]


@dataclass(slots=True)
class HistogramSnapshot:
    """Summary statistics for a single labeled histogram series."""

    count: int
    total: float
    minimum: float
    maximum: float
    buckets: dict[str, int]

    @property
    def mean(self) -> float:
        return 0.0 if self.count == 0 else self.total / self.count

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "sum": self.total,
            "mean": self.mean,
            "min": self.minimum,
            "max": self.maximum,
            "buckets": dict(self.buckets),
        }


class Histogram:
    """Cumulative bucket histogram for latencies and payload sizes."""

    def __init__(
        self,
        name: str,
        description: str = "",
        *,
        buckets: tuple[float, ...] = _DEFAULT_BUCKETS,
    ) -> None:
        self.name = name
        self.description = description
        self.buckets = tuple(sorted(set(buckets)))
        self._lock = threading.Lock()
        self._series: dict[LabelTuple, dict[str, Any]] = {}

    def observe(self, value: float, labels: Mapping[str, Any] | None = None) -> None:
        key = _normalize_labels(labels)
        with self._lock:
            entry = self._series.get(key)
            if entry is None:
                entry = {
                    "count": 0,
                    "sum": 0.0,
                    "min": value,
                    "max": value,
                    "buckets": [0] * (len(self.buckets) + 1),
                }
                self._series[key] = entry
            entry["count"] += 1
            entry["sum"] += value
            entry["min"] = min(entry["min"], value)
            entry["max"] = max(entry["max"], value)
            for idx, upper in enumerate(self.buckets):
                if value <= upper:
                    entry["buckets"][idx] += 1
            entry["buckets"][-1] += 1

    def get_snapshot(self, labels: Mapping[str, Any] | None = None) -> HistogramSnapshot | None:
        key = _normalize_labels(labels)
        with self._lock:
            entry = self._series.get(key)
            if entry is None:
                return None
            bucket_map = {str(b): entry["buckets"][i] for i, b in enumerate(self.buckets)}
            bucket_map["+Inf"] = entry["buckets"][-1]
            return HistogramSnapshot(
                count=entry["count"],
                total=entry["sum"],
                minimum=entry["min"],
                maximum=entry["max"],
                buckets=bucket_map,
            )

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            results: list[dict[str, Any]] = []
            for key, entry in self._series.items():
                bucket_map = {str(b): entry["buckets"][i] for i, b in enumerate(self.buckets)}
                bucket_map["+Inf"] = entry["buckets"][-1]
                results.append(
                    {
                        "labels": _labels_to_dict(key),
                        "count": entry["count"],
                        "sum": entry["sum"],
                        "mean": entry["sum"] / entry["count"] if entry["count"] else 0.0,
                        "min": entry["min"],
                        "max": entry["max"],
                        "buckets": bucket_map,
                    }
                )
            return results


class MetricsRegistry:
    """Thread-safe container managing named counters, gauges, and histograms."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, Counter] = {}
        self._gauges: dict[str, Gauge] = {}
        self._histograms: dict[str, Histogram] = {}

    def counter(self, name: str, description: str = "") -> Counter:
        with self._lock:
            if name not in self._counters:
                self._counters[name] = Counter(name, description)
            return self._counters[name]

    def gauge(self, name: str, description: str = "") -> Gauge:
        with self._lock:
            if name not in self._gauges:
                self._gauges[name] = Gauge(name, description)
            return self._gauges[name]

    def histogram(
        self,
        name: str,
        description: str = "",
        *,
        buckets: tuple[float, ...] = _DEFAULT_BUCKETS,
    ) -> Histogram:
        with self._lock:
            if name not in self._histograms:
                self._histograms[name] = Histogram(name, description, buckets=buckets)
            return self._histograms[name]

    def export(self) -> dict[str, Any]:
        with self._lock:
            return {
                "counters": {k: v.snapshot() for k, v in self._counters.items()},
                "gauges": {k: v.snapshot() for k, v in self._gauges.items()},
                "histograms": {k: v.snapshot() for k, v in self._histograms.items()},
            }

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()


class TelemetryManager:
    """Facade grouping a :class:`MetricsRegistry` and a :class:`Tracer`."""

    def __init__(self, service_name: str = "edi", *, enabled: bool = True) -> None:
        self.service_name = service_name
        self.enabled = enabled
        self.metrics = MetricsRegistry()
        self.tracer = Tracer(service_name=service_name)

    @contextmanager
    def measure_operation(
        self,
        name: str,
        *,
        labels: Mapping[str, Any] | None = None,
        kind: SpanKind = SpanKind.INTERNAL,
    ) -> Generator[Span, None, None]:
        """Time an operation into a histogram while emitting a tracing span."""
        started = time.perf_counter()
        duration_hist = self.metrics.histogram(f"{name}.duration_seconds")
        calls_counter = self.metrics.counter(f"{name}.calls_total")
        errors_counter = self.metrics.counter(f"{name}.errors_total")
        with self.tracer.start_span(name, kind=kind, attributes=labels) as span:
            if self.enabled:
                calls_counter.inc(labels=labels)
            try:
                yield span
            except BaseException:
                if self.enabled:
                    errors_counter.inc(labels=labels)
                raise
            finally:
                if self.enabled:
                    duration_hist.observe(time.perf_counter() - started, labels=labels)


_default_lock = threading.Lock()
_default_telemetry: TelemetryManager | None = None


def configure_telemetry(service_name: str = "edi", *, enabled: bool = True) -> TelemetryManager:
    """Create and install the process-wide :class:`TelemetryManager`."""
    global _default_telemetry
    with _default_lock:
        _default_telemetry = TelemetryManager(service_name=service_name, enabled=enabled)
        return _default_telemetry


def get_telemetry() -> TelemetryManager:
    """Return the process-wide :class:`TelemetryManager`."""
    global _default_telemetry
    with _default_lock:
        if _default_telemetry is None:
            _default_telemetry = TelemetryManager()
        return _default_telemetry
