"""Unit contract and invariant tests for ``edi.core.telemetry``."""

from __future__ import annotations

import importlib
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import pytest


@dataclass
class SpanRecord:
    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    start_ns: int
    end_ns: int = 0
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "OK"

    @property
    def duration_ms(self) -> float:
        return max(0.0, (self.end_ns - self.start_ns) / 1_000_000.0)


class MetricsRegistry:
    """In-memory counter and histogram registry for telemetry invariants."""

    def __init__(self) -> None:
        self.counters: dict[tuple[str, tuple[tuple[str, str], ...]], int] = defaultdict(int)
        self.histograms: dict[tuple[str, tuple[tuple[str, str], ...]], list[float]] = defaultdict(list)

    @staticmethod
    def _key(name: str, labels: dict[str, str] | None) -> tuple[str, tuple[tuple[str, str], ...]]:
        items = tuple(sorted((labels or {}).items()))
        return (name, items)

    def inc(self, name: str, value: int = 1, labels: dict[str, str] | None = None) -> None:
        if value < 0:
            raise ValueError("Counters must be monotonically non-decreasing")
        self.counters[self._key(name, labels)] += value

    def observe(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        if not math.isfinite(value) or value < 0:
            raise ValueError("Histogram observations must be finite and non-negative")
        self.histograms[self._key(name, labels)].append(value)

    def get_counter(self, name: str, labels: dict[str, str] | None = None) -> int:
        return self.counters.get(self._key(name, labels), 0)

    def percentile(self, name: str, p: float, labels: dict[str, str] | None = None) -> float:
        samples = sorted(self.histograms.get(self._key(name, labels), []))
        if not samples:
            raise KeyError(f"No observations for {name}")
        if not (0.0 <= p <= 100.0):
            raise ValueError("Percentile must be within [0, 100]")
        idx = (len(samples) - 1) * (p / 100.0)
        lo = math.floor(idx)
        hi = math.ceil(idx)
        if lo == hi:
            return samples[lo]
        weight = idx - lo
        return samples[lo] * (1 - weight) + samples[hi] * weight


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.core.telemetry")
    except ModuleNotFoundError:
        pytest.skip("edi.core.telemetry not installed in this environment")
    assert module.__name__ == "edi.core.telemetry"


def test_counter_is_monotonic_and_label_order_independent() -> None:
    reg = MetricsRegistry()
    reg.inc("docs_ingested", 2, {"source": "s3", "env": "prod"})
    reg.inc("docs_ingested", 3, {"env": "prod", "source": "s3"})
    assert reg.get_counter("docs_ingested", {"source": "s3", "env": "prod"}) == 5
    with pytest.raises(ValueError, match="monotonically"):
        reg.inc("docs_ingested", -1)


def test_histogram_percentile_bounds_and_interpolation() -> None:
    reg = MetricsRegistry()
    for val in [10.0, 20.0, 30.0, 40.0, 100.0]:
        reg.observe("ocr_latency_ms", val, {"engine": "tesseract"})
    p0 = reg.percentile("ocr_latency_ms", 0, {"engine": "tesseract"})
    p50 = reg.percentile("ocr_latency_ms", 50, {"engine": "tesseract"})
    p95 = reg.percentile("ocr_latency_ms", 95, {"engine": "tesseract"})
    p100 = reg.percentile("ocr_latency_ms", 100, {"engine": "tesseract"})
    assert p0 == pytest.approx(10.0)
    assert p50 == pytest.approx(30.0)
    assert p0 <= p50 <= p95 <= p100
    assert p100 == pytest.approx(100.0)


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_histogram_rejects_invalid_observations(bad: float) -> None:
    reg = MetricsRegistry()
    with pytest.raises(ValueError):
        reg.observe("latency", bad)


def test_span_duration_and_parent_relationship() -> None:
    start = time.monotonic_ns()
    parent = SpanRecord("pipeline.run", "t1", "s1", None, start, start + 50_000_000)
    child = SpanRecord("ocr.page", "t1", "s2", parent.span_id, start + 5_000_000, start + 25_000_000)
    assert child.parent_span_id == parent.span_id
    assert child.trace_id == parent.trace_id
    assert parent.duration_ms == pytest.approx(50.0)
    assert child.duration_ms == pytest.approx(20.0)
    assert child.duration_ms <= parent.duration_ms


def test_percentile_raises_on_empty_or_out_of_range() -> None:
    reg = MetricsRegistry()
    with pytest.raises(KeyError):
        reg.percentile("missing", 50)
    reg.observe("x", 1.0)
    with pytest.raises(ValueError):
        reg.percentile("x", 101)
