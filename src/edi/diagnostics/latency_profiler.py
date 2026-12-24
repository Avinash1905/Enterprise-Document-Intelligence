"""Lightweight context-managed latency profiler with percentile aggregation."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True)
class StageLatencyStats:
    """Summary timing statistics for a named pipeline stage."""

    stage: str
    count: int
    min_ms: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    total_ms: float


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile in [0, 100] from a sample list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (max(0.0, min(100.0, pct)) / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] + (ordered[high] - ordered[low]) * weight


class LatencyProfiler:
    """Records per-stage elapsed durations and computes bottleneck rankings."""

    def __init__(self) -> None:
        self._samples: dict[str, list[float]] = defaultdict(list)

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.record(stage, elapsed_ms)

    def record(self, stage: str, duration_ms: float) -> None:
        if duration_ms < 0:
            raise ValueError("duration_ms must be non-negative")
        self._samples[stage].append(float(duration_ms))

    def stats(self, stage: str) -> StageLatencyStats:
        values = self._samples.get(stage)
        if not values:
            raise KeyError(f"no samples recorded for stage '{stage}'")
        total = sum(values)
        return StageLatencyStats(
            stage=stage,
            count=len(values),
            min_ms=round(min(values), 3),
            mean_ms=round(total / len(values), 3),
            p50_ms=round(percentile(values, 50.0), 3),
            p95_ms=round(percentile(values, 95.0), 3),
            p99_ms=round(percentile(values, 99.0), 3),
            max_ms=round(max(values), 3),
            total_ms=round(total, 3),
        )

    def summary(self) -> list[StageLatencyStats]:
        results = [self.stats(stage) for stage in sorted(self._samples)]
        results.sort(key=lambda item: (-item.total_ms, item.stage))
        return results

    def reset(self) -> None:
        self._samples.clear()

    def format_table(self) -> str:
        """Render a compact monospace summary table ordered by total duration."""
        header = f"{'Stage':<24} {'Count':>6} {'Mean(ms)':>10} {'P95(ms)':>10} {'Max(ms)':>10} {'Total(ms)':>11}"
        lines = [header, "-" * len(header)]
        for row in self.summary():
            lines.append(
                f"{row.stage:<24} {row.count:>6d} {row.mean_ms:>10.2f} "
                f"{row.p95_ms:>10.2f} {row.max_ms:>10.2f} {row.total_ms:>11.2f}"
            )
        return "\n".join(lines)
