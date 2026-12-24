"""Shared timing and reporting primitives for EDI micro-benchmarks."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class BenchmarkResult:
    """Result captured from executing a repeated benchmark workload."""

    name: str
    iterations: int
    mean_ms: float
    median_ms: float
    min_ms: float
    max_ms: float
    stdev_ms: float
    throughput_per_sec: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "iterations": self.iterations,
            "mean_ms": self.mean_ms,
            "median_ms": self.median_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
            "stdev_ms": self.stdev_ms,
            "throughput_per_sec": self.throughput_per_sec,
            "metadata": self.metadata,
        }


def run_timed_benchmark(
    name: str,
    fn: Callable[[], Any],
    *,
    warmup: int = 1,
    iterations: int = 5,
    units_per_iteration: float = 1.0,
    metadata: dict[str, Any] | None = None,
) -> BenchmarkResult:
    """Run warmup plus measured iterations and compute summary latency stats."""
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    for _ in range(max(0, warmup)):
        fn()

    samples_ms: list[float] = []
    for _ in range(iterations):
        start = time.perf_counter()
        fn()
        samples_ms.append((time.perf_counter() - start) * 1000.0)

    mean_ms = statistics.fmean(samples_ms)
    stdev_ms = statistics.stdev(samples_ms) if len(samples_ms) > 1 else 0.0
    throughput = (units_per_iteration / (mean_ms / 1000.0)) if mean_ms > 0 else 0.0

    return BenchmarkResult(
        name=name,
        iterations=iterations,
        mean_ms=round(mean_ms, 3),
        median_ms=round(statistics.median(samples_ms), 3),
        min_ms=round(min(samples_ms), 3),
        max_ms=round(max(samples_ms), 3),
        stdev_ms=round(stdev_ms, 3),
        throughput_per_sec=round(throughput, 2),
        metadata=dict(metadata or {}),
    )


def compare_benchmark_results(
    baseline: BenchmarkResult,
    candidate: BenchmarkResult,
) -> dict[str, Any]:
    """Compare candidate latency and throughput against a baseline result."""
    latency_ratio = candidate.mean_ms / baseline.mean_ms if baseline.mean_ms > 0 else 1.0
    speedup = baseline.mean_ms / candidate.mean_ms if candidate.mean_ms > 0 else 1.0
    return {
        "name": candidate.name,
        "baseline_mean_ms": baseline.mean_ms,
        "candidate_mean_ms": candidate.mean_ms,
        "latency_ratio": round(latency_ratio, 3),
        "speedup": round(speedup, 3),
        "regressed": latency_ratio > 1.15,
    }


__all__ = [
    "BenchmarkResult",
    "compare_benchmark_results",
    "run_timed_benchmark",
]
