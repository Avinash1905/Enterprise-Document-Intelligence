"""OCR accuracy (CER, WER) and throughput benchmark utilities."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable


def levenshtein_distance(seq_a: str | list[str], seq_b: str | list[str]) -> int:
    """Compute edit distance between two character or token sequences."""
    len_a = len(seq_a)
    len_b = len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a
    prev = list(range(len_b + 1))
    for i in range(1, len_a + 1):
        curr = [i] + [0] * len_b
        item_a = seq_a[i - 1]
        for j in range(1, len_b + 1):
            cost = 0 if item_a == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[len_b]


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (CER) between reference and OCR output."""
    ref = " ".join(reference.split())
    hyp = " ".join(hypothesis.split())
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein_distance(ref, hyp) / len(ref)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER) between reference and OCR output."""
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return levenshtein_distance(ref_words, hyp_words) / len(ref_words)


@dataclass(frozen=True)
class OcrSampleResult:
    """Per-page benchmark accuracy and timing result."""

    sample_id: str
    cer: float
    wer: float
    latency_ms: float


@dataclass
class OcrBenchmarkReport:
    """Aggregate OCR benchmark report across evaluated pages."""

    engine_name: str
    page_count: int
    mean_cer: float
    mean_wer: float
    pages_per_second: float
    total_ms: float
    samples: list[OcrSampleResult] = field(default_factory=list)


def benchmark_ocr_engine(
    engine_name: str,
    samples: list[tuple[str, bytes, str]],
    engine_fn: Callable[[bytes], str],
) -> OcrBenchmarkReport:
    """Benchmark an OCR callable on (sample_id, image_bytes, reference_text) tuples."""
    if not samples:
        raise ValueError("samples must not be empty")
    results: list[OcrSampleResult] = []
    total_start = time.perf_counter()

    for sample_id, payload, reference in samples:
        start = time.perf_counter()
        hypothesis = engine_fn(payload)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        cer = character_error_rate(reference, hypothesis)
        wer = word_error_rate(reference, hypothesis)
        results.append(
            OcrSampleResult(
                sample_id=sample_id,
                cer=round(cer, 4),
                wer=round(wer, 4),
                latency_ms=round(elapsed_ms, 3),
            )
        )

    total_ms = (time.perf_counter() - total_start) * 1000.0
    n = len(results)
    pps = (n / (total_ms / 1000.0)) if total_ms > 0 else 0.0
    return OcrBenchmarkReport(
        engine_name=engine_name,
        page_count=n,
        mean_cer=round(sum(r.cer for r in results) / n, 4),
        mean_wer=round(sum(r.wer for r in results) / n, 4),
        pages_per_second=round(pps, 2),
        total_ms=round(total_ms, 3),
        samples=results,
    )
