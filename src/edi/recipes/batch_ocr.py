"""Batch OCR processing recipe with retries, quality gating, and checkpoints."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable


@dataclass(frozen=True)
class OcrPageInput:
    """Single rendered page submitted to the batch OCR pipeline."""

    doc_id: str
    page_number: int
    payload: bytes
    dpi: int = 300

    @property
    def page_key(self) -> str:
        return f"{self.doc_id}:p{self.page_number:04d}"

    @property
    def checksum(self) -> str:
        return hashlib.sha256(self.payload).hexdigest()[:16]


@dataclass(frozen=True)
class OcrPageOutput:
    """OCR result for a single page including confidence and retry metadata."""

    page_key: str
    text: str
    confidence: float
    attempts: int
    latency_ms: float
    low_confidence: bool
    status: str  # "ok" | "skipped_checkpoint" | "failed"
    error: str | None = None


@dataclass
class BatchOcrSummary:
    """Aggregated summary for a completed OCR batch run."""

    total_pages: int
    succeeded: int
    skipped_from_checkpoint: int
    failed: int
    low_confidence_pages: int
    avg_confidence: float
    avg_latency_ms: float
    results: list[OcrPageOutput] = field(default_factory=list)


@dataclass
class BatchOcrConfig:
    """Runtime knobs for batch OCR execution."""

    max_retries: int = 2
    min_confidence: float = 0.72
    backoff_seconds: float = 0.0
    batch_size: int = 16


def iter_batches(items: list[OcrPageInput], batch_size: int) -> Iterable[list[OcrPageInput]]:
    """Yield fixed-size page batches."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def default_ocr_engine(page: OcrPageInput) -> tuple[str, float]:
    """Deterministic UTF-8 text extractor serving as the default local OCR engine."""
    text = page.payload.decode("utf-8", errors="replace").strip()
    if not text:
        return "", 0.0
    printable_ratio = sum(1 for ch in text if ch.isprintable()) / max(len(text), 1)
    dpi_factor = min(1.0, page.dpi / 300.0)
    confidence = round(max(0.1, min(0.99, printable_ratio * (0.75 + 0.24 * dpi_factor))), 4)
    return text, confidence


def run_batch_ocr(
    pages: Iterable[OcrPageInput],
    *,
    engine: Callable[[OcrPageInput], tuple[str, float]] = default_ocr_engine,
    config: BatchOcrConfig | None = None,
    completed_keys: set[str] | None = None,
) -> BatchOcrSummary:
    """Process page batches with retry handling and checkpoint skipping."""
    cfg = config or BatchOcrConfig()
    checkpoint = completed_keys if completed_keys is not None else set()
    page_list = list(pages)
    results: list[OcrPageOutput] = []

    succeeded = 0
    skipped = 0
    failed = 0
    low_conf = 0
    conf_sum = 0.0
    lat_sum = 0.0

    for batch in iter_batches(page_list, cfg.batch_size):
        for page in batch:
            if page.page_key in checkpoint:
                skipped += 1
                results.append(
                    OcrPageOutput(
                        page_key=page.page_key,
                        text="",
                        confidence=1.0,
                        attempts=0,
                        latency_ms=0.0,
                        low_confidence=False,
                        status="skipped_checkpoint",
                    )
                )
                continue

            start = time.perf_counter()
            last_error: str | None = None
            text = ""
            confidence = 0.0
            attempts = 0
            for attempt in range(1, cfg.max_retries + 2):
                attempts = attempt
                try:
                    text, confidence = engine(page)
                    last_error = None
                    break
                except Exception as exc:  # noqa: BLE001
                    last_error = str(exc)
                    if cfg.backoff_seconds > 0 and attempt <= cfg.max_retries:
                        time.sleep(cfg.backoff_seconds * attempt)

            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
            lat_sum += elapsed_ms
            if last_error is not None:
                failed += 1
                results.append(
                    OcrPageOutput(
                        page_key=page.page_key,
                        text="",
                        confidence=0.0,
                        attempts=attempts,
                        latency_ms=elapsed_ms,
                        low_confidence=True,
                        status="failed",
                        error=last_error,
                    )
                )
                continue

            is_low = confidence < cfg.min_confidence
            if is_low:
                low_conf += 1
            succeeded += 1
            conf_sum += confidence
            checkpoint.add(page.page_key)
            results.append(
                OcrPageOutput(
                    page_key=page.page_key,
                    text=text,
                    confidence=confidence,
                    attempts=attempts,
                    latency_ms=elapsed_ms,
                    low_confidence=is_low,
                    status="ok",
                )
            )

    avg_conf = round(conf_sum / succeeded, 4) if succeeded else 0.0
    processed_count = succeeded + failed
    avg_lat = round(lat_sum / processed_count, 3) if processed_count else 0.0
    return BatchOcrSummary(
        total_pages=len(page_list),
        succeeded=succeeded,
        skipped_from_checkpoint=skipped,
        failed=failed,
        low_confidence_pages=low_conf,
        avg_confidence=avg_conf,
        avg_latency_ms=avg_lat,
        results=results,
    )
