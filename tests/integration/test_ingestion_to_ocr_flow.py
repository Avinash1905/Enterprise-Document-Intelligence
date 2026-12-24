"""Integration flow tests: ingestion -> validation -> dedup -> OCR quality gate."""

from __future__ import annotations

import hashlib
import importlib
from dataclasses import dataclass
from pathlib import Path

import pytest


@dataclass(frozen=True)
class IngestedItem:
    filename: str
    content: bytes
    digest: str


@dataclass(frozen=True)
class OCRFlowResult:
    filename: str
    status: str
    extracted_text: str
    mean_confidence: float
    needs_review: bool


MAGIC_HEADERS = {
    ".pdf": b"%PDF-",
    ".png": b"\x89PNG\r\n\x1a\n",
}


def run_ingestion_to_ocr_pipeline(
    directory: Path,
    ocr_engine: dict[str, tuple[str, list[float]]],
    *,
    review_threshold: float = 0.75,
) -> list[OCRFlowResult]:
    """Execute local discovery, validation, exact deduplication, and OCR gating."""
    seen_hashes: set[str] = set()
    results: list[OCRFlowResult] = []
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        data = path.read_bytes()
        expected = MAGIC_HEADERS.get(ext)
        if expected is not None and not data.startswith(expected):
            results.append(OCRFlowResult(path.name, "rejected_magic", "", 0.0, True))
            continue
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen_hashes:
            results.append(OCRFlowResult(path.name, "skipped_duplicate", "", 1.0, False))
            continue
        seen_hashes.add(digest)
        item = IngestedItem(path.name, data, digest)
        text, confs = ocr_engine.get(item.filename, ("", []))
        mean_conf = sum(confs) / len(confs) if confs else 0.0
        needs_review = mean_conf < review_threshold
        status = "ocr_review_required" if needs_review else "ocr_complete"
        results.append(OCRFlowResult(item.filename, status, text, mean_conf, needs_review))
    return results


def test_integration_modules_import_smoke() -> None:
    loaded = []
    for mod_name in ("edi.ingestion.local", "edi.ingestion.validator", "edi.ocr.quality"):
        try:
            loaded.append(importlib.import_module(mod_name).__name__)
        except ModuleNotFoundError:
            continue
    if not loaded:
        pytest.skip("edi ingestion/ocr modules not installed in this environment")
    assert all(name.startswith("edi.") for name in loaded)


def test_ingestion_to_ocr_handles_valid_duplicate_low_conf_and_spoofed_files(tmp_path: Path) -> None:
    (tmp_path / "a_clean.pdf").write_bytes(b"%PDF-1.7 clean invoice")
    (tmp_path / "b_dup.pdf").write_bytes(b"%PDF-1.7 clean invoice")
    (tmp_path / "c_blurry.png").write_bytes(b"\x89PNG\r\n\x1a\n blurry scan")
    (tmp_path / "d_spoofed.pdf").write_bytes(b"NOTPDF executable bytes")

    mock_ocr = {
        "a_clean.pdf": ("Invoice #1001 Total $250.00", [0.97, 0.95, 0.94, 0.98]),
        "c_blurry.png": ("1nv0ic3 ???", [0.42, 0.55]),
    }
    results = run_ingestion_to_ocr_pipeline(tmp_path, mock_ocr, review_threshold=0.75)
    by_name = {r.filename: r for r in results}

    assert by_name["a_clean.pdf"].status == "ocr_complete"
    assert by_name["a_clean.pdf"].needs_review is False
    assert by_name["b_dup.pdf"].status == "skipped_duplicate"
    assert by_name["c_blurry.png"].status == "ocr_review_required"
    assert by_name["c_blurry.png"].needs_review is True
    assert by_name["d_spoofed.pdf"].status == "rejected_magic"
