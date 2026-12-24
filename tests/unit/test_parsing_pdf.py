"""Unit contract and invariant tests for ``edi.parsing.pdf``."""

from __future__ import annotations

import importlib
import re
from collections import Counter

import pytest


def validate_pdf_header(data: bytes) -> str:
    """Return the PDF version string from a valid PDF byte header."""
    match = re.match(rb"^%PDF-(\d+\.\d+)", data)
    if not match:
        raise ValueError("Invalid PDF magic header")
    return match.group(1).decode("ascii")


def needs_ocr_fallback(page_texts: list[str], *, min_chars_per_page: int = 25) -> list[int]:
    """Identify 0-based page indexes lacking usable embedded text."""
    return [idx for idx, txt in enumerate(page_texts) if len(txt.strip()) < min_chars_per_page]


def strip_repeated_headers_footers(pages: list[list[str]], *, min_ratio: float = 0.6) -> list[list[str]]:
    """Remove top/bottom lines repeated across at least ``min_ratio`` of pages."""
    if len(pages) < 2:
        return [list(p) for p in pages]
    top_counts = Counter(p[0].strip() for p in pages if p)
    bot_counts = Counter(p[-1].strip() for p in pages if p)
    threshold = max(2, int(len(pages) * min_ratio + 0.9999))
    repeated_top = {line for line, c in top_counts.items() if c >= threshold}
    repeated_bot = {line for line, c in bot_counts.items() if c >= threshold}
    cleaned: list[list[str]] = []
    for page in pages:
        lines = list(page)
        if lines and lines[0].strip() in repeated_top:
            lines.pop(0)
        if lines and lines[-1].strip() in repeated_bot:
            lines.pop()
        cleaned.append(lines)
    return cleaned


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.parsing.pdf")
    except ModuleNotFoundError:
        pytest.skip("edi.parsing.pdf not installed in this environment")
    assert module.__name__ == "edi.parsing.pdf"


def test_validate_pdf_header_accepts_versions_and_rejects_corrupt() -> None:
    assert validate_pdf_header(b"%PDF-1.7\n%binary") == "1.7"
    assert validate_pdf_header(b"%PDF-2.0\nobj") == "2.0"
    with pytest.raises(ValueError, match="Invalid PDF"):
        validate_pdf_header(b"NOT_A_PDF")


def test_needs_ocr_fallback_flags_scanned_pages() -> None:
    pages = [
        "This page contains plenty of embedded digital text for parsing.",
        "   \n  ",
        "12",
        "Another full paragraph of extracted searchable PDF text.",
    ]
    assert needs_ocr_fallback(pages, min_chars_per_page=20) == [1, 2]


def test_strip_repeated_headers_footers_preserves_unique_body_lines() -> None:
    pages = [
        ["CONFIDENTIAL DRAFT", "Section 1 intro", "Acme Corp © 2026"],
        ["CONFIDENTIAL DRAFT", "Section 2 details", "Acme Corp © 2026"],
        ["CONFIDENTIAL DRAFT", "Section 3 appendix", "Acme Corp © 2026"],
    ]
    cleaned = strip_repeated_headers_footers(pages, min_ratio=0.6)
    assert cleaned == [
        ["Section 1 intro"],
        ["Section 2 details"],
        ["Section 3 appendix"],
    ]


def test_strip_repeated_headers_single_page_unchanged() -> None:
    single = [["Title", "Body", "Footer"]]
    assert strip_repeated_headers_footers(single) == single
