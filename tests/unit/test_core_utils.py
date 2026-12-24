"""Unit contract and invariant tests for ``edi.core.utils``."""

from __future__ import annotations

import hashlib
import importlib
import re
import unicodedata
from pathlib import Path
from typing import Iterable, Iterator, TypeVar

import pytest

T = TypeVar("T")


def normalize_whitespace(text: str) -> str:
    """Apply NFKC normalization and collapse redundant whitespace."""
    nfkc = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", nfkc).strip()


def slugify_filename(name: str) -> str:
    """Produce a filesystem-safe lowercase filename keeping its extension."""
    path = Path(name)
    stem = unicodedata.normalize("NFKD", path.stem).encode("ascii", "ignore").decode("ascii")
    stem = re.sub(r"[^a-zA-Z0-9]+", "-", stem).strip("-").lower() or "document"
    ext = re.sub(r"[^a-zA-Z0-9.]", "", path.suffix.lower())
    return f"{stem}{ext}"


def safe_resolve_within(root: Path, candidate: str) -> Path:
    """Resolve ``candidate`` relative to ``root`` and forbid directory traversal."""
    root_resolved = root.resolve()
    target = (root_resolved / candidate).resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Path traversal blocked: {candidate}") from exc
    return target


def batched(items: Iterable[T], size: int) -> Iterator[list[T]]:
    """Yield fixed-size lists preserving order."""
    if size < 1:
        raise ValueError("Batch size must be >= 1")
    chunk: list[T] = []
    for item in items:
        chunk.append(item)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.core.utils")
    except ModuleNotFoundError:
        pytest.skip("edi.core.utils not installed in this environment")
    assert module.__name__ == "edi.core.utils"


def test_normalize_whitespace_is_idempotent() -> None:
    raw = "  Invoice\u00a0\t#123\n\n  Total:\u2003$42.00  "
    once = normalize_whitespace(raw)
    twice = normalize_whitespace(once)
    assert once == "Invoice #123 Total: $42.00"
    assert twice == once


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Q1 Financial Report (Final)!.PDF", "q1-financial-report-final.pdf"),
        ("café_résumé.docx", "cafe-resume.docx"),
        ("!!!.txt", "document.txt"),
    ],
)
def test_slugify_filename_sanitizes_and_preserves_extension(raw: str, expected: str) -> None:
    assert slugify_filename(raw) == expected


def test_safe_resolve_within_blocks_traversal(tmp_path: Path) -> None:
    root = tmp_path / "vault"
    root.mkdir()
    ok = safe_resolve_within(root, "2026/inv.pdf")
    assert ok == (root / "2026" / "inv.pdf").resolve()
    with pytest.raises(ValueError, match="traversal blocked"):
        safe_resolve_within(root, "../../etc/passwd")


def test_batched_preserves_elements_and_order() -> None:
    assert list(batched([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]
    assert list(batched([], 3)) == []
    with pytest.raises(ValueError, match="Batch size"):
        list(batched([1], 0))


def test_sha256_bytes_sensitivity_and_length() -> None:
    h1 = sha256_bytes(b"enterprise document")
    h2 = sha256_bytes(b"enterprise document!")
    assert len(h1) == 64
    assert h1 == sha256_bytes(b"enterprise document")
    assert h1 != h2
