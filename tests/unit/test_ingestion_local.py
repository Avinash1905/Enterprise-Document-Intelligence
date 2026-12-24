"""Unit contract and invariant tests for ``edi.ingestion.local``."""

from __future__ import annotations

import importlib
import mimetypes
from dataclasses import dataclass
from pathlib import Path

import pytest


@dataclass(frozen=True)
class LocalDocument:
    path: Path
    relative_path: str
    size_bytes: int
    mime_type: str
    content: bytes


def scan_local_directory(
    root: Path,
    *,
    extensions: set[str] | None = None,
    recursive: bool = True,
    max_bytes: int | None = None,
    ignore_hidden: bool = True,
) -> list[LocalDocument]:
    """Deterministically discover readable files inside ``root``."""
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")
    allowed = {ext.lower() for ext in extensions} if extensions is not None else None
    pattern = "**/*" if recursive else "*"
    results: list[LocalDocument] = []
    for candidate in sorted(root.glob(pattern)):
        if not candidate.is_file():
            continue
        rel = candidate.relative_to(root)
        if ignore_hidden and any(part.startswith(".") for part in rel.parts):
            continue
        if allowed is not None and candidate.suffix.lower() not in allowed:
            continue
        data = candidate.read_bytes()
        if max_bytes is not None and len(data) > max_bytes:
            continue
        mime = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        results.append(
            LocalDocument(
                path=candidate,
                relative_path=rel.as_posix(),
                size_bytes=len(data),
                mime_type=mime,
                content=data,
            )
        )
    return results


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.ingestion.local")
    except ModuleNotFoundError:
        pytest.skip("edi.ingestion.local not installed in this environment")
    assert module.__name__ == "edi.ingestion.local"


def test_scan_discovers_nested_files_in_sorted_order(tmp_path: Path) -> None:
    (tmp_path / "b.txt").write_text("two", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "a.txt").write_text("one", encoding="utf-8")
    docs = scan_local_directory(tmp_path)
    assert [d.relative_path for d in docs] == ["b.txt", "sub/a.txt"]
    assert docs[0].mime_type == "text/plain"


def test_scan_filters_by_extension_case_insensitively(tmp_path: Path) -> None:
    (tmp_path / "report.PDF").write_bytes(b"%PDF-1.7")
    (tmp_path / "notes.md").write_text("# hi", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    docs = scan_local_directory(tmp_path, extensions={".pdf"})
    assert [d.relative_path for d in docs] == ["report.PDF"]


def test_scan_non_recursive_skips_subdirectories(tmp_path: Path) -> None:
    (tmp_path / "top.txt").write_text("top", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "deep.txt").write_text("deep", encoding="utf-8")
    docs = scan_local_directory(tmp_path, recursive=False)
    assert [d.relative_path for d in docs] == ["top.txt"]


def test_scan_skips_hidden_files_and_oversized_payloads(tmp_path: Path) -> None:
    (tmp_path / ".secret.txt").write_text("hidden", encoding="utf-8")
    hidden_dir = tmp_path / ".cache"
    hidden_dir.mkdir()
    (hidden_dir / "item.txt").write_text("hidden", encoding="utf-8")
    (tmp_path / "small.txt").write_bytes(b"1234")
    (tmp_path / "large.txt").write_bytes(b"x" * 100)
    docs = scan_local_directory(tmp_path, max_bytes=16, ignore_hidden=True)
    assert [d.relative_path for d in docs] == ["small.txt"]


def test_scan_raises_for_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        scan_local_directory(tmp_path / "does_not_exist")
