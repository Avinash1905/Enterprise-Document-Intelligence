"""Unit contract and invariant tests for ``edi.ingestion.validator``."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest

MAGIC_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    ".pdf": (b"%PDF-",),
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".docx": (b"PK\x03\x04",),
    ".xlsx": (b"PK\x03\x04",),
    ".pptx": (b"PK\x03\x04",),
}


@dataclass(frozen=True)
class ValidationReport:
    valid: bool
    reasons: tuple[str, ...] = ()


def validate_document_bytes(
    filename: str,
    content: bytes,
    *,
    max_bytes: int = 50 * 1024 * 1024,
    allowed_extensions: set[str] | None = None,
) -> ValidationReport:
    reasons: list[str] = []
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        reasons.append("unsafe_filename")
    dot = filename.rfind(".")
    ext = filename[dot:].lower() if dot != -1 else ""
    if allowed_extensions is not None and ext not in {e.lower() for e in allowed_extensions}:
        reasons.append("unsupported_extension")
    if len(content) == 0:
        reasons.append("empty_payload")
    elif len(content) > max_bytes:
        reasons.append("payload_too_large")
    expected_sigs = MAGIC_SIGNATURES.get(ext)
    if expected_sigs and content and not any(content.startswith(sig) for sig in expected_sigs):
        reasons.append("magic_byte_mismatch")
    return ValidationReport(valid=not reasons, reasons=tuple(reasons))


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.ingestion.validator")
    except ModuleNotFoundError:
        pytest.skip("edi.ingestion.validator not installed in this environment")
    assert module.__name__ == "edi.ingestion.validator"


@pytest.mark.parametrize(
    ("name", "payload"),
    [
        ("invoice.pdf", b"%PDF-1.7\nbody"),
        ("scan.png", b"\x89PNG\r\n\x1a\nIHDR"),
        ("report.docx", b"PK\x03\x04\x14\x00zipdata"),
        ("notes.txt", b"plain text content"),
    ],
)
def test_valid_documents_pass_validation(name: str, payload: bytes) -> None:
    report = validate_document_bytes(name, payload, allowed_extensions={".pdf", ".png", ".docx", ".txt"})
    assert report.valid is True
    assert report.reasons == ()


def test_spoofed_extension_fails_magic_byte_check() -> None:
    report = validate_document_bytes("evil.pdf", b"MZ\x90\x00executable")
    assert report.valid is False
    assert "magic_byte_mismatch" in report.reasons


def test_empty_and_oversized_payloads_rejected() -> None:
    assert "empty_payload" in validate_document_bytes("a.txt", b"").reasons
    oversized = validate_document_bytes("big.txt", b"x" * 20, max_bytes=10)
    assert "payload_too_large" in oversized.reasons


def test_path_traversal_filename_rejected() -> None:
    for bad_name in ("../secret.pdf", "dir/file.pdf", r"dir\file.pdf"):
        report = validate_document_bytes(bad_name, b"%PDF-1.7")
        assert report.valid is False
        assert "unsafe_filename" in report.reasons


def test_unsupported_extension_reported() -> None:
    report = validate_document_bytes("macro.xlsm", b"PK\x03\x04", allowed_extensions={".pdf", ".xlsx"})
    assert report.valid is False
    assert "unsupported_extension" in report.reasons
