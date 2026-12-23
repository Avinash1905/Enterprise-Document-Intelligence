"""Unit tests for ingestion connectors, file validation, and deduplication."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest


ALLOWED_EXTENSIONS = frozenset({".pdf", ".docx", ".xlsx", ".csv", ".txt", ".md", ".png", ".jpg"})
MAX_BYTES = 50 * 1024 * 1024


def validate_upload(filename: str, size_bytes: int) -> tuple[bool, str | None]:
    if ".." in filename or filename.startswith(("/", "\\")):
        return False, "path_traversal_detected"
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return False, f"unsupported_extension:{suffix}"
    if size_bytes <= 0:
        return False, "empty_file"
    if size_bytes > MAX_BYTES:
        return False, "file_too_large"
    return True, None


def sanitize_filename(name: str) -> str:
    base = Path(name.replace("\\", "/")).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._") or "document"


def simhash64(text: str) -> int:
    weights = [0] * 64
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        digest = int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big")
        for bit in range(64):
            weights[bit] += 1 if (digest >> bit) & 1 else -1
    fingerprint = 0
    for bit, weight in enumerate(weights):
        if weight >= 0:
            fingerprint |= 1 << bit
    return fingerprint


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class ExactDedupIndex:
    def __init__(self) -> None:
        self._seen: dict[tuple[str, str], str] = {}

    def register(self, tenant_id: str, content: bytes, doc_id: str) -> str | None:
        digest = hashlib.sha256(content).hexdigest()
        key = (tenant_id, digest)
        if key in self._seen:
            return self._seen[key]
        self._seen[key] = doc_id
        return None


def scan_local_connector(root: Path, allowed: frozenset[str] = ALLOWED_EXTENSIONS) -> list[Path]:
    return sorted(
        path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in allowed
    )


@pytest.mark.parametrize(
    ("filename", "size", "expected_ok", "expected_err"),
    [
        ("report_q1.pdf", 1024, True, None),
        ("notes.md", 12, True, None),
        ("../etc/passwd", 100, False, "path_traversal_detected"),
        ("malware.exe", 512, False, "unsupported_extension:.exe"),
        ("empty.txt", 0, False, "empty_file"),
        ("huge.pdf", MAX_BYTES + 1, False, "file_too_large"),
    ],
)
def test_validate_upload_rules(
    filename: str, size: int, expected_ok: bool, expected_err: str | None
) -> None:
    ok, err = validate_upload(filename, size)
    assert ok is expected_ok
    assert err == expected_err


def test_sanitize_filename_removes_unsafe_chars() -> None:
    assert sanitize_filename("..\\dir\\My Report (Final)!.pdf") == "My_Report__Final__.pdf"
    assert sanitize_filename("...") == "document"


def test_local_connector_discovers_allowed_files(sample_corpus_dir: Path) -> None:
    (sample_corpus_dir / "ignored.bin").write_bytes(b"\x00\x01")
    discovered = scan_local_connector(sample_corpus_dir)
    names = [p.name for p in discovered]
    assert names == ["invoice_001.txt", "msa_2026.txt", "policy.md"]


def test_exact_dedup_is_tenant_scoped() -> None:
    dedup = ExactDedupIndex()
    payload = b"Confidential merger memo v1"
    assert dedup.register("tenant-a", payload, "doc-1") is None
    assert dedup.register("tenant-a", payload, "doc-2") == "doc-1"
    assert dedup.register("tenant-b", payload, "doc-3") is None


def test_simhash_detects_near_duplicate_documents() -> None:
    doc_a = (
        "Enterprise security policy requires AES-256 encryption at rest and TLS 1.3 in transit "
        "for all customer documents processed by the ingestion cluster."
    )
    doc_b = (
        "Enterprise security policy requires AES-256 encryption at rest and TLS 1.3 in transit "
        "for all customer documents processed by the ingestion service."
    )
    doc_c = "Quarterly lunch catering menu features pasta, salad, sparkling water, and fruit."
    fp_a = simhash64(doc_a)
    fp_b = simhash64(doc_b)
    fp_c = simhash64(doc_c)
    assert hamming_distance(fp_a, fp_b) < hamming_distance(fp_a, fp_c)
    assert hamming_distance(fp_a, fp_b) <= 10
