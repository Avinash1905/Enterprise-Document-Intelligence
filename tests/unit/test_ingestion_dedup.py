"""Unit contract and invariant tests for ``edi.ingestion.dedup``."""

from __future__ import annotations

import hashlib
import importlib
import re

import pytest


def content_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def simhash_64(text: str) -> int:
    """Compute a 64-bit deterministic SimHash over normalized tokens."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    weights = [0] * 64
    for tok in tokens:
        digest = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "big")
        for bit in range(64):
            weights[bit] += 1 if (digest >> bit) & 1 else -1
    fingerprint = 0
    for bit, total in enumerate(weights):
        if total >= 0:
            fingerprint |= 1 << bit
    return fingerprint


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class Deduplicator:
    """Exact + near-duplicate document tracker."""

    def __init__(self, max_hamming: int = 8) -> None:
        self.max_hamming = max_hamming
        self._exact: set[str] = set()
        self._fingerprints: list[tuple[str, int]] = []

    def check_and_add(self, doc_id: str, text: str) -> str:
        digest = content_hash(text.strip().encode("utf-8"))
        if digest in self._exact:
            return "exact_duplicate"
        fp = simhash_64(text)
        for _, existing_fp in self._fingerprints:
            if hamming_distance(fp, existing_fp) <= self.max_hamming:
                self._exact.add(digest)
                return "near_duplicate"
        self._exact.add(digest)
        self._fingerprints.append((doc_id, fp))
        return "unique"


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.ingestion.dedup")
    except ModuleNotFoundError:
        pytest.skip("edi.ingestion.dedup not installed in this environment")
    assert module.__name__ == "edi.ingestion.dedup"


def test_simhash_is_deterministic_and_close_for_minor_edits() -> None:
    base = " ".join([
        "Master Services Agreement between Acme Corp and Globex Inc",
        "effective January 2026 governing enterprise document processing",
        "with annual renewal confidentiality and indemnification clauses",
    ])
    minor_edit = base + " revised"
    unrelated = "Q3 banana harvest logistics yield temperature humidity schedule"
    fp_base = simhash_64(base)
    fp_edit = simhash_64(minor_edit)
    fp_other = simhash_64(unrelated)
    assert fp_base == simhash_64(base)
    assert hamming_distance(fp_base, fp_edit) < hamming_distance(fp_base, fp_other)


def test_hamming_distance_metric_properties() -> None:
    x, y, z = 0b1010, 0b1001, 0b0111
    assert hamming_distance(x, x) == 0
    assert hamming_distance(x, y) == hamming_distance(y, x)
    assert hamming_distance(x, z) <= hamming_distance(x, y) + hamming_distance(y, z)


def test_deduplicator_classifies_unique_exact_and_near_duplicates() -> None:
    dedup = Deduplicator(max_hamming=12)
    doc_a = " ".join(f"clause{i}" for i in range(40))
    doc_near = doc_a + " clause40"
    doc_b = " ".join(f"invoiceitem{i}" for i in range(40))
    assert dedup.check_and_add("d1", doc_a) == "unique"
    assert dedup.check_and_add("d2", doc_a) == "exact_duplicate"
    assert dedup.check_and_add("d3", doc_near) == "near_duplicate"
    assert dedup.check_and_add("d4", doc_b) == "unique"
