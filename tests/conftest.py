"""Shared pytest fixtures for Enterprise Document Intelligence (EDI) test suites."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest


@dataclass
class FakeClock:
    """Controllable monotonic clock for deterministic TTL and backoff tests."""

    now: float = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("Cannot move FakeClock backwards")
        self.now += seconds
        return self.now


@dataclass(frozen=True)
class SampleDocument:
    """Lightweight test document descriptor mirroring core EDI metadata."""

    doc_id: str
    tenant_id: str
    filename: str
    content: bytes
    classification: str = "internal"
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.content).hexdigest()


@pytest.fixture()
def fake_clock() -> FakeClock:
    return FakeClock()


@pytest.fixture()
def tenant_id() -> str:
    return "tenant-acme-001"


@pytest.fixture()
def sample_invoice_text() -> str:
    return (
        "INVOICE #INV-2026-0412\n"
        "Vendor: Northwind Logistics LLC\n"
        "Bill To: Acme Corp, 100 Market Street, Suite 400\n"
        "Contact: billing@acme.example | +1-415-555-0199\n"
        "Issue Date: 2026-03-01\n"
        "Due Date: 2026-03-31\n"
        "Line Items:\n"
        "  1. Freight Handling   Qty 2   Unit $450.00   Total $900.00\n"
        "  2. Customs Clearance  Qty 1   Unit $150.00   Total $150.00\n"
        "Subtotal: $1,050.00\n"
        "Tax (8%): $84.00\n"
        "Total Due: $1,134.00\n"
    )


@pytest.fixture()
def sample_contract_text() -> str:
    return (
        "MASTER SERVICES AGREEMENT\n"
        "1. Term. This Agreement commences on January 1, 2026 for a twelve (12) month term.\n"
        "2. Confidentiality. Receiving Party shall protect Confidential Information for five (5) years.\n"
        "3. Termination. Either party may terminate for convenience upon thirty (30) days written notice.\n"
        "4. Liability Cap. Total liability shall not exceed fees paid in the prior twelve (12) months.\n"
        "5. Governing Law. This Agreement is governed by the laws of the State of Delaware.\n"
    )


@pytest.fixture()
def sample_document(tenant_id: str, sample_invoice_text: str) -> SampleDocument:
    return SampleDocument(
        doc_id="doc-inv-0412",
        tenant_id=tenant_id,
        filename="inv_2026_0412.txt",
        content=sample_invoice_text.encode("utf-8"),
        classification="confidential",
        tags=("invoice", "finance", "q1"),
        metadata={"currency": "USD", "pages": 1},
    )


@pytest.fixture()
def sample_corpus_dir(
    tmp_path: Path,
    sample_invoice_text: str,
    sample_contract_text: str,
) -> Path:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "invoice_001.txt").write_text(sample_invoice_text, encoding="utf-8")
    (corpus / "msa_2026.txt").write_text(sample_contract_text, encoding="utf-8")
    (corpus / "policy.md").write_text(
        "# Security Policy\n\nAll files at rest are encrypted using AES-256-GCM.\n",
        encoding="utf-8",
    )
    return corpus
