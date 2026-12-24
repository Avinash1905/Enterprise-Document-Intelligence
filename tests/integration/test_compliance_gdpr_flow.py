"""Integration tests for GDPR data-subject erasure, export, and retention holds."""

from __future__ import annotations

import hashlib
import unittest
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone


@dataclass
class StoredDocument:
    """Simulated tenant document participating in compliance workflows."""

    doc_id: str
    tenant_id: str
    subject_id: str
    text: str
    created_at: datetime
    retention_days: int
    legal_hold: bool = False
    erased: bool = False


@dataclass(frozen=True)
class ErasureCertificate:
    """Receipt produced after erasing or tombstone-redacting a subject's data."""

    request_id: str
    subject_id: str
    erased_doc_ids: tuple[str, ...]
    deferred_doc_ids: tuple[str, ...]
    digest: str


@dataclass
class ComplianceStore:
    """In-memory multi-store facade covering documents, chunks, and indexes."""

    documents: dict[str, StoredDocument] = field(default_factory=dict)
    chunks: dict[str, list[str]] = field(default_factory=dict)
    index_terms: dict[str, set[str]] = field(default_factory=dict)

    def ingest(self, doc: StoredDocument) -> None:
        self.documents[doc.doc_id] = doc
        words = [w.strip(".,:;").lower() for w in doc.text.split() if w.strip(".,:;")]
        self.chunks[doc.doc_id] = [doc.text]
        for word in words:
            self.index_terms.setdefault(word, set()).add(doc.doc_id)

    def export_subject_data(self, tenant_id: str, subject_id: str) -> list[dict[str, str]]:
        return [
            {"doc_id": d.doc_id, "text": d.text, "created_at": d.created_at.isoformat()}
            for d in sorted(self.documents.values(), key=lambda x: x.doc_id)
            if d.tenant_id == tenant_id and d.subject_id == subject_id and not d.erased
        ]

    def process_erasure(self, request_id: str, tenant_id: str, subject_id: str) -> ErasureCertificate:
        erased: list[str] = []
        deferred: list[str] = []
        for doc in sorted(self.documents.values(), key=lambda x: x.doc_id):
            if doc.tenant_id != tenant_id or doc.subject_id != subject_id or doc.erased:
                continue
            if doc.legal_hold:
                deferred.append(doc.doc_id)
                continue
            doc.text = "[ERASED]"
            doc.erased = True
            self.chunks.pop(doc.doc_id, None)
            for doc_set in list(self.index_terms.values()):
                doc_set.discard(doc.doc_id)
            self.index_terms = {k: v for k, v in self.index_terms.items() if v}
            erased.append(doc.doc_id)
        raw = f"{request_id}:{subject_id}:{','.join(erased)}:{','.join(deferred)}".encode("utf-8")
        return ErasureCertificate(
            request_id=request_id,
            subject_id=subject_id,
            erased_doc_ids=tuple(erased),
            deferred_doc_ids=tuple(deferred),
            digest=hashlib.sha256(raw).hexdigest(),
        )

    def find_expired(self, now: datetime) -> list[str]:
        expired: list[str] = []
        for doc in sorted(self.documents.values(), key=lambda x: x.doc_id):
            if doc.erased or doc.legal_hold:
                continue
            if doc.created_at + timedelta(days=doc.retention_days) <= now:
                expired.append(doc.doc_id)
        return expired


class TestComplianceGdprFlow(unittest.TestCase):
    """Verify Art. 15 export, Art. 17 erasure, legal hold deferral, and TTL sweeps."""

    def setUp(self) -> None:
        self.now = datetime(2026, 6, 1, tzinfo=timezone.utc)
        self.store = ComplianceStore()
        self.store.ingest(
            StoredDocument(
                doc_id="d1",
                tenant_id="t1",
                subject_id="subj-alice",
                text="Alice signed invoice 4411.",
                created_at=self.now - timedelta(days=400),
                retention_days=365,
            )
        )
        self.store.ingest(
            StoredDocument(
                doc_id="d2",
                tenant_id="t1",
                subject_id="subj-alice",
                text="Alice tax dispute evidence.",
                created_at=self.now - timedelta(days=100),
                retention_days=365,
                legal_hold=True,
            )
        )
        self.store.ingest(
            StoredDocument(
                doc_id="d3",
                tenant_id="t2",
                subject_id="subj-alice",
                text="Separate tenant Alice record.",
                created_at=self.now - timedelta(days=10),
                retention_days=365,
            )
        )

    def test_subject_export_and_erasure_respects_tenant_and_legal_hold(self) -> None:
        exported = self.store.export_subject_data("t1", "subj-alice")
        self.assertEqual([item["doc_id"] for item in exported], ["d1", "d2"])

        cert = self.store.process_erasure("req-99", "t1", "subj-alice")
        self.assertEqual(cert.erased_doc_ids, ("d1",))
        self.assertEqual(cert.deferred_doc_ids, ("d2",))
        self.assertEqual(len(cert.digest), 64)
        self.assertNotIn("d1", self.store.chunks)
        self.assertNotIn("invoice", self.store.index_terms)
        self.assertIn("d2", self.store.chunks)
        self.assertIn("d3", self.store.chunks)
        self.assertEqual(self.store.documents["d1"].text, "[ERASED]")

    def test_retention_expiry_skips_legal_hold(self) -> None:
        expired = self.store.find_expired(self.now)
        self.assertEqual(expired, ["d1"])
        self.store.documents["d2"].created_at = self.now - timedelta(days=500)
        self.assertEqual(self.store.find_expired(self.now), ["d1"])
        self.store.documents["d2"].legal_hold = False
        self.assertEqual(self.store.find_expired(self.now), ["d1", "d2"])


if __name__ == "__main__":
    unittest.main()
