"""Retention policy engine, legal hold overrides, GDPR subject export, and erasure workflows."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Mapping, Sequence

from .audit import AuditLogger


@dataclass(frozen=True)
class RetentionPolicy:
    """Defines how long documents of a given class must be retained before disposal."""

    policy_id: str
    document_class: str
    retention_days: int
    action_on_expiry: str = "delete"  # delete | archive | anonymize
    min_retention_days: int = 0

    def expiry_for(self, created_at: datetime) -> datetime:
        ts = created_at if created_at.tzinfo else created_at.replace(tzinfo=timezone.utc)
        days = max(self.min_retention_days, self.retention_days)
        return ts + timedelta(days=days)


@dataclass(frozen=True)
class LegalHold:
    """Suspends deletion and anonymization across specified documents or tenants."""

    hold_id: str
    tenant_id: str
    reason: str
    placed_by: str
    placed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    document_ids: frozenset[str] = frozenset()
    active: bool = True

    def covers(self, tenant_id: str, document_id: str) -> bool:
        if not self.active or self.tenant_id != tenant_id:
            return False
        if not self.document_ids:
            return True  # Tenant-wide hold
        return document_id in self.document_ids


@dataclass
class ComplianceRecord:
    """Tracked compliance metadata for an ingested document."""

    document_id: str
    tenant_id: str
    document_class: str
    subject_ids: frozenset[str]
    created_at: datetime
    metadata: dict[str, object] = field(default_factory=dict)
    deleted: bool = False
    anonymized: bool = False


@dataclass(frozen=True)
class DeletionEvaluation:
    """Decision on whether a document can be purged under retention and legal hold rules."""

    document_id: str
    eligible: bool
    action: str
    expires_at: datetime | None
    blocking_hold_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class GDPRSubjectExport:
    """Portable DSAR (Data Subject Access Request) export bundle with integrity digest."""

    subject_id: str
    tenant_id: str
    generated_at: str
    documents: tuple[dict[str, object], ...]
    audit_events: tuple[dict[str, object], ...]
    digest_sha256: str


class ComplianceManager:
    """Coordinates retention policies, legal holds, GDPR export, and erasure requests."""

    def __init__(self, audit_logger: AuditLogger | None = None) -> None:
        self.audit = audit_logger or AuditLogger()
        self._policies: dict[str, RetentionPolicy] = {}
        self._holds: dict[str, LegalHold] = {}
        self._records: dict[str, ComplianceRecord] = {}

    def register_policy(self, policy: RetentionPolicy) -> None:
        self._policies[policy.document_class] = policy

    def register_document(self, record: ComplianceRecord) -> None:
        self._records[record.document_id] = record

    def place_hold(self, hold: LegalHold) -> None:
        self._holds[hold.hold_id] = hold
        self.audit.log(
            tenant_id=hold.tenant_id,
            actor_id=hold.placed_by,
            action="compliance.legal_hold.placed",
            resource_id=hold.hold_id,
            outcome="success",
            metadata={"reason": hold.reason, "document_count": len(hold.document_ids)},
        )

    def release_hold(self, hold_id: str, *, released_by: str) -> bool:
        hold = self._holds.get(hold_id)
        if hold is None or not hold.active:
            return False
        self._holds[hold_id] = LegalHold(
            hold_id=hold.hold_id,
            tenant_id=hold.tenant_id,
            reason=hold.reason,
            placed_by=hold.placed_by,
            placed_at=hold.placed_at,
            document_ids=hold.document_ids,
            active=False,
        )
        self.audit.log(
            tenant_id=hold.tenant_id,
            actor_id=released_by,
            action="compliance.legal_hold.released",
            resource_id=hold_id,
            outcome="success",
        )
        return True

    def active_holds_for(self, tenant_id: str, document_id: str) -> list[LegalHold]:
        return [h for h in self._holds.values() if h.covers(tenant_id, document_id)]

    def evaluate_retention(
        self,
        document_id: str,
        *,
        now: datetime | None = None,
    ) -> DeletionEvaluation:
        ref = now or datetime.now(timezone.utc)
        rec = self._records.get(document_id)
        if rec is None:
            return DeletionEvaluation(document_id, False, "none", None, (), "Unknown document")
        if rec.deleted:
            return DeletionEvaluation(document_id, False, "none", None, (), "Already deleted")

        blocking = tuple(h.hold_id for h in self.active_holds_for(rec.tenant_id, rec.document_id))
        if blocking:
            return DeletionEvaluation(
                document_id,
                False,
                "hold",
                None,
                blocking,
                f"Blocked by active legal hold(s): {', '.join(blocking)}",
            )

        policy = self._policies.get(rec.document_class)
        if policy is None:
            return DeletionEvaluation(
                document_id,
                False,
                "retain",
                None,
                (),
                f"No retention policy configured for class '{rec.document_class}'",
            )

        expiry = policy.expiry_for(rec.created_at)
        if ref < expiry:
            return DeletionEvaluation(
                document_id,
                False,
                "retain",
                expiry,
                (),
                f"Within retention window until {expiry.isoformat()}",
            )

        return DeletionEvaluation(
            document_id,
            True,
            policy.action_on_expiry,
            expiry,
            (),
            f"Retention period expired on {expiry.isoformat()}",
        )

    def find_purge_candidates(
        self,
        *,
        tenant_id: str | None = None,
        now: datetime | None = None,
    ) -> list[DeletionEvaluation]:
        candidates: list[DeletionEvaluation] = []
        for doc_id, rec in self._records.items():
            if tenant_id is not None and rec.tenant_id != tenant_id:
                continue
            ev = self.evaluate_retention(doc_id, now=now)
            if ev.eligible:
                candidates.append(ev)
        return candidates

    def export_subject_data(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        requested_by: str,
        now: datetime | None = None,
    ) -> GDPRSubjectExport:
        """Build a portable GDPR DSAR export for all records linked to ``subject_id``."""
        ts = (now or datetime.now(timezone.utc)).isoformat()
        docs = [
            {
                "document_id": r.document_id,
                "document_class": r.document_class,
                "created_at": r.created_at.isoformat(),
                "deleted": r.deleted,
                "anonymized": r.anonymized,
                "metadata": dict(r.metadata),
            }
            for r in self._records.values()
            if r.tenant_id == tenant_id and subject_id in r.subject_ids
        ]
        events = [
            e.to_dict()
            for e in self.audit.query(tenant_id=tenant_id, actor_id=subject_id, limit=1000)
        ]
        body = json.dumps(
            {"subject_id": subject_id, "tenant_id": tenant_id, "documents": docs, "audit_events": events},
            sort_keys=True,
            default=str,
        )
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        self.audit.log(
            tenant_id=tenant_id,
            actor_id=requested_by,
            action="compliance.gdpr.export",
            resource_id=subject_id,
            outcome="success",
            metadata={"document_count": len(docs), "digest_sha256": digest},
        )
        return GDPRSubjectExport(
            subject_id=subject_id,
            tenant_id=tenant_id,
            generated_at=ts,
            documents=tuple(docs),
            audit_events=tuple(events),
            digest_sha256=digest,
        )

    def erase_subject(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        requested_by: str,
    ) -> dict[str, list[str]]:
        """Process a GDPR right-to-erasure request while honoring active legal holds."""
        erased: list[str] = []
        blocked_by_hold: list[str] = []
        anon_token = "anon_" + hashlib.sha256(subject_id.encode("utf-8")).hexdigest()[:12]

        for rec in self._records.values():
            if rec.tenant_id != tenant_id or subject_id not in rec.subject_ids:
                continue
            if self.active_holds_for(tenant_id, rec.document_id):
                blocked_by_hold.append(rec.document_id)
                continue
            rec.subject_ids = frozenset(
                anon_token if sid == subject_id else sid for sid in rec.subject_ids
            )
            rec.metadata = {k: "[ERASED]" for k in rec.metadata}
            rec.anonymized = True
            erased.append(rec.document_id)

        self.audit.log(
            tenant_id=tenant_id,
            actor_id=requested_by,
            action="compliance.gdpr.erasure",
            resource_id=subject_id,
            outcome="success" if not blocked_by_hold else "partial",
            metadata={"erased": erased, "blocked_by_hold": blocked_by_hold},
        )
        return {"erased": erased, "blocked_by_hold": blocked_by_hold}
