"""Integration tests for security audit logging, hash chaining, and RBAC enforcement."""

from __future__ import annotations

import hashlib
import json
import unittest
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class AuditRecord:
    """Immutable audit log entry linked via SHA-256 hash chain."""

    sequence: int
    timestamp: str
    tenant_id: str
    actor_id: str
    role: str
    action: str
    resource_id: str
    outcome: str
    metadata: dict[str, Any]
    prev_hash: str
    entry_hash: str


@dataclass
class AuditLedger:
    """Append-only audit ledger verifying tamper resistance."""

    records: list[AuditRecord] = field(default_factory=list)

    @staticmethod
    def _compute_hash(payload: dict[str, Any], prev_hash: str) -> str:
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(prev_hash.encode("ascii") + b"|" + encoded).hexdigest()

    def append(
        self,
        *,
        tenant_id: str,
        actor_id: str,
        role: str,
        action: str,
        resource_id: str,
        outcome: str,
        metadata: dict[str, Any] | None = None,
    ) -> AuditRecord:
        seq = len(self.records) + 1
        prev_hash = self.records[-1].entry_hash if self.records else GENESIS_HASH
        ts = datetime.now(timezone.utc).isoformat()
        meta = dict(metadata or {})
        payload = {
            "sequence": seq,
            "timestamp": ts,
            "tenant_id": tenant_id,
            "actor_id": actor_id,
            "role": role,
            "action": action,
            "resource_id": resource_id,
            "outcome": outcome,
            "metadata": meta,
        }
        entry_hash = self._compute_hash(payload, prev_hash)
        record = AuditRecord(
            sequence=seq,
            timestamp=ts,
            tenant_id=tenant_id,
            actor_id=actor_id,
            role=role,
            action=action,
            resource_id=resource_id,
            outcome=outcome,
            metadata=meta,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )
        self.records.append(record)
        return record

    def verify_integrity(self) -> tuple[bool, int | None]:
        expected_prev = GENESIS_HASH
        for record in self.records:
            if record.prev_hash != expected_prev:
                return False, record.sequence
            payload = {
                "sequence": record.sequence,
                "timestamp": record.timestamp,
                "tenant_id": record.tenant_id,
                "actor_id": record.actor_id,
                "role": record.role,
                "action": record.action,
                "resource_id": record.resource_id,
                "outcome": record.outcome,
                "metadata": record.metadata,
            }
            if self._compute_hash(payload, expected_prev) != record.entry_hash:
                return False, record.sequence
            expected_prev = record.entry_hash
        return True, None


class AccessPolicyGate:
    """Minimal tenant-aware RBAC gate used for end-to-end audit flow testing."""

    ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
        "viewer": frozenset({"doc:read", "search:query"}),
        "analyst": frozenset({"doc:read", "doc:write", "search:query", "report:export"}),
        "admin": frozenset({"doc:read", "doc:write", "doc:delete", "audit:read", "search:query", "report:export"}),
    }

    def __init__(self, ledger: AuditLedger) -> None:
        self._ledger = ledger

    def authorize(
        self,
        *,
        actor_tenant: str,
        resource_tenant: str,
        actor_id: str,
        role: str,
        action: str,
        resource_id: str,
    ) -> bool:
        allowed_actions = self.ROLE_PERMISSIONS.get(role, frozenset())
        same_tenant = actor_tenant == resource_tenant
        permitted = same_tenant and action in allowed_actions
        reason = "ok" if permitted else ("cross_tenant" if not same_tenant else "missing_permission")
        self._ledger.append(
            tenant_id=actor_tenant,
            actor_id=actor_id,
            role=role,
            action=action,
            resource_id=resource_id,
            outcome="allow" if permitted else "deny",
            metadata={"resource_tenant": resource_tenant, "reason": reason},
        )
        return permitted


class TestSecurityAuditFlow(unittest.TestCase):
    """End-to-end checks for authorization decisions and tamper-evident logs."""

    def setUp(self) -> None:
        self.ledger = AuditLedger()
        self.gate = AccessPolicyGate(self.ledger)

    def test_end_to_end_allow_and_deny_decisions(self) -> None:
        self.assertTrue(
            self.gate.authorize(
                actor_tenant="acme",
                resource_tenant="acme",
                actor_id="user-1",
                role="analyst",
                action="doc:write",
                resource_id="doc-100",
            )
        )
        self.assertFalse(
            self.gate.authorize(
                actor_tenant="acme",
                resource_tenant="acme",
                actor_id="user-2",
                role="viewer",
                action="doc:delete",
                resource_id="doc-100",
            )
        )
        self.assertFalse(
            self.gate.authorize(
                actor_tenant="globex",
                resource_tenant="acme",
                actor_id="user-9",
                role="admin",
                action="doc:read",
                resource_id="doc-100",
            )
        )
        self.assertEqual([r.outcome for r in self.ledger.records], ["allow", "deny", "deny"])
        self.assertEqual(self.ledger.records[2].metadata["reason"], "cross_tenant")
        ok, bad_seq = self.ledger.verify_integrity()
        self.assertTrue(ok)
        self.assertIsNone(bad_seq)

    def test_tampering_breaks_hash_chain(self) -> None:
        self.gate.authorize(
            actor_tenant="acme",
            resource_tenant="acme",
            actor_id="user-1",
            role="admin",
            action="doc:read",
            resource_id="doc-1",
        )
        self.gate.authorize(
            actor_tenant="acme",
            resource_tenant="acme",
            actor_id="user-1",
            role="admin",
            action="doc:delete",
            resource_id="doc-1",
        )
        original = self.ledger.records[0]
        tampered = AuditRecord(**{**original.__dict__, "outcome": "deny"})
        self.ledger.records[0] = tampered
        ok, bad_seq = self.ledger.verify_integrity()
        self.assertFalse(ok)
        self.assertEqual(bad_seq, 1)


if __name__ == "__main__":
    unittest.main()
