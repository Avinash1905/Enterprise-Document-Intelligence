"""Tamper-evident SHA-256 hash-chained audit logger with Merkle snapshots."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Protocol, Sequence

GENESIS_HASH = "0" * 64


def _canonical_json(obj: Mapping[str, object]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def compute_record_hash(
    sequence: int,
    timestamp: str,
    prev_hash: str,
    tenant_id: str,
    actor_id: str,
    action: str,
    resource_id: str,
    outcome: str,
    metadata: Mapping[str, object],
) -> str:
    payload = {
        "sequence": sequence,
        "timestamp": timestamp,
        "prev_hash": prev_hash,
        "tenant_id": tenant_id,
        "actor_id": actor_id,
        "action": action,
        "resource_id": resource_id,
        "outcome": outcome,
        "metadata": dict(metadata),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def compute_merkle_root(hashes: Sequence[str]) -> str:
    """Compute a binary SHA-256 Merkle root over a list of hex record hashes."""
    if not hashes:
        return GENESIS_HASH
    level = list(hashes)
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        next_level: list[str] = []
        for idx in range(0, len(level), 2):
            combined = (level[idx] + level[idx + 1]).encode("ascii")
            next_level.append(hashlib.sha256(combined).hexdigest())
        level = next_level
    return level[0]


@dataclass(frozen=True)
class AuditRecord:
    """Immutable audit log entry cryptographically linked to its predecessor."""

    sequence: int
    timestamp: str
    prev_hash: str
    record_hash: str
    tenant_id: str
    actor_id: str
    action: str
    resource_id: str
    outcome: str  # allow | deny | error | success
    metadata: Mapping[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "prev_hash": self.prev_hash,
            "record_hash": self.record_hash,
            "tenant_id": self.tenant_id,
            "actor_id": self.actor_id,
            "action": self.action,
            "resource_id": self.resource_id,
            "outcome": self.outcome,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> "AuditRecord":
        meta = raw.get("metadata")
        return cls(
            sequence=int(raw["sequence"]),
            timestamp=str(raw["timestamp"]),
            prev_hash=str(raw["prev_hash"]),
            record_hash=str(raw["record_hash"]),
            tenant_id=str(raw["tenant_id"]),
            actor_id=str(raw["actor_id"]),
            action=str(raw["action"]),
            resource_id=str(raw["resource_id"]),
            outcome=str(raw["outcome"]),
            metadata=dict(meta) if isinstance(meta, Mapping) else {},
        )


@dataclass(frozen=True)
class ChainVerificationResult:
    """Outcome of verifying continuity and hashes across the audit chain."""

    valid: bool
    checked_count: int
    merkle_root: str
    broken_at_sequence: int | None = None
    error: str = ""


class AuditStore(Protocol):
    """Append-only storage backend for audit records."""

    def append(self, record: AuditRecord) -> None: ...

    def all_records(self) -> list[AuditRecord]: ...


class InMemoryAuditStore:
    """Thread-safe in-memory audit store for testing and embedded runtimes."""

    def __init__(self) -> None:
        self._records: list[AuditRecord] = []
        self._lock = threading.Lock()

    def append(self, record: AuditRecord) -> None:
        with self._lock:
            self._records.append(record)

    def all_records(self) -> list[AuditRecord]:
        with self._lock:
            return list(self._records)


class JsonlAuditStore:
    """Thread-safe append-only JSON Lines file store."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, record: AuditRecord) -> None:
        line = _canonical_json(record.to_dict()) + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()

    def all_records(self) -> list[AuditRecord]:
        with self._lock:
            if not self.path.exists():
                return []
            records: list[AuditRecord] = []
            with self.path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if stripped:
                        records.append(AuditRecord.from_dict(json.loads(stripped)))
            return records


class AuditLogger:
    """Writes hash-chained security/compliance events and verifies chain integrity."""

    def __init__(self, store: AuditStore | None = None) -> None:
        self.store: AuditStore = store or InMemoryAuditStore()
        self._lock = threading.Lock()
        existing = self.store.all_records()
        self._sequence = existing[-1].sequence + 1 if existing else 0
        self._prev_hash = existing[-1].record_hash if existing else GENESIS_HASH

    def log(
        self,
        *,
        tenant_id: str,
        actor_id: str,
        action: str,
        resource_id: str,
        outcome: str,
        metadata: Mapping[str, object] | None = None,
        timestamp: datetime | None = None,
    ) -> AuditRecord:
        ts = (timestamp or datetime.now(timezone.utc)).isoformat()
        meta = dict(metadata or {})
        with self._lock:
            digest = compute_record_hash(
                sequence=self._sequence,
                timestamp=ts,
                prev_hash=self._prev_hash,
                tenant_id=tenant_id,
                actor_id=actor_id,
                action=action,
                resource_id=resource_id,
                outcome=outcome,
                metadata=meta,
            )
            record = AuditRecord(
                sequence=self._sequence,
                timestamp=ts,
                prev_hash=self._prev_hash,
                record_hash=digest,
                tenant_id=tenant_id,
                actor_id=actor_id,
                action=action,
                resource_id=resource_id,
                outcome=outcome,
                metadata=meta,
            )
            self.store.append(record)
            self._prev_hash = digest
            self._sequence += 1
            return record

    def query(
        self,
        *,
        tenant_id: str | None = None,
        actor_id: str | None = None,
        action: str | None = None,
        resource_id: str | None = None,
        limit: int = 100,
    ) -> list[AuditRecord]:
        matched: list[AuditRecord] = []
        for rec in reversed(self.store.all_records()):
            if tenant_id is not None and rec.tenant_id != tenant_id:
                continue
            if actor_id is not None and rec.actor_id != actor_id:
                continue
            if action is not None and rec.action != action:
                continue
            if resource_id is not None and rec.resource_id != resource_id:
                continue
            matched.append(rec)
            if len(matched) >= limit:
                break
        return matched

    def verify_chain(self) -> ChainVerificationResult:
        """Recompute every hash and verify unbroken sequence/prev_hash links."""
        records = self.store.all_records()
        expected_prev = GENESIS_HASH
        hashes: list[str] = []

        for expected_seq, rec in enumerate(records):
            if rec.sequence != expected_seq:
                return ChainVerificationResult(
                    valid=False,
                    checked_count=expected_seq,
                    merkle_root=compute_merkle_root(hashes),
                    broken_at_sequence=rec.sequence,
                    error=f"Sequence gap: expected {expected_seq}, got {rec.sequence}",
                )
            if rec.prev_hash != expected_prev:
                return ChainVerificationResult(
                    valid=False,
                    checked_count=expected_seq,
                    merkle_root=compute_merkle_root(hashes),
                    broken_at_sequence=rec.sequence,
                    error="prev_hash linkage broken",
                )
            recomputed = compute_record_hash(
                sequence=rec.sequence,
                timestamp=rec.timestamp,
                prev_hash=rec.prev_hash,
                tenant_id=rec.tenant_id,
                actor_id=rec.actor_id,
                action=rec.action,
                resource_id=rec.resource_id,
                outcome=rec.outcome,
                metadata=rec.metadata,
            )
            if rec.record_hash != recomputed:
                return ChainVerificationResult(
                    valid=False,
                    checked_count=expected_seq,
                    merkle_root=compute_merkle_root(hashes),
                    broken_at_sequence=rec.sequence,
                    error="record_hash mismatch (entry tampered)",
                )
            hashes.append(rec.record_hash)
            expected_prev = rec.record_hash

        return ChainVerificationResult(
            valid=True,
            checked_count=len(records),
            merkle_root=compute_merkle_root(hashes),
        )
