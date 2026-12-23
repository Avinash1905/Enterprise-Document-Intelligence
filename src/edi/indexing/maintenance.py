"""Incremental index updates, content versioning, tombstones, and compaction."""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

from edi.indexing.base import IndexRecord, LexicalIndex, VectorIndex


class MutationAction(str, Enum):
    """Outcome recorded for an incremental indexing operation."""

    INSERTED = "inserted"
    UPDATED = "updated"
    SKIPPED_UNCHANGED = "skipped_unchanged"
    DELETED = "deleted"
    TOMBSTONED = "tombstoned"


@dataclass(frozen=True, slots=True)
class UpdateSummary:
    """Telemetry returned by :class:`IncrementalIndexUpdater`."""

    inserted: int = 0
    updated: int = 0
    skipped: int = 0
    deleted: int = 0
    elapsed_ms: float = 0.0
    actions: dict[str, MutationAction] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CompactionPolicy:
    """Thresholds controlling when tombstone compaction executes."""

    min_tombstones: int = 50
    max_tombstone_ratio: float = 0.15

    def should_compact(self, live_count: int, tombstone_count: int) -> bool:
        if tombstone_count <= 0:
            return False
        if tombstone_count >= self.min_tombstones:
            return True
        total = live_count + tombstone_count
        return total > 0 and (tombstone_count / total) >= self.max_tombstone_ratio


@dataclass(frozen=True, slots=True)
class CompactionReport:
    """Summary returned after purging tombstoned records from indexes."""

    compacted: bool
    purged_count: int
    vector_deleted: int
    lexical_deleted: int
    elapsed_ms: float
    reason: str


def compute_record_hash(record: IndexRecord) -> str:
    """Compute a deterministic SHA-256 fingerprint over record content and metadata."""
    hasher = hashlib.sha256()
    hasher.update(record.record_id.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(record.text.encode("utf-8"))
    hasher.update(b"\x00")
    if record.vector is not None:
        vec_repr = ",".join(f"{v:.6f}" for v in record.vector)
        hasher.update(vec_repr.encode("utf-8"))
    hasher.update(b"\x00")
    for key in sorted(record.metadata):
        hasher.update(f"{key}={record.metadata[key]!r};".encode("utf-8"))
    return hasher.hexdigest()


class TombstoneRegistry:
    """Tracks logically deleted record IDs awaiting physical compaction."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._deleted_at: dict[str, float] = {}

    def mark_deleted(self, record_ids: Sequence[str]) -> int:
        now = time.time()
        added = 0
        with self._lock:
            for rid in record_ids:
                if rid not in self._deleted_at:
                    self._deleted_at[rid] = now
                    added += 1
        return added

    def resurrect(self, record_id: str) -> None:
        with self._lock:
            self._deleted_at.pop(record_id, None)

    def is_deleted(self, record_id: str) -> bool:
        with self._lock:
            return record_id in self._deleted_at

    def pending_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._deleted_at.keys())

    def drain(self) -> list[str]:
        with self._lock:
            ids = sorted(self._deleted_at.keys())
            self._deleted_at.clear()
            return ids

    def __len__(self) -> int:
        with self._lock:
            return len(self._deleted_at)


class ContentVersionTracker:
    """Tracks latest content hashes and monotonic revisions per record ID."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._hashes: dict[str, str] = {}
        self._revisions: dict[str, int] = {}

    def classify(self, record: IndexRecord) -> tuple[MutationAction, str]:
        digest = compute_record_hash(record)
        with self._lock:
            previous = self._hashes.get(record.record_id)
            if previous is None:
                return MutationAction.INSERTED, digest
            if previous == digest:
                return MutationAction.SKIPPED_UNCHANGED, digest
            return MutationAction.UPDATED, digest

    def commit(self, record_id: str, digest: str) -> int:
        with self._lock:
            self._hashes[record_id] = digest
            rev = self._revisions.get(record_id, 0) + 1
            self._revisions[record_id] = rev
            return rev

    def remove(self, record_id: str) -> bool:
        with self._lock:
            existed = record_id in self._hashes
            self._hashes.pop(record_id, None)
            self._revisions.pop(record_id, None)
            return existed

    def revision(self, record_id: str) -> int:
        with self._lock:
            return self._revisions.get(record_id, 0)

    def live_count(self) -> int:
        with self._lock:
            return len(self._hashes)


class IncrementalIndexUpdater:
    """Coordinates idempotent incremental updates and tombstone compaction."""

    def __init__(
        self,
        *,
        vector_index: VectorIndex | None = None,
        lexical_index: LexicalIndex | None = None,
        compaction_policy: CompactionPolicy | None = None,
    ) -> None:
        if vector_index is None and lexical_index is None:
            raise ValueError("At least one of vector_index or lexical_index is required")
        self._vector_index = vector_index
        self._lexical_index = lexical_index
        self._policy = compaction_policy or CompactionPolicy()
        self._versions = ContentVersionTracker()
        self.tombstones = TombstoneRegistry()

    def apply_upserts(self, records: Sequence[IndexRecord]) -> UpdateSummary:
        started = time.perf_counter()
        to_write: list[IndexRecord] = []
        pending_commits: list[tuple[str, str]] = []
        actions: dict[str, MutationAction] = {}
        inserted = 0
        updated = 0
        skipped = 0

        for record in records:
            action, digest = self._versions.classify(record)
            if action is MutationAction.SKIPPED_UNCHANGED and not self.tombstones.is_deleted(record.record_id):
                skipped += 1
                actions[record.record_id] = MutationAction.SKIPPED_UNCHANGED
                continue
            self.tombstones.resurrect(record.record_id)
            to_write.append(record)
            pending_commits.append((record.record_id, digest))
            if action is MutationAction.INSERTED:
                inserted += 1
            else:
                updated += 1
            actions[record.record_id] = action

        if to_write:
            if self._lexical_index is not None:
                self._lexical_index.upsert(to_write)
            if self._vector_index is not None:
                vec_records = [r for r in to_write if r.vector is not None]
                if vec_records:
                    self._vector_index.upsert(vec_records)
            for rid, digest in pending_commits:
                self._versions.commit(rid, digest)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return UpdateSummary(
            inserted=inserted,
            updated=updated,
            skipped=skipped,
            elapsed_ms=round(elapsed_ms, 3),
            actions=actions,
        )

    def soft_delete(self, record_ids: Sequence[str]) -> UpdateSummary:
        started = time.perf_counter()
        actions: dict[str, MutationAction] = {}
        deleted = 0
        for rid in record_ids:
            self._versions.remove(rid)
            self.tombstones.mark_deleted([rid])
            actions[rid] = MutationAction.TOMBSTONED
            deleted += 1
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return UpdateSummary(deleted=deleted, elapsed_ms=round(elapsed_ms, 3), actions=actions)

    def compact(self, *, force: bool = False) -> CompactionReport:
        started = time.perf_counter()
        pending = len(self.tombstones)
        live = self._versions.live_count()
        if not force and not self._policy.should_compact(live, pending):
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return CompactionReport(
                compacted=False,
                purged_count=0,
                vector_deleted=0,
                lexical_deleted=0,
                elapsed_ms=round(elapsed_ms, 3),
                reason="below_threshold",
            )
        ids = self.tombstones.drain()
        vec_del = self._vector_index.delete(ids) if (self._vector_index is not None and ids) else 0
        lex_del = self._lexical_index.delete(ids) if (self._lexical_index is not None and ids) else 0
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return CompactionReport(
            compacted=True,
            purged_count=len(ids),
            vector_deleted=vec_del,
            lexical_deleted=lex_del,
            elapsed_ms=round(elapsed_ms, 3),
            reason="forced" if force else "policy_triggered",
        )
