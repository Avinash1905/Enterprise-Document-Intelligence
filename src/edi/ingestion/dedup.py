"""Content-addressed deduplication and persistent checksum ledger for EDI."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
import sqlite3
import threading
from typing import Protocol

from edi.core.cache import HashAlgorithm, compute_bytes_hash
from edi.core.models import Document, DocumentStatus
from edi.core.utils import format_iso_datetime, parse_iso_datetime, utc_now
from edi.ingestion.base import FetchedItem

__all__ = [
    "ChecksumLedger",
    "DedupCheckResult",
    "DedupDecision",
    "DedupRecord",
    "DocumentDeduplicator",
    "InMemoryLedgerBackend",
    "LedgerBackend",
    "SQLiteLedgerBackend",
]


class DedupDecision(StrEnum):
    """Outcome of checking a document checksum against the ledger."""

    NEW = "new"
    DUPLICATE = "duplicate"


@dataclass(frozen=True, slots=True)
class DedupRecord:
    """Persisted ledger row representing the canonical first sighting of a checksum."""

    tenant_id: str
    checksum: str
    document_id: str
    source_uri: str
    size_bytes: int
    first_seen_at: datetime = field(default_factory=utc_now)
    last_seen_at: datetime = field(default_factory=utc_now)
    seen_count: int = 1


@dataclass(frozen=True, slots=True)
class DedupCheckResult:
    """Result returned by :meth:`ChecksumLedger.check_and_record`."""

    decision: DedupDecision
    checksum: str
    existing: DedupRecord | None = None

    @property
    def is_duplicate(self) -> bool:
        return self.decision is DedupDecision.DUPLICATE


class LedgerBackend(Protocol):
    """Storage abstraction for checksum deduplication ledgers."""

    def get(self, tenant_id: str, checksum: str) -> DedupRecord | None: ...

    def put(self, record: DedupRecord) -> None: ...

    def record_duplicate_hit(self, tenant_id: str, checksum: str, seen_at: datetime) -> DedupRecord | None: ...

    def delete(self, tenant_id: str, checksum: str) -> bool: ...

    def count(self, tenant_id: str | None = None) -> int: ...

    def close(self) -> None: ...


class InMemoryLedgerBackend:
    """Thread-safe in-memory ledger backend suitable for tests and ephemeral workers."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._rows: dict[tuple[str, str], DedupRecord] = {}

    def get(self, tenant_id: str, checksum: str) -> DedupRecord | None:
        with self._lock:
            return self._rows.get((tenant_id, checksum))

    def put(self, record: DedupRecord) -> None:
        with self._lock:
            self._rows[(record.tenant_id, record.checksum)] = record

    def record_duplicate_hit(
        self,
        tenant_id: str,
        checksum: str,
        seen_at: datetime,
    ) -> DedupRecord | None:
        with self._lock:
            key = (tenant_id, checksum)
            existing = self._rows.get(key)
            if existing is None:
                return None
            updated = DedupRecord(
                tenant_id=existing.tenant_id,
                checksum=existing.checksum,
                document_id=existing.document_id,
                source_uri=existing.source_uri,
                size_bytes=existing.size_bytes,
                first_seen_at=existing.first_seen_at,
                last_seen_at=seen_at,
                seen_count=existing.seen_count + 1,
            )
            self._rows[key] = updated
            return updated

    def delete(self, tenant_id: str, checksum: str) -> bool:
        with self._lock:
            return self._rows.pop((tenant_id, checksum), None) is not None

    def count(self, tenant_id: str | None = None) -> int:
        with self._lock:
            if tenant_id is None:
                return len(self._rows)
            return sum(1 for (tid, _), _ in self._rows.items() if tid == tenant_id)

    def close(self) -> None:
        pass


class SQLiteLedgerBackend:
    """Durable SQLite-backed deduplication ledger with composite tenant/checksum PK."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._lock = threading.RLock()
        target = str(db_path)
        if target != ":memory:":
            Path(target).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(target, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dedup_ledger (
                    tenant_id TEXT NOT NULL,
                    checksum TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    source_uri TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    first_seen_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    seen_count INTEGER NOT NULL DEFAULT 1,
                    PRIMARY KEY (tenant_id, checksum)
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dedup_document_id ON dedup_ledger(document_id)"
            )
            self._conn.commit()

    def _row_to_record(self, row: sqlite3.Row) -> DedupRecord:
        return DedupRecord(
            tenant_id=str(row["tenant_id"]),
            checksum=str(row["checksum"]),
            document_id=str(row["document_id"]),
            source_uri=str(row["source_uri"]),
            size_bytes=int(row["size_bytes"]),
            first_seen_at=parse_iso_datetime(str(row["first_seen_at"])),
            last_seen_at=parse_iso_datetime(str(row["last_seen_at"])),
            seen_count=int(row["seen_count"]),
        )

    def get(self, tenant_id: str, checksum: str) -> DedupRecord | None:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM dedup_ledger WHERE tenant_id = ? AND checksum = ?",
                (tenant_id, checksum),
            )
            row = cur.fetchone()
            return self._row_to_record(row) if row is not None else None

    def put(self, record: DedupRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO dedup_ledger (
                    tenant_id, checksum, document_id, source_uri, size_bytes,
                    first_seen_at, last_seen_at, seen_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.tenant_id,
                    record.checksum,
                    record.document_id,
                    record.source_uri,
                    record.size_bytes,
                    format_iso_datetime(record.first_seen_at),
                    format_iso_datetime(record.last_seen_at),
                    record.seen_count,
                ),
            )
            self._conn.commit()

    def record_duplicate_hit(
        self,
        tenant_id: str,
        checksum: str,
        seen_at: datetime,
    ) -> DedupRecord | None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE dedup_ledger
                SET seen_count = seen_count + 1, last_seen_at = ?
                WHERE tenant_id = ? AND checksum = ?
                """,
                (format_iso_datetime(seen_at), tenant_id, checksum),
            )
            self._conn.commit()
            return self.get(tenant_id, checksum)

    def delete(self, tenant_id: str, checksum: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM dedup_ledger WHERE tenant_id = ? AND checksum = ?",
                (tenant_id, checksum),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def count(self, tenant_id: str | None = None) -> int:
        with self._lock:
            if tenant_id is None:
                cur = self._conn.execute("SELECT COUNT(*) FROM dedup_ledger")
            else:
                cur = self._conn.execute(
                    "SELECT COUNT(*) FROM dedup_ledger WHERE tenant_id = ?",
                    (tenant_id,),
                )
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class ChecksumLedger:
    """High-level ledger API wrapping a :class:`LedgerBackend`."""

    def __init__(self, backend: LedgerBackend | None = None) -> None:
        self.backend: LedgerBackend = backend or InMemoryLedgerBackend()
        self._lock = threading.RLock()

    def lookup(self, tenant_id: str, checksum: str) -> DedupRecord | None:
        return self.backend.get(tenant_id, checksum.lower())

    def check_and_record(
        self,
        *,
        tenant_id: str,
        checksum: str,
        document_id: str,
        source_uri: str,
        size_bytes: int,
    ) -> DedupCheckResult:
        norm = checksum.lower()
        now = utc_now()
        with self._lock:
            existing = self.backend.get(tenant_id, norm)
            if existing is not None:
                updated = self.backend.record_duplicate_hit(tenant_id, norm, now) or existing
                return DedupCheckResult(
                    decision=DedupDecision.DUPLICATE,
                    checksum=norm,
                    existing=updated,
                )
            self.backend.put(
                DedupRecord(
                    tenant_id=tenant_id,
                    checksum=norm,
                    document_id=document_id,
                    source_uri=source_uri,
                    size_bytes=size_bytes,
                    first_seen_at=now,
                    last_seen_at=now,
                    seen_count=1,
                )
            )
            return DedupCheckResult(decision=DedupDecision.NEW, checksum=norm)

    def remove(self, tenant_id: str, checksum: str) -> bool:
        return self.backend.delete(tenant_id, checksum.lower())

    def count(self, tenant_id: str | None = None) -> int:
        return self.backend.count(tenant_id)

    def close(self) -> None:
        self.backend.close()


class DocumentDeduplicator:
    """Pipeline ``IngestionHook`` rejecting duplicate documents based on content digest."""

    def __init__(
        self,
        ledger: ChecksumLedger | None = None,
        *,
        algorithm: HashAlgorithm = HashAlgorithm.SHA256,
    ) -> None:
        self.ledger = ledger or ChecksumLedger()
        self.algorithm = algorithm

    def on_item_fetched(self, item: FetchedItem, document: Document) -> DocumentStatus | None:
        checksum = (
            item.sha256
            if self.algorithm is HashAlgorithm.SHA256 and item.sha256
            else compute_bytes_hash(item.content, algorithm=self.algorithm)
        )
        result = self.ledger.check_and_record(
            tenant_id=document.metadata.tenant_id,
            checksum=checksum,
            document_id=document.id,
            source_uri=document.metadata.source_uri,
            size_bytes=item.size_bytes,
        )
        if result.is_duplicate and result.existing is not None:
            document.metadata.attributes["duplicate_of"] = result.existing.document_id
            document.metadata.attributes["duplicate_seen_count"] = result.existing.seen_count
            return DocumentStatus.DUPLICATE
        return None
