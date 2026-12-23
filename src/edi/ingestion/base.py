"""Connector protocol, lifecycle base class, and ingestion pipeline orchestrator."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
import time
from typing import Any, Protocol, runtime_checkable

from edi.core.cache import HashAlgorithm, compute_bytes_hash
from edi.core.exceptions import ConnectorError, EDIError, IngestionError, wrap_exception
from edi.core.logging import correlation_scope, get_logger
from edi.core.models import (
    Document,
    DocumentMetadata,
    DocumentStatus,
    IngestionRecord,
    IngestionSourceType,
)
from edi.core.utils import guess_mime_type, sanitize_filename, utc_now

__all__ = [
    "BaseConnector",
    "ConnectorHealth",
    "ConnectorState",
    "DocumentConnector",
    "FetchedItem",
    "IngestionBatch",
    "IngestionHook",
    "IngestionOptions",
    "IngestionPipeline",
    "IngestionStats",
    "SourceItem",
]

logger = get_logger("ingestion.base")


class ConnectorState(StrEnum):
    """Operational lifecycle state of a document connector."""

    IDLE = "idle"
    CONNECTED = "connected"
    DEGRADED = "degraded"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class ConnectorHealth:
    """Health probe snapshot returned by connectors."""

    connector_name: str
    source_type: IngestionSourceType
    healthy: bool
    state: ConnectorState
    latency_ms: float = 0.0
    message: str = "ok"
    checked_at: datetime = field(default_factory=utc_now)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "connector_name": self.connector_name,
            "source_type": self.source_type.value,
            "healthy": self.healthy,
            "state": self.state.value,
            "latency_ms": round(self.latency_ms, 2),
            "message": self.message,
            "checked_at": self.checked_at.isoformat(),
            "details": dict(self.details),
        }


@dataclass(frozen=True, slots=True)
class SourceItem:
    """Lightweight descriptor of a candidate document discovered at a source."""

    source_id: str
    source_uri: str
    source_type: IngestionSourceType
    filename: str
    size_bytes: int | None = None
    mime_type: str | None = None
    etag: str | None = None
    modified_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class FetchedItem:
    """Concrete document payload retrieved from a connector."""

    source: SourceItem
    content: bytes
    content_type: str
    sha256: str = ""
    fetched_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        if not self.sha256:
            object.__setattr__(
                self,
                "sha256",
                compute_bytes_hash(self.content, algorithm=HashAlgorithm.SHA256),
            )

    @property
    def size_bytes(self) -> int:
        return len(self.content)

    def to_document(self, *, tenant_id: str = "default") -> Document:
        """Build a canonical :class:`Document` aggregate from this fetched item."""
        meta = DocumentMetadata(
            filename=sanitize_filename(self.source.filename),
            mime_type=self.content_type or guess_mime_type(self.source.filename),
            size_bytes=self.size_bytes,
            sha256=self.sha256,
            source_type=self.source.source_type,
            source_uri=self.source.source_uri,
            tenant_id=tenant_id,
            attributes=dict(self.source.metadata),
            created_at=self.source.modified_at or self.fetched_at,
            ingested_at=self.fetched_at,
        )
        return Document(metadata=meta, status=DocumentStatus.PENDING)


@dataclass(frozen=True, slots=True)
class IngestionOptions:
    """Execution controls for a single ingestion pipeline run."""

    tenant_id: str = "default"
    batch_size: int = 50
    max_items: int | None = None
    acknowledge_on_success: bool = False
    fail_fast: bool = False
    tags: tuple[str, ...] = ()


@dataclass(slots=True)
class IngestionStats:
    """Counters accumulated during an ingestion pipeline execution."""

    discovered: int = 0
    ingested: int = 0
    duplicates: int = 0
    quarantined: int = 0
    failed: int = 0
    bytes_processed: int = 0
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "discovered": self.discovered,
            "ingested": self.ingested,
            "duplicates": self.duplicates,
            "quarantined": self.quarantined,
            "failed": self.failed,
            "bytes_processed": self.bytes_processed,
            "duration_ms": round(self.duration_ms, 2),
        }


@dataclass(slots=True)
class IngestionBatch:
    """Aggregate result returned by :meth:`IngestionPipeline.run`."""

    connector_name: str
    source_type: IngestionSourceType
    documents: list[Document] = field(default_factory=list)
    records: list[IngestionRecord] = field(default_factory=list)
    stats: IngestionStats = field(default_factory=IngestionStats)
    errors: list[EDIError] = field(default_factory=list)


@runtime_checkable
class DocumentConnector(Protocol):
    """Structural contract implemented by every EDI ingestion connector."""

    name: str
    source_type: IngestionSourceType

    def connect(self) -> None: ...

    def close(self) -> None: ...

    def health_check(self) -> ConnectorHealth: ...

    def list_items(self, *, limit: int | None = None) -> Iterator[SourceItem]: ...

    def fetch_item(self, item: SourceItem) -> FetchedItem: ...

    def acknowledge(self, item: SourceItem) -> None: ...


@runtime_checkable
class IngestionHook(Protocol):
    """Optional pre-/post-ingestion callback used for dedup, validation, or persistence."""

    def on_item_fetched(self, item: FetchedItem, document: Document) -> DocumentStatus | None: ...


class BaseConnector(ABC):
    """Abstract base class managing connection state and context-manager semantics."""

    def __init__(self, name: str, source_type: IngestionSourceType) -> None:
        self.name = name
        self.source_type = source_type
        self.state = ConnectorState.IDLE

    def connect(self) -> None:
        self.state = ConnectorState.CONNECTED

    def close(self) -> None:
        self.state = ConnectorState.CLOSED

    def __enter__(self) -> BaseConnector:
        self.connect()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def _ensure_connected(self) -> None:
        if self.state is ConnectorState.CLOSED:
            raise ConnectorError(f"Connector '{self.name}' is closed")
        if self.state is ConnectorState.IDLE:
            self.connect()

    def health_check(self) -> ConnectorHealth:
        started = time.perf_counter()
        try:
            self._probe()
        except Exception as exc:
            self.state = ConnectorState.DEGRADED
            return ConnectorHealth(
                connector_name=self.name,
                source_type=self.source_type,
                healthy=False,
                state=self.state,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                message=str(exc) or type(exc).__name__,
            )
        return ConnectorHealth(
            connector_name=self.name,
            source_type=self.source_type,
            healthy=True,
            state=self.state,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    def _probe(self) -> None:
        """Override in subclasses to verify upstream connectivity."""

    @abstractmethod
    def list_items(self, *, limit: int | None = None) -> Iterator[SourceItem]:
        """Yield available :class:`SourceItem` descriptors from the upstream source."""

    @abstractmethod
    def fetch_item(self, item: SourceItem) -> FetchedItem:
        """Download and return the payload for ``item``."""

    def acknowledge(self, item: SourceItem) -> None:  # noqa: ARG002
        """Mark an item as consumed at the source (no-op by default)."""


class IngestionPipeline:
    """Orchestrates discovery, fetch, hooks, status tracking, and acknowledgment."""

    def __init__(
        self,
        connector: DocumentConnector,
        *,
        hooks: list[IngestionHook] | None = None,
        sink: Callable[[Document, FetchedItem], None] | None = None,
    ) -> None:
        self.connector = connector
        self.hooks: list[IngestionHook] = list(hooks) if hooks else []
        self.sink = sink

    def run(self, options: IngestionOptions | None = None) -> IngestionBatch:
        """Execute one ingestion sweep over ``self.connector``."""
        opts = options or IngestionOptions()
        started = time.perf_counter()
        batch = IngestionBatch(
            connector_name=self.connector.name,
            source_type=self.connector.source_type,
        )

        with correlation_scope(tenant_id=opts.tenant_id, connector=self.connector.name):
            self.connector.connect()
            try:
                for source in self.connector.list_items(limit=opts.max_items):
                    batch.stats.discovered += 1
                    self._process_one(source, opts, batch)
                    if opts.max_items is not None and batch.stats.discovered >= opts.max_items:
                        break
            finally:
                batch.stats.duration_ms = (time.perf_counter() - started) * 1000.0

        logger.info(
            "ingestion.batch.completed",
            connector=self.connector.name,
            **batch.stats.to_dict(),
        )
        return batch

    def _process_one(
        self,
        source: SourceItem,
        opts: IngestionOptions,
        batch: IngestionBatch,
    ) -> None:
        try:
            fetched = self.connector.fetch_item(source)
            batch.stats.bytes_processed += fetched.size_bytes
            doc = fetched.to_document(tenant_id=opts.tenant_id)
            if opts.tags:
                doc.metadata.tags.extend(opts.tags)

            terminal_status: DocumentStatus | None = None
            for hook in self.hooks:
                outcome = hook.on_item_fetched(fetched, doc)
                if outcome in {DocumentStatus.DUPLICATE, DocumentStatus.QUARANTINED}:
                    terminal_status = outcome
                    break

            if terminal_status is DocumentStatus.DUPLICATE:
                doc.transition_to(DocumentStatus.DUPLICATE)
                batch.stats.duplicates += 1
                batch.records.append(
                    IngestionRecord(
                        source_uri=source.source_uri,
                        source_type=source.source_type,
                        status=DocumentStatus.DUPLICATE,
                        document_id=doc.id,
                        sha256=fetched.sha256,
                        reason="duplicate_checksum",
                    )
                )
                return

            if terminal_status is DocumentStatus.QUARANTINED:
                doc.transition_to(DocumentStatus.QUARANTINED)
                batch.stats.quarantined += 1
                batch.records.append(
                    IngestionRecord(
                        source_uri=source.source_uri,
                        source_type=source.source_type,
                        status=DocumentStatus.QUARANTINED,
                        document_id=doc.id,
                        sha256=fetched.sha256,
                        reason="validation_quarantined",
                    )
                )
                return

            if self.sink is not None:
                self.sink(doc, fetched)
            doc.transition_to(DocumentStatus.INGESTED)
            batch.documents.append(doc)
            batch.stats.ingested += 1
            batch.records.append(
                IngestionRecord(
                    source_uri=source.source_uri,
                    source_type=source.source_type,
                    status=DocumentStatus.INGESTED,
                    document_id=doc.id,
                    sha256=fetched.sha256,
                )
            )
            if opts.acknowledge_on_success:
                self.connector.acknowledge(source)

        except Exception as exc:
            err = wrap_exception(
                exc,
                code=IngestionError.default_code,
                details={"source_uri": source.source_uri, "connector": self.connector.name},
            )
            batch.errors.append(err)
            batch.stats.failed += 1
            batch.records.append(
                IngestionRecord(
                    source_uri=source.source_uri,
                    source_type=source.source_type,
                    status=DocumentStatus.FAILED,
                    reason=str(err),
                )
            )
            if opts.fail_fast:
                raise err from exc
