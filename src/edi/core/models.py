"""Core document, extraction, and audit domain models for EDI."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

__all__ = [
    "AuditEvent",
    "BoundingBox",
    "Document",
    "DocumentContent",
    "DocumentMetadata",
    "DocumentStatus",
    "DocumentType",
    "ExtractedEntity",
    "ExtractedField",
    "ExtractedTable",
    "ExtractionResult",
    "IngestionRecord",
    "IngestionSourceType",
    "PageInfo",
    "QuarantineRecord",
    "SensitivityLevel",
]


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


class DocumentStatus(StrEnum):
    """Lifecycle states of a document moving through EDI."""

    PENDING = "pending"
    VALIDATING = "validating"
    QUARANTINED = "quarantined"
    DUPLICATE = "duplicate"
    INGESTED = "ingested"
    PROCESSING = "processing"
    EXTRACTED = "extracted"
    INDEXED = "indexed"
    FAILED = "failed"
    ARCHIVED = "archived"


class DocumentType(StrEnum):
    """High-level semantic classification of enterprise documents."""

    UNKNOWN = "unknown"
    INVOICE = "invoice"
    CONTRACT = "contract"
    PURCHASE_ORDER = "purchase_order"
    RECEIPT = "receipt"
    RESUME = "resume"
    POLICY = "policy"
    REPORT = "report"
    EMAIL = "email"
    FORM = "form"


class IngestionSourceType(StrEnum):
    """Origin connector types supported by the ingestion layer."""

    LOCAL = "local"
    S3 = "s3"
    AZURE_BLOB = "azure_blob"
    GCS = "gcs"
    SHAREPOINT = "sharepoint"
    EMAIL = "email"
    WEBHOOK = "webhook"
    API_UPLOAD = "api_upload"


class SensitivityLevel(StrEnum):
    """Data governance sensitivity classification."""

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Normalized page coordinates in the closed interval ``[0.0, 1.0]``."""

    x0: float
    y0: float
    x1: float
    y1: float
    page: int = 1

    def __post_init__(self) -> None:
        if self.page < 1:
            raise ValueError("BoundingBox.page must be >= 1")
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError("BoundingBox coordinates must satisfy x1 >= x0 and y1 >= y0")

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return self.width * self.height

    def iou(self, other: BoundingBox) -> float:
        """Compute Intersection over Union with another box on the same page."""
        if self.page != other.page:
            return 0.0
        ix0 = max(self.x0, other.x0)
        iy0 = max(self.y0, other.y0)
        ix1 = min(self.x1, other.x1)
        iy1 = min(self.y1, other.y1)
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        union = self.area + other.area - inter
        return 0.0 if union == 0.0 else inter / union

    def to_dict(self) -> dict[str, Any]:
        return {"x0": self.x0, "y0": self.y0, "x1": self.x1, "y1": self.y1, "page": self.page}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BoundingBox:
        return cls(
            x0=float(data["x0"]),
            y0=float(data["y0"]),
            x1=float(data["x1"]),
            y1=float(data["y1"]),
            page=int(data.get("page", 1)),
        )


@dataclass(frozen=True, slots=True)
class PageInfo:
    """Structural metadata for a single document page."""

    page_number: int
    width: float = 0.0
    height: float = 0.0
    rotation: int = 0
    text: str = ""
    language: str | None = None
    ocr_confidence: float | None = None

    def __post_init__(self) -> None:
        if self.page_number < 1:
            raise ValueError("PageInfo.page_number must be >= 1")
        if self.ocr_confidence is not None and not 0.0 <= self.ocr_confidence <= 1.0:
            raise ValueError("PageInfo.ocr_confidence must be in [0.0, 1.0]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_number": self.page_number,
            "width": self.width,
            "height": self.height,
            "rotation": self.rotation,
            "text": self.text,
            "language": self.language,
            "ocr_confidence": self.ocr_confidence,
        }


@dataclass(slots=True)
class DocumentMetadata:
    """Descriptive, provenance, and governance metadata for a document."""

    filename: str
    mime_type: str
    size_bytes: int
    sha256: str
    source_type: IngestionSourceType = IngestionSourceType.LOCAL
    source_uri: str = ""
    tenant_id: str = "default"
    document_type: DocumentType = DocumentType.UNKNOWN
    sensitivity: SensitivityLevel = SensitivityLevel.INTERNAL
    language: str | None = None
    page_count: int = 0
    tags: list[str] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=_utc_now)
    ingested_at: datetime = field(default_factory=_utc_now)

    def __post_init__(self) -> None:
        if self.size_bytes < 0:
            raise ValueError("DocumentMetadata.size_bytes must be >= 0")
        if self.page_count < 0:
            raise ValueError("DocumentMetadata.page_count must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "mime_type": self.mime_type,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "source_type": self.source_type.value,
            "source_uri": self.source_uri,
            "tenant_id": self.tenant_id,
            "document_type": self.document_type.value,
            "sensitivity": self.sensitivity.value,
            "language": self.language,
            "page_count": self.page_count,
            "tags": list(self.tags),
            "attributes": dict(self.attributes),
            "created_at": self.created_at.isoformat(),
            "ingested_at": self.ingested_at.isoformat(),
        }


@dataclass(slots=True)
class DocumentContent:
    """Extracted text and page representations for a document."""

    raw_text: str = ""
    pages: list[PageInfo] = field(default_factory=list)
    encoding: str = "utf-8"

    @property
    def char_count(self) -> int:
        return len(self.raw_text)

    @property
    def word_count(self) -> int:
        return len(self.raw_text.split())

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "pages": [page.to_dict() for page in self.pages],
            "encoding": self.encoding,
            "char_count": self.char_count,
            "word_count": self.word_count,
        }


@dataclass(slots=True)
class Document:
    """Primary aggregate root representing a document inside EDI."""

    metadata: DocumentMetadata
    id: str = field(default_factory=lambda: _new_id("doc"))
    status: DocumentStatus = DocumentStatus.PENDING
    content: DocumentContent | None = None
    storage_uri: str | None = None
    error_message: str | None = None
    version: int = 1
    updated_at: datetime = field(default_factory=_utc_now)

    def transition_to(self, new_status: DocumentStatus, *, error_message: str | None = None) -> None:
        """Advance document lifecycle state and bump version metadata."""
        self.status = new_status
        self.error_message = error_message
        self.version += 1
        self.updated_at = _utc_now()

    def to_dict(self, *, include_content: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "status": self.status.value,
            "metadata": self.metadata.to_dict(),
            "storage_uri": self.storage_uri,
            "error_message": self.error_message,
            "version": self.version,
            "updated_at": self.updated_at.isoformat(),
        }
        if include_content and self.content is not None:
            data["content"] = self.content.to_dict()
        return data


@dataclass(frozen=True, slots=True)
class ExtractedEntity:
    """Named entity span discovered within document text."""

    label: str
    text: str
    confidence: float
    start_offset: int | None = None
    end_offset: int | None = None
    bbox: BoundingBox | None = None
    normalized_value: str | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("ExtractedEntity.confidence must be in [0.0, 1.0]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "text": self.text,
            "confidence": self.confidence,
            "start_offset": self.start_offset,
            "end_offset": self.end_offset,
            "bbox": self.bbox.to_dict() if self.bbox else None,
            "normalized_value": self.normalized_value,
        }


@dataclass(frozen=True, slots=True)
class ExtractedField:
    """Typed key-value field extracted from a structured or semi-structured document."""

    name: str
    value: Any
    confidence: float
    raw_text: str | None = None
    bbox: BoundingBox | None = None
    source: str = "model"

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("ExtractedField.confidence must be in [0.0, 1.0]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "confidence": self.confidence,
            "raw_text": self.raw_text,
            "bbox": self.bbox.to_dict() if self.bbox else None,
            "source": self.source,
        }


@dataclass(slots=True)
class ExtractedTable:
    """Tabular structure extracted from one or more pages."""

    table_id: str
    headers: list[str]
    rows: list[list[str]]
    page: int = 1
    bbox: BoundingBox | None = None
    confidence: float = 1.0

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def column_count(self) -> int:
        return len(self.headers) if self.headers else (len(self.rows[0]) if self.rows else 0)

    def to_records(self) -> list[dict[str, str]]:
        """Convert rows into header-keyed dictionaries."""
        if not self.headers:
            return []
        return [
            {header: row[idx] if idx < len(row) else "" for idx, header in enumerate(self.headers)}
            for row in self.rows
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "table_id": self.table_id,
            "headers": list(self.headers),
            "rows": [list(r) for r in self.rows],
            "page": self.page,
            "bbox": self.bbox.to_dict() if self.bbox else None,
            "confidence": self.confidence,
        }


@dataclass(slots=True)
class ExtractionResult:
    """Aggregated output produced by an extraction pipeline run."""

    document_id: str
    extractor_name: str
    extractor_version: str = "1.0.0"
    fields: list[ExtractedField] = field(default_factory=list)
    entities: list[ExtractedEntity] = field(default_factory=list)
    tables: list[ExtractedTable] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    duration_ms: float = 0.0
    created_at: datetime = field(default_factory=_utc_now)

    @property
    def average_confidence(self) -> float:
        scores = [f.confidence for f in self.fields] + [e.confidence for e in self.entities]
        return 0.0 if not scores else sum(scores) / len(scores)

    def get_field(self, name: str) -> ExtractedField | None:
        for item in self.fields:
            if item.name == name:
                return item
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "extractor_name": self.extractor_name,
            "extractor_version": self.extractor_version,
            "fields": [f.to_dict() for f in self.fields],
            "entities": [e.to_dict() for e in self.entities],
            "tables": [t.to_dict() for t in self.tables],
            "warnings": list(self.warnings),
            "average_confidence": self.average_confidence,
            "duration_ms": self.duration_ms,
            "created_at": self.created_at.isoformat(),
        }


@dataclass(frozen=True, slots=True)
class AuditEvent:
    """Immutable audit record capturing a document or system action."""

    action: str
    actor: str
    resource_id: str
    event_id: str = field(default_factory=lambda: _new_id("evt"))
    tenant_id: str = "default"
    outcome: str = "success"
    details: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "action": self.action,
            "actor": self.actor,
            "resource_id": self.resource_id,
            "tenant_id": self.tenant_id,
            "outcome": self.outcome,
            "details": dict(self.details),
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass(frozen=True, slots=True)
class IngestionRecord:
    """Result record for a single item processed by an ingestion pipeline."""

    source_uri: str
    source_type: IngestionSourceType
    status: DocumentStatus
    document_id: str | None = None
    sha256: str | None = None
    reason: str | None = None
    processed_at: datetime = field(default_factory=_utc_now)


@dataclass(frozen=True, slots=True)
class QuarantineRecord:
    """Record persisted when a document is placed in quarantine storage."""

    quarantine_id: str
    original_filename: str
    sha256: str
    quarantine_path: str
    reason: str
    issues: tuple[str, ...] = ()
    tenant_id: str = "default"
    quarantined_at: datetime = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "quarantine_id": self.quarantine_id,
            "original_filename": self.original_filename,
            "sha256": self.sha256,
            "quarantine_path": self.quarantine_path,
            "reason": self.reason,
            "issues": list(self.issues),
            "tenant_id": self.tenant_id,
            "quarantined_at": self.quarantined_at.isoformat(),
        }
