"""Request/response schemas and OpenAPI tag metadata for the EDI HTTP API."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

try:  # Optional Pydantic v2 dependency
    from pydantic import BaseModel, Field  # type: ignore[import-not-found]
    HAS_PYDANTIC = True
except ImportError:  # pragma: no cover
    BaseModel = object  # type: ignore[assignment,misc]
    Field = None  # type: ignore[assignment]
    HAS_PYDANTIC = False


OPENAPI_TAGS: list[dict[str, str]] = [
    {"name": "Health", "description": "Liveness, readiness, and service telemetry probes."},
    {"name": "Documents", "description": "Document CRUD, ingestion pipelines, and job status."},
    {"name": "Query", "description": "Hybrid search, grounded RAG Q&A, citations, and SSE streaming."},
    {"name": "Admin", "description": "Audit chain verification, legal holds, retention, and GDPR workflows."},
]


if HAS_PYDANTIC:

    class DocumentCreateRequest(BaseModel):
        title: str = Field(..., min_length=1, max_length=512)
        content: str = Field(..., min_length=1)
        document_class: str = Field(default="general", max_length=64)
        classification_level: int = Field(default=1, ge=1, le=5)
        department: str = Field(default="")
        tags: list[str] = Field(default_factory=list)
        subject_ids: list[str] = Field(default_factory=list)
        metadata: dict[str, Any] = Field(default_factory=dict)

    class DocumentResponse(BaseModel):
        document_id: str
        tenant_id: str
        owner_id: str
        title: str
        document_class: str
        classification_level: int
        tags: list[str] = Field(default_factory=list)
        created_at: str
        content_length: int
        metadata: dict[str, Any] = Field(default_factory=dict)

    class IngestBatchRequest(BaseModel):
        documents: list[DocumentCreateRequest] = Field(..., min_length=1, max_length=500)
        idempotency_key: str | None = None

    class JobStatusResponse(BaseModel):
        job_id: str
        tenant_id: str
        status: str
        total_documents: int
        ingested_ids: list[str] = Field(default_factory=list)
        errors: list[str] = Field(default_factory=list)
        created_at: str
        updated_at: str

    class SearchRequest(BaseModel):
        query: str = Field(..., min_length=1, max_length=2000)
        top_k: int = Field(default=8, ge=1, le=50)

    class SearchHit(BaseModel):
        chunk_id: str
        document_id: str
        title: str
        score: float
        snippet: str

    class SearchResponse(BaseModel):
        query: str
        hits: list[SearchHit]
        total: int

    class CitationItem(BaseModel):
        label: str
        chunk_id: str
        document_id: str
        title: str
        page: int | None = None
        excerpt: str

    class QueryRequest(BaseModel):
        query: str = Field(..., min_length=1, max_length=4000)
        top_k: int = Field(default=8, ge=1, le=30)
        max_context_tokens: int = Field(default=3000, ge=256, le=32000)
        enable_multi_hop: bool = True
        max_hops: int = Field(default=3, ge=1, le=5)
        prompt_name: str = "rag.qa"

    class QueryResponse(BaseModel):
        query: str
        answer: str
        citations: list[CitationItem]
        groundedness_score: float
        guardrail_action: str
        violations: list[str] = Field(default_factory=list)
        provider: str
        model: str
        plan_strategy: str
        timings_ms: dict[str, float] = Field(default_factory=dict)

    class LegalHoldRequest(BaseModel):
        hold_id: str = Field(..., min_length=1, max_length=128)
        reason: str = Field(..., min_length=1, max_length=1000)
        document_ids: list[str] = Field(default_factory=list)

    class GDPRRequest(BaseModel):
        subject_id: str = Field(..., min_length=1, max_length=256)

    class AuditVerifyResponse(BaseModel):
        valid: bool
        checked_count: int
        merkle_root: str
        broken_at_sequence: int | None = None
        error: str = ""

    class HealthResponse(BaseModel):
        status: str
        version: str
        uptime_seconds: float

else:

    @dataclass
    class DocumentCreateRequest:  # type: ignore[no-redef]
        title: str
        content: str
        document_class: str = "general"
        classification_level: int = 1
        department: str = ""
        tags: list[str] = field(default_factory=list)
        subject_ids: list[str] = field(default_factory=list)
        metadata: dict[str, Any] = field(default_factory=dict)

        def model_dump(self) -> dict[str, Any]:
            return asdict(self)

    @dataclass
    class DocumentResponse:  # type: ignore[no-redef]
        document_id: str
        tenant_id: str
        owner_id: str
        title: str
        document_class: str
        classification_level: int
        created_at: str
        content_length: int
        tags: list[str] = field(default_factory=list)
        metadata: dict[str, Any] = field(default_factory=dict)

    @dataclass
    class IngestBatchRequest:  # type: ignore[no-redef]
        documents: list[DocumentCreateRequest]
        idempotency_key: str | None = None

    @dataclass
    class JobStatusResponse:  # type: ignore[no-redef]
        job_id: str
        tenant_id: str
        status: str
        total_documents: int
        created_at: str
        updated_at: str
        ingested_ids: list[str] = field(default_factory=list)
        errors: list[str] = field(default_factory=list)

    @dataclass
    class SearchRequest:  # type: ignore[no-redef]
        query: str
        top_k: int = 8

    @dataclass
    class SearchHit:  # type: ignore[no-redef]
        chunk_id: str
        document_id: str
        title: str
        score: float
        snippet: str

    @dataclass
    class SearchResponse:  # type: ignore[no-redef]
        query: str
        hits: list[SearchHit]
        total: int

    @dataclass
    class CitationItem:  # type: ignore[no-redef]
        label: str
        chunk_id: str
        document_id: str
        title: str
        excerpt: str
        page: int | None = None

    @dataclass
    class QueryRequest:  # type: ignore[no-redef]
        query: str
        top_k: int = 8
        max_context_tokens: int = 3000
        enable_multi_hop: bool = True
        max_hops: int = 3
        prompt_name: str = "rag.qa"

    @dataclass
    class QueryResponse:  # type: ignore[no-redef]
        query: str
        answer: str
        citations: list[CitationItem]
        groundedness_score: float
        guardrail_action: str
        provider: str
        model: str
        plan_strategy: str
        violations: list[str] = field(default_factory=list)
        timings_ms: dict[str, float] = field(default_factory=dict)

    @dataclass
    class LegalHoldRequest:  # type: ignore[no-redef]
        hold_id: str
        reason: str
        document_ids: list[str] = field(default_factory=list)

    @dataclass
    class GDPRRequest:  # type: ignore[no-redef]
        subject_id: str

    @dataclass
    class AuditVerifyResponse:  # type: ignore[no-redef]
        valid: bool
        checked_count: int
        merkle_root: str
        broken_at_sequence: int | None = None
        error: str = ""

    @dataclass
    class HealthResponse:  # type: ignore[no-redef]
        status: str
        version: str
        uptime_seconds: float
