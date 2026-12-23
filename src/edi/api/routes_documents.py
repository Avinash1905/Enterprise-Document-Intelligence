"""Document CRUD, batch ingestion, and background job status API routes."""

from __future__ import annotations

import secrets
from datetime import datetime, timezone
from typing import Any

try:  # Optional FastAPI dependency
    from fastapi import APIRouter, HTTPException, Request
except ImportError:  # pragma: no cover
    APIRouter = None  # type: ignore[assignment]
    HTTPException = RuntimeError  # type: ignore[assignment,misc]
    Request = Any  # type: ignore[assignment,misc]

from ..security.auth import AuthContext
from ..security.compliance import ComplianceRecord
from ..security.rbac import Action, Resource
from .app import AppContainer
from .schemas import DocumentCreateRequest, DocumentResponse, IngestBatchRequest, JobStatusResponse


def _auth_from_request(container: AppContainer, request: Request) -> AuthContext:
    req_id = getattr(request.state, "request_id", "")
    return container.authenticator.authenticate_headers(dict(request.headers), request_id=req_id)


def _doc_to_resource(doc: dict[str, Any]) -> Resource:
    return Resource(
        resource_type="document",
        resource_id=str(doc["document_id"]),
        tenant_id=str(doc["tenant_id"]),
        owner_id=str(doc.get("owner_id", "")),
        department=str(doc.get("department", "")),
        classification_level=int(doc.get("classification_level", 1)),
        tags=frozenset(doc.get("tags", ())),
    )


def _doc_to_response(doc: dict[str, Any]) -> DocumentResponse:
    return DocumentResponse(
        document_id=str(doc["document_id"]),
        tenant_id=str(doc["tenant_id"]),
        owner_id=str(doc["owner_id"]),
        title=str(doc["title"]),
        document_class=str(doc["document_class"]),
        classification_level=int(doc["classification_level"]),
        tags=list(doc.get("tags", ())),
        created_at=str(doc["created_at"]),
        content_length=len(str(doc.get("content", ""))),
        metadata=dict(doc.get("metadata", {})),
    )


def _persist_document(
    container: AppContainer,
    auth: AuthContext,
    payload: DocumentCreateRequest,
) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    doc_id = f"doc_{secrets.token_hex(6)}"
    doc = {
        "document_id": doc_id,
        "tenant_id": auth.principal.tenant_id,
        "owner_id": auth.principal.subject_id,
        "title": payload.title,
        "content": payload.content,
        "document_class": payload.document_class,
        "classification_level": payload.classification_level,
        "department": payload.department or auth.principal.department,
        "tags": list(payload.tags),
        "subject_ids": list(payload.subject_ids),
        "metadata": dict(payload.metadata),
        "created_at": now.isoformat(),
    }
    container.store.documents[doc_id] = doc
    container.compliance.register_document(
        ComplianceRecord(
            document_id=doc_id,
            tenant_id=auth.principal.tenant_id,
            document_class=payload.document_class,
            subject_ids=frozenset(payload.subject_ids),
            created_at=now,
            metadata=dict(payload.metadata),
        )
    )
    container.audit.log(
        tenant_id=auth.principal.tenant_id,
        actor_id=auth.principal.subject_id,
        action="document.created",
        resource_id=doc_id,
        outcome="success",
        metadata={"title": payload.title, "document_class": payload.document_class},
    )
    return doc


def build_documents_router(container: AppContainer) -> Any:
    """Create the FastAPI router serving ``/v1/documents``, ``/v1/ingest``, and ``/v1/jobs``."""
    if APIRouter is None:
        raise RuntimeError("fastapi is required to build document routes")

    router = APIRouter(prefix="/v1", tags=["Documents"])

    @router.post("/documents", response_model=DocumentResponse, status_code=201)
    async def create_document(payload: DocumentCreateRequest, request: Request) -> DocumentResponse:
        auth = _auth_from_request(container, request)
        target = Resource(
            resource_type="document",
            resource_id="new",
            tenant_id=auth.principal.tenant_id,
            owner_id=auth.principal.subject_id,
            department=payload.department or auth.principal.department,
            classification_level=payload.classification_level,
            tags=frozenset(payload.tags),
        )
        container.policy.enforce(auth.principal, Action.WRITE, target)
        doc = _persist_document(container, auth, payload)
        return _doc_to_response(doc)

    @router.get("/documents", response_model=list[DocumentResponse])
    async def list_documents(request: Request, limit: int = 50, offset: int = 0) -> list[DocumentResponse]:
        auth = _auth_from_request(container, request)
        authorized = [
            doc
            for doc in container.store.documents.values()
            if container.policy.evaluate(auth.principal, Action.READ, _doc_to_resource(doc)).allowed
        ]
        safe_offset = max(0, offset)
        safe_limit = min(max(1, limit), 200)
        return [_doc_to_response(d) for d in authorized[safe_offset : safe_offset + safe_limit]]

    @router.get("/documents/{doc_id}", response_model=DocumentResponse)
    async def get_document(doc_id: str, request: Request) -> DocumentResponse:
        auth = _auth_from_request(container, request)
        doc = container.store.documents.get(doc_id)
        if doc is None:
            raise KeyError(f"Document '{doc_id}' not found")
        container.policy.enforce(auth.principal, Action.READ, _doc_to_resource(doc))
        container.audit.log(
            tenant_id=auth.principal.tenant_id,
            actor_id=auth.principal.subject_id,
            action="document.read",
            resource_id=doc_id,
            outcome="allow",
        )
        return _doc_to_response(doc)

    @router.delete("/documents/{doc_id}", status_code=200)
    async def delete_document(doc_id: str, request: Request) -> dict[str, Any]:
        auth = _auth_from_request(container, request)
        doc = container.store.documents.get(doc_id)
        if doc is None:
            raise KeyError(f"Document '{doc_id}' not found")
        container.policy.enforce(auth.principal, Action.DELETE, _doc_to_resource(doc))

        holds = container.compliance.active_holds_for(doc["tenant_id"], doc_id)
        if holds:
            hold_ids = [h.hold_id for h in holds]
            container.audit.log(
                tenant_id=auth.principal.tenant_id,
                actor_id=auth.principal.subject_id,
                action="document.delete_blocked_legal_hold",
                resource_id=doc_id,
                outcome="deny",
                metadata={"hold_ids": hold_ids},
            )
            raise HTTPException(
                status_code=409,
                detail=f"Document '{doc_id}' is protected by active legal hold(s): {hold_ids}",
            )

        del container.store.documents[doc_id]
        container.audit.log(
            tenant_id=auth.principal.tenant_id,
            actor_id=auth.principal.subject_id,
            action="document.deleted",
            resource_id=doc_id,
            outcome="success",
        )
        return {"deleted": True, "document_id": doc_id}

    @router.post("/ingest", response_model=JobStatusResponse, status_code=202)
    async def ingest_batch(payload: IngestBatchRequest, request: Request) -> JobStatusResponse:
        auth = _auth_from_request(container, request)
        corpus = Resource("corpus", auth.principal.tenant_id, auth.principal.tenant_id)
        container.policy.enforce(auth.principal, Action.WRITE, corpus)

        if payload.idempotency_key:
            for existing in container.store.jobs.values():
                if (
                    existing.get("tenant_id") == auth.principal.tenant_id
                    and existing.get("idempotency_key") == payload.idempotency_key
                ):
                    return JobStatusResponse(**existing["response"])

        now = datetime.now(timezone.utc).isoformat()
        job_id = f"job_{secrets.token_hex(6)}"
        ingested_ids: list[str] = []
        errors: list[str] = []

        for idx, item in enumerate(payload.documents):
            try:
                doc = _persist_document(container, auth, item)
                ingested_ids.append(str(doc["document_id"]))
            except Exception as exc:
                errors.append(f"item[{idx}]: {exc}")

        status = "succeeded" if not errors else ("partial" if ingested_ids else "failed")
        response_data = {
            "job_id": job_id,
            "tenant_id": auth.principal.tenant_id,
            "status": status,
            "total_documents": len(payload.documents),
            "ingested_ids": ingested_ids,
            "errors": errors,
            "created_at": now,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        container.store.jobs[job_id] = {
            "tenant_id": auth.principal.tenant_id,
            "idempotency_key": payload.idempotency_key,
            "response": response_data,
        }
        return JobStatusResponse(**response_data)

    @router.get("/jobs/{job_id}", response_model=JobStatusResponse)
    async def get_job_status(job_id: str, request: Request) -> JobStatusResponse:
        auth = _auth_from_request(container, request)
        job = container.store.jobs.get(job_id)
        if job is None or job["tenant_id"] != auth.principal.tenant_id:
            raise KeyError(f"Ingestion job '{job_id}' not found")
        return JobStatusResponse(**job["response"])

    return router
