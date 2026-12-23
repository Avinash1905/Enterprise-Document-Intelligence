"""Admin, compliance, tamper-evident audit, readiness, and metrics API routes."""

from __future__ import annotations

import time
from dataclasses import asdict
from typing import Any

try:  # Optional FastAPI dependency
    from fastapi import APIRouter, Request
except ImportError:  # pragma: no cover
    APIRouter = None  # type: ignore[assignment]
    Request = Any  # type: ignore[assignment,misc]

from ..security.compliance import LegalHold
from ..security.rbac import Action, Resource
from .app import AppContainer
from .routes_documents import _auth_from_request
from .schemas import AuditVerifyResponse, GDPRRequest, LegalHoldRequest


def build_admin_router(container: AppContainer) -> Any:
    """Create the FastAPI router for admin, compliance, audit, readiness, and metrics."""
    if APIRouter is None:
        raise RuntimeError("fastapi is required to build admin routes")

    router = APIRouter(tags=["Admin"])

    @router.get("/ready", tags=["Health"])
    async def readiness() -> dict[str, Any]:
        chain = container.audit.verify_chain()
        return {
            "ready": chain.valid,
            "audit_chain_valid": chain.valid,
            "documents_indexed": len(container.store.documents),
        }

    @router.get("/metrics", tags=["Health"])
    async def metrics() -> dict[str, Any]:
        return {
            "uptime_seconds": round(time.time() - container.started_at, 2),
            "documents_total": len(container.store.documents),
            "jobs_total": len(container.store.jobs),
            "audit_records_total": len(container.audit.store.all_records()),
        }

    @router.get("/v1/admin/audit")
    async def list_audit_events(
        request: Request,
        actor_id: str | None = None,
        action: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        auth = _auth_from_request(container, request)
        sys_res = Resource("system", "audit", auth.principal.tenant_id)
        container.policy.enforce(auth.principal, Action.ADMIN_AUDIT, sys_res)
        records = container.audit.query(
            tenant_id=auth.principal.tenant_id,
            actor_id=actor_id,
            action=action,
            limit=min(max(1, limit), 500),
        )
        return [r.to_dict() for r in records]

    @router.get("/v1/admin/audit/verify", response_model=AuditVerifyResponse)
    async def verify_audit_chain(request: Request) -> AuditVerifyResponse:
        auth = _auth_from_request(container, request)
        sys_res = Resource("system", "audit", auth.principal.tenant_id)
        container.policy.enforce(auth.principal, Action.ADMIN_AUDIT, sys_res)
        res = container.audit.verify_chain()
        return AuditVerifyResponse(
            valid=res.valid,
            checked_count=res.checked_count,
            merkle_root=res.merkle_root,
            broken_at_sequence=res.broken_at_sequence,
            error=res.error,
        )

    @router.post("/v1/admin/compliance/holds", status_code=201)
    async def place_legal_hold(payload: LegalHoldRequest, request: Request) -> dict[str, Any]:
        auth = _auth_from_request(container, request)
        sys_res = Resource("system", "compliance", auth.principal.tenant_id)
        container.policy.enforce(auth.principal, Action.ADMIN_COMPLIANCE, sys_res)

        hold = LegalHold(
            hold_id=payload.hold_id,
            tenant_id=auth.principal.tenant_id,
            reason=payload.reason,
            placed_by=auth.principal.subject_id,
            document_ids=frozenset(payload.document_ids),
        )
        container.compliance.place_hold(hold)
        return {
            "hold_id": hold.hold_id,
            "tenant_id": hold.tenant_id,
            "active": hold.active,
            "document_ids": sorted(hold.document_ids),
        }

    @router.delete("/v1/admin/compliance/holds/{hold_id}")
    async def release_legal_hold(hold_id: str, request: Request) -> dict[str, Any]:
        auth = _auth_from_request(container, request)
        sys_res = Resource("system", "compliance", auth.principal.tenant_id)
        container.policy.enforce(auth.principal, Action.ADMIN_COMPLIANCE, sys_res)
        released = container.compliance.release_hold(hold_id, released_by=auth.principal.subject_id)
        if not released:
            raise KeyError(f"Active legal hold '{hold_id}' not found")
        return {"hold_id": hold_id, "released": True}

    @router.get("/v1/admin/compliance/purge-candidates")
    async def purge_candidates(request: Request) -> list[dict[str, Any]]:
        auth = _auth_from_request(container, request)
        sys_res = Resource("system", "compliance", auth.principal.tenant_id)
        container.policy.enforce(auth.principal, Action.ADMIN_COMPLIANCE, sys_res)
        items = container.compliance.find_purge_candidates(tenant_id=auth.principal.tenant_id)
        return [
            {
                "document_id": item.document_id,
                "action": item.action,
                "expires_at": item.expires_at.isoformat() if item.expires_at else None,
                "reason": item.reason,
            }
            for item in items
        ]

    @router.post("/v1/admin/compliance/gdpr/export")
    async def gdpr_export(payload: GDPRRequest, request: Request) -> dict[str, Any]:
        auth = _auth_from_request(container, request)
        sys_res = Resource("system", "compliance", auth.principal.tenant_id)
        container.policy.enforce(auth.principal, Action.ADMIN_COMPLIANCE, sys_res)
        bundle = container.compliance.export_subject_data(
            tenant_id=auth.principal.tenant_id,
            subject_id=payload.subject_id,
            requested_by=auth.principal.subject_id,
        )
        return asdict(bundle)

    @router.post("/v1/admin/compliance/gdpr/erase")
    async def gdpr_erase(payload: GDPRRequest, request: Request) -> dict[str, Any]:
        auth = _auth_from_request(container, request)
        sys_res = Resource("system", "compliance", auth.principal.tenant_id)
        container.policy.enforce(auth.principal, Action.ADMIN_COMPLIANCE, sys_res)
        return container.compliance.erase_subject(
            tenant_id=auth.principal.tenant_id,
            subject_id=payload.subject_id,
            requested_by=auth.principal.subject_id,
        )

    return router
