"""Search, grounded RAG Q&A, citation lookup, and SSE streaming API routes."""

from __future__ import annotations

import json
from typing import Any, Iterator

try:  # Optional FastAPI dependency
    from fastapi import APIRouter, HTTPException, Request
    from fastapi.responses import StreamingResponse
except ImportError:  # pragma: no cover
    APIRouter = None  # type: ignore[assignment]
    HTTPException = RuntimeError  # type: ignore[assignment,misc]
    Request = Any  # type: ignore[assignment,misc]
    StreamingResponse = None  # type: ignore[assignment]

from ..rag.pipeline import QueryPlan, RAGRequest
from ..rag.citations import CitationReport
from ..security.rbac import Action, Resource
from .app import AppContainer
from .routes_documents import _auth_from_request, _doc_to_resource
from .schemas import CitationItem, QueryRequest, QueryResponse, SearchHit, SearchRequest, SearchResponse


def format_sse_event(event: str, data: object) -> str:
    """Serialize an event name and JSON-compatible payload into SSE wire format."""
    body = json.dumps(data, ensure_ascii=False, default=str)
    return f"event: {event}\ndata: {body}\n\n"


def _citations_to_items(report: CitationReport) -> list[CitationItem]:
    return [
        CitationItem(
            label=c.label,
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            title=c.title,
            page=c.page,
            excerpt=c.excerpt,
        )
        for c in report.citations
    ]


def build_query_router(container: AppContainer) -> Any:
    """Create the FastAPI router serving search, RAG Q&A, streaming, and citation endpoints."""
    if APIRouter is None or StreamingResponse is None:
        raise RuntimeError("fastapi is required to build query routes")

    router = APIRouter(prefix="/v1", tags=["Query"])

    @router.post("/search", response_model=SearchResponse)
    async def search_documents(payload: SearchRequest, request: Request) -> SearchResponse:
        auth = _auth_from_request(container, request)
        corpus = Resource("corpus", auth.principal.tenant_id, auth.principal.tenant_id)
        container.policy.enforce(auth.principal, Action.SEARCH, corpus)

        chunks = container.store.retrieve(
            payload.query,
            top_k=payload.top_k,
            filters={"tenant_id": auth.principal.tenant_id},
        )
        hits: list[SearchHit] = []
        for chunk in chunks:
            doc = container.store.documents.get(chunk.document_id)
            if doc is None:
                continue
            if not container.policy.evaluate(auth.principal, Action.READ, _doc_to_resource(doc)).allowed:
                continue
            hits.append(
                SearchHit(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    title=chunk.title,
                    score=chunk.score,
                    snippet=chunk.text[:240],
                )
            )
        return SearchResponse(query=payload.query, hits=hits, total=len(hits))

    @router.post("/query", response_model=QueryResponse)
    async def query_rag(payload: QueryRequest, request: Request) -> QueryResponse:
        auth = _auth_from_request(container, request)
        corpus = Resource("corpus", auth.principal.tenant_id, auth.principal.tenant_id)
        container.policy.enforce(auth.principal, Action.SEARCH, corpus)

        in_decision = container.guardrails.check_input(payload.query)
        if not in_decision.allowed:
            container.audit.log(
                tenant_id=auth.principal.tenant_id,
                actor_id=auth.principal.subject_id,
                action="rag.query.blocked",
                resource_id="guardrail",
                outcome="deny",
                metadata={"violations": [v.message for v in in_decision.violations]},
            )
            raise HTTPException(
                status_code=400,
                detail="; ".join(v.message for v in in_decision.violations) or "Query blocked by policy",
            )

        rag_req = RAGRequest(
            query=payload.query,
            top_k=payload.top_k,
            max_context_tokens=payload.max_context_tokens,
            prompt_name=payload.prompt_name,
            filters={"tenant_id": auth.principal.tenant_id},
            enable_multi_hop=payload.enable_multi_hop,
            max_hops=payload.max_hops,
        )
        result = container.rag.answer(rag_req)
        out_decision = container.guardrails.check_output(
            result.answer,
            query=payload.query,
            context_text=result.packed_context.formatted_text,
            citation_report=result.citation_report,
        )
        container.audit.log(
            tenant_id=auth.principal.tenant_id,
            actor_id=auth.principal.subject_id,
            action="rag.query.completed",
            resource_id=result.prompt_fingerprint,
            outcome="success",
            metadata={
                "groundedness": result.citation_report.groundedness_score,
                "guardrail_action": out_decision.action,
                "citations": len(result.citation_report.citations),
            },
        )
        return QueryResponse(
            query=payload.query,
            answer=out_decision.sanitized_text,
            citations=_citations_to_items(result.citation_report),
            groundedness_score=result.citation_report.groundedness_score,
            guardrail_action=out_decision.action,
            violations=[v.message for v in out_decision.violations],
            provider=result.provider,
            model=result.model,
            plan_strategy=result.plan.strategy,
            timings_ms=dict(result.timings_ms),
        )

    @router.post("/query/stream")
    async def stream_query_rag(payload: QueryRequest, request: Request) -> Any:
        auth = _auth_from_request(container, request)
        corpus = Resource("corpus", auth.principal.tenant_id, auth.principal.tenant_id)
        container.policy.enforce(auth.principal, Action.SEARCH, corpus)

        in_decision = container.guardrails.check_input(payload.query)
        if not in_decision.allowed:
            raise HTTPException(status_code=400, detail="Query blocked by input guardrail")

        rag_req = RAGRequest(
            query=payload.query,
            top_k=payload.top_k,
            max_context_tokens=payload.max_context_tokens,
            prompt_name=payload.prompt_name,
            filters={"tenant_id": auth.principal.tenant_id},
            enable_multi_hop=payload.enable_multi_hop,
            max_hops=payload.max_hops,
        )

        def _event_stream() -> Iterator[str]:
            for event in container.rag.stream_answer(rag_req):
                if event.event_type == "plan" and isinstance(event.data, QueryPlan):
                    yield format_sse_event(
                        "plan",
                        {
                            "strategy": event.data.strategy,
                            "hops": [h.text for h in event.data.sub_questions],
                        },
                    )
                elif event.event_type == "delta":
                    yield format_sse_event("delta", {"text": str(event.data)})
                elif event.event_type == "report" and isinstance(event.data, CitationReport):
                    yield format_sse_event(
                        "report",
                        {
                            "groundedness_score": event.data.groundedness_score,
                            "citations": [
                                {
                                    "label": c.label,
                                    "document_id": c.document_id,
                                    "title": c.title,
                                    "page": c.page,
                                }
                                for c in event.data.citations
                            ],
                        },
                    )
            yield format_sse_event("done", {"status": "completed"})

        return StreamingResponse(_event_stream(), media_type="text/event-stream")

    @router.get("/citations/{doc_id}")
    async def get_document_citations(doc_id: str, request: Request) -> dict[str, Any]:
        auth = _auth_from_request(container, request)
        doc = container.store.documents.get(doc_id)
        if doc is None:
            raise KeyError(f"Document '{doc_id}' not found")
        container.policy.enforce(auth.principal, Action.READ, _doc_to_resource(doc))
        content = str(doc.get("content", ""))
        return {
            "document_id": doc_id,
            "title": doc.get("title", ""),
            "excerpt": content[:400],
            "character_count": len(content),
            "classification_level": doc.get("classification_level", 1),
        }

    return router
