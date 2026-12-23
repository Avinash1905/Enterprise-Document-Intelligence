"""FastAPI application factory, dependency container, and structured exception handlers."""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Callable

try:  # Optional FastAPI dependency
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
except ImportError:  # pragma: no cover
    FastAPI = None  # type: ignore[assignment]
    Request = Any  # type: ignore[assignment,misc]
    JSONResponse = None  # type: ignore[assignment]

from ..rag.guardrails import GuardrailEngine
from ..rag.llm import MockLLMProvider
from ..rag.pipeline import RAGPipeline
from ..security.audit import AuditLogger
from ..security.auth import APIKeyStore, Authenticator, AuthenticationError, JWTService
from ..security.compliance import ComplianceManager
from ..security.rbac import AuthorizationError, PolicyEngine
from .middleware import CORSPolicy, SlidingWindowRateLimiter, install_middleware


@dataclass(frozen=True)
class APIConfig:
    """Configuration for the Enterprise Document Intelligence API service."""

    title: str = "Enterprise Document Intelligence API"
    version: str = "1.0.0"
    jwt_secret: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    rate_limit_per_minute: int = 120
    cors: CORSPolicy = field(default_factory=CORSPolicy)
    enable_docs: bool = True


class InMemoryDocumentStore:
    """Simple multi-tenant in-memory store backing default API routes."""

    def __init__(self) -> None:
        self.documents: dict[str, dict[str, Any]] = {}
        self.jobs: dict[str, dict[str, Any]] = {}

    def retrieve(self, query: str, *, top_k: int = 8, filters: dict[str, Any] | None = None) -> list[Any]:
        from ..rag.prompts import ContextChunk

        terms = {t.lower() for t in query.split() if len(t) > 2}
        tenant = (filters or {}).get("tenant_id")
        scored: list[tuple[float, ContextChunk]] = []

        for doc_id, doc in self.documents.items():
            if tenant and doc.get("tenant_id") != tenant:
                continue
            content = str(doc.get("content", ""))
            lower = content.lower()
            overlap = sum(1 for t in terms if t in lower)
            if overlap == 0 and terms:
                continue
            score = overlap / max(1, len(terms))
            scored.append(
                (
                    score,
                    ContextChunk(
                        chunk_id=f"{doc_id}:c0",
                        document_id=doc_id,
                        text=content,
                        score=round(score, 4),
                        title=str(doc.get("title", "")),
                        page=1,
                    ),
                )
            )
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [chunk for _, chunk in scored[:top_k]]


@dataclass
class AppContainer:
    """Runtime dependency bundle attached to ``app.state.container``."""

    config: APIConfig
    started_at: float = field(default_factory=time.time)
    store: InMemoryDocumentStore = field(default_factory=InMemoryDocumentStore)
    audit: AuditLogger = field(default_factory=AuditLogger)
    policy: PolicyEngine = field(default_factory=PolicyEngine)
    guardrails: GuardrailEngine = field(default_factory=GuardrailEngine)
    api_keys: APIKeyStore = field(default_factory=APIKeyStore)
    compliance: ComplianceManager = field(init=False)
    authenticator: Authenticator = field(init=False)
    rag: RAGPipeline = field(init=False)

    def __post_init__(self) -> None:
        jwt_svc = JWTService(self.config.jwt_secret)
        self.authenticator = Authenticator(jwt_svc, self.api_keys)
        self.compliance = ComplianceManager(self.audit)
        self.rag = RAGPipeline(retriever=self.store, llm=MockLLMProvider())


def create_app(
    config: APIConfig | None = None,
    *,
    container: AppContainer | None = None,
    router_factories: tuple[Callable[[AppContainer], Any], ...] = (),
) -> Any:
    """Build and configure the FastAPI application instance."""
    if FastAPI is None or JSONResponse is None:
        raise RuntimeError("Install optional dependency 'fastapi' to run the HTTP server")

    cfg = config or APIConfig()
    deps = container or AppContainer(cfg)

    app = FastAPI(
        title=cfg.title,
        version=cfg.version,
        docs_url="/docs" if cfg.enable_docs else None,
        redoc_url="/redoc" if cfg.enable_docs else None,
    )
    app.state.container = deps

    limiter = SlidingWindowRateLimiter(max_requests=cfg.rate_limit_per_minute, window_seconds=60.0)
    install_middleware(app, cors=cfg.cors, rate_limiter=limiter)

    @app.exception_handler(AuthenticationError)
    async def auth_error_handler(request: Request, exc: AuthenticationError) -> Any:
        return JSONResponse(
            status_code=401,
            content={"error": "unauthorized", "message": str(exc)},
        )

    @app.exception_handler(AuthorizationError)
    async def authz_error_handler(request: Request, exc: AuthorizationError) -> Any:
        return JSONResponse(
            status_code=403,
            content={"error": "forbidden", "message": str(exc)},
        )

    @app.exception_handler(KeyError)
    async def not_found_handler(request: Request, exc: KeyError) -> Any:
        return JSONResponse(
            status_code=404,
            content={"error": "not_found", "message": str(exc)},
        )

    @app.get("/health", tags=["Health"])
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": cfg.version,
            "uptime_seconds": round(time.time() - deps.started_at, 2),
        }

    for factory in router_factories:
        app.include_router(factory(deps))

    return app
