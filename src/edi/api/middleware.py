"""API middleware: request tracing, sliding-window rate limiting, CORS, and security headers."""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Mapping

try:  # Optional FastAPI/Starlette dependencies
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
except ImportError:  # pragma: no cover
    FastAPI = None  # type: ignore[assignment]
    Request = Any  # type: ignore[assignment,misc]
    CORSMiddleware = None  # type: ignore[assignment]
    JSONResponse = None  # type: ignore[assignment]


SECURITY_HEADERS: Mapping[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Cache-Control": "no-store",
}


@dataclass(frozen=True)
class CORSPolicy:
    """Explicit CORS settings applied to the FastAPI application."""

    allow_origins: tuple[str, ...] = ("*",)
    allow_methods: tuple[str, ...] = ("GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS")
    allow_headers: tuple[str, ...] = ("Authorization", "Content-Type", "X-API-Key", "X-Request-ID")
    allow_credentials: bool = False
    max_age: int = 600


@dataclass(frozen=True)
class RateLimitDecision:
    """Outcome of checking a client key against the sliding window limiter."""

    allowed: bool
    limit: int
    remaining: int
    reset_after_seconds: float


class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window log rate limiter."""

    def __init__(self, *, max_requests: int = 120, window_seconds: float = 60.0) -> None:
        if max_requests <= 0 or window_seconds <= 0:
            raise ValueError("max_requests and window_seconds must be positive")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, client_key: str, *, now: float | None = None) -> RateLimitDecision:
        ts = now if now is not None else time.monotonic()
        cutoff = ts - self.window_seconds
        with self._lock:
            bucket = self._hits.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                reset_after = max(0.0, self.window_seconds - (ts - bucket[0]))
                return RateLimitDecision(
                    allowed=False,
                    limit=self.max_requests,
                    remaining=0,
                    reset_after_seconds=round(reset_after, 3),
                )
            bucket.append(ts)
            remaining = self.max_requests - len(bucket)
            return RateLimitDecision(
                allowed=True,
                limit=self.max_requests,
                remaining=remaining,
                reset_after_seconds=self.window_seconds,
            )

    def reset(self, client_key: str | None = None) -> None:
        with self._lock:
            if client_key is None:
                self._hits.clear()
            else:
                self._hits.pop(client_key, None)


def extract_client_key(headers: Mapping[str, str], client_host: str = "unknown") -> str:
    lower = {k.lower(): v for k, v in headers.items()}
    if lower.get("x-api-key"):
        return "key:" + lower["x-api-key"].split(".", 1)[0]
    auth = lower.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return "bearer:" + auth[7:23]
    forwarded = lower.get("x-forwarded-for", "").split(",")[0].strip()
    return f"ip:{forwarded or client_host}"


def install_middleware(
    app: Any,
    *,
    cors: CORSPolicy | None = None,
    rate_limiter: SlidingWindowRateLimiter | None = None,
    exempt_paths: frozenset[str] = frozenset({"/health", "/ready", "/docs", "/openapi.json"}),
) -> None:
    """Attach CORS, tracing, security headers, and rate-limiting middleware to FastAPI."""
    if FastAPI is None or CORSMiddleware is None or JSONResponse is None:
        raise RuntimeError("fastapi is required to install HTTP middleware")

    cors_cfg = cors or CORSPolicy()
    limiter = rate_limiter or SlidingWindowRateLimiter()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cors_cfg.allow_origins),
        allow_credentials=cors_cfg.allow_credentials,
        allow_methods=list(cors_cfg.allow_methods),
        allow_headers=list(cors_cfg.allow_headers),
        max_age=cors_cfg.max_age,
    )

    @app.middleware("http")
    async def request_guard_middleware(request: Request, call_next: Callable[[Request], Any]) -> Any:
        request_id = request.headers.get("x-request-id") or f"req_{uuid.uuid4().hex[:12]}"
        request.state.request_id = request_id
        start = time.perf_counter()

        if request.url.path not in exempt_paths:
            host = request.client.host if request.client else "unknown"
            key = extract_client_key(dict(request.headers), host)
            decision = limiter.check(key)
            if not decision.allowed:
                resp = JSONResponse(
                    status_code=429,
                    content={
                        "error": "rate_limit_exceeded",
                        "message": f"Exceeded {decision.limit} requests per window",
                        "request_id": request_id,
                    },
                    headers={
                        "Retry-After": str(max(1, int(decision.reset_after_seconds))),
                        "X-RateLimit-Limit": str(decision.limit),
                        "X-RateLimit-Remaining": "0",
                        "X-Request-ID": request_id,
                        **SECURITY_HEADERS,
                    },
                )
                return resp
            remaining_hdr = str(decision.remaining)
        else:
            remaining_hdr = str(limiter.max_requests)

        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        response.headers["X-RateLimit-Limit"] = str(limiter.max_requests)
        response.headers["X-RateLimit-Remaining"] = remaining_hdr
        for header, value in SECURITY_HEADERS.items():
            response.headers.setdefault(header, value)
        return response
