"""Structured logging with correlation context propagation and secret redaction."""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from datetime import UTC, datetime
import json
import logging
import re
import sys
import time
from typing import Any, TextIO
from uuid import uuid4

__all__ = [
    "ConsoleFormatter",
    "CorrelationContext",
    "JsonFormatter",
    "RedactingFilter",
    "StructuredLogger",
    "configure_logging",
    "correlation_scope",
    "get_correlation_context",
    "get_logger",
    "log_operation",
    "reset_correlation_context",
    "set_correlation_context",
]

_REDACTED = "***REDACTED***"
_RESERVED_LOG_ATTRS = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "taskName",
        "message",
    }
)
_DEFAULT_SENSITIVE_KEYS = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "api_key",
        "apikey",
        "authorization",
        "auth_token",
        "access_token",
        "refresh_token",
        "token",
        "cookie",
        "set-cookie",
        "private_key",
        "encryption_key",
        "webhook_secret",
        "ssn",
    }
)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class CorrelationContext:
    """Request/pipeline correlation metadata bound to the current execution context."""

    correlation_id: str = field(default_factory=lambda: uuid4().hex)
    trace_id: str | None = None
    span_id: str | None = None
    tenant_id: str | None = None
    document_id: str | None = None
    actor: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"correlation_id": self.correlation_id}
        if self.trace_id:
            payload["trace_id"] = self.trace_id
        if self.span_id:
            payload["span_id"] = self.span_id
        if self.tenant_id:
            payload["tenant_id"] = self.tenant_id
        if self.document_id:
            payload["document_id"] = self.document_id
        if self.actor:
            payload["actor"] = self.actor
        if self.extra:
            payload.update(self.extra)
        return payload


_correlation_var: ContextVar[CorrelationContext | None] = ContextVar(
    "edi_correlation_context", default=None
)


def get_correlation_context() -> CorrelationContext | None:
    """Return the active correlation context, if one is set."""
    return _correlation_var.get()


def set_correlation_context(context: CorrelationContext) -> Token[CorrelationContext | None]:
    """Install a correlation context and return a reset token."""
    return _correlation_var.set(context)


def reset_correlation_context(token: Token[CorrelationContext | None]) -> None:
    """Restore the previous correlation context using its token."""
    _correlation_var.reset(token)


@contextmanager
def correlation_scope(
    *,
    correlation_id: str | None = None,
    trace_id: str | None = None,
    span_id: str | None = None,
    tenant_id: str | None = None,
    document_id: str | None = None,
    actor: str | None = None,
    **extra: Any,
) -> Generator[CorrelationContext, None, None]:
    """Context manager that merges values into the active correlation context."""
    current = get_correlation_context()
    merged_extra = dict(current.extra) if current else {}
    merged_extra.update(extra)
    next_ctx = CorrelationContext(
        correlation_id=correlation_id or (current.correlation_id if current else uuid4().hex),
        trace_id=trace_id if trace_id is not None else (current.trace_id if current else None),
        span_id=span_id if span_id is not None else (current.span_id if current else None),
        tenant_id=tenant_id if tenant_id is not None else (current.tenant_id if current else None),
        document_id=document_id
        if document_id is not None
        else (current.document_id if current else None),
        actor=actor if actor is not None else (current.actor if current else None),
        extra=merged_extra,
    )
    token = set_correlation_context(next_ctx)
    try:
        yield next_ctx
    finally:
        reset_correlation_context(token)


def _redact_value(value: Any, sensitive_keys: frozenset[str], *, depth: int = 0) -> Any:
    if depth > 6:
        return value
    if isinstance(value, str):
        return _BEARER_RE.sub(rf"\1{_REDACTED}", value)
    if isinstance(value, Mapping):
        sanitized: dict[Any, Any] = {}
        for k, v in value.items():
            if isinstance(k, str) and k.lower() in sensitive_keys:
                sanitized[k] = _REDACTED
            else:
                sanitized[k] = _redact_value(v, sensitive_keys, depth=depth + 1)
        return sanitized
    if isinstance(value, list):
        return [_redact_value(item, sensitive_keys, depth=depth + 1) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item, sensitive_keys, depth=depth + 1) for item in value)
    return value


class RedactingFilter(logging.Filter):
    """Logging filter that scrubs sensitive fields and bearer tokens from records."""

    def __init__(self, extra_sensitive_keys: set[str] | frozenset[str] | None = None) -> None:
        super().__init__()
        self.sensitive_keys = (
            _DEFAULT_SENSITIVE_KEYS | frozenset(k.lower() for k in extra_sensitive_keys)
            if extra_sensitive_keys
            else _DEFAULT_SENSITIVE_KEYS
        )

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _BEARER_RE.sub(rf"\1{_REDACTED}", record.msg)
        for key in list(record.__dict__):
            if key in _RESERVED_LOG_ATTRS:
                continue
            if key.lower() in self.sensitive_keys:
                setattr(record, key, _REDACTED)
            else:
                setattr(
                    record,
                    key,
                    _redact_value(getattr(record, key), self.sensitive_keys),
                )
        return True


def _extract_extras(record: logging.LogRecord) -> dict[str, Any]:
    extras: dict[str, Any] = {}
    for key, value in record.__dict__.items():
        if key not in _RESERVED_LOG_ATTRS and not key.startswith("_"):
            extras[key] = value
    return extras


class JsonFormatter(logging.Formatter):
    """Render log records as single-line JSON documents."""

    def __init__(self, service_name: str = "edi") -> None:
        super().__init__()
        self.service_name = service_name

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "service": self.service_name,
            "logger": record.name,
            "message": record.getMessage(),
        }
        ctx = get_correlation_context()
        if ctx is not None:
            payload.update(ctx.to_dict())
        extras = _extract_extras(record)
        if extras:
            payload["fields"] = extras
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


class ConsoleFormatter(logging.Formatter):
    """Human-readable single-line formatter for local development."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
        ctx = get_correlation_context()
        cid = f" cid={ctx.correlation_id[:8]}" if ctx else ""
        extras = _extract_extras(record)
        kv = " ".join(f"{k}={v!r}" for k, v in extras.items())
        suffix = f" | {kv}" if kv else ""
        line = f"{ts}Z {record.levelname:<8} [{record.name}]{cid} {record.getMessage()}{suffix}"
        if record.exc_info:
            line = f"{line}\n{self.formatException(record.exc_info)}"
        return line


class StructuredLogger:
    """Thin wrapper over :class:`logging.Logger` accepting keyword context fields."""

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    @property
    def name(self) -> str:
        return self._logger.name

    def _emit(self, level: int, message: str, exc_info: Any = None, **fields: Any) -> None:
        if self._logger.isEnabledFor(level):
            self._logger.log(level, message, exc_info=exc_info, extra=fields)

    def debug(self, message: str, **fields: Any) -> None:
        self._emit(logging.DEBUG, message, **fields)

    def info(self, message: str, **fields: Any) -> None:
        self._emit(logging.INFO, message, **fields)

    def warning(self, message: str, **fields: Any) -> None:
        self._emit(logging.WARNING, message, **fields)

    def error(self, message: str, exc_info: Any = None, **fields: Any) -> None:
        self._emit(logging.ERROR, message, exc_info=exc_info, **fields)

    def critical(self, message: str, exc_info: Any = None, **fields: Any) -> None:
        self._emit(logging.CRITICAL, message, exc_info=exc_info, **fields)


def configure_logging(
    *,
    level: str | int = "INFO",
    fmt: str = "json",
    service_name: str = "edi",
    stream: TextIO | None = None,
    extra_sensitive_keys: set[str] | frozenset[str] | None = None,
) -> logging.Logger:
    """Configure the root ``edi`` logger with redaction and structured formatting."""
    logger = logging.getLogger("edi")
    logger.setLevel(level.upper() if isinstance(level, str) else level)
    logger.propagate = False
    logger.handlers.clear()

    handler = logging.StreamHandler(stream or sys.stderr)
    handler.addFilter(RedactingFilter(extra_sensitive_keys=extra_sensitive_keys))
    if fmt.lower() == "console":
        handler.setFormatter(ConsoleFormatter())
    else:
        handler.setFormatter(JsonFormatter(service_name=service_name))
    logger.addHandler(handler)
    return logger


def get_logger(name: str) -> StructuredLogger:
    """Return a :class:`StructuredLogger` scoped under the ``edi`` hierarchy."""
    qualified = name if name.startswith("edi.") or name == "edi" else f"edi.{name}"
    return StructuredLogger(logging.getLogger(qualified))


@contextmanager
def log_operation(
    logger: StructuredLogger,
    operation: str,
    **fields: Any,
) -> Generator[None, None, None]:
    """Log start, completion duration, or failure for a named operation."""
    started = time.perf_counter()
    logger.debug(f"{operation}.started", operation=operation, **fields)
    try:
        yield
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.error(
            f"{operation}.failed",
            exc_info=True,
            operation=operation,
            duration_ms=round(elapsed_ms, 2),
            error_type=type(exc).__name__,
            **fields,
        )
        raise
    else:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.info(
            f"{operation}.completed",
            operation=operation,
            duration_ms=round(elapsed_ms, 2),
            **fields,
        )
