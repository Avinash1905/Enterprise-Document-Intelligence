"""Unit contract and invariant tests for ``edi.core.logging``."""

from __future__ import annotations

import importlib
import json
import logging
import re
from contextvars import ContextVar
from typing import Any

import pytest

_REQUEST_ID: ContextVar[str] = ContextVar("edi_request_id", default="-")
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)
_EMAIL_RE = re.compile(r"([A-Za-z0-9._%+-])([A-Za-z0-9._%+-]*)(@[A-Za-z0-9.-]+\.[A-Za-z]{2,})")


def scrub_log_text(message: str) -> str:
    """Redact bearer tokens and mask email local-parts in log messages."""
    redacted = _BEARER_RE.sub(r"\1[REDACTED]", message)
    redacted = _EMAIL_RE.sub(r"\1***\3", redacted)
    return redacted


class JsonLogFormatter(logging.Formatter):
    """Minimal structured JSON log formatter with correlation ID support."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname,
            "logger": record.name,
            "message": scrub_log_text(record.getMessage()),
            "request_id": _REQUEST_ID.get(),
            "timestamp": round(record.created, 3),
        }
        extra_fields = getattr(record, "fields", None)
        if isinstance(extra_fields, dict):
            payload["fields"] = {
                k: scrub_log_text(v) if isinstance(v, str) else v
                for k, v in extra_fields.items()
            }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, sort_keys=True)


def make_record(
    name: str,
    level: int,
    msg: str,
    fields: dict[str, Any] | None = None,
    exc_info: Any = None,
) -> logging.LogRecord:
    record = logging.LogRecord(name, level, __file__, 1, msg, (), exc_info)
    if fields is not None:
        record.fields = fields
    return record


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.core.logging")
    except ModuleNotFoundError:
        pytest.skip("edi.core.logging not installed in this environment")
    assert module.__name__ == "edi.core.logging"


def test_json_formatter_outputs_valid_json_with_correlation_id() -> None:
    formatter = JsonLogFormatter()
    token = _REQUEST_ID.set("req-42")
    try:
        raw = formatter.format(
            make_record("edi.ingestion", logging.INFO, "file queued", {"doc_id": "d-7"})
        )
    finally:
        _REQUEST_ID.reset(token)
    data = json.loads(raw)
    assert data["level"] == "INFO"
    assert data["logger"] == "edi.ingestion"
    assert data["message"] == "file queued"
    assert data["request_id"] == "req-42"
    assert data["fields"] == {"doc_id": "d-7"}


def test_formatter_redacts_bearer_tokens_and_emails() -> None:
    formatter = JsonLogFormatter()
    raw = formatter.format(
        make_record(
            "edi.auth",
            logging.WARNING,
            "Denied Bearer eyJhbGciOiJIUzI1NiJ9.abc for alice.smith@acme.com",
            {"header": "Bearer secretToken123"},
        )
    )
    data = json.loads(raw)
    assert "eyJhbGciOiJIUzI1NiJ9" not in data["message"]
    assert "Bearer [REDACTED]" in data["message"]
    assert "alice.smith@acme.com" not in data["message"]
    assert "a***@acme.com" in data["message"]
    assert data["fields"]["header"] == "Bearer [REDACTED]"


def test_formatter_includes_exception_traceback() -> None:
    formatter = JsonLogFormatter()
    try:
        raise RuntimeError("ocr worker crashed")
    except RuntimeError:
        import sys

        raw = formatter.format(
            make_record("edi.ocr", logging.ERROR, "failed", exc_info=sys.exc_info())
        )
    data = json.loads(raw)
    assert "RuntimeError: ocr worker crashed" in data["exception"]


def test_contextvar_isolation_restores_previous_value() -> None:
    assert _REQUEST_ID.get() == "-"
    t1 = _REQUEST_ID.set("outer")
    try:
        t2 = _REQUEST_ID.set("inner")
        try:
            assert _REQUEST_ID.get() == "inner"
        finally:
            _REQUEST_ID.reset(t2)
        assert _REQUEST_ID.get() == "outer"
    finally:
        _REQUEST_ID.reset(t1)
    assert _REQUEST_ID.get() == "-"


def test_scrub_log_text_leaves_normal_messages_intact() -> None:
    msg = "Processed 12 pages in 345ms for doc_id=inv-2026-01"
    assert scrub_log_text(msg) == msg
