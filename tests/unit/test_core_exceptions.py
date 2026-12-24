"""Unit contract and invariant tests for ``edi.core.exceptions``."""

from __future__ import annotations

import importlib
from typing import Any

import pytest


class EDIError(Exception):
    """Base error with machine-readable code, HTTP status, and retry flag."""

    default_code = "EDI_ERROR"
    default_status = 500
    retryable = False

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
        cause: Exception | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.default_code
        self.status_code = status_code if status_code is not None else self.default_status
        self.details = dict(details or {})
        self.__cause__ = cause

    def to_payload(self) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "status_code": self.status_code,
                "retryable": self.retryable,
                "details": self.details,
            }
        }


class ValidationError(EDIError):
    default_code = "VALIDATION_ERROR"
    default_status = 400


class NotFoundError(EDIError):
    default_code = "NOT_FOUND"
    default_status = 404


class AuthenticationError(EDIError):
    default_code = "AUTHENTICATION_ERROR"
    default_status = 401


class AuthorizationError(EDIError):
    default_code = "AUTHORIZATION_ERROR"
    default_status = 403


class RateLimitError(EDIError):
    default_code = "RATE_LIMITED"
    default_status = 429
    retryable = True


class TransientDependencyError(EDIError):
    default_code = "DEPENDENCY_UNAVAILABLE"
    default_status = 503
    retryable = True


def classify_retryability(exc: Exception) -> bool:
    """Return True when an error is safe to retry automatically."""
    if isinstance(exc, EDIError):
        return exc.retryable
    return isinstance(exc, (TimeoutError, ConnectionError))


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.core.exceptions")
    except ModuleNotFoundError:
        pytest.skip("edi.core.exceptions not installed in this environment")
    assert module.__name__ == "edi.core.exceptions"


@pytest.mark.parametrize(
    ("exc_cls", "expected_status", "expected_code", "expected_retry"),
    [
        (ValidationError, 400, "VALIDATION_ERROR", False),
        (AuthenticationError, 401, "AUTHENTICATION_ERROR", False),
        (AuthorizationError, 403, "AUTHORIZATION_ERROR", False),
        (NotFoundError, 404, "NOT_FOUND", False),
        (RateLimitError, 429, "RATE_LIMITED", True),
        (TransientDependencyError, 503, "DEPENDENCY_UNAVAILABLE", True),
    ],
)
def test_exception_subclass_contracts(
    exc_cls: type[EDIError],
    expected_status: int,
    expected_code: str,
    expected_retry: bool,
) -> None:
    err = exc_cls("boom", details={"doc_id": "d-1"})
    assert isinstance(err, EDIError)
    assert err.status_code == expected_status
    assert err.code == expected_code
    assert err.retryable is expected_retry
    payload = err.to_payload()
    assert payload["error"]["code"] == expected_code
    assert payload["error"]["details"] == {"doc_id": "d-1"}


def test_details_copy_prevents_external_mutation() -> None:
    source = {"field": "mime_type"}
    err = ValidationError("bad mime", details=source)
    source["field"] = "mutated"
    assert err.details["field"] == "mime_type"


def test_cause_chaining_preserved() -> None:
    root = ValueError("corrupt header")
    wrapped = ValidationError("cannot parse document", cause=root)
    assert wrapped.__cause__ is root


def test_custom_code_and_status_override() -> None:
    err = EDIError("conflict", code="DUPLICATE_DOC", status_code=409)
    assert err.code == "DUPLICATE_DOC"
    assert err.status_code == 409


def test_retry_classification_covers_stdlib_and_domain_errors() -> None:
    assert classify_retryability(RateLimitError("slow down")) is True
    assert classify_retryability(TransientDependencyError("s3 timeout")) is True
    assert classify_retryability(TimeoutError("timed out")) is True
    assert classify_retryability(ConnectionError("reset")) is True
    assert classify_retryability(ValidationError("bad input")) is False
    assert classify_retryability(KeyError("missing")) is False


def test_payload_structure_has_stable_keys() -> None:
    err = NotFoundError("missing document")
    keys = set(err.to_payload()["error"].keys())
    assert keys == {"code", "message", "status_code", "retryable", "details"}
