"""Structured exception hierarchy and machine-readable error codes for EDI.

Every domain error inherits from :class:`EDIError`, carrying a stable
:class:`ErrorCode`, HTTP status mapping, retryability hint, severity, and
structured diagnostic details suitable for API responses and structured logs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

__all__ = [
    "AuthenticationError",
    "AuthorizationError",
    "CacheError",
    "CircuitOpenError",
    "ConfigurationError",
    "ConflictError",
    "ConnectorError",
    "DependencyResolutionError",
    "DuplicateDocumentError",
    "EDIError",
    "EDITimeoutError",
    "ErrorCode",
    "ErrorSeverity",
    "IngestionError",
    "NotFoundError",
    "ProcessingError",
    "QuarantineError",
    "RateLimitError",
    "RegistryError",
    "RetryExhaustedError",
    "UnsupportedMediaTypeError",
    "ValidationError",
    "VirusScanError",
    "error_class_for_code",
    "wrap_exception",
]


class ErrorSeverity(StrEnum):
    """Operational severity associated with an exception."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ErrorCode(StrEnum):
    """Stable machine-readable error codes across EDI subsystems."""

    INTERNAL_ERROR = "EDI_1000"
    CONFIGURATION_ERROR = "EDI_1001"
    VALIDATION_ERROR = "EDI_1002"
    NOT_FOUND = "EDI_1003"
    CONFLICT = "EDI_1004"
    AUTHENTICATION_FAILED = "EDI_1005"
    AUTHORIZATION_DENIED = "EDI_1006"
    RATE_LIMITED = "EDI_1007"
    TIMEOUT = "EDI_1008"

    CONNECTOR_ERROR = "EDI_2000"
    INGESTION_ERROR = "EDI_2001"
    DUPLICATE_DOCUMENT = "EDI_2002"
    UNSUPPORTED_MEDIA_TYPE = "EDI_2003"
    QUARANTINED = "EDI_2004"
    VIRUS_DETECTED = "EDI_2005"

    REGISTRY_ERROR = "EDI_3000"
    DEPENDENCY_ERROR = "EDI_3001"
    CIRCUIT_OPEN = "EDI_3002"
    RETRY_EXHAUSTED = "EDI_3003"
    CACHE_ERROR = "EDI_3004"
    PROCESSING_ERROR = "EDI_4000"


@dataclass(frozen=True, slots=True)
class ErrorDescriptor:
    """Default metadata bound to an :class:`ErrorCode`."""

    http_status: int
    retryable: bool
    severity: ErrorSeverity
    summary: str
    extra: dict[str, Any] = field(default_factory=dict)


ERROR_DESCRIPTORS: dict[ErrorCode, ErrorDescriptor] = {
    ErrorCode.INTERNAL_ERROR: ErrorDescriptor(500, False, ErrorSeverity.CRITICAL, "Internal error"),
    ErrorCode.CONFIGURATION_ERROR: ErrorDescriptor(500, False, ErrorSeverity.CRITICAL, "Invalid configuration"),
    ErrorCode.VALIDATION_ERROR: ErrorDescriptor(400, False, ErrorSeverity.LOW, "Validation failed"),
    ErrorCode.NOT_FOUND: ErrorDescriptor(404, False, ErrorSeverity.LOW, "Resource not found"),
    ErrorCode.CONFLICT: ErrorDescriptor(409, False, ErrorSeverity.MEDIUM, "Resource conflict"),
    ErrorCode.AUTHENTICATION_FAILED: ErrorDescriptor(401, False, ErrorSeverity.MEDIUM, "Authentication failed"),
    ErrorCode.AUTHORIZATION_DENIED: ErrorDescriptor(403, False, ErrorSeverity.MEDIUM, "Authorization denied"),
    ErrorCode.RATE_LIMITED: ErrorDescriptor(429, True, ErrorSeverity.MEDIUM, "Rate limit exceeded"),
    ErrorCode.TIMEOUT: ErrorDescriptor(504, True, ErrorSeverity.HIGH, "Operation timed out"),
    ErrorCode.CONNECTOR_ERROR: ErrorDescriptor(502, True, ErrorSeverity.HIGH, "Connector failure"),
    ErrorCode.INGESTION_ERROR: ErrorDescriptor(500, True, ErrorSeverity.HIGH, "Ingestion failure"),
    ErrorCode.DUPLICATE_DOCUMENT: ErrorDescriptor(409, False, ErrorSeverity.LOW, "Duplicate document"),
    ErrorCode.UNSUPPORTED_MEDIA_TYPE: ErrorDescriptor(415, False, ErrorSeverity.LOW, "Unsupported media type"),
    ErrorCode.QUARANTINED: ErrorDescriptor(422, False, ErrorSeverity.MEDIUM, "Document quarantined"),
    ErrorCode.VIRUS_DETECTED: ErrorDescriptor(422, False, ErrorSeverity.CRITICAL, "Malware signature detected"),
    ErrorCode.REGISTRY_ERROR: ErrorDescriptor(500, False, ErrorSeverity.HIGH, "Plugin registry error"),
    ErrorCode.DEPENDENCY_ERROR: ErrorDescriptor(500, False, ErrorSeverity.HIGH, "Dependency resolution failed"),
    ErrorCode.CIRCUIT_OPEN: ErrorDescriptor(503, True, ErrorSeverity.HIGH, "Circuit breaker open"),
    ErrorCode.RETRY_EXHAUSTED: ErrorDescriptor(503, False, ErrorSeverity.HIGH, "Retry attempts exhausted"),
    ErrorCode.CACHE_ERROR: ErrorDescriptor(500, True, ErrorSeverity.MEDIUM, "Cache operation failed"),
    ErrorCode.PROCESSING_ERROR: ErrorDescriptor(500, False, ErrorSeverity.HIGH, "Document processing failed"),
}


class EDIError(Exception):
    """Base class for all structured Enterprise Document Intelligence errors."""

    default_code: ErrorCode = ErrorCode.INTERNAL_ERROR

    def __init__(
        self,
        message: str,
        *,
        code: ErrorCode | None = None,
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
        retryable: bool | None = None,
        http_status: int | None = None,
        severity: ErrorSeverity | None = None,
        correlation_id: str | None = None,
    ) -> None:
        self.code = code or self.default_code
        descriptor = ERROR_DESCRIPTORS[self.code]
        self.message = message
        self.details: dict[str, Any] = dict(details) if details else {}
        self.cause = cause
        self.retryable = descriptor.retryable if retryable is None else retryable
        self.http_status = descriptor.http_status if http_status is None else http_status
        self.severity = descriptor.severity if severity is None else severity
        self.correlation_id = correlation_id
        self.occurred_at = datetime.now(tz=UTC)
        super().__init__(message)
        if cause is not None:
            self.__cause__ = cause

    def with_context(self, **kwargs: Any) -> EDIError:
        """Attach additional structured diagnostic context in place and return self."""
        self.details.update(kwargs)
        return self

    def to_dict(self, *, include_cause: bool = False) -> dict[str, Any]:
        """Serialize the error into an API- and log-friendly dictionary."""
        payload: dict[str, Any] = {
            "error": {
                "code": self.code.value,
                "type": type(self).__name__,
                "message": self.message,
                "severity": self.severity.value,
                "http_status": self.http_status,
                "retryable": self.retryable,
                "occurred_at": self.occurred_at.isoformat(),
                "details": self.details,
            }
        }
        if self.correlation_id is not None:
            payload["error"]["correlation_id"] = self.correlation_id
        if include_cause and self.cause is not None:
            payload["error"]["cause"] = f"{type(self.cause).__name__}: {self.cause}"
        return payload

    def __str__(self) -> str:
        return f"[{self.code.value}] {self.message}"

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(code={self.code!r}, message={self.message!r}, "
            f"retryable={self.retryable!r})"
        )


class ConfigurationError(EDIError):
    """Raised when configuration values are missing or invalid."""

    default_code = ErrorCode.CONFIGURATION_ERROR


class ValidationError(EDIError):
    """Raised when input data violates domain validation constraints."""

    default_code = ErrorCode.VALIDATION_ERROR


class NotFoundError(EDIError):
    """Raised when a requested resource cannot be located."""

    default_code = ErrorCode.NOT_FOUND


class ConflictError(EDIError):
    """Raised when an operation conflicts with existing state."""

    default_code = ErrorCode.CONFLICT


class AuthenticationError(EDIError):
    """Raised when credentials or signatures cannot be verified."""

    default_code = ErrorCode.AUTHENTICATION_FAILED


class AuthorizationError(EDIError):
    """Raised when a principal lacks permission for an action."""

    default_code = ErrorCode.AUTHORIZATION_DENIED


class RateLimitError(EDIError):
    """Raised when an upstream or local rate limit is exceeded."""

    default_code = ErrorCode.RATE_LIMITED

    def __init__(
        self,
        message: str,
        *,
        retry_after_seconds: float | None = None,
        **kwargs: Any,
    ) -> None:
        details = dict(kwargs.pop("details", None) or {})
        if retry_after_seconds is not None:
            details["retry_after_seconds"] = retry_after_seconds
        self.retry_after_seconds = retry_after_seconds
        super().__init__(message, details=details, **kwargs)


class EDITimeoutError(EDIError):
    """Raised when an operation exceeds its allocated deadline."""

    default_code = ErrorCode.TIMEOUT


class ConnectorError(EDIError):
    """Raised when an ingestion or storage connector encounters an error."""

    default_code = ErrorCode.CONNECTOR_ERROR


class IngestionError(EDIError):
    """Raised when ingesting a document into the pipeline fails."""

    default_code = ErrorCode.INGESTION_ERROR


class DuplicateDocumentError(IngestionError):
    """Raised when a document matches an existing checksum in the ledger."""

    default_code = ErrorCode.DUPLICATE_DOCUMENT


class UnsupportedMediaTypeError(ValidationError):
    """Raised when a document's MIME type is not allowed or unsupported."""

    default_code = ErrorCode.UNSUPPORTED_MEDIA_TYPE


class QuarantineError(IngestionError):
    """Raised when a document fails safety checks and is moved to quarantine."""

    default_code = ErrorCode.QUARANTINED


class VirusScanError(QuarantineError):
    """Raised when malware scanning detects a threat or cannot complete safely."""

    default_code = ErrorCode.VIRUS_DETECTED


class RegistryError(EDIError):
    """Raised on duplicate, missing, or invalid plugin registrations."""

    default_code = ErrorCode.REGISTRY_ERROR


class DependencyResolutionError(RegistryError):
    """Raised when a dependency container cannot satisfy a service graph."""

    default_code = ErrorCode.DEPENDENCY_ERROR


class CircuitOpenError(EDIError):
    """Raised when a call is rejected because a circuit breaker is open."""

    default_code = ErrorCode.CIRCUIT_OPEN


class RetryExhaustedError(EDIError):
    """Raised when all configured retry attempts have failed."""

    default_code = ErrorCode.RETRY_EXHAUSTED


class CacheError(EDIError):
    """Raised when a cache backend operation fails."""

    default_code = ErrorCode.CACHE_ERROR


class ProcessingError(EDIError):
    """Raised when document parsing, OCR, or extraction fails."""

    default_code = ErrorCode.PROCESSING_ERROR


_CODE_TO_CLASS: dict[ErrorCode, type[EDIError]] = {
    ErrorCode.INTERNAL_ERROR: EDIError,
    ErrorCode.CONFIGURATION_ERROR: ConfigurationError,
    ErrorCode.VALIDATION_ERROR: ValidationError,
    ErrorCode.NOT_FOUND: NotFoundError,
    ErrorCode.CONFLICT: ConflictError,
    ErrorCode.AUTHENTICATION_FAILED: AuthenticationError,
    ErrorCode.AUTHORIZATION_DENIED: AuthorizationError,
    ErrorCode.RATE_LIMITED: RateLimitError,
    ErrorCode.TIMEOUT: EDITimeoutError,
    ErrorCode.CONNECTOR_ERROR: ConnectorError,
    ErrorCode.INGESTION_ERROR: IngestionError,
    ErrorCode.DUPLICATE_DOCUMENT: DuplicateDocumentError,
    ErrorCode.UNSUPPORTED_MEDIA_TYPE: UnsupportedMediaTypeError,
    ErrorCode.QUARANTINED: QuarantineError,
    ErrorCode.VIRUS_DETECTED: VirusScanError,
    ErrorCode.REGISTRY_ERROR: RegistryError,
    ErrorCode.DEPENDENCY_ERROR: DependencyResolutionError,
    ErrorCode.CIRCUIT_OPEN: CircuitOpenError,
    ErrorCode.RETRY_EXHAUSTED: RetryExhaustedError,
    ErrorCode.CACHE_ERROR: CacheError,
    ErrorCode.PROCESSING_ERROR: ProcessingError,
}


def error_class_for_code(code: ErrorCode) -> type[EDIError]:
    """Return the canonical :class:`EDIError` subclass for a given code."""
    return _CODE_TO_CLASS.get(code, EDIError)


def wrap_exception(
    exc: BaseException,
    message: str | None = None,
    *,
    code: ErrorCode = ErrorCode.INTERNAL_ERROR,
    details: dict[str, Any] | None = None,
    correlation_id: str | None = None,
) -> EDIError:
    """Wrap an arbitrary exception into an :class:`EDIError` instance.

    If ``exc`` is already an :class:`EDIError`, it is returned unchanged after
    merging any additional ``details`` or ``correlation_id``.
    """
    if isinstance(exc, EDIError):
        if details:
            exc.with_context(**details)
        if correlation_id and exc.correlation_id is None:
            exc.correlation_id = correlation_id
        return exc
    cls = error_class_for_code(code)
    merged_details = dict(details) if details else {}
    merged_details.setdefault("original_type", type(exc).__name__)
    return cls(
        message or str(exc) or type(exc).__name__,
        code=code,
        details=merged_details,
        cause=exc,
        correlation_id=correlation_id,
    )
