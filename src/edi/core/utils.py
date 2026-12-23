"""Pagination, validation, datetime, MIME, and path safety utilities for EDI."""

from __future__ import annotations

import base64
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
import json
import mimetypes
from pathlib import Path, PurePosixPath
import re
from typing import Any, Generic, TypeVar
from urllib.parse import urlparse
from uuid import UUID

from edi.core.exceptions import ValidationError

__all__ = [
    "PageRequest",
    "PageResult",
    "chunked",
    "decode_cursor",
    "deep_merge",
    "duration_ms",
    "encode_cursor",
    "ensure_utc",
    "extension_for_mime",
    "format_iso_datetime",
    "guess_mime_type",
    "human_readable_bytes",
    "is_allowed_mime",
    "normalize_mime_type",
    "paginate_sequence",
    "parse_iso_datetime",
    "safe_join_path",
    "sanitize_filename",
    "utc_now",
    "validate_email",
    "validate_filename",
    "validate_non_empty_str",
    "validate_positive_int",
    "validate_uri",
    "validate_uuid",
]

T = TypeVar("T")

_EMAIL_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_UNSAFE_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_EXTRA_MIME_MAP: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".csv": "text/csv",
    ".json": "application/json",
    ".xml": "application/xml",
    ".eml": "message/rfc822",
    ".msg": "application/vnd.ms-outlook",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".webp": "image/webp",
    ".md": "text/markdown",
}


@dataclass(frozen=True, slots=True)
class PageRequest:
    """Validated offset/limit pagination parameters."""

    page: int = 1
    page_size: int = 25
    max_page_size: int = 200

    def __post_init__(self) -> None:
        if self.page < 1:
            raise ValidationError("page must be >= 1", details={"page": self.page})
        if self.page_size < 1:
            raise ValidationError("page_size must be >= 1", details={"page_size": self.page_size})
        if self.page_size > self.max_page_size:
            raise ValidationError(
                f"page_size must be <= {self.max_page_size}",
                details={"page_size": self.page_size, "max_page_size": self.max_page_size},
            )

    @property
    def offset(self) -> int:
        return (self.page - 1) * self.page_size

    @property
    def limit(self) -> int:
        return self.page_size


@dataclass(frozen=True, slots=True)
class PageResult(Generic[T]):
    """Envelope returned for paginated collections."""

    items: tuple[T, ...]
    total: int
    page: int
    page_size: int
    next_cursor: str | None = None

    @property
    def total_pages(self) -> int:
        if self.total == 0:
            return 0
        return (self.total + self.page_size - 1) // self.page_size

    @property
    def has_next(self) -> bool:
        return self.page < self.total_pages

    @property
    def has_prev(self) -> bool:
        return self.page > 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": list(self.items),
            "total": self.total,
            "page": self.page,
            "page_size": self.page_size,
            "total_pages": self.total_pages,
            "has_next": self.has_next,
            "has_prev": self.has_prev,
            "next_cursor": self.next_cursor,
        }


def encode_cursor(payload: Mapping[str, Any]) -> str:
    """Encode an opaque URL-safe cursor token from a mapping."""
    raw = json.dumps(dict(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_cursor(token: str) -> dict[str, Any]:
    """Decode and validate a URL-safe cursor token."""
    padded = token + "=" * (-len(token) % 4)
    try:
        decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
        parsed = json.loads(decoded.decode("utf-8"))
    except Exception as exc:
        raise ValidationError("Invalid pagination cursor", cause=exc) from exc
    if not isinstance(parsed, dict):
        raise ValidationError("Pagination cursor payload must be a JSON object")
    return parsed


def paginate_sequence(items: Sequence[T], request: PageRequest) -> PageResult[T]:
    """Slice an in-memory sequence according to ``request``."""
    total = len(items)
    start = request.offset
    end = start + request.limit
    slice_items = tuple(items[start:end])
    next_cursor = encode_cursor({"offset": end}) if end < total else None
    return PageResult(
        items=slice_items,
        total=total,
        page=request.page,
        page_size=request.page_size,
        next_cursor=next_cursor,
    )


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(tz=UTC)


def ensure_utc(dt: datetime) -> datetime:
    """Convert naive or offset-aware datetimes to UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def parse_iso_datetime(value: str) -> datetime:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime."""
    cleaned = value.strip()
    if not cleaned:
        raise ValidationError("Timestamp string must not be empty")
    if cleaned.endswith("Z"):
        cleaned = f"{cleaned[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValidationError(f"Invalid ISO-8601 datetime: {value!r}", cause=exc) from exc
    return ensure_utc(parsed)


def format_iso_datetime(dt: datetime) -> str:
    """Format a datetime as an RFC 3339 / ISO-8601 UTC string ending in ``Z``."""
    return ensure_utc(dt).isoformat().replace("+00:00", "Z")


def duration_ms(start: datetime, end: datetime) -> float:
    """Return elapsed milliseconds between two datetimes."""
    return (ensure_utc(end) - ensure_utc(start)).total_seconds() * 1000.0


def normalize_mime_type(mime_type: str) -> str:
    """Strip parameters (e.g. ``; charset=utf-8``) and lowercase a MIME type."""
    return mime_type.split(";", 1)[0].strip().lower()


def guess_mime_type(filename: str, *, default: str = "application/octet-stream") -> str:
    """Guess a normalized MIME type from a filename or path."""
    suffix = Path(filename).suffix.lower()
    if suffix in _EXTRA_MIME_MAP:
        return _EXTRA_MIME_MAP[suffix]
    guessed, _ = mimetypes.guess_type(filename)
    return normalize_mime_type(guessed) if guessed else default


def extension_for_mime(mime_type: str) -> str | None:
    """Return a canonical file extension (including leading dot) for a MIME type."""
    norm = normalize_mime_type(mime_type)
    for ext, mapped in _EXTRA_MIME_MAP.items():
        if mapped == norm:
            return ext
    return mimetypes.guess_extension(norm)


def is_allowed_mime(mime_type: str, allowed: Iterable[str]) -> bool:
    """Check whether ``mime_type`` matches any exact or wildcard (``image/*``) rule."""
    norm = normalize_mime_type(mime_type)
    if not norm or "/" not in norm:
        return False
    main_type, _ = norm.split("/", 1)
    for rule in allowed:
        norm_rule = normalize_mime_type(rule)
        if norm_rule == "*/*" or norm_rule == norm:
            return True
        if norm_rule.endswith("/*") and norm_rule[:-2] == main_type:
            return True
    return False


def validate_non_empty_str(value: str, field_name: str = "value") -> str:
    """Ensure a string is non-empty after stripping whitespace."""
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field_name} must be a non-empty string")
    return value.strip()


def validate_positive_int(value: int, field_name: str = "value") -> int:
    """Ensure an integer is strictly positive (and not a bool)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValidationError(f"{field_name} must be a positive integer", details={"value": value})
    return value


def sanitize_filename(filename: str, *, max_length: int = 200) -> str:
    """Strip directory traversal components and unsafe characters from a filename."""
    base = PurePosixPath(filename.replace("\\", "/")).name
    cleaned = _UNSAFE_FILENAME_RE.sub("_", base).strip(" .")
    if not cleaned:
        cleaned = "document"
    if len(cleaned) > max_length:
        stem, dot, ext = cleaned.rpartition(".")
        if dot and stem and len(ext) <= 12:
            keep = max(1, max_length - len(ext) - 1)
            cleaned = f"{stem[:keep]}.{ext}"
        else:
            cleaned = cleaned[:max_length]
    return cleaned


def validate_filename(filename: str) -> str:
    """Reject empty filenames or path traversal sequences."""
    if not filename or "\x00" in filename:
        raise ValidationError("Filename must not be empty or contain NUL bytes")
    if ".." in PurePosixPath(filename.replace("\\", "/")).parts:
        raise ValidationError("Filename must not contain parent traversal segments")
    if "/" in filename or "\\" in filename:
        raise ValidationError("Filename must not contain path separators")
    return filename


def validate_uri(uri: str, *, allowed_schemes: tuple[str, ...] = ("http", "https")) -> str:
    """Validate that a URI parses cleanly and uses one of ``allowed_schemes``."""
    cleaned = validate_non_empty_str(uri, "uri")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in allowed_schemes:
        raise ValidationError(
            f"Unsupported URI scheme {parsed.scheme!r}",
            details={"allowed_schemes": list(allowed_schemes)},
        )
    if not parsed.netloc:
        raise ValidationError("URI must include a host component", details={"uri": cleaned})
    return cleaned


def validate_email(address: str) -> str:
    """Validate basic RFC-style email address syntax."""
    cleaned = validate_non_empty_str(address, "email")
    if len(cleaned) > 254 or not _EMAIL_RE.match(cleaned):
        raise ValidationError(f"Invalid email address: {address!r}")
    return cleaned


def validate_uuid(value: str) -> str:
    """Validate that ``value`` is a canonical UUID string."""
    try:
        return str(UUID(value))
    except (ValueError, TypeError) as exc:
        raise ValidationError(f"Invalid UUID: {value!r}", cause=exc) from exc


def safe_join_path(root: str | Path, *parts: str) -> Path:
    """Join ``parts`` beneath ``root``, rejecting any path traversal escape."""
    base = Path(root).resolve()
    candidate = base.joinpath(*parts).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise ValidationError(
            "Resolved path escapes allowed root directory",
            details={"root": str(base), "candidate": str(candidate)},
            cause=exc,
        ) from exc
    return candidate


def human_readable_bytes(size_bytes: int) -> str:
    """Format a byte count using binary IEC units (B, KiB, MiB, ...)."""
    if size_bytes < 0:
        raise ValidationError("size_bytes must be >= 0")
    units = ("B", "KiB", "MiB", "GiB", "TiB", "PiB")
    value = float(size_bytes)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{int(value)} B" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{size_bytes} B"


def chunked(iterable: Iterable[T], size: int) -> Iterator[list[T]]:
    """Yield consecutive lists of at most ``size`` items from ``iterable``."""
    validate_positive_int(size, "size")
    batch: list[T] = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge two mappings without mutating either input."""
    result: dict[str, Any] = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], Mapping) and isinstance(value, Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result
