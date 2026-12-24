"""Validator for EDI runtime configuration dictionaries and safety invariants."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from edi.validators import ValidationReport


_VALID_ENVS: frozenset[str] = frozenset({"dev", "staging", "prod", "test"})
_VALID_LOG_LEVELS: frozenset[str] = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


def _validate_url(url: str, *, require_tls: bool) -> str | None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return "must be a valid http/https URL"
    if require_tls and parsed.scheme != "https":
        return "production endpoints must use https"
    return None


def validate_runtime_config(config: dict[str, Any]) -> ValidationReport:
    """Validate EDI application settings across environments."""
    report = ValidationReport(validator="config_validator")
    if not isinstance(config, dict):
        report.add("CFG_NOT_OBJECT", "config must be a mapping")
        return report

    env = str(config.get("env", "")).lower()
    if env not in _VALID_ENVS:
        report.add("CFG_BAD_ENV", f"env must be one of {sorted(_VALID_ENVS)}", path="$.env")
    is_prod = env == "prod"

    log_level = str(config.get("log_level", "INFO")).upper()
    if log_level not in _VALID_LOG_LEVELS:
        report.add("CFG_BAD_LOG_LEVEL", f"unsupported log_level '{log_level}'", path="$.log_level")
    elif is_prod and log_level == "DEBUG":
        report.add(
            "CFG_DEBUG_IN_PROD",
            "DEBUG logging enabled in production may leak sensitive metadata",
            path="$.log_level",
            severity="warning",
        )

    port = config.get("port", 8080)
    if not isinstance(port, int) or isinstance(port, bool) or not (1 <= port <= 65535):
        report.add("CFG_BAD_PORT", f"port must be in 1..65535, got {port!r}", path="$.port")

    workers = config.get("workers", 1)
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        report.add("CFG_BAD_WORKERS", "workers must be an integer >= 1", path="$.workers")

    chunk_size = config.get("chunk_size", 512)
    chunk_overlap = config.get("chunk_overlap", 64)
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        report.add("CFG_BAD_CHUNK_SIZE", "chunk_size must be positive", path="$.chunk_size")
    elif not isinstance(chunk_overlap, int) or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        report.add(
            "CFG_BAD_CHUNK_OVERLAP",
            "chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size",
            path="$.chunk_overlap",
        )

    db_url = config.get("database_url")
    if is_prod and not db_url:
        report.add("CFG_MISSING_DB_URL", "database_url is required in prod", path="$.database_url")
    elif db_url is not None and (not isinstance(db_url, str) or "://" not in db_url):
        report.add("CFG_BAD_DB_URL", "database_url must include scheme://host", path="$.database_url")

    for key in ("api_base_url", "vector_endpoint"):
        val = config.get(key)
        if val is None:
            continue
        if not isinstance(val, str):
            report.add("CFG_BAD_URL", f"{key} must be a string", path=f"$.{key}")
            continue
        err = _validate_url(val, require_tls=is_prod)
        if err:
            report.add("CFG_INVALID_URL", f"{key} {err}", path=f"$.{key}")

    secret_key = config.get("secret_key", "")
    if is_prod and (not isinstance(secret_key, str) or len(secret_key) < 32):
        report.add(
            "CFG_WEAK_SECRET",
            "secret_key must be at least 32 characters in production",
            path="$.secret_key",
        )

    return report
