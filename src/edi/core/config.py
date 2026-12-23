"""Strongly typed settings and environment configuration for EDI.

Supports loading immutable configuration dataclasses from ``os.environ`` or an
arbitrary mapping, optional ``.env`` file parsing, validation, secret redaction,
and thread-safe cached singleton access.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
import os
from pathlib import Path
import threading
from typing import Any

__all__ = [
    "ConfigError",
    "DatabaseSettings",
    "Environment",
    "IngestionSettings",
    "LogFormat",
    "ResilienceSettings",
    "SecuritySettings",
    "Settings",
    "StorageBackend",
    "StorageSettings",
    "TelemetrySettings",
    "get_settings",
    "load_settings",
    "parse_dotenv",
    "reset_settings",
]

_TRUTHY = frozenset({"1", "true", "yes", "on", "y", "t"})
_FALSY = frozenset({"0", "false", "no", "off", "n", "f"})
_MASK = "***REDACTED***"


class ConfigError(ValueError):
    """Raised when environment configuration cannot be parsed or fails validation."""


class Environment(StrEnum):
    """Deployment environment classification."""

    DEVELOPMENT = "development"
    TESTING = "testing"
    STAGING = "staging"
    PRODUCTION = "production"


class LogFormat(StrEnum):
    """Structured log output format."""

    JSON = "json"
    CONSOLE = "console"


class StorageBackend(StrEnum):
    """Supported document storage backend identifiers."""

    LOCAL = "local"
    S3 = "s3"
    AZURE_BLOB = "azure_blob"
    GCS = "gcs"


def _parse_bool(raw: str | None, default: bool, key: str) -> bool:
    if raw is None or raw.strip() == "":
        return default
    normalized = raw.strip().lower()
    if normalized in _TRUTHY:
        return True
    if normalized in _FALSY:
        return False
    raise ConfigError(f"Invalid boolean for {key}: {raw!r}")


def _parse_int(raw: str | None, default: int, key: str) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"Invalid integer for {key}: {raw!r}") from exc


def _parse_float(raw: str | None, default: float, key: str) -> float:
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"Invalid float for {key}: {raw!r}") from exc


def _parse_tuple(raw: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if raw is None or raw.strip() == "":
        return default
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def parse_dotenv(path: str | Path) -> dict[str, str]:
    """Parse key-value pairs from a ``.env`` file without mutating ``os.environ``.

    Supports blank lines, ``#`` comments, optional ``export `` prefixes, and
    single- or double-quoted values.
    """
    env_path = Path(path)
    if not env_path.is_file():
        return {}
    values: dict[str, str] = {}
    for line_no, raw_line in enumerate(env_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            raise ConfigError(f"Malformed line {line_no} in {env_path}: missing '='")
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise ConfigError(f"Malformed line {line_no} in {env_path}: empty key")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        values[key] = value
    return values


@dataclass(frozen=True, slots=True)
class DatabaseSettings:
    """Relational database connection pool settings."""

    url: str = "sqlite:///./data/edi.db"
    pool_size: int = 10
    max_overflow: int = 20
    echo_sql: bool = False
    connect_timeout_seconds: float = 10.0

    def validate(self) -> None:
        if not self.url.strip():
            raise ConfigError("EDI_DB_URL must not be empty")
        if self.pool_size < 1:
            raise ConfigError("EDI_DB_POOL_SIZE must be >= 1")
        if self.max_overflow < 0:
            raise ConfigError("EDI_DB_MAX_OVERFLOW must be >= 0")
        if self.connect_timeout_seconds <= 0:
            raise ConfigError("EDI_DB_CONNECT_TIMEOUT_SECONDS must be > 0")


@dataclass(frozen=True, slots=True)
class StorageSettings:
    """Document storage backend configuration."""

    backend: StorageBackend = StorageBackend.LOCAL
    local_root: str = "./data/documents"
    quarantine_root: str = "./quarantine"
    bucket: str = ""
    region: str = "us-east-1"
    endpoint_url: str | None = None
    prefix: str = "edi/"

    def validate(self) -> None:
        if self.backend is StorageBackend.LOCAL and not self.local_root.strip():
            raise ConfigError("EDI_STORAGE_LOCAL_ROOT must not be empty for local backend")
        if self.backend in {StorageBackend.S3, StorageBackend.GCS} and not self.bucket.strip():
            raise ConfigError(f"EDI_STORAGE_BUCKET is required for {self.backend.value} backend")
        if not self.quarantine_root.strip():
            raise ConfigError("EDI_STORAGE_QUARANTINE_ROOT must not be empty")


@dataclass(frozen=True, slots=True)
class TelemetrySettings:
    """Logging, metrics, and tracing configuration."""

    service_name: str = "edi"
    log_level: str = "INFO"
    log_format: LogFormat = LogFormat.JSON
    metrics_enabled: bool = True
    tracing_enabled: bool = False
    sample_rate: float = 1.0
    otlp_endpoint: str | None = None

    def validate(self) -> None:
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if self.log_level.upper() not in valid_levels:
            raise ConfigError(f"Invalid EDI_LOG_LEVEL: {self.log_level!r}")
        if not 0.0 <= self.sample_rate <= 1.0:
            raise ConfigError("EDI_TRACE_SAMPLE_RATE must be between 0.0 and 1.0")


@dataclass(frozen=True, slots=True)
class ResilienceSettings:
    """Default retry, timeout, and circuit-breaker thresholds."""

    max_retries: int = 3
    retry_base_delay_seconds: float = 0.25
    retry_max_delay_seconds: float = 30.0
    circuit_failure_threshold: int = 5
    circuit_recovery_seconds: float = 30.0
    request_timeout_seconds: float = 30.0

    def validate(self) -> None:
        if self.max_retries < 0:
            raise ConfigError("EDI_MAX_RETRIES must be >= 0")
        if self.retry_base_delay_seconds <= 0:
            raise ConfigError("EDI_RETRY_BASE_DELAY_SECONDS must be > 0")
        if self.retry_max_delay_seconds < self.retry_base_delay_seconds:
            raise ConfigError("EDI_RETRY_MAX_DELAY_SECONDS must be >= retry base delay")
        if self.circuit_failure_threshold < 1:
            raise ConfigError("EDI_CIRCUIT_FAILURE_THRESHOLD must be >= 1")
        if self.circuit_recovery_seconds <= 0:
            raise ConfigError("EDI_CIRCUIT_RECOVERY_SECONDS must be > 0")
        if self.request_timeout_seconds <= 0:
            raise ConfigError("EDI_REQUEST_TIMEOUT_SECONDS must be > 0")


@dataclass(frozen=True, slots=True)
class IngestionSettings:
    """Document ingestion limits and validation defaults."""

    batch_size: int = 50
    max_file_size_bytes: int = 100 * 1024 * 1024
    allowed_mime_types: tuple[str, ...] = (
        "application/pdf",
        "text/plain",
        "text/csv",
        "application/json",
        "image/png",
        "image/jpeg",
        "image/tiff",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    enable_deduplication: bool = True
    enable_virus_scan: bool = True
    ledger_path: str = "./data/dedup_ledger.sqlite"

    def validate(self) -> None:
        if self.batch_size < 1:
            raise ConfigError("EDI_INGESTION_BATCH_SIZE must be >= 1")
        if self.max_file_size_bytes < 1:
            raise ConfigError("EDI_MAX_FILE_SIZE_BYTES must be >= 1")


@dataclass(frozen=True, slots=True)
class SecuritySettings:
    """Security keys and webhook validation settings."""

    api_key: str | None = field(default=None, repr=False)
    webhook_secret: str | None = field(default=None, repr=False)
    encryption_key: str | None = field(default=None, repr=False)
    allow_insecure_http: bool = False
    max_url_redirects: int = 3

    def validate(self, env: Environment) -> None:
        if self.max_url_redirects < 0:
            raise ConfigError("EDI_MAX_URL_REDIRECTS must be >= 0")
        if env is Environment.PRODUCTION and self.allow_insecure_http:
            raise ConfigError("EDI_ALLOW_INSECURE_HTTP cannot be enabled in production")
        if env is Environment.PRODUCTION and not self.api_key:
            raise ConfigError("EDI_API_KEY must be set in production")


@dataclass(frozen=True, slots=True)
class Settings:
    """Aggregate root configuration object for the EDI platform."""

    env: Environment = Environment.DEVELOPMENT
    debug: bool = False
    tenant_id: str = "default"
    database: DatabaseSettings = field(default_factory=DatabaseSettings)
    storage: StorageSettings = field(default_factory=StorageSettings)
    telemetry: TelemetrySettings = field(default_factory=TelemetrySettings)
    resilience: ResilienceSettings = field(default_factory=ResilienceSettings)
    ingestion: IngestionSettings = field(default_factory=IngestionSettings)
    security: SecuritySettings = field(default_factory=SecuritySettings)

    def validate(self) -> None:
        """Validate all nested configuration sections and cross-field invariants."""
        if not self.tenant_id.strip():
            raise ConfigError("EDI_TENANT_ID must not be empty")
        if self.env is Environment.PRODUCTION and self.debug:
            raise ConfigError("EDI_DEBUG must be false in production")
        self.database.validate()
        self.storage.validate()
        self.telemetry.validate()
        self.resilience.validate()
        self.ingestion.validate()
        self.security.validate(self.env)

    @property
    def is_production(self) -> bool:
        return self.env is Environment.PRODUCTION

    def to_safe_dict(self) -> dict[str, Any]:
        """Return a serializable dictionary with secrets and credentials masked."""
        return {
            "env": self.env.value,
            "debug": self.debug,
            "tenant_id": self.tenant_id,
            "database": {
                "url": _redact_url_credentials(self.database.url),
                "pool_size": self.database.pool_size,
                "max_overflow": self.database.max_overflow,
                "echo_sql": self.database.echo_sql,
                "connect_timeout_seconds": self.database.connect_timeout_seconds,
            },
            "storage": {
                "backend": self.storage.backend.value,
                "local_root": self.storage.local_root,
                "quarantine_root": self.storage.quarantine_root,
                "bucket": self.storage.bucket,
                "region": self.storage.region,
                "endpoint_url": self.storage.endpoint_url,
                "prefix": self.storage.prefix,
            },
            "telemetry": {
                "service_name": self.telemetry.service_name,
                "log_level": self.telemetry.log_level,
                "log_format": self.telemetry.log_format.value,
                "metrics_enabled": self.telemetry.metrics_enabled,
                "tracing_enabled": self.telemetry.tracing_enabled,
                "sample_rate": self.telemetry.sample_rate,
                "otlp_endpoint": self.telemetry.otlp_endpoint,
            },
            "resilience": {
                "max_retries": self.resilience.max_retries,
                "retry_base_delay_seconds": self.resilience.retry_base_delay_seconds,
                "retry_max_delay_seconds": self.resilience.retry_max_delay_seconds,
                "circuit_failure_threshold": self.resilience.circuit_failure_threshold,
                "circuit_recovery_seconds": self.resilience.circuit_recovery_seconds,
                "request_timeout_seconds": self.resilience.request_timeout_seconds,
            },
            "ingestion": {
                "batch_size": self.ingestion.batch_size,
                "max_file_size_bytes": self.ingestion.max_file_size_bytes,
                "allowed_mime_types": list(self.ingestion.allowed_mime_types),
                "enable_deduplication": self.ingestion.enable_deduplication,
                "enable_virus_scan": self.ingestion.enable_virus_scan,
                "ledger_path": self.ingestion.ledger_path,
            },
            "security": {
                "api_key": _MASK if self.security.api_key else None,
                "webhook_secret": _MASK if self.security.webhook_secret else None,
                "encryption_key": _MASK if self.security.encryption_key else None,
                "allow_insecure_http": self.security.allow_insecure_http,
                "max_url_redirects": self.security.max_url_redirects,
            },
        }


def _redact_url_credentials(url: str) -> str:
    if "://" not in url or "@" not in url:
        return url
    scheme, rest = url.split("://", 1)
    credentials, host_part = rest.rsplit("@", 1)
    if ":" in credentials:
        user, _ = credentials.split(":", 1)
        return f"{scheme}://{user}:{_MASK}@{host_part}"
    return f"{scheme}://{_MASK}@{host_part}"


def load_settings(
    environ: Mapping[str, str] | None = None,
    *,
    env_file: str | Path | None = None,
    validate: bool = True,
) -> Settings:
    """Load and optionally validate ``Settings`` from environment variables."""
    merged: dict[str, str] = {}
    if env_file is not None:
        merged.update(parse_dotenv(env_file))
    source = os.environ if environ is None else environ
    merged.update(source)

    def get(key: str, default: str | None = None) -> str | None:
        return merged.get(key, default)

    raw_env = (get("EDI_ENV", Environment.DEVELOPMENT.value) or "").strip().lower()
    try:
        env = Environment(raw_env)
    except ValueError as exc:
        raise ConfigError(f"Invalid EDI_ENV value: {raw_env!r}") from exc

    raw_backend = (get("EDI_STORAGE_BACKEND", StorageBackend.LOCAL.value) or "").strip().lower()
    try:
        backend = StorageBackend(raw_backend)
    except ValueError as exc:
        raise ConfigError(f"Invalid EDI_STORAGE_BACKEND value: {raw_backend!r}") from exc

    raw_fmt = (get("EDI_LOG_FORMAT", LogFormat.JSON.value) or "").strip().lower()
    try:
        log_format = LogFormat(raw_fmt)
    except ValueError as exc:
        raise ConfigError(f"Invalid EDI_LOG_FORMAT value: {raw_fmt!r}") from exc

    settings = Settings(
        env=env,
        debug=_parse_bool(get("EDI_DEBUG"), False, "EDI_DEBUG"),
        tenant_id=(get("EDI_TENANT_ID", "default") or "default").strip(),
        database=DatabaseSettings(
            url=get("EDI_DB_URL", "sqlite:///./data/edi.db") or "",
            pool_size=_parse_int(get("EDI_DB_POOL_SIZE"), 10, "EDI_DB_POOL_SIZE"),
            max_overflow=_parse_int(get("EDI_DB_MAX_OVERFLOW"), 20, "EDI_DB_MAX_OVERFLOW"),
            echo_sql=_parse_bool(get("EDI_DB_ECHO_SQL"), False, "EDI_DB_ECHO_SQL"),
            connect_timeout_seconds=_parse_float(
                get("EDI_DB_CONNECT_TIMEOUT_SECONDS"), 10.0, "EDI_DB_CONNECT_TIMEOUT_SECONDS"
            ),
        ),
        storage=StorageSettings(
            backend=backend,
            local_root=get("EDI_STORAGE_LOCAL_ROOT", "./data/documents") or "",
            quarantine_root=get("EDI_STORAGE_QUARANTINE_ROOT", "./quarantine") or "",
            bucket=get("EDI_STORAGE_BUCKET", "") or "",
            region=get("EDI_STORAGE_REGION", "us-east-1") or "us-east-1",
            endpoint_url=get("EDI_STORAGE_ENDPOINT_URL") or None,
            prefix=get("EDI_STORAGE_PREFIX", "edi/") or "",
        ),
        telemetry=TelemetrySettings(
            service_name=get("EDI_SERVICE_NAME", "edi") or "edi",
            log_level=(get("EDI_LOG_LEVEL", "INFO") or "INFO").upper(),
            log_format=log_format,
            metrics_enabled=_parse_bool(get("EDI_METRICS_ENABLED"), True, "EDI_METRICS_ENABLED"),
            tracing_enabled=_parse_bool(get("EDI_TRACING_ENABLED"), False, "EDI_TRACING_ENABLED"),
            sample_rate=_parse_float(get("EDI_TRACE_SAMPLE_RATE"), 1.0, "EDI_TRACE_SAMPLE_RATE"),
            otlp_endpoint=get("EDI_OTLP_ENDPOINT") or None,
        ),
        resilience=ResilienceSettings(
            max_retries=_parse_int(get("EDI_MAX_RETRIES"), 3, "EDI_MAX_RETRIES"),
            retry_base_delay_seconds=_parse_float(
                get("EDI_RETRY_BASE_DELAY_SECONDS"), 0.25, "EDI_RETRY_BASE_DELAY_SECONDS"
            ),
            retry_max_delay_seconds=_parse_float(
                get("EDI_RETRY_MAX_DELAY_SECONDS"), 30.0, "EDI_RETRY_MAX_DELAY_SECONDS"
            ),
            circuit_failure_threshold=_parse_int(
                get("EDI_CIRCUIT_FAILURE_THRESHOLD"), 5, "EDI_CIRCUIT_FAILURE_THRESHOLD"
            ),
            circuit_recovery_seconds=_parse_float(
                get("EDI_CIRCUIT_RECOVERY_SECONDS"), 30.0, "EDI_CIRCUIT_RECOVERY_SECONDS"
            ),
            request_timeout_seconds=_parse_float(
                get("EDI_REQUEST_TIMEOUT_SECONDS"), 30.0, "EDI_REQUEST_TIMEOUT_SECONDS"
            ),
        ),
        ingestion=IngestionSettings(
            batch_size=_parse_int(get("EDI_INGESTION_BATCH_SIZE"), 50, "EDI_INGESTION_BATCH_SIZE"),
            max_file_size_bytes=_parse_int(
                get("EDI_MAX_FILE_SIZE_BYTES"),
                100 * 1024 * 1024,
                "EDI_MAX_FILE_SIZE_BYTES",
            ),
            allowed_mime_types=_parse_tuple(
                get("EDI_ALLOWED_MIME_TYPES"), IngestionSettings().allowed_mime_types
            ),
            enable_deduplication=_parse_bool(
                get("EDI_ENABLE_DEDUPLICATION"), True, "EDI_ENABLE_DEDUPLICATION"
            ),
            enable_virus_scan=_parse_bool(
                get("EDI_ENABLE_VIRUS_SCAN"), True, "EDI_ENABLE_VIRUS_SCAN"
            ),
            ledger_path=get("EDI_DEDUP_LEDGER_PATH", "./data/dedup_ledger.sqlite") or "",
        ),
        security=SecuritySettings(
            api_key=get("EDI_API_KEY") or None,
            webhook_secret=get("EDI_WEBHOOK_SECRET") or None,
            encryption_key=get("EDI_ENCRYPTION_KEY") or None,
            allow_insecure_http=_parse_bool(
                get("EDI_ALLOW_INSECURE_HTTP"), False, "EDI_ALLOW_INSECURE_HTTP"
            ),
            max_url_redirects=_parse_int(get("EDI_MAX_URL_REDIRECTS"), 3, "EDI_MAX_URL_REDIRECTS"),
        ),
    )
    if validate:
        settings.validate()
    return settings


_settings_lock = threading.Lock()
_cached_settings: Settings | None = None


def get_settings(*, force_reload: bool = False) -> Settings:
    """Return the process-wide cached ``Settings`` instance."""
    global _cached_settings
    with _settings_lock:
        if _cached_settings is None or force_reload:
            _cached_settings = load_settings()
        return _cached_settings


def reset_settings() -> None:
    """Clear the cached settings singleton (primarily for test isolation)."""
    global _cached_settings
    with _settings_lock:
        _cached_settings = None
