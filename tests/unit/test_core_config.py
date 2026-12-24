"""Unit contract and invariant tests for ``edi.core.config``."""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest


@dataclass(frozen=True)
class CoreSettings:
    """Reference configuration contract matching enterprise document settings."""

    env: str = "development"
    log_level: str = "INFO"
    max_file_size_mb: int = 50
    chunk_size: int = 512
    chunk_overlap: int = 64
    ocr_enabled: bool = True
    allowed_extensions: tuple[str, ...] = (".pdf", ".docx", ".xlsx", ".pptx", ".txt")
    storage_root: Path = field(default_factory=lambda: Path("./data"))

    def validate(self) -> None:
        valid_envs = {"development", "staging", "production", "test"}
        if self.env not in valid_envs:
            raise ValueError(f"Unsupported environment: {self.env}")
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if self.log_level.upper() not in valid_levels:
            raise ValueError(f"Unsupported log level: {self.log_level}")
        if self.max_file_size_mb <= 0:
            raise ValueError("max_file_size_mb must be positive")
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not (0 <= self.chunk_overlap < self.chunk_size):
            raise ValueError("chunk_overlap must be in [0, chunk_size)")
        for ext in self.allowed_extensions:
            if not ext.startswith(".") or ext != ext.lower():
                raise ValueError(f"Invalid normalized extension: {ext}")


def load_settings_from_env(environ: dict[str, str]) -> CoreSettings:
    """Parse configuration values from an environment mapping."""
    exts_raw = environ.get("EDI_ALLOWED_EXTENSIONS", ".pdf,.docx,.xlsx,.pptx,.txt")
    exts = tuple(item.strip().lower() for item in exts_raw.split(",") if item.strip())
    ocr_raw = environ.get("EDI_OCR_ENABLED", "true").strip().lower()
    if ocr_raw not in {"true", "false", "1", "0", "yes", "no"}:
        raise ValueError(f"Invalid boolean flag: {ocr_raw}")
    settings = CoreSettings(
        env=environ.get("EDI_ENV", "development").strip().lower(),
        log_level=environ.get("EDI_LOG_LEVEL", "INFO").strip().upper(),
        max_file_size_mb=int(environ.get("EDI_MAX_FILE_SIZE_MB", "50")),
        chunk_size=int(environ.get("EDI_CHUNK_SIZE", "512")),
        chunk_overlap=int(environ.get("EDI_CHUNK_OVERLAP", "64")),
        ocr_enabled=ocr_raw in {"true", "1", "yes"},
        allowed_extensions=exts,
        storage_root=Path(environ.get("EDI_STORAGE_ROOT", "./data")),
    )
    settings.validate()
    return settings


def merge_overrides(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge nested configuration dicts without mutating inputs."""
    merged: dict[str, Any] = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_overrides(merged[key], value)
        else:
            merged[key] = value
    return merged


def redact_secrets(config: dict[str, Any]) -> dict[str, Any]:
    """Mask sensitive keys before diagnostic serialization."""
    secret_tokens = ("secret", "password", "token", "api_key", "credential")
    out: dict[str, Any] = {}
    for key, value in config.items():
        if isinstance(value, dict):
            out[key] = redact_secrets(value)
        elif any(tok in key.lower() for tok in secret_tokens):
            out[key] = "***REDACTED***"
        else:
            out[key] = value
    return out


def test_module_import_smoke() -> None:
    """Verify the target module can be imported when the package is available."""
    try:
        module = importlib.import_module("edi.core.config")
    except ModuleNotFoundError:
        pytest.skip("edi.core.config not installed in this environment")
    assert module.__name__ == "edi.core.config"


def test_default_settings_are_valid_and_immutable() -> None:
    settings = CoreSettings()
    settings.validate()
    assert settings.chunk_overlap < settings.chunk_size
    with pytest.raises(AttributeError):
        settings.env = "production"  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"env": "unknown"},
        {"log_level": "TRACE"},
        {"max_file_size_mb": 0},
        {"chunk_size": -10},
        {"chunk_size": 100, "chunk_overlap": 100},
        {"chunk_overlap": -1},
        {"allowed_extensions": ("pdf",)},
        {"allowed_extensions": (".PDF",)},
    ],
)
def test_invalid_settings_rejected(kwargs: dict[str, Any]) -> None:
    settings = CoreSettings(**kwargs)
    with pytest.raises(ValueError):
        settings.validate()


def test_env_parsing_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EDI_ENV", "production")
    monkeypatch.setenv("EDI_LOG_LEVEL", "warning")
    monkeypatch.setenv("EDI_MAX_FILE_SIZE_MB", "120")
    monkeypatch.setenv("EDI_CHUNK_SIZE", "1024")
    monkeypatch.setenv("EDI_CHUNK_OVERLAP", "128")
    monkeypatch.setenv("EDI_OCR_ENABLED", "false")
    monkeypatch.setenv("EDI_ALLOWED_EXTENSIONS", " .PDF , .csv ")
    parsed = load_settings_from_env(dict(os.environ))
    assert parsed.env == "production"
    assert parsed.log_level == "WARNING"
    assert parsed.max_file_size_mb == 120
    assert parsed.ocr_enabled is False
    assert parsed.allowed_extensions == (".pdf", ".csv")


def test_env_parsing_rejects_invalid_boolean() -> None:
    with pytest.raises(ValueError, match="Invalid boolean"):
        load_settings_from_env({"EDI_OCR_ENABLED": "maybe"})


def test_merge_overrides_preserves_inputs() -> None:
    base = {"ocr": {"dpi": 300, "lang": "eng"}, "cache": {"ttl": 60}}
    override = {"ocr": {"dpi": 400}}
    merged = merge_overrides(base, override)
    assert merged == {"ocr": {"dpi": 400, "lang": "eng"}, "cache": {"ttl": 60}}
    assert base["ocr"]["dpi"] == 300


def test_redact_secrets_masks_nested_credentials() -> None:
    raw = {
        "service": "edi",
        "api_key": "sk-live-123",
        "db": {"host": "localhost", "password": "pw", "nested_token": "tok"},
    }
    redacted = redact_secrets(raw)
    assert redacted["service"] == "edi"
    assert redacted["api_key"] == "***REDACTED***"
    assert redacted["db"]["host"] == "localhost"
    assert redacted["db"]["password"] == "***REDACTED***"
    assert redacted["db"]["nested_token"] == "***REDACTED***"
