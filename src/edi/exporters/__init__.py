"""Shared export envelope, integrity hashing, and format registry for EDI."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class ExportArtifact:
    """Serialized output artifact accompanied by integrity metadata."""

    format_name: str
    content: str
    media_type: str
    extension: str
    record_count: int
    sha256: str
    generated_at: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def write_to(self, target_path: str | Path) -> Path:
        """Persist artifact text to disk as UTF-8 and return the resolved path."""
        path = Path(target_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.content, encoding="utf-8")
        return path

    @property
    def byte_size(self) -> int:
        return len(self.content.encode("utf-8"))


def build_artifact(
    *,
    format_name: str,
    content: str,
    media_type: str,
    extension: str,
    record_count: int,
    metadata: dict[str, Any] | None = None,
) -> ExportArtifact:
    """Wrap serialized text content into a checksummed ExportArtifact."""
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    timestamp = datetime.now(timezone.utc).isoformat()
    return ExportArtifact(
        format_name=format_name,
        content=content,
        media_type=media_type,
        extension=extension,
        record_count=record_count,
        sha256=digest,
        generated_at=timestamp,
        metadata=dict(metadata or {}),
    )


class ExporterRegistry:
    """Dispatch table mapping format names to exporter callables."""

    def __init__(self) -> None:
        self._exporters: dict[str, Callable[..., ExportArtifact]] = {}

    def register(self, format_name: str, handler: Callable[..., ExportArtifact]) -> None:
        key = format_name.strip().lower()
        if not key:
            raise ValueError("format_name must not be empty")
        self._exporters[key] = handler

    def available_formats(self) -> list[str]:
        return sorted(self._exporters)

    def export(self, format_name: str, data: Any, **kwargs: Any) -> ExportArtifact:
        key = format_name.strip().lower()
        if key not in self._exporters:
            raise KeyError(f"unsupported export format '{format_name}'")
        return self._exporters[key](data, **kwargs)


__all__ = [
    "ExportArtifact",
    "ExporterRegistry",
    "build_artifact",
]
