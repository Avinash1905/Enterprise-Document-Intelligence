"""Canonical JSON exporter supporting dataclasses, decimals, and datetimes."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from edi.exporters import ExportArtifact, build_artifact


def _json_default(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=str)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def _count_records(data: Any) -> int:
    if isinstance(data, list):
        return len(data)
    if isinstance(data, dict):
        return len(data)
    return 1


def export_json(
    data: Any,
    *,
    indent: int | None = 2,
    sort_keys: bool = True,
    ensure_ascii: bool = False,
    wrap_envelope: bool = False,
    schema_version: str = "1.0",
    metadata: dict[str, Any] | None = None,
) -> ExportArtifact:
    """Serialize arbitrary EDI structures into a deterministic JSON artifact."""
    payload: Any = data
    record_count = _count_records(data)
    if wrap_envelope:
        payload = {
            "schema_version": schema_version,
            "record_count": record_count,
            "metadata": dict(metadata or {}),
            "data": data,
        }
    content = json.dumps(
        payload,
        indent=indent,
        sort_keys=sort_keys,
        ensure_ascii=ensure_ascii,
        default=_json_default,
        separators=(",", ":") if indent is None else (",", ": "),
    )
    return build_artifact(
        format_name="json",
        content=content,
        media_type="application/json",
        extension=".json",
        record_count=record_count,
        metadata={"schema_version": schema_version, "canonical": indent is None and sort_keys},
    )


def export_canonical_json(data: Any) -> ExportArtifact:
    """Produce compact, sorted-key canonical JSON suitable for signing or hashing."""
    return export_json(data, indent=None, sort_keys=True, ensure_ascii=True, wrap_envelope=False)
