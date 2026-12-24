"""JSON Lines (NDJSON) streaming exporter and round-trip parser."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Iterable, Iterator

from edi.exporters import ExportArtifact, build_artifact


def _encode_default(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=str)
    raise TypeError(f"unsupported JSONL value type: {type(value).__name__}")


def iter_jsonl_lines(
    records: Iterable[Any],
    *,
    sort_keys: bool = True,
    ensure_ascii: bool = False,
) -> Iterator[str]:
    """Yield one compact JSON object line per record."""
    for record in records:
        yield json.dumps(
            record,
            sort_keys=sort_keys,
            ensure_ascii=ensure_ascii,
            separators=(",", ":"),
            default=_encode_default,
        )


def export_jsonl(
    records: Iterable[Any],
    *,
    sort_keys: bool = True,
    ensure_ascii: bool = False,
    trailing_newline: bool = True,
) -> ExportArtifact:
    """Serialize an iterable of records into an NDJSON/JSONL ExportArtifact."""
    lines = list(iter_jsonl_lines(records, sort_keys=sort_keys, ensure_ascii=ensure_ascii))
    content = "\n".join(lines)
    if content and trailing_newline:
        content += "\n"
    return build_artifact(
        format_name="jsonl",
        content=content,
        media_type="application/x-ndjson",
        extension=".jsonl",
        record_count=len(lines),
        metadata={"sort_keys": sort_keys},
    )


def parse_jsonl(content: str, *, skip_blank: bool = True) -> list[Any]:
    """Parse JSONL text back into Python objects with line-accurate error messages."""
    parsed: list[Any] = []
    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            if skip_blank:
                continue
            raise ValueError(f"blank line encountered at line {line_no}")
        try:
            parsed.append(json.loads(stripped))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at line {line_no}: {exc.msg}") from exc
    return parsed
