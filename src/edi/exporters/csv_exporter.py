"""CSV/TSV exporter with nested-dict flattening and spreadsheet formula protection."""

from __future__ import annotations

import csv
import io
from typing import Any, Iterable

from edi.exporters import ExportArtifact, build_artifact


_FORMULA_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")


def flatten_record(record: dict[str, Any], *, sep: str = ".", prefix: str = "") -> dict[str, Any]:
    """Recursively flatten nested dicts into single-level dotted keys."""
    flat: dict[str, Any] = {}
    for key, value in record.items():
        full_key = f"{prefix}{sep}{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(flatten_record(value, sep=sep, prefix=full_key))
        elif isinstance(value, (list, tuple)):
            flat[full_key] = "; ".join(str(item) for item in value)
        else:
            flat[full_key] = value
    return flat


def sanitize_csv_cell(value: Any, *, neutralize_formulas: bool = True) -> str:
    """Convert value to string and neutralize spreadsheet formula injection."""
    if value is None:
        return ""
    text = str(value)
    if neutralize_formulas and text and text[0] in _FORMULA_PREFIXES:
        # Preserve pure negative numbers such as -42.5
        if text[0] == "-" and text[1:].replace(".", "", 1).isdigit():
            return text
        return "'" + text
    return text


def export_csv(
    records: Iterable[dict[str, Any]],
    *,
    columns: list[str] | None = None,
    delimiter: str = ",",
    flatten: bool = True,
    neutralize_formulas: bool = True,
) -> ExportArtifact:
    """Serialize tabular records into a formula-safe CSV or TSV ExportArtifact."""
    raw_list = list(records)
    processed = [flatten_record(r) if flatten else dict(r) for r in raw_list]

    if columns is None:
        seen: list[str] = []
        seen_set: set[str] = set()
        for row in processed:
            for key in row:
                if key not in seen_set:
                    seen_set.add(key)
                    seen.append(key)
        fieldnames = sorted(seen) if not processed else seen
    else:
        fieldnames = list(columns)

    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=delimiter, lineterminator="\n")
    writer.writerow(fieldnames)
    for row in processed:
        writer.writerow(
            [sanitize_csv_cell(row.get(col, ""), neutralize_formulas=neutralize_formulas) for col in fieldnames]
        )

    is_tsv = delimiter == "\t"
    return build_artifact(
        format_name="tsv" if is_tsv else "csv",
        content=buffer.getvalue(),
        media_type="text/tab-separated-values" if is_tsv else "text/csv",
        extension=".tsv" if is_tsv else ".csv",
        record_count=len(processed),
        metadata={"columns": fieldnames, "formula_safe": neutralize_formulas},
    )
