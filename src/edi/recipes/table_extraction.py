"""Structured table extraction recipe supporting Markdown, CSV, and pipe grids."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass


_SEPARATOR_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$")


@dataclass(frozen=True)
class ExtractedTable:
    """Normalized table with column headers, typed rows, and source span."""

    table_id: str
    headers: tuple[str, ...]
    rows: tuple[dict[str, str | int | float], ...]
    source_format: str
    start_line: int
    end_line: int

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def column_count(self) -> int:
        return len(self.headers)


def coerce_cell(value: str) -> str | int | float:
    """Convert numeric string cells to int or float while preserving labels."""
    stripped = value.strip()
    if not stripped:
        return ""
    numeric_candidate = stripped.replace(",", "")
    if re.fullmatch(r"-?\d+", numeric_candidate):
        return int(numeric_candidate)
    if re.fullmatch(r"-?\d+\.\d+", numeric_candidate):
        return float(numeric_candidate)
    return stripped


def _split_pipe_row(line: str) -> list[str]:
    trimmed = line.strip()
    if trimmed.startswith("|"):
        trimmed = trimmed[1:]
    if trimmed.endswith("|"):
        trimmed = trimmed[:-1]
    return [cell.strip() for cell in trimmed.split("|")]


def _build_records(headers: list[str], raw_rows: list[list[str]]) -> tuple[dict[str, str | int | float], ...]:
    records: list[dict[str, str | int | float]] = []
    for row in raw_rows:
        padded = row + [""] * max(0, len(headers) - len(row))
        records.append({headers[i]: coerce_cell(padded[i]) for i in range(len(headers))})
    return tuple(records)


def extract_markdown_tables(text: str) -> list[ExtractedTable]:
    """Detect and parse GitHub-flavored Markdown tables from plain text."""
    lines = text.splitlines()
    tables: list[ExtractedTable] = []
    idx = 0
    while idx + 1 < len(lines):
        if "|" in lines[idx] and _SEPARATOR_RE.match(lines[idx + 1]):
            headers = _split_pipe_row(lines[idx])
            start_line = idx + 1
            raw_rows: list[list[str]] = []
            idx += 2
            while idx < len(lines) and "|" in lines[idx] and lines[idx].strip():
                raw_rows.append(_split_pipe_row(lines[idx]))
                idx += 1
            tables.append(
                ExtractedTable(
                    table_id=f"md-table-{len(tables) + 1}",
                    headers=tuple(headers),
                    rows=_build_records(headers, raw_rows),
                    source_format="markdown",
                    start_line=start_line,
                    end_line=idx,
                )
            )
            continue
        idx += 1
    return tables


def extract_csv_table(csv_text: str, delimiter: str = ",", table_id: str = "csv-table-1") -> ExtractedTable:
    """Parse a delimited CSV/TSV block into an ExtractedTable."""
    cleaned = csv_text.strip()
    if not cleaned:
        raise ValueError("csv_text must not be empty")
    reader = csv.reader(io.StringIO(cleaned), delimiter=delimiter)
    all_rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not all_rows:
        raise ValueError("no table rows found in csv_text")
    headers = [cell.strip() for cell in all_rows[0]]
    body = all_rows[1:]
    return ExtractedTable(
        table_id=table_id,
        headers=tuple(headers),
        rows=_build_records(headers, body),
        source_format="tsv" if delimiter == "\t" else "csv",
        start_line=1,
        end_line=len(all_rows),
    )


def summarize_numeric_column(table: ExtractedTable, column: str) -> dict[str, float]:
    """Compute count, sum, min, max, and mean for a numeric table column."""
    if column not in table.headers:
        raise KeyError(f"column '{column}' not present in table headers")
    values = [float(row[column]) for row in table.rows if isinstance(row[column], (int, float))]
    if not values:
        return {"count": 0.0, "sum": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0}
    total = sum(values)
    return {
        "count": float(len(values)),
        "sum": round(total, 4),
        "min": min(values),
        "max": max(values),
        "mean": round(total / len(values), 4),
    }
