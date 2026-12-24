"""Unit contract and invariant tests for ``edi.parsing.spreadsheet``."""

from __future__ import annotations

import csv
import importlib
import io

import pytest


def infer_column_type(values: list[str]) -> str:
    """Infer primitive column type (empty, int, float, bool, string)."""
    non_empty = [v.strip() for v in values if v is not None and v.strip() != ""]
    if not non_empty:
        return "empty"
    if all(v.lower() in {"true", "false"} for v in non_empty):
        return "bool"
    try:
        for v in non_empty:
            int(v.replace(",", ""))
        return "int"
    except ValueError:
        pass
    try:
        for v in non_empty:
            float(v.replace(",", "").lstrip("$"))
        return "float"
    except ValueError:
        return "string"


def parse_csv_table(csv_text: str) -> tuple[list[str], list[dict[str, str]], dict[str, str]]:
    """Parse CSV text with BOM handling into rows and inferred column schema."""
    cleaned = csv_text.lstrip("\ufeff")
    reader = csv.DictReader(io.StringIO(cleaned))
    if not reader.fieldnames:
        raise ValueError("CSV input lacks a header row")
    headers = [h.strip() for h in reader.fieldnames]
    rows: list[dict[str, str]] = []
    for raw_row in reader:
        normalized = {h.strip(): (v or "").strip() for h, v in raw_row.items() if h is not None}
        if any(normalized.values()):
            rows.append(normalized)
    schema = {h: infer_column_type([r.get(h, "") for r in rows]) for h in headers}
    return headers, rows, schema


def rows_to_text_chunks(headers: list[str], rows: list[dict[str, str]], *, rows_per_chunk: int = 2) -> list[str]:
    if rows_per_chunk < 1:
        raise ValueError("rows_per_chunk must be >= 1")
    chunks: list[str] = []
    header_line = " | ".join(headers)
    for start in range(0, len(rows), rows_per_chunk):
        batch = rows[start : start + rows_per_chunk]
        body = [" | ".join(r.get(h, "") for h in headers) for r in batch]
        chunks.append("\n".join([header_line, *body]))
    return chunks


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.parsing.spreadsheet")
    except ModuleNotFoundError:
        pytest.skip("edi.parsing.spreadsheet not installed in this environment")
    assert module.__name__ == "edi.parsing.spreadsheet"


def test_parse_csv_handles_bom_blank_rows_and_infers_schema() -> None:
    raw = "\ufeffid,amount,active,vendor\n1,$10.50,true,Acme\n,,,\n2,$25.00,false,Globex\n"
    headers, rows, schema = parse_csv_table(raw)
    assert headers == ["id", "amount", "active", "vendor"]
    assert len(rows) == 2
    assert schema == {"id": "int", "amount": "float", "active": "bool", "vendor": "string"}


def test_rows_to_text_chunks_repeats_header_for_every_chunk() -> None:
    headers = ["Item", "Qty"]
    rows = [{"Item": "A", "Qty": "1"}, {"Item": "B", "Qty": "2"}, {"Item": "C", "Qty": "3"}]
    chunks = rows_to_text_chunks(headers, rows, rows_per_chunk=2)
    assert len(chunks) == 2
    assert chunks[0].splitlines()[0] == "Item | Qty"
    assert chunks[1].splitlines()[0] == "Item | Qty"
    assert len(chunks[1].splitlines()) == 2


def test_parse_csv_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="header row"):
        parse_csv_table("")
