"""Unit tests for markup, spreadsheet, invoice, and contract parsers."""

from __future__ import annotations

import csv
import io
import re
from typing import Any

import pytest


def parse_markdown_headings(md: str) -> list[tuple[int, str]]:
    headings: list[tuple[int, str]] = []
    for line in md.splitlines():
        match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if match:
            headings.append((len(match.group(1)), match.group(2)))
    return headings


def parse_csv_rows(raw_csv: str) -> tuple[list[str], list[dict[str, Any]]]:
    reader = csv.DictReader(io.StringIO(raw_csv.strip()))
    headers = list(reader.fieldnames or [])
    rows: list[dict[str, Any]] = []
    for row in reader:
        typed: dict[str, Any] = {}
        for key, value in row.items():
            val = (value or "").strip()
            if re.fullmatch(r"-?\d+", val):
                typed[key] = int(val)
            elif re.fullmatch(r"-?\d+\.\d+", val):
                typed[key] = float(val)
            else:
                typed[key] = val
        rows.append(typed)
    return headers, rows


def parse_invoice(text: str) -> dict[str, Any]:
    inv_no = re.search(r"INVOICE\s+#([A-Z0-9-]+)", text)
    vendor = re.search(r"Vendor:\s*(.+)", text)
    issue_date = re.search(r"Issue Date:\s*(\d{4}-\d{2}-\d{2})", text)
    due_date = re.search(r"Due Date:\s*(\d{4}-\d{2}-\d{2})", text)
    subtotal = re.search(r"Subtotal:\s*\$([\d,]+\.\d{2})", text)
    tax = re.search(r"Tax.*?:\s*\$([\d,]+\.\d{2})", text)
    total = re.search(r"Total Due:\s*\$([\d,]+\.\d{2})", text)

    def _money(match: re.Match[str] | None) -> float | None:
        return float(match.group(1).replace(",", "")) if match else None

    return {
        "invoice_number": inv_no.group(1) if inv_no else None,
        "vendor": vendor.group(1).strip() if vendor else None,
        "issue_date": issue_date.group(1) if issue_date else None,
        "due_date": due_date.group(1) if due_date else None,
        "subtotal": _money(subtotal),
        "tax": _money(tax),
        "total": _money(total),
    }


CLAUSE_PATTERNS = {
    "term": re.compile(r"\bterm\b", re.IGNORECASE),
    "confidentiality": re.compile(r"\bconfidential(?:ity)?\b", re.IGNORECASE),
    "termination": re.compile(r"\bterminate|termination\b", re.IGNORECASE),
    "liability_cap": re.compile(r"\bliability\b", re.IGNORECASE),
    "governing_law": re.compile(r"\bgoverning law|governed by\b", re.IGNORECASE),
}


def extract_contract_clauses(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        for clause_name, pattern in CLAUSE_PATTERNS.items():
            if clause_name not in found and pattern.search(stripped):
                found[clause_name] = stripped
    return found


def test_parse_markdown_headings_preserves_hierarchy() -> None:
    md = "# Title\nIntro text.\n## Section A\n### Sub A1\n## Section B\n"
    assert parse_markdown_headings(md) == [
        (1, "Title"),
        (2, "Section A"),
        (3, "Sub A1"),
        (2, "Section B"),
    ]


def test_parse_csv_rows_infers_numeric_types() -> None:
    raw = "item,qty,unit_price\nWidget,3,19.50\nGadget,10,5.00\n"
    headers, rows = parse_csv_rows(raw)
    assert headers == ["item", "qty", "unit_price"]
    assert rows[0] == {"item": "Widget", "qty": 3, "unit_price": 19.5}
    assert isinstance(rows[1]["qty"], int)
    assert isinstance(rows[1]["unit_price"], float)


def test_parse_invoice_extracts_fields_and_reconciles_totals(sample_invoice_text: str) -> None:
    parsed = parse_invoice(sample_invoice_text)
    assert parsed["invoice_number"] == "INV-2026-0412"
    assert parsed["vendor"] == "Northwind Logistics LLC"
    assert parsed["issue_date"] == "2026-03-01"
    assert parsed["due_date"] == "2026-03-31"
    assert parsed["subtotal"] + parsed["tax"] == pytest.approx(parsed["total"])


def test_extract_contract_clauses_identifies_key_sections(sample_contract_text: str) -> None:
    clauses = extract_contract_clauses(sample_contract_text)
    assert set(clauses.keys()) == {
        "term",
        "confidentiality",
        "termination",
        "liability_cap",
        "governing_law",
    }
    assert "Delaware" in clauses["governing_law"]
    assert "thirty (30) days" in clauses["termination"]
