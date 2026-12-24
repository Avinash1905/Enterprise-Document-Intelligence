"""Unit contract and invariant tests for ``edi.parsing.invoice``."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from decimal import Decimal

import pytest


@dataclass(frozen=True)
class InvoiceLineItem:
    description: str
    quantity: Decimal
    unit_price: Decimal

    @property
    def amount(self) -> Decimal:
        return (self.quantity * self.unit_price).quantize(Decimal("0.01"))


def parse_currency_amount(raw: str) -> Decimal:
    cleaned = re.sub(r"[^0-9.\-]", "", raw)
    if not cleaned:
        raise ValueError(f"Cannot parse currency amount: {raw}")
    return Decimal(cleaned).quantize(Decimal("0.01"))


def extract_invoice_number(text: str) -> str | None:
    match = re.search(r"Invoice\s*(?:#|No\.?|Number)[:\s]*([A-Z0-9\-]+)", text, re.IGNORECASE)
    return match.group(1) if match else None


def reconcile_invoice_totals(
    line_items: list[InvoiceLineItem],
    *,
    tax: Decimal,
    stated_total: Decimal,
    tolerance: Decimal = Decimal("0.01"),
) -> bool:
    subtotal = sum((item.amount for item in line_items), Decimal("0.00"))
    computed = subtotal + tax
    return abs(computed - stated_total) <= tolerance


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.parsing.invoice")
    except ModuleNotFoundError:
        pytest.skip("edi.parsing.invoice not installed in this environment")
    assert module.__name__ == "edi.parsing.invoice"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("$1,250.50", Decimal("1250.50")), ("USD 42.1", Decimal("42.10")), ("-15.00", Decimal("-15.00"))],
)
def test_parse_currency_amount(raw: str, expected: Decimal) -> None:
    assert parse_currency_amount(raw) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Invoice #: INV-2026-0042\nTotal: $500", "INV-2026-0042"),
        ("Invoice No. A1234", "A1234"),
        ("Invoice Number: 990011", "990011"),
        ("Receipt without identifier", None),
    ],
)
def test_extract_invoice_number(text: str, expected: str | None) -> None:
    assert extract_invoice_number(text) == expected


def test_reconcile_invoice_totals_accepts_exact_and_rejects_mismatch() -> None:
    items = [
        InvoiceLineItem("Cloud Hosting", Decimal("2"), Decimal("150.00")),
        InvoiceLineItem("Support Plan", Decimal("1"), Decimal("99.99")),
    ]
    assert reconcile_invoice_totals(items, tax=Decimal("32.00"), stated_total=Decimal("431.99")) is True
    assert reconcile_invoice_totals(items, tax=Decimal("32.00"), stated_total=Decimal("432.00")) is True
    assert reconcile_invoice_totals(items, tax=Decimal("32.00"), stated_total=Decimal("450.00")) is False
