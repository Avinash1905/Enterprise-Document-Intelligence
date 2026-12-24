"""End-to-end invoice parsing, line-item extraction, and total reconciliation recipe."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Iterable


_INVOICE_NO_RE = re.compile(r"invoice\s*(?:no\.?|#|number)\s*[:#]?\s*([A-Z0-9-]+)", re.IGNORECASE)
_VENDOR_RE = re.compile(r"vendor\s*:\s*(.+)", re.IGNORECASE)
_DATE_RE = re.compile(r"(?:invoice\s+)?date\s*:\s*(\d{4}-\d{2}-\d{2})", re.IGNORECASE)
_CURRENCY_RE = re.compile(r"currency\s*:\s*([A-Z]{3})", re.IGNORECASE)
_SUBTOTAL_RE = re.compile(r"sub[\s-]?total\s*:\s*[$€£]?\s*([\d,]+\.\d{2})", re.IGNORECASE)
_TAX_RE = re.compile(r"tax(?:\s*\([^)]+\))?\s*:\s*[$€£]?\s*([\d,]+\.\d{2})", re.IGNORECASE)
_TOTAL_RE = re.compile(r"(?<!sub[\s-])total\s*:\s*[$€£]?\s*([\d,]+\.\d{2})", re.IGNORECASE)
_LINE_ITEM_RE = re.compile(
    r"^\s*(.+?)\s{2,}(\d+(?:\.\d+)?)\s+[$€£]?([\d,]+\.\d{2})\s+[$€£]?([\d,]+\.\d{2})\s*$"
)


def _to_decimal(raw: str) -> Decimal:
    cleaned = raw.replace(",", "").strip()
    try:
        return Decimal(cleaned).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise ValueError(f"invalid monetary amount: {raw!r}") from exc


@dataclass(frozen=True)
class LineItem:
    """Single parsed invoice line item."""

    description: str
    quantity: Decimal
    unit_price: Decimal
    amount: Decimal

    @property
    def expected_amount(self) -> Decimal:
        return (self.quantity * self.unit_price).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    @property
    def matches_math(self) -> bool:
        return self.expected_amount == self.amount


@dataclass(frozen=True)
class InvoiceHeader:
    """Core metadata extracted from an invoice header."""

    invoice_number: str | None
    vendor: str | None
    invoice_date: str | None
    currency: str


@dataclass(frozen=True)
class ReconciliationResult:
    """Audit result verifying subtotal, tax, and grand total arithmetic."""

    computed_subtotal: Decimal
    declared_subtotal: Decimal | None
    declared_tax: Decimal
    declared_total: Decimal | None
    computed_total: Decimal
    line_item_mismatches: tuple[str, ...]
    balanced: bool
    discrepancy: Decimal


@dataclass
class ParsedInvoice:
    """Full output of the invoice extraction pipeline."""

    header: InvoiceHeader
    line_items: list[LineItem] = field(default_factory=list)
    reconciliation: ReconciliationResult | None = None
    warnings: list[str] = field(default_factory=list)


def extract_header(text: str) -> InvoiceHeader:
    """Extract vendor, invoice number, date, and currency code from raw text."""
    inv_match = _INVOICE_NO_RE.search(text)
    vendor_match = _VENDOR_RE.search(text)
    date_match = _DATE_RE.search(text)
    currency_match = _CURRENCY_RE.search(text)
    return InvoiceHeader(
        invoice_number=inv_match.group(1).strip() if inv_match else None,
        vendor=vendor_match.group(1).strip() if vendor_match else None,
        invoice_date=date_match.group(1).strip() if date_match else None,
        currency=currency_match.group(1).upper() if currency_match else "USD",
    )


def extract_line_items(lines: Iterable[str]) -> list[LineItem]:
    """Parse aligned invoice line items (description, qty, unit price, amount)."""
    items: list[LineItem] = []
    for line in lines:
        match = _LINE_ITEM_RE.match(line)
        if not match:
            continue
        desc = match.group(1).strip()
        qty = Decimal(match.group(2))
        unit_price = _to_decimal(match.group(3))
        amount = _to_decimal(match.group(4))
        items.append(LineItem(description=desc, quantity=qty, unit_price=unit_price, amount=amount))
    return items


def reconcile_totals(text: str, line_items: list[LineItem]) -> ReconciliationResult:
    """Cross-check line-item sums against declared subtotal, tax, and total."""
    subtotal_match = _SUBTOTAL_RE.search(text)
    tax_match = _TAX_RE.search(text)
    total_match = _TOTAL_RE.search(text)

    computed_subtotal = sum((item.amount for item in line_items), Decimal("0.00"))
    declared_subtotal = _to_decimal(subtotal_match.group(1)) if subtotal_match else None
    declared_tax = _to_decimal(tax_match.group(1)) if tax_match else Decimal("0.00")
    declared_total = _to_decimal(total_match.group(1)) if total_match else None
    computed_total = (computed_subtotal + declared_tax).quantize(Decimal("0.01"))

    mismatches = tuple(item.description for item in line_items if not item.matches_math)
    discrepancy = Decimal("0.00")
    if declared_total is not None:
        discrepancy = (declared_total - computed_total).quantize(Decimal("0.01"))
    subtotal_ok = declared_subtotal is None or declared_subtotal == computed_subtotal
    total_ok = declared_total is None or discrepancy == Decimal("0.00")
    balanced = subtotal_ok and total_ok and not mismatches

    return ReconciliationResult(
        computed_subtotal=computed_subtotal,
        declared_subtotal=declared_subtotal,
        declared_tax=declared_tax,
        declared_total=declared_total,
        computed_total=computed_total,
        line_item_mismatches=mismatches,
        balanced=balanced,
        discrepancy=discrepancy,
    )


def run_invoice_pipeline(raw_text: str) -> ParsedInvoice:
    """Execute full invoice parsing and reconciliation on raw OCR text."""
    header = extract_header(raw_text)
    items = extract_line_items(raw_text.splitlines())
    reconciliation = reconcile_totals(raw_text, items)
    warnings: list[str] = []
    if not header.invoice_number:
        warnings.append("missing invoice number")
    if not items:
        warnings.append("no line items extracted")
    if not reconciliation.balanced:
        warnings.append(f"invoice out of balance (discrepancy={reconciliation.discrepancy})")
    return ParsedInvoice(header=header, line_items=items, reconciliation=reconciliation, warnings=warnings)
