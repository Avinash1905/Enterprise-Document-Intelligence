"""Invoice extractor for header fields, line items, taxes, totals, and reconciliation."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import re

from edi.parsing.base import (
    BaseDocumentParser,
    DocumentMetadata,
    DocumentNode,
    NodeType,
    ParsedDocument,
    TableData,
)

_CURRENCY_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY", "₹": "INR"}
_CURRENCY_CODE_RE = re.compile(r"\b(USD|EUR|GBP|CAD|AUD|JPY|INR|CHF)\b")
_INVOICE_NO_RE = re.compile(r"(?:invoice|inv)\s*(?:#|no\.?|number)?\s*[:#]?\s*([A-Z0-9][A-Z0-9\-/]{2,30})", re.IGNORECASE)
_PO_NO_RE = re.compile(r"(?:p\.?o\.?|purchase\s+order)\s*(?:#|no\.?|number)?\s*[:#]?\s*([A-Z0-9][A-Z0-9\-/]{2,30})", re.IGNORECASE)
_INV_DATE_RE = re.compile(r"(?:invoice\s+date|date\s+of\s+issue|dated|issue\s+date)\s*[:]?\s*(\d{4}[-/]\d{2}[-/]\d{2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})", re.IGNORECASE)
_DUE_DATE_RE = re.compile(r"(?:due\s+date|payment\s+due)\s*[:]?\s*(\d{4}[-/]\d{2}[-/]\d{2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})", re.IGNORECASE)

_MONEY_PAT = r"[\$€£¥₹]?\s*-?\d{1,3}(?:,\d{3})*(?:\.\d{2})|[\$€£¥₹]?\s*-?\d+\.\d{2}"
_SUBTOTAL_RE = re.compile(rf"\bsub[\s\-]?total\b[^0-9\-]{{0,15}}({_MONEY_PAT})", re.IGNORECASE)
_TAX_RE = re.compile(rf"\b(?:sales\s+tax|vat|gst|tax)\b(?:\s*\(?(\d+(?:\.\d+)?)%\)?)?[^0-9\-]{{0,15}}({_MONEY_PAT})", re.IGNORECASE)
_DISCOUNT_RE = re.compile(rf"\bdiscount\b[^0-9\-]{{0,15}}({_MONEY_PAT})", re.IGNORECASE)
_SHIPPING_RE = re.compile(rf"\b(?:shipping|freight|delivery|handling)\b[^0-9\-]{{0,15}}({_MONEY_PAT})", re.IGNORECASE)
_TOTAL_RE = re.compile(rf"(?<!sub)(?<!sub\s)(?<!sub-)\b(?:grand\s+total|total\s+due|amount\s+due|balance\s+due|total)\b[^0-9\-]{{0,15}}({_MONEY_PAT})", re.IGNORECASE)

# Line item row: "Description   2   $50.00   $100.00" or "Description   2   50.00   100.00"
_LINE_ITEM_RE = re.compile(
    rf"^\s*(?P<desc>[A-Za-z0-9][A-Za-z0-9\s\-/,&().#]{{2,60}}?)\s{{2,}}"
    rf"(?P<qty>\d+(?:\.\d+)?)\s+(?:x\s+)?(?P<unit>{_MONEY_PAT})\s+(?P<amount>{_MONEY_PAT})\s*$"
)
_LINE_ITEM_PIPE_RE = re.compile(
    rf"^\s*(?P<desc>[^|]{{2,60}}?)\s*\|\s*(?P<qty>\d+(?:\.\d+)?)\s*\|\s*(?P<unit>{_MONEY_PAT})\s*\|\s*(?P<amount>{_MONEY_PAT})\s*$"
)


def _parse_money(raw: str) -> Decimal | None:
    cleaned = re.sub(r"[\$€£¥₹,\s]", "", raw)
    try:
        return Decimal(cleaned).quantize(Decimal("0.01"))
    except (InvalidOperation, ValueError):
        return None


def _detect_currency(text: str) -> str:
    code_match = _CURRENCY_CODE_RE.search(text)
    if code_match:
        return code_match.group(1)
    for symbol, code in _CURRENCY_SYMBOLS.items():
        if symbol in text:
            return code
    return "USD"


@dataclass
class InvoiceLineItem:
    """Single billed line item extracted from an invoice."""

    description: str
    quantity: Decimal
    unit_price: Decimal
    amount: Decimal
    amount_matches_qty_price: bool = True


@dataclass
class InvoiceExtraction:
    """Structured invoice payload with arithmetic reconciliation diagnostics."""

    invoice_number: str | None = None
    purchase_order: str | None = None
    invoice_date: str | None = None
    due_date: str | None = None
    currency: str = "USD"
    line_items: list[InvoiceLineItem] = field(default_factory=list)
    subtotal: Decimal | None = None
    tax_amount: Decimal | None = None
    tax_rate_percent: Decimal | None = None
    discount_amount: Decimal | None = None
    shipping_amount: Decimal | None = None
    total_amount: Decimal | None = None
    is_reconciled: bool = False
    discrepancies: list[str] = field(default_factory=list)
    confidence: float = 0.0


def _extract_last_money(pattern: re.Pattern[str], text: str, group_idx: int = 1) -> Decimal | None:
    matches = list(pattern.finditer(text))
    if not matches:
        return None
    return _parse_money(matches[-1].group(group_idx))


def extract_invoice(text: str) -> InvoiceExtraction:
    """Extract structured invoice data and verify line-item / total arithmetic."""
    inv = InvoiceExtraction(currency=_detect_currency(text))

    inv_match = _INVOICE_NO_RE.search(text)
    if inv_match:
        inv.invoice_number = inv_match.group(1).strip()

    po_match = _PO_NO_RE.search(text)
    if po_match:
        inv.purchase_order = po_match.group(1).strip()

    date_match = _INV_DATE_RE.search(text)
    if date_match:
        inv.invoice_date = date_match.group(1).strip()

    due_match = _DUE_DATE_RE.search(text)
    if due_match:
        inv.due_date = due_match.group(1).strip()

    for line in text.splitlines():
        match = _LINE_ITEM_PIPE_RE.match(line) or _LINE_ITEM_RE.match(line)
        if not match:
            continue
        desc = match.group("desc").strip()
        if desc.lower().startswith(("description", "item", "subtotal", "total", "tax")):
            continue
        unit_price = _parse_money(match.group("unit"))
        amount = _parse_money(match.group("amount"))
        try:
            qty = Decimal(match.group("qty"))
        except InvalidOperation:
            continue
        if unit_price is None or amount is None:
            continue
        expected = (qty * unit_price).quantize(Decimal("0.01"))
        inv.line_items.append(
            InvoiceLineItem(
                description=desc,
                quantity=qty,
                unit_price=unit_price,
                amount=amount,
                amount_matches_qty_price=abs(expected - amount) <= Decimal("0.02"),
            )
        )

    inv.subtotal = _extract_last_money(_SUBTOTAL_RE, text)
    tax_matches = list(_TAX_RE.finditer(text))
    if tax_matches:
        last_tax = tax_matches[-1]
        if last_tax.group(1):
            try:
                inv.tax_rate_percent = Decimal(last_tax.group(1))
            except InvalidOperation:
                pass
        inv.tax_amount = _parse_money(last_tax.group(2))

    inv.discount_amount = _extract_last_money(_DISCOUNT_RE, text)
    inv.shipping_amount = _extract_last_money(_SHIPPING_RE, text)
    inv.total_amount = _extract_last_money(_TOTAL_RE, text)

    # Reconcile extracted totals.
    discrepancies: list[str] = []
    tolerance = Decimal("0.05")
    items_sum = sum((item.amount for item in inv.line_items), Decimal("0.00"))
    for item in inv.line_items:
        if not item.amount_matches_qty_price:
            discrepancies.append(
                f"Line '{item.description}': {item.quantity} x {item.unit_price} != {item.amount}"
            )

    if inv.line_items and inv.subtotal is not None and abs(items_sum - inv.subtotal) > tolerance:
        discrepancies.append(f"Line items sum ({items_sum}) != subtotal ({inv.subtotal})")

    base_sub = inv.subtotal if inv.subtotal is not None else (items_sum if inv.line_items else None)
    if base_sub is not None and inv.total_amount is not None:
        computed_total = (
            base_sub
            + (inv.tax_amount or Decimal("0.00"))
            + (inv.shipping_amount or Decimal("0.00"))
            - abs(inv.discount_amount or Decimal("0.00"))
        )
        if abs(computed_total - inv.total_amount) > tolerance:
            discrepancies.append(
                f"Computed total ({computed_total}) != stated total ({inv.total_amount})"
            )

    inv.discrepancies = discrepancies
    inv.is_reconciled = (inv.total_amount is not None) and not discrepancies

    score = 0.0
    if inv.invoice_number:
        score += 0.20
    if inv.invoice_date:
        score += 0.12
    if inv.line_items:
        score += 0.23
    if inv.subtotal is not None:
        score += 0.10
    if inv.total_amount is not None:
        score += 0.20
    if inv.is_reconciled:
        score += 0.15
    inv.confidence = round(min(1.0, score), 3)
    return inv


class InvoiceParser(BaseDocumentParser):
    """Parse plain-text or OCR invoice content into structured AST nodes."""

    parser_name = "invoice"
    mime_types = ("application/x-edi-invoice",)
    extensions = (".invoice", ".inv")

    def _parse_impl(
        self,
        data: bytes,
        *,
        source_name: str | None,
        mime_type: str,
    ) -> ParsedDocument:
        text = data.decode("utf-8", errors="replace")
        inv = extract_invoice(text)

        nodes: list[DocumentNode] = []
        kv_fields = (
            ("invoice_number", inv.invoice_number),
            ("purchase_order", inv.purchase_order),
            ("invoice_date", inv.invoice_date),
            ("due_date", inv.due_date),
            ("currency", inv.currency),
            ("subtotal", str(inv.subtotal) if inv.subtotal is not None else None),
            ("tax_amount", str(inv.tax_amount) if inv.tax_amount is not None else None),
            ("discount_amount", str(inv.discount_amount) if inv.discount_amount is not None else None),
            ("shipping_amount", str(inv.shipping_amount) if inv.shipping_amount is not None else None),
            ("total_amount", str(inv.total_amount) if inv.total_amount is not None else None),
        )
        for key, value in kv_fields:
            if value is not None:
                nodes.append(
                    DocumentNode(node_type=NodeType.KEY_VALUE, text=value, attributes={"key": key})
                )

        if inv.line_items:
            table = TableData(
                name="line_items",
                headers=["description", "quantity", "unit_price", "amount"],
                rows=[
                    [item.description, str(item.quantity), str(item.unit_price), str(item.amount)]
                    for item in inv.line_items
                ],
            )
            nodes.append(DocumentNode(node_type=NodeType.TABLE, table=table))

        metadata = DocumentMetadata(
            title=f"Invoice {inv.invoice_number}" if inv.invoice_number else "Invoice",
            created_at=inv.invoice_date,
            mime_type=mime_type,
            source_name=source_name,
            extra={
                "is_reconciled": inv.is_reconciled,
                "confidence": inv.confidence,
                "discrepancies": inv.discrepancies,
            },
        )
        return ParsedDocument(
            metadata=metadata,
            nodes=nodes,
            parser_name="invoice",
            warnings=list(inv.discrepancies),
        )
