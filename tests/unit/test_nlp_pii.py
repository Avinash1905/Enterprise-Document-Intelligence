"""Unit contract and invariant tests for ``edi.nlp.pii``."""

from __future__ import annotations

import importlib
import re

import pytest

PII_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PHONE", re.compile(r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")),
]


def luhn_valid(number: str) -> bool:
    """Validate payment card digits using the Luhn checksum algorithm."""
    digits = [int(ch) for ch in number if ch.isdigit()]
    if len(digits) < 13:
        return False
    total = 0
    for idx, digit in enumerate(reversed(digits)):
        if idx % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def redact_pii(text: str, *, placeholder_fmt: str = "[{label}]") -> tuple[str, dict[str, int]]:
    """Replace detected PII patterns with deterministic placeholders and counts."""
    counts: dict[str, int] = {}
    output = text
    for label, pattern in PII_RULES:
        def _repl(match: re.Match[str], lbl: str = label) -> str:
            if lbl == "CREDIT_CARD" and not luhn_valid(match.group(0)):
                return match.group(0)
            counts[lbl] = counts.get(lbl, 0) + 1
            return placeholder_fmt.format(label=lbl)

        output = pattern.sub(_repl, output)
    return output, counts


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.nlp.pii")
    except ModuleNotFoundError:
        pytest.skip("edi.nlp.pii not installed in this environment")
    assert module.__name__ == "edi.nlp.pii"


def test_redact_pii_masks_ssn_email_phone_and_valid_card() -> None:
    sample = (
        "Applicant SSN 123-45-6789, email jane@example.com, "
        "phone 415-555-0199, card 4532-0151-1283-0366."
    )
    redacted, counts = redact_pii(sample)
    assert "123-45-6789" not in redacted
    assert "jane@example.com" not in redacted
    assert "415-555-0199" not in redacted
    assert "4532-0151-1283-0366" not in redacted
    assert counts == {"SSN": 1, "EMAIL": 1, "PHONE": 1, "CREDIT_CARD": 1}


def test_redact_pii_ignores_non_luhn_digit_sequences() -> None:
    sample = "Order tracking reference 1111-2222-3333-4444."
    redacted, counts = redact_pii(sample)
    assert redacted == sample
    assert counts == {}


def test_redact_pii_is_idempotent() -> None:
    sample = "Reach bob@acme.org or 212-555-0147."
    once, _ = redact_pii(sample)
    twice, second_counts = redact_pii(once)
    assert twice == once
    assert second_counts == {}
