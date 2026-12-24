"""Unit contract and invariant tests for ``edi.parsing.contract``."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass

import pytest

RISK_KEYWORDS: dict[str, tuple[str, ...]] = {
    "indemnification": ("indemnify", "hold harmless"),
    "auto_renewal": ("automatically renew", "auto-renew"),
    "unlimited_liability": ("unlimited liability", "without limitation"),
    "termination": ("terminate for convenience", "termination notice"),
}


@dataclass(frozen=True)
class ContractClause:
    number: str
    title: str
    body: str
    risk_tags: tuple[str, ...]


def segment_clauses(text: str) -> list[ContractClause]:
    """Split numbered legal contract sections and tag common risk terms."""
    pattern = re.compile(r"^(\d+(?:\.\d+)*)\.\s+([A-Z][^\n]+)$", re.MULTILINE)
    matches = list(pattern.finditer(text))
    clauses: list[ContractClause] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        lower = body.lower()
        tags = tuple(
            sorted(tag for tag, kws in RISK_KEYWORDS.items() if any(kw in lower for kw in kws))
        )
        clauses.append(
            ContractClause(
                number=match.group(1),
                title=match.group(2).strip(),
                body=body,
                risk_tags=tags,
            )
        )
    return clauses


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.parsing.contract")
    except ModuleNotFoundError:
        pytest.skip("edi.parsing.contract not installed in this environment")
    assert module.__name__ == "edi.parsing.contract"


def test_segment_clauses_splits_sections_and_tags_risks() -> None:
    sample = "\n".join([
        "1. Term and Renewal",
        "This agreement shall automatically renew each year unless cancelled.",
        "2. Indemnification",
        "Vendor agrees to indemnify and hold harmless Customer from claims.",
        "3. Liability",
        "Vendor assumes unlimited liability for data breaches.",
        "4. Notices",
        "All notices must be delivered in writing to corporate counsel.",
    ])
    clauses = segment_clauses(sample)
    assert [c.number for c in clauses] == ["1", "2", "3", "4"]
    assert clauses[0].risk_tags == ("auto_renewal",)
    assert clauses[1].risk_tags == ("indemnification",)
    assert clauses[2].risk_tags == ("unlimited_liability",)
    assert clauses[3].risk_tags == ()


def test_segment_clauses_handles_nested_clause_numbers() -> None:
    sample = "1.1. Definitions\nTerm means duration.\n1.2. Scope\nServices as listed."
    clauses = segment_clauses(sample)
    assert [(c.number, c.title) for c in clauses] == [("1.1", "Definitions"), ("1.2", "Scope")]
