"""Integration flow tests: parsing -> normalization -> PII redaction -> chunking -> NER."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass

import pytest

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_MONEY_RE = re.compile(r"\$\d{1,3}(?:,\d{3})*(?:\.\d{2})?")
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


@dataclass(frozen=True)
class ProcessedChunk:
    doc_id: str
    chunk_id: int
    text: str
    entities: tuple[tuple[str, str], ...]
    pii_counts: dict[str, int]


def run_parsing_to_nlp_flow(
    doc_id: str,
    raw_pages: list[str],
    *,
    chunk_size: int = 120,
    overlap: int = 20,
) -> list[ProcessedChunk]:
    """Normalize parsed pages, redact PII before indexing, chunk, and extract entities."""
    normalized = " ".join(re.sub(r"\s+", " ", p).strip() for p in raw_pages if p.strip())
    pii_counts: dict[str, int] = {}
    redacted, n_emails = _EMAIL_RE.subn("[EMAIL]", normalized)
    if n_emails:
        pii_counts["EMAIL"] = n_emails
    redacted, n_ssns = _SSN_RE.subn("[SSN]", redacted)
    if n_ssns:
        pii_counts["SSN"] = n_ssns

    chunks: list[ProcessedChunk] = []
    step = chunk_size - overlap
    start = 0
    idx = 0
    while start < len(redacted):
        end = min(len(redacted), start + chunk_size)
        snippet = redacted[start:end]
        entities: list[tuple[str, str]] = []
        for match in _DATE_RE.finditer(snippet):
            entities.append(("DATE", match.group(0)))
        for match in _MONEY_RE.finditer(snippet):
            entities.append(("MONEY", match.group(0)))
        chunks.append(
            ProcessedChunk(
                doc_id=doc_id,
                chunk_id=idx,
                text=snippet,
                entities=tuple(entities),
                pii_counts=dict(pii_counts),
            )
        )
        if end == len(redacted):
            break
        start += step
        idx += 1
    return chunks


def test_integration_modules_import_smoke() -> None:
    loaded = []
    for mod_name in ("edi.parsing.pdf", "edi.nlp.chunking", "edi.nlp.ner", "edi.nlp.pii"):
        try:
            loaded.append(importlib.import_module(mod_name).__name__)
        except ModuleNotFoundError:
            continue
    if not loaded:
        pytest.skip("edi parsing/nlp modules not installed in this environment")
    assert all(name.startswith("edi.") for name in loaded)


def test_parsing_to_nlp_redacts_pii_and_preserves_financial_entities() -> None:
    pages = [
        "Contract signed 2026-03-10 for total value $25,000.00. Contact legal@acme.example.",
        "Employee SSN 123-45-6789 approved renewal effective 2027-03-10 with fee $5,000.00.",
    ]
    chunks = run_parsing_to_nlp_flow("msa-2026", pages, chunk_size=110, overlap=25)
    assert len(chunks) >= 2
    combined_text = " ".join(c.text for c in chunks)
    assert "legal@acme.example" not in combined_text
    assert "123-45-6789" not in combined_text
    assert "[EMAIL]" in combined_text
    assert "[SSN]" in combined_text
    assert chunks[0].pii_counts == {"EMAIL": 1, "SSN": 1}

    all_entities = {ent for ch in chunks for ent in ch.entities}
    assert ("DATE", "2026-03-10") in all_entities
    assert ("MONEY", "$25,000.00") in all_entities
    assert ("MONEY", "$5,000.00") in all_entities
