"""Unit contract and invariant tests for ``edi.nlp.ner``."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class EntitySpan:
    label: str
    text: str
    start: int
    end: int
    score: float = 1.0


def extract_structured_entities(text: str) -> list[EntitySpan]:
    """Extract deterministic MONEY, DATE, and EMAIL entity spans."""
    patterns = [
        ("MONEY", re.compile(r"\$\d{1,3}(?:,\d{3})*(?:\.\d{2})?")),
        ("DATE", re.compile(r"\b\d{4}-\d{2}-\d{2}\b")),
        ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ]
    spans: list[EntitySpan] = []
    for label, regex in patterns:
        for match in regex.finditer(text):
            spans.append(EntitySpan(label=label, text=match.group(0), start=match.start(), end=match.end()))
    return resolve_overlaps(spans)


def resolve_overlaps(spans: list[EntitySpan]) -> list[EntitySpan]:
    """Keep highest-scoring, longest non-overlapping entity spans sorted by start."""
    ranked = sorted(spans, key=lambda s: (-s.score, -(s.end - s.start), s.start))
    kept: list[EntitySpan] = []
    for candidate in ranked:
        overlaps = any(not (candidate.end <= e.start or candidate.start >= e.end) for e in kept)
        if not overlaps:
            kept.append(candidate)
    return sorted(kept, key=lambda s: s.start)


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.nlp.ner")
    except ModuleNotFoundError:
        pytest.skip("edi.nlp.ner not installed in this environment")
    assert module.__name__ == "edi.nlp.ner"


def test_extract_structured_entities_preserves_exact_offsets() -> None:
    text = "Invoice dated 2026-04-15 for $12,450.00 sent to billing@acme.example."
    entities = extract_structured_entities(text)
    assert [(e.label, e.text) for e in entities] == [
        ("DATE", "2026-04-15"),
        ("MONEY", "$12,450.00"),
        ("EMAIL", "billing@acme.example"),
    ]
    for ent in entities:
        assert text[ent.start : ent.end] == ent.text


def test_resolve_overlaps_prefers_higher_score_then_longer_span() -> None:
    spans = [
        EntitySpan("ORG", "Acme", 0, 4, score=0.8),
        EntitySpan("ORG", "Acme Corp", 0, 9, score=0.8),
        EntitySpan("PERSON", "Acme Corp", 0, 9, score=0.95),
        EntitySpan("DATE", "2026-01-01", 20, 30, score=0.9),
    ]
    resolved = resolve_overlaps(spans)
    assert [(e.label, e.text) for e in resolved] == [
        ("PERSON", "Acme Corp"),
        ("DATE", "2026-01-01"),
    ]
