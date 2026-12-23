"""Named entity recognition and canonical knowledge-base entity linking."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from edi.nlp.base import DocumentView, Entity, NLPContext, TextSpan

_STOP_CAPS = frozenset(
    {"The", "This", "That", "These", "Those", "However", "Therefore", "Please", "Note", "Section", "Article"}
)


def _normalize_surface(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def _token_jaccard(a: str, b: str) -> float:
    ta = set(_normalize_surface(a).split())
    tb = set(_normalize_surface(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


@runtime_checkable
class NERExtractor(Protocol):
    """Protocol implemented by named entity extractors."""

    def extract(self, text: str) -> list[Entity]:
        """Extract entities with exact character spans from ``text``."""
        ...


@dataclass(frozen=True, slots=True)
class KnowledgeBaseEntry:
    """Canonical record in an entity-linking knowledge base."""

    entity_id: str
    canonical_name: str
    label: str
    aliases: tuple[str, ...] = ()
    metadata: dict[str, str] = field(default_factory=dict)

    def all_surfaces(self) -> tuple[str, ...]:
        """Return canonical name plus all known aliases."""
        return (self.canonical_name, *self.aliases)


class RuleBasedNER:
    """High-precision regex and heuristic NER extractor for enterprise documents."""

    _PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
        ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), 0.99),
        ("URL", re.compile(r"\bhttps?://[^\s<>\"')]+"), 0.97),
        (
            "MONEY",
            re.compile(
                r"(?:USD|EUR|GBP|CAD|AUD|\$|€|£)\s?\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?"
                r"(?:\s?(?:million|billion|thousand|M|B|K))?\b",
                re.IGNORECASE,
            ),
            0.94,
        ),
        ("PERCENT", re.compile(r"\b\d{1,3}(?:\.\d+)?%"), 0.95),
        (
            "DATE",
            re.compile(
                r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|"
                r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
                r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|"
                r"Dec(?:ember)?)\s+\d{1,2},?\s+\d{4})\b"
            ),
            0.92,
        ),
        (
            "ORG",
            re.compile(
                r"\b(?:[A-Z][A-Za-z0-9&'-]*\s+){1,5}"
                r"(?:Inc\.?|Corp\.?|Corporation|LLC|Ltd\.?|Limited|LLP|GmbH|PLC|Group|Holdings)\b"
            ),
            0.88,
        ),
        (
            "LAW_REF",
            re.compile(r"\b(?:Section|Article|Clause|Rule)\s+\d+(?:\.\d+)*(?:\([a-z0-9]+\))?\b"),
            0.90,
        ),
        (
            "TICKER",
            re.compile(r"\b(?:NYSE|NASDAQ|LSE):\s*[A-Z]{1,5}\b"),
            0.93,
        ),
    )

    _PERSON_RE = re.compile(r"\b(?:Mr\.|Mrs\.|Ms\.|Dr\.)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b")

    def extract(self, text: str) -> list[Entity]:
        """Extract rule-matched entities from ``text``."""
        found: list[Entity] = []
        for label, pattern, confidence in self._PATTERNS:
            for match in pattern.finditer(text):
                raw = match.group(0)
                found.append(
                    Entity(
                        text=raw,
                        label=label,
                        span=TextSpan(start=match.start(), end=match.end(), text=raw),
                        confidence=confidence,
                        attributes={"extractor": "rule"},
                    )
                )
        for match in self._PERSON_RE.finditer(text):
            person_name = match.group(1)
            if person_name.split()[0] in _STOP_CAPS:
                continue
            start = match.start(1)
            end = match.end(1)
            found.append(
                Entity(
                    text=person_name,
                    label="PERSON",
                    span=TextSpan(start=start, end=end, text=person_name),
                    confidence=0.86,
                    attributes={"extractor": "rule_honorific"},
                )
            )
        return resolve_entity_overlaps(found)


class GazetteerNER:
    """Case-configurable longest-match dictionary entity extractor."""

    def __init__(
        self,
        gazetteer: Mapping[str, Iterable[str]],
        *,
        case_sensitive: bool = False,
        confidence: float = 0.91,
    ) -> None:
        self._case_sensitive = case_sensitive
        self._confidence = confidence
        self._entries: list[tuple[str, str, re.Pattern[str]]] = []
        flags = 0 if case_sensitive else re.IGNORECASE

        items: list[tuple[str, str]] = []
        for label, terms in gazetteer.items():
            for term in terms:
                clean = term.strip()
                if clean:
                    items.append((label, clean))
        # Longest terms first to prefer specific matches during overlap resolution.
        items.sort(key=lambda pair: len(pair[1]), reverse=True)
        for label, term in items:
            pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", flags)
            self._entries.append((label, term, pattern))

    def extract(self, text: str) -> list[Entity]:
        found: list[Entity] = []
        for label, canonical, pattern in self._entries:
            for match in pattern.finditer(text):
                surface = match.group(0)
                found.append(
                    Entity(
                        text=surface,
                        label=label,
                        span=TextSpan(start=match.start(), end=match.end(), text=surface),
                        confidence=self._confidence,
                        canonical_name=canonical,
                        attributes={"extractor": "gazetteer"},
                    )
                )
        return resolve_entity_overlaps(found)


class CompositeNER:
    """Combines multiple NER extractors and resolves overlapping spans."""

    def __init__(self, extractors: Sequence[NERExtractor]) -> None:
        self._extractors = list(extractors)

    def extract(self, text: str) -> list[Entity]:
        merged: list[Entity] = []
        for extractor in self._extractors:
            merged.extend(extractor.extract(text))
        return resolve_entity_overlaps(merged)


class EntityLinker:
    """Links extracted entity mentions to canonical knowledge-base records."""

    def __init__(
        self,
        entries: Iterable[KnowledgeBaseEntry],
        *,
        min_similarity: float = 0.65,
        enforce_label_match: bool = True,
    ) -> None:
        if not (0.0 <= min_similarity <= 1.0):
            raise ValueError("min_similarity must be within [0, 1]")
        self._min_similarity = min_similarity
        self._enforce_label_match = enforce_label_match
        self._by_exact: dict[str, list[KnowledgeBaseEntry]] = {}
        self._all_entries: list[KnowledgeBaseEntry] = []

        for entry in entries:
            self._all_entries.append(entry)
            for surface in entry.all_surfaces():
                key = _normalize_surface(surface)
                if key:
                    self._by_exact.setdefault(key, []).append(entry)

    def link_one(self, entity: Entity) -> Entity:
        """Return a linked copy of ``entity`` when a matching KB entry is found."""
        norm = _normalize_surface(entity.text)
        candidates = self._by_exact.get(norm, [])
        if self._enforce_label_match:
            candidates = [c for c in candidates if c.label == entity.label]
        if candidates:
            best = candidates[0]
            return Entity(
                text=entity.text,
                label=entity.label,
                span=entity.span,
                confidence=min(1.0, max(entity.confidence, 0.95)),
                canonical_id=best.entity_id,
                canonical_name=best.canonical_name,
                attributes={**entity.attributes, "link_method": "exact", "link_score": 1.0},
            )

        best_entry: KnowledgeBaseEntry | None = None
        best_score = 0.0
        for entry in self._all_entries:
            if self._enforce_label_match and entry.label != entity.label:
                continue
            for surface in entry.all_surfaces():
                score = _token_jaccard(entity.text, surface)
                if score > best_score:
                    best_score = score
                    best_entry = entry

        if best_entry is not None and best_score >= self._min_similarity:
            return Entity(
                text=entity.text,
                label=entity.label,
                span=entity.span,
                confidence=round(min(1.0, (entity.confidence + best_score) / 2.0), 4),
                canonical_id=best_entry.entity_id,
                canonical_name=best_entry.canonical_name,
                attributes={
                    **entity.attributes,
                    "link_method": "fuzzy_jaccard",
                    "link_score": round(best_score, 4),
                },
            )
        return entity

    def link(self, entities: Sequence[Entity]) -> list[Entity]:
        """Link a sequence of entities against the configured knowledge base."""
        return [self.link_one(ent) for ent in entities]


def resolve_entity_overlaps(entities: Iterable[Entity]) -> list[Entity]:
    """Resolve overlapping mentions preferring longer spans, then higher confidence."""
    ranked = sorted(
        entities,
        key=lambda e: (-e.span.length, -e.confidence, e.span.start),
    )
    accepted: list[Entity] = []
    for candidate in ranked:
        if any(existing.span.overlaps(candidate.span) for existing in accepted):
            continue
        accepted.append(candidate)
    return sorted(accepted, key=lambda e: (e.span.start, e.span.end))


class NERPipelineStage:
    """Adapter running an extractor and optional entity linker in an NLP pipeline."""

    def __init__(
        self,
        extractor: NERExtractor,
        linker: EntityLinker | None = None,
        *,
        stage_name: str = "ner",
    ) -> None:
        self._extractor = extractor
        self._linker = linker
        self._stage_name = stage_name

    @property
    def name(self) -> str:
        return self._stage_name

    def process(self, doc: DocumentView, context: NLPContext) -> DocumentView:
        entities = self._extractor.extract(doc.text)
        if self._linker is not None:
            entities = self._linker.link(entities)
        for ent in entities:
            doc.add_entity(ent)
            doc.add_annotation(ent.to_annotation(source=self._stage_name))
        return doc
