"""Query rewriting, synonym expansion, spell correction, and HyDE generation."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_CONVERSATIONAL_PREFIXES = (
    re.compile(r"^(?:can|could|would)\s+you\s+(?:please\s+)?(?:find|show|tell|explain|give)\s+(?:me\s+)?", re.I),
    re.compile(r"^(?:please\s+)?(?:search\s+for|look\s+up|what\s+(?:is|are)\s+(?:the\s+)?)", re.I),
    re.compile(r"^(?:i\s+(?:want|need)\s+to\s+know\s+(?:about\s+)?)", re.I),
)

_DEFAULT_ACRONYMS: dict[str, str] = {
    "sla": "service level agreement",
    "pii": "personally identifiable information",
    "phi": "protected health information",
    "pci": "payment card industry",
    "nda": "non-disclosure agreement",
    "msa": "master services agreement",
    "sow": "statement of work",
    "soc2": "service organization control 2",
    "gdpr": "general data protection regulation",
    "rbac": "role-based access control",
}

_DEFAULT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "terminate": ("cancel", "end", "rescind"),
    "contract": ("agreement", "deed", "covenant"),
    "invoice": ("bill", "statement", "remittance"),
    "penalty": ("fine", "sanction", "liquidated damages"),
    "breach": ("violation", "infringement", "default"),
    "policy": ("guideline", "standard", "directive"),
    "retention": ("archival", "preservation", "storage period"),
}


@dataclass(frozen=True, slots=True)
class ExpandedQuery:
    """Output produced by :class:`QueryExpansionEngine`."""

    original: str
    rewritten: str
    expanded_terms: tuple[str, ...]
    variants: tuple[str, ...]
    hypothetical_document: str | None = None
    corrections: dict[str, str] = field(default_factory=dict)

    @property
    def combined_lexical_query(self) -> str:
        """Return rewritten query concatenated with unique expansion terms."""
        base_tokens = {t.lower() for t in _TOKEN_RE.findall(self.rewritten)}
        extras = [t for t in self.expanded_terms if t.lower() not in base_tokens]
        if not extras:
            return self.rewritten
        return f"{self.rewritten} {' '.join(extras)}"


@runtime_checkable
class HyDEGenerator(Protocol):
    """Protocol generating hypothetical answer passages for dense retrieval."""

    def generate(self, query: str) -> str:
        ...


class TemplateHyDEGenerator:
    """Zero-dependency HyDE passage generator using enterprise document templates."""

    def generate(self, query: str) -> str:
        cleaned = query.strip().rstrip("?.!")
        if not cleaned:
            return ""
        return (
            f"Summary regarding {cleaned}. "
            f"This section defines policies, obligations, thresholds, and procedures "
            f"pertaining to {cleaned}. Compliance controls and review requirements apply "
            f"to all stakeholders covered by {cleaned}."
        )


class QueryRewriter:
    """Normalizes conversational queries and expands known acronyms."""

    def __init__(self, acronyms: Mapping[str, str] | None = None) -> None:
        self._acronyms = {k.lower(): v for k, v in (acronyms or _DEFAULT_ACRONYMS).items()}

    def rewrite(self, query: str, *, expand_acronyms: bool = True) -> str:
        text = re.sub(r"\s+", " ", query.strip())
        for prefix in _CONVERSATIONAL_PREFIXES:
            text = prefix.sub("", text).strip()
        text = text.rstrip("?").strip()
        if not text:
            return query.strip()
        if expand_acronyms:
            extras: list[str] = []
            seen = {t.lower() for t in _TOKEN_RE.findall(text)}
            for tok in _TOKEN_RE.findall(text):
                expansion = self._acronyms.get(tok.lower())
                if expansion and expansion not in text.lower():
                    extras.append(expansion)
                    seen.update(expansion.split())
            if extras:
                text = f"{text} ({'; '.join(extras)})"
        return text


class SynonymExpander:
    """Expands query tokens using curated domain synonym rings."""

    def __init__(
        self,
        synonyms: Mapping[str, Iterable[str]] | None = None,
        *,
        max_per_term: int = 2,
    ) -> None:
        source = synonyms if synonyms is not None else _DEFAULT_SYNONYMS
        self._synonyms: dict[str, list[str]] = {
            key.lower(): [s.lower() for s in vals] for key, vals in source.items()
        }
        self._max_per_term = max_per_term

    def expand(self, text: str) -> list[str]:
        tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
        expanded: list[str] = []
        seen: set[str] = set()
        for tok in tokens:
            for syn in self._synonyms.get(tok, ())[: self._max_per_term]:
                if syn not in seen and syn != tok:
                    seen.add(syn)
                    expanded.append(syn)
        return expanded


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


class VocabularySpellCorrector:
    """Corrects out-of-vocabulary query tokens using bounded edit distance."""

    def __init__(self, vocabulary: Iterable[str], *, max_distance: int = 2) -> None:
        self._vocab = sorted({w.lower() for w in vocabulary if len(w) >= 3})
        self._vocab_set = set(self._vocab)
        self._max_distance = max_distance

    def correct_query(self, query: str) -> tuple[str, dict[str, str]]:
        corrections: dict[str, str] = {}
        tokens = query.split()
        rebuilt: list[str] = []
        for raw in tokens:
            clean = re.sub(r"[^A-Za-z0-9]", "", raw).lower()
            if len(clean) < 4 or clean.isdigit() or clean in self._vocab_set:
                rebuilt.append(raw)
                continue
            best_word = clean
            best_dist = self._max_distance + 1
            for cand in self._vocab:
                if abs(len(cand) - len(clean)) > self._max_distance:
                    continue
                dist = _levenshtein(clean, cand)
                if dist < best_dist:
                    best_dist = dist
                    best_word = cand
                    if dist == 1:
                        break
            if best_word != clean and best_dist <= self._max_distance:
                corrections[raw] = best_word
                rebuilt.append(best_word)
            else:
                rebuilt.append(raw)
        return " ".join(rebuilt), corrections


class QueryExpansionEngine:
    """Orchestrates rewriting, spell-checking, synonym expansion, and HyDE."""

    def __init__(
        self,
        *,
        rewriter: QueryRewriter | None = None,
        synonyms: SynonymExpander | None = None,
        spell_corrector: VocabularySpellCorrector | None = None,
        hyde: HyDEGenerator | None = None,
    ) -> None:
        self._rewriter = rewriter or QueryRewriter()
        self._synonyms = synonyms or SynonymExpander()
        self._spell = spell_corrector
        self._hyde = hyde or TemplateHyDEGenerator()

    def expand(self, query: str, *, include_hyde: bool = False) -> ExpandedQuery:
        corrections: dict[str, str] = {}
        working = query.strip()
        if self._spell is not None and working:
            working, corrections = self._spell.correct_query(working)
        rewritten = self._rewriter.rewrite(working)
        exp_terms = self._synonyms.expand(rewritten)

        variants: list[str] = [working]
        if rewritten != working:
            variants.append(rewritten)
        if exp_terms:
            variants.append(f"{working} {' '.join(exp_terms[:4])}")
        deduped = tuple(dict.fromkeys(v for v in variants if v))

        hypo = self._hyde.generate(rewritten) if include_hyde and rewritten else None
        return ExpandedQuery(
            original=query,
            rewritten=rewritten,
            expanded_terms=tuple(exp_terms),
            variants=deduped,
            hypothetical_document=hypo,
            corrections=corrections,
        )
