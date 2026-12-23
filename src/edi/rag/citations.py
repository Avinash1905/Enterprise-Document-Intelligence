"""Citation extraction, inline source grounding verification, and bibliography formatting."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

from .prompts import ContextChunk

_CITATION_PATTERN = re.compile(r"\[(S\d+)\]")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_WORD_PATTERN = re.compile(r"[a-z0-9]+")
_NUMBER_PATTERN = re.compile(r"\$?\d+(?:,\d{3})*(?:\.\d+)?%?")

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
        "will", "with", "this", "these", "those", "which", "who", "also", "been",
    }
)


@dataclass(frozen=True)
class Citation:
    """Resolved inline citation linking an answer marker to a document chunk."""

    label: str
    chunk_id: str
    document_id: str
    title: str
    page: int | None
    excerpt: str


@dataclass(frozen=True)
class ClaimVerification:
    """Grounding evaluation for a single sentence/claim in the generated answer."""

    claim: str
    cited_labels: tuple[str, ...]
    invalid_labels: tuple[str, ...]
    overlap_score: float
    bigram_score: float
    missing_numbers: tuple[str, ...]
    grounded: bool
    best_source_label: str | None


@dataclass(frozen=True)
class CitationReport:
    """Aggregated citation verification report across an entire answer."""

    answer: str
    citations: tuple[Citation, ...]
    claims: tuple[ClaimVerification, ...]
    groundedness_score: float
    invalid_labels: tuple[str, ...]
    uncited_claim_count: int
    ungrounded_claim_count: int

    def format_bibliography(self) -> str:
        """Render used citations as a stable Markdown reference list."""
        if not self.citations:
            return ""
        lines = ["Sources:"]
        for c in self.citations:
            title = c.title or c.document_id
            page_info = f", p. {c.page}" if c.page is not None else ""
            lines.append(f"- [{c.label}] {title} (`{c.document_id}`{page_info})")
        return "\n".join(lines)


def split_sentences(text: str) -> list[str]:
    """Split prose into non-empty sentences while preserving inline markers."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return []
    return [s.strip() for s in _SENTENCE_SPLIT.split(cleaned) if s.strip()]


def extract_citation_labels(text: str) -> list[str]:
    """Return unique inline ``[S#]`` citation labels in first-appearance order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for label in _CITATION_PATTERN.findall(text):
        if label not in seen:
            seen.add(label)
            ordered.append(label)
    return ordered


def _content_tokens(text: str) -> list[str]:
    return [w for w in _WORD_PATTERN.findall(text.lower()) if len(w) > 1 and w not in _STOPWORDS]


def _bigrams(tokens: Sequence[str]) -> set[tuple[str, str]]:
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def _normalize_number(token: str) -> str:
    return token.replace(",", "").strip()


def compute_idf(documents: Sequence[str]) -> dict[str, float]:
    """Compute smoothed inverse document frequency weights over context chunks."""
    n = len(documents)
    if n == 0:
        return {}
    df: Counter[str] = Counter()
    for doc in documents:
        df.update(set(_content_tokens(doc)))
    return {term: math.log((n + 1.0) / (count + 1.0)) + 1.0 for term, count in df.items()}


def compute_lexical_overlap(
    claim_tokens: Sequence[str],
    source_tokens: set[str],
    idf: Mapping[str, float],
) -> float:
    """IDF-weighted fraction of claim content tokens supported by a source."""
    if not claim_tokens:
        return 1.0
    total = 0.0
    matched = 0.0
    for tok in set(claim_tokens):
        w = idf.get(tok, 1.0)
        total += w
        if tok in source_tokens:
            matched += w
    return matched / total if total > 0 else 0.0


def compute_ngram_containment(claim_tokens: Sequence[str], source_tokens: Sequence[str]) -> float:
    """Fraction of claim bigrams appearing in the source text."""
    cb = _bigrams(claim_tokens)
    if not cb:
        return 1.0 if not claim_tokens else (1.0 if set(claim_tokens) <= set(source_tokens) else 0.0)
    sb = _bigrams(source_tokens)
    return len(cb & sb) / len(cb)


class CitationVerifier:
    """Verifies that generated claims align with their cited source chunks."""

    def __init__(
        self,
        *,
        overlap_threshold: float = 0.45,
        require_numbers_in_source: bool = True,
        excerpt_chars: int = 200,
    ) -> None:
        self.overlap_threshold = overlap_threshold
        self.require_numbers_in_source = require_numbers_in_source
        self.excerpt_chars = excerpt_chars

    def _build_citation(self, label: str, chunk: ContextChunk) -> Citation:
        excerpt = chunk.text.strip().replace("\n", " ")
        if len(excerpt) > self.excerpt_chars:
            excerpt = excerpt[: self.excerpt_chars].rstrip() + "..."
        return Citation(
            label=label,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            title=chunk.title,
            page=chunk.page,
            excerpt=excerpt,
        )

    def verify(self, answer: str, citation_map: Mapping[str, ContextChunk]) -> CitationReport:
        """Audit all sentences and ``[S#]`` markers in ``answer`` against ``citation_map``."""
        all_labels = extract_citation_labels(answer)
        valid_citations = tuple(
            self._build_citation(lbl, citation_map[lbl])
            for lbl in all_labels
            if lbl in citation_map
        )
        invalid_global = sorted(lbl for lbl in all_labels if lbl not in citation_map)

        idf = compute_idf([c.text for c in citation_map.values()])
        source_tok_lists = {lbl: _content_tokens(c.text) for lbl, c in citation_map.items()}
        source_tok_sets = {lbl: set(toks) for lbl, toks in source_tok_lists.items()}
        source_numbers = {
            lbl: {_normalize_number(n) for n in _NUMBER_PATTERN.findall(c.text)}
            for lbl, c in citation_map.items()
        }

        sentences = split_sentences(answer)
        claim_results: list[ClaimVerification] = []
        uncited_count = 0
        ungrounded_count = 0

        for sentence in sentences:
            cited = extract_citation_labels(sentence)
            valid_cited = [lbl for lbl in cited if lbl in citation_map]
            invalid_cited = tuple(lbl for lbl in cited if lbl not in citation_map)
            stripped = _CITATION_PATTERN.sub("", sentence).strip()
            c_tokens = _content_tokens(stripped)
            c_numbers = [_normalize_number(n) for n in _NUMBER_PATTERN.findall(stripped)]

            if not cited:
                uncited_count += 1

            pool_labels = valid_cited if valid_cited else list(citation_map.keys())
            combined_tokens: set[str] = set()
            combined_numbers: set[str] = set()
            for lbl in pool_labels:
                combined_tokens.update(source_tok_sets[lbl])
                combined_numbers.update(source_numbers[lbl])

            overlap = compute_lexical_overlap(c_tokens, combined_tokens, idf)

            best_label: str | None = None
            best_score = -1.0
            best_bigram = 0.0
            for lbl in pool_labels:
                s_ov = compute_lexical_overlap(c_tokens, source_tok_sets[lbl], idf)
                s_bg = compute_ngram_containment(c_tokens, source_tok_lists[lbl])
                combined = 0.7 * s_ov + 0.3 * s_bg
                if combined > best_score:
                    best_score = combined
                    best_label = lbl
                    best_bigram = s_bg

            missing_nums = tuple(n for n in c_numbers if n not in combined_numbers)
            numbers_ok = (not self.require_numbers_in_source) or (not missing_nums)
            has_valid_ref = bool(valid_cited) or not c_tokens
            grounded = (
                overlap >= self.overlap_threshold
                and numbers_ok
                and not invalid_cited
                and (has_valid_ref or not citation_map)
            )
            if not grounded:
                ungrounded_count += 1

            claim_results.append(
                ClaimVerification(
                    claim=sentence,
                    cited_labels=tuple(cited),
                    invalid_labels=invalid_cited,
                    overlap_score=round(overlap, 4),
                    bigram_score=round(best_bigram, 4),
                    missing_numbers=missing_nums,
                    grounded=grounded,
                    best_source_label=best_label,
                )
            )

        if not claim_results:
            score = 0.0
        else:
            score = round(sum(1 for c in claim_results if c.grounded) / len(claim_results), 4)

        return CitationReport(
            answer=answer,
            citations=valid_citations,
            claims=tuple(claim_results),
            groundedness_score=score,
            invalid_labels=tuple(invalid_global),
            uncited_claim_count=uncited_count,
            ungrounded_claim_count=ungrounded_count,
        )
