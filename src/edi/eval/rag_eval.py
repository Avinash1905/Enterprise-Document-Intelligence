"""RAG answer quality evaluators for faithfulness, relevance, and citations.

Designed to run deterministically offline in unit tests and CI regression gates,
while allowing callers to inject a custom semantic verifier callback when an
LLM judge is enabled.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Sequence


_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
        "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "that",
        "the", "their", "there", "this", "to", "was", "were", "will", "with",
        "what", "when", "where", "which", "who", "why", "how", "can", "could",
        "should", "would", "may", "might", "also", "been", "being", "had",
        "into", "more", "most", "other", "over", "such", "than", "then", "they",
        "those", "through", "under", "up", "very", "we", "you", "your",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.-]*")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CITATION_RE = re.compile(r"\[([A-Za-z0-9_.:-]+)\]")


@dataclass(frozen=True)
class ContextChunk:
    """Retrieved source chunk passed into the RAG generator."""

    chunk_id: str
    text: str
    document_id: str = ""
    score: float = 0.0
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RagSample:
    """Single RAG question-context-answer sample to evaluate."""

    sample_id: str
    question: str
    answer: str
    contexts: tuple[ContextChunk, ...]
    expected_answer: str = ""


@dataclass(frozen=True)
class ClaimVerdict:
    """Grounding evaluation result for an individual answer claim."""

    claim: str
    supported: bool
    overlap_score: float
    best_chunk_id: str | None


@dataclass(frozen=True)
class CitationReport:
    """Citation precision, coverage, and hallucinated-id diagnostics."""

    cited_ids: tuple[str, ...]
    valid_ids: tuple[str, ...]
    invalid_ids: tuple[str, ...]
    precision: float
    sentence_coverage: float


@dataclass(frozen=True)
class RagEvalResult:
    """Composite RAG evaluation score for a single generated response."""

    sample_id: str
    faithfulness: float
    answer_relevance: float
    context_coverage: float
    citation_precision: float
    citation_coverage: float
    overall_score: float
    claim_verdicts: tuple[ClaimVerdict, ...]
    citations: CitationReport
    flags: tuple[str, ...]

    def as_dict(self) -> dict[str, float | str | list[str]]:
        return {
            "sample_id": self.sample_id,
            "faithfulness": round(self.faithfulness, 6),
            "answer_relevance": round(self.answer_relevance, 6),
            "context_coverage": round(self.context_coverage, 6),
            "citation_precision": round(self.citation_precision, 6),
            "citation_coverage": round(self.citation_coverage, 6),
            "overall_score": round(self.overall_score, 6),
            "flags": list(self.flags),
        }


ClaimVerifier = Callable[[str, Sequence[ContextChunk]], tuple[bool, float, str | None]]


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Lowercase alphanumeric tokenizer with optional stopword removal."""
    tokens = _TOKEN_RE.findall(text.lower())
    cleaned = [tok.strip("._-") for tok in tokens]
    return [
        tok for tok in cleaned
        if tok and (not remove_stopwords or tok not in _STOPWORDS)
    ]


def split_claims(answer: str) -> list[str]:
    """Split an answer into candidate factual claims, stripping bullet markers."""
    stripped = re.sub(r"\s+", " ", answer.strip())
    if not stripped:
        return []
    raw_parts = _SENTENCE_SPLIT_RE.split(answer)
    claims: list[str] = []
    for part in raw_parts:
        candidate = re.sub(r"^\s*[-*•]\s+|\s*^\d+[.)]\s+", "", part).strip()
        if len(candidate) >= 8 and tokenize(candidate):
            claims.append(candidate)
    return claims


def extract_citations(text: str) -> list[str]:
    """Extract ordered, deduplicated inline citation markers such as ``[doc_1]``."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _CITATION_RE.finditer(text):
        cid = match.group(1)
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered


def cosine_term_similarity(text_a: str, text_b: str) -> float:
    """Compute bag-of-words cosine similarity on content tokens."""
    vec_a = Counter(tokenize(text_a))
    vec_b = Counter(tokenize(text_b))
    if not vec_a or not vec_b:
        return 0.0
    shared = set(vec_a) & set(vec_b)
    dot = sum(vec_a[t] * vec_b[t] for t in shared)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _default_claim_verifier(
    claim: str,
    contexts: Sequence[ContextChunk],
    *,
    support_threshold: float = 0.45,
) -> tuple[bool, float, str | None]:
    claim_no_cite = _CITATION_RE.sub("", claim)
    claim_tokens = set(tokenize(claim_no_cite))
    if not claim_tokens or not contexts:
        return False, 0.0, None
    best_overlap = 0.0
    best_chunk_id: str | None = None
    for chunk in contexts:
        chunk_tokens = set(tokenize(chunk.text))
        if not chunk_tokens:
            continue
        overlap = len(claim_tokens & chunk_tokens) / float(len(claim_tokens))
        if overlap > best_overlap:
            best_overlap = overlap
            best_chunk_id = chunk.chunk_id
    return best_overlap >= support_threshold, best_overlap, best_chunk_id


def score_faithfulness(
    answer: str,
    contexts: Sequence[ContextChunk],
    *,
    support_threshold: float = 0.45,
    verifier: ClaimVerifier | None = None,
) -> tuple[float, tuple[ClaimVerdict, ...]]:
    """Estimate fraction of answer claims grounded in the retrieved contexts."""
    claims = split_claims(answer)
    if not claims:
        return 0.0, ()
    verdicts: list[ClaimVerdict] = []
    for claim in claims:
        if verifier is not None:
            supported, score, chunk_id = verifier(claim, contexts)
        else:
            supported, score, chunk_id = _default_claim_verifier(
                claim,
                contexts,
                support_threshold=support_threshold,
            )
        verdicts.append(
            ClaimVerdict(
                claim=claim,
                supported=supported,
                overlap_score=score,
                best_chunk_id=chunk_id,
            )
        )
    grounded = sum(1 for v in verdicts if v.supported)
    return grounded / float(len(verdicts)), tuple(verdicts)


def score_answer_relevance(
    question: str,
    answer: str,
    expected_answer: str = "",
) -> float:
    """Measure how directly the answer addresses the question (and optional reference)."""
    clean_answer = _CITATION_RE.sub("", answer)
    if not clean_answer.strip() or not question.strip():
        return 0.0
    q_sim = cosine_term_similarity(question, clean_answer)
    q_tokens = set(tokenize(question))
    a_tokens = set(tokenize(clean_answer))
    q_coverage = (len(q_tokens & a_tokens) / float(len(q_tokens))) if q_tokens else 0.0
    base = 0.55 * q_sim + 0.45 * q_coverage
    if expected_answer.strip():
        ref_sim = cosine_term_similarity(expected_answer, clean_answer)
        return min(1.0, 0.5 * base + 0.5 * ref_sim)
    return min(1.0, base)


def score_context_coverage(
    question: str,
    contexts: Sequence[ContextChunk],
) -> float:
    """Compute fraction of unique content tokens from the question found in context."""
    q_tokens = set(tokenize(question))
    if not q_tokens or not contexts:
        return 0.0
    ctx_tokens: set[str] = set()
    for chunk in contexts:
        ctx_tokens.update(tokenize(chunk.text))
    return len(q_tokens & ctx_tokens) / float(len(q_tokens))


def evaluate_citations(
    answer: str,
    contexts: Sequence[ContextChunk],
) -> CitationReport:
    """Verify inline citation markers map to valid retrieved chunk/document IDs."""
    valid_pool = {c.chunk_id for c in contexts}
    valid_pool.update(c.document_id for c in contexts if c.document_id)
    cited = extract_citations(answer)
    valid = [cid for cid in cited if cid in valid_pool]
    invalid = [cid for cid in cited if cid not in valid_pool]
    precision = (len(valid) / float(len(cited))) if cited else 0.0

    claims = split_claims(answer)
    if not claims:
        coverage = 0.0
    else:
        cited_sentences = sum(
            1
            for sentence in claims
            if any(cid in valid_pool for cid in extract_citations(sentence))
        )
        coverage = cited_sentences / float(len(claims))

    return CitationReport(
        cited_ids=tuple(cited),
        valid_ids=tuple(valid),
        invalid_ids=tuple(invalid),
        precision=precision,
        sentence_coverage=coverage,
    )


def evaluate_rag_response(
    sample: RagSample,
    *,
    support_threshold: float = 0.45,
    verifier: ClaimVerifier | None = None,
) -> RagEvalResult:
    """Evaluate a full RAG sample and return scores plus diagnostic flags."""
    faithfulness, verdicts = score_faithfulness(
        sample.answer,
        sample.contexts,
        support_threshold=support_threshold,
        verifier=verifier,
    )
    relevance = score_answer_relevance(
        sample.question,
        sample.answer,
        expected_answer=sample.expected_answer,
    )
    context_cov = score_context_coverage(sample.question, sample.contexts)
    citations = evaluate_citations(sample.answer, sample.contexts)

    overall = (
        0.40 * faithfulness
        + 0.25 * relevance
        + 0.15 * context_cov
        + 0.10 * citations.precision
        + 0.10 * citations.sentence_coverage
    )

    flags: list[str] = []
    if faithfulness < 0.6:
        flags.append("low_faithfulness")
    if relevance < 0.35:
        flags.append("low_relevance")
    if citations.invalid_ids:
        flags.append("hallucinated_citation")
    if not citations.cited_ids and sample.answer.strip():
        flags.append("missing_citations")
    if context_cov < 0.4:
        flags.append("weak_context_coverage")

    return RagEvalResult(
        sample_id=sample.sample_id,
        faithfulness=faithfulness,
        answer_relevance=relevance,
        context_coverage=context_cov,
        citation_precision=citations.precision,
        citation_coverage=citations.sentence_coverage,
        overall_score=overall,
        claim_verdicts=verdicts,
        citations=citations,
        flags=tuple(flags),
    )
