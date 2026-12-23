"""Extractive TextRank and hierarchical section-aware document summarization."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from edi.nlp.base import DocumentView, NLPContext

_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_WORD_RE = re.compile(r"[A-Za-z0-9]{2,}")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "been", "have", "has", "had", "not", "but", "all", "can", "will", "would",
        "shall", "may", "such", "any", "into", "than", "then", "its", "their", "also",
        "which", "when", "where", "there", "these", "those", "about", "after", "before",
    }
)


@dataclass(frozen=True, slots=True)
class RankedSentence:
    """Sentence paired with its source index and importance score."""

    index: int
    text: str
    score: float


@dataclass(frozen=True, slots=True)
class SummaryResult:
    """Structured output returned by summarizers."""

    summary: str
    selected_sentences: tuple[RankedSentence, ...]
    original_char_count: int
    compression_ratio: float
    section_summaries: dict[str, str] = field(default_factory=dict)


@runtime_checkable
class Summarizer(Protocol):
    """Protocol implemented by document summarizers."""

    def summarize(self, text: str, *, max_sentences: int = 5) -> SummaryResult:
        """Produce a concise summary of ``text``."""
        ...


def split_sentences(text: str) -> list[str]:
    """Split text into cleaned non-empty sentences."""
    normalized = re.sub(r"\s+", " ", text.strip())
    if not normalized:
        return []
    return [seg.strip() for seg in _SENT_RE.split(normalized) if seg.strip()]


def _tf_vector(sentence: str) -> Counter[str]:
    return Counter(
        tok.lower()
        for tok in _WORD_RE.findall(sentence)
        if tok.lower() not in _STOPWORDS
    )


def _cosine_tf(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    if not common:
        return 0.0
    dot = sum(a[t] * b[t] for t in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return 0.0 if (na == 0.0 or nb == 0.0) else dot / (na * nb)


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [("body", text.strip())]
    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append(("introduction", preamble))
    for idx, match in enumerate(matches):
        title = match.group(1).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((title, body))
    return sections


class TextRankSummarizer:
    """Extractive summarizer using PageRank power iteration over sentence similarity."""

    def __init__(
        self,
        *,
        damping: float = 0.85,
        max_iterations: int = 50,
        tolerance: float = 1e-5,
        lead_bias: float = 0.12,
        redundancy_penalty: float = 0.65,
    ) -> None:
        if not (0.0 < damping < 1.0):
            raise ValueError("damping must be strictly between 0 and 1")
        self.damping = damping
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.lead_bias = lead_bias
        self.redundancy_penalty = redundancy_penalty

    def _build_similarity_matrix(self, vectors: list[Counter[str]]) -> list[list[float]]:
        n = len(vectors)
        matrix = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                sim = _cosine_tf(vectors[i], vectors[j])
                matrix[i][j] = sim
                matrix[j][i] = sim
        return matrix

    def _pagerank(self, matrix: list[list[float]]) -> list[float]:
        n = len(matrix)
        if n == 0:
            return []
        if n == 1:
            return [1.0]
        row_sums = [sum(row) for row in matrix]
        scores = [1.0 / n] * n
        base = (1.0 - self.damping) / n

        for _ in range(self.max_iterations):
            updated = [0.0] * n
            for i in range(n):
                rank_sum = 0.0
                for j in range(n):
                    if row_sums[j] > 0.0:
                        rank_sum += (matrix[j][i] / row_sums[j]) * scores[j]
                updated[i] = base + self.damping * rank_sum
            delta = sum(abs(updated[i] - scores[i]) for i in range(n))
            scores = updated
            if delta < self.tolerance:
                break

        # Apply subtle position prior favoring early thesis sentences.
        for i in range(n):
            position_bonus = self.lead_bias / (1.0 + i * 0.5)
            scores[i] += position_bonus
        max_score = max(scores) or 1.0
        return [s / max_score for s in scores]

    def _select_diverse(
        self,
        sentences: list[str],
        scores: list[float],
        vectors: list[Counter[str]],
        max_sentences: int,
    ) -> list[RankedSentence]:
        remaining = list(range(len(sentences)))
        chosen: list[int] = []
        while remaining and len(chosen) < max_sentences:
            best_idx = remaining[0]
            best_val = -1.0
            for idx in remaining:
                redundancy = (
                    max(_cosine_tf(vectors[idx], vectors[c]) for c in chosen)
                    if chosen
                    else 0.0
                )
                adjusted = scores[idx] * (1.0 - self.redundancy_penalty * redundancy)
                if adjusted > best_val:
                    best_val = adjusted
                    best_idx = idx
            chosen.append(best_idx)
            remaining.remove(best_idx)

        ordered = sorted(chosen)
        return [
            RankedSentence(index=i, text=sentences[i], score=round(scores[i], 4))
            for i in ordered
        ]

    def summarize(self, text: str, *, max_sentences: int = 5) -> SummaryResult:
        if max_sentences <= 0:
            raise ValueError("max_sentences must be positive")
        original_len = len(text)
        sentences = split_sentences(text)
        if not sentences:
            return SummaryResult(
                summary="",
                selected_sentences=(),
                original_char_count=original_len,
                compression_ratio=0.0,
            )
        if len(sentences) <= max_sentences:
            selected = tuple(
                RankedSentence(index=i, text=s, score=1.0)
                for i, s in enumerate(sentences)
            )
            joined = " ".join(sentences)
            return SummaryResult(
                summary=joined,
                selected_sentences=selected,
                original_char_count=original_len,
                compression_ratio=round(len(joined) / max(original_len, 1), 4),
            )

        vectors = [_tf_vector(s) for s in sentences]
        matrix = self._build_similarity_matrix(vectors)
        scores = self._pagerank(matrix)
        selected = self._select_diverse(sentences, scores, vectors, max_sentences)
        joined = " ".join(item.text for item in selected)
        return SummaryResult(
            summary=joined,
            selected_sentences=tuple(selected),
            original_char_count=original_len,
            compression_ratio=round(len(joined) / max(original_len, 1), 4),
        )


class HierarchicalSummarizer:
    """Map-reduce summarizer producing per-section and global executive summaries."""

    def __init__(
        self,
        base_summarizer: Summarizer | None = None,
        *,
        sentences_per_section: int = 2,
        max_chunk_chars: int = 3000,
    ) -> None:
        self._base = base_summarizer or TextRankSummarizer()
        self._sentences_per_section = sentences_per_section
        self._max_chunk_chars = max_chunk_chars

    def _sub_split(self, body: str) -> list[str]:
        if len(body) <= self._max_chunk_chars:
            return [body]
        paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
        chunks: list[str] = []
        buf = ""
        for para in paragraphs:
            candidate = f"{buf}\n\n{para}" if buf else para
            if len(candidate) <= self._max_chunk_chars:
                buf = candidate
            else:
                if buf:
                    chunks.append(buf)
                buf = para
        if buf:
            chunks.append(buf)
        return chunks or [body]

    def summarize(self, text: str, *, max_sentences: int = 5) -> SummaryResult:
        original_len = len(text)
        sections = _split_markdown_sections(text)
        section_summaries: dict[str, str] = {}
        intermediate: list[str] = []

        for title, body in sections:
            sub_chunks = self._sub_split(body)
            if len(sub_chunks) == 1:
                sec_res = self._base.summarize(body, max_sentences=self._sentences_per_section)
            else:
                partials = [
                    self._base.summarize(chunk, max_sentences=self._sentences_per_section).summary
                    for chunk in sub_chunks
                ]
                sec_res = self._base.summarize(
                    " ".join(partials), max_sentences=self._sentences_per_section
                )
            section_summaries[title] = sec_res.summary
            if sec_res.summary:
                intermediate.append(sec_res.summary)

        combined = " ".join(intermediate)
        global_res = self._base.summarize(combined, max_sentences=max_sentences)
        return SummaryResult(
            summary=global_res.summary,
            selected_sentences=global_res.selected_sentences,
            original_char_count=original_len,
            compression_ratio=round(len(global_res.summary) / max(original_len, 1), 4),
            section_summaries=section_summaries,
        )


class SummarizationStage:
    """NLP pipeline stage storing executive and section summaries in metadata."""

    def __init__(
        self,
        summarizer: Summarizer | None = None,
        *,
        max_sentences: int = 4,
    ) -> None:
        self._summarizer = summarizer or HierarchicalSummarizer()
        self._max_sentences = max_sentences

    @property
    def name(self) -> str:
        return "summarizer"

    def process(self, doc: DocumentView, context: NLPContext) -> DocumentView:
        result = self._summarizer.summarize(doc.text, max_sentences=self._max_sentences)
        doc.metadata["summary"] = result.summary
        doc.metadata["summary_compression_ratio"] = result.compression_ratio
        if result.section_summaries:
            doc.metadata["section_summaries"] = result.section_summaries
        return doc
