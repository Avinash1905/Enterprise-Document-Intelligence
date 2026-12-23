"""Inverted lexical index with Okapi BM25 / BM25+ scoring and text analyzer."""

from __future__ import annotations

import heapq
import math
import re
import threading
from collections import Counter, defaultdict
from collections.abc import Sequence

from edi.indexing.base import FilterPredicate, IndexRecord, IndexStats, SearchHit

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_DEFAULT_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
        "will", "with", "this", "but", "not", "can", "all",
    }
)
_SUFFIXES = ("ization", "ational", "fulness", "ousness", "iveness", "ement", "ation", "ment", "ness", "ing", "ies", "ed", "es", "s")


def _light_stem(token: str) -> str:
    if len(token) <= 3 or token.isdigit():
        return token
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "ies":
                return token[:-3] + "y"
            return token[: -len(suffix)]
    return token


class TextAnalyzer:
    """Configurable analyzer performing tokenization, stopword filtering, and stemming."""

    def __init__(
        self,
        *,
        lowercase: bool = True,
        stopwords: frozenset[str] = _DEFAULT_STOPWORDS,
        stemming: bool = True,
        min_token_length: int = 2,
    ) -> None:
        self.lowercase = lowercase
        self.stopwords = stopwords
        self.stemming = stemming
        self.min_token_length = min_token_length

    def analyze(self, text: str) -> list[str]:
        tokens: list[str] = []
        for raw in _TOKEN_RE.findall(text):
            tok = raw.lower() if self.lowercase else raw
            if len(tok) < self.min_token_length or tok in self.stopwords:
                continue
            if self.stemming:
                tok = _light_stem(tok)
            tokens.append(tok)
        return tokens


class BM25Index:
    """Thread-safe inverted index supporting Okapi BM25 and BM25+ ranking."""

    def __init__(
        self,
        *,
        analyzer: TextAnalyzer | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        delta: float = 0.0,
        phrase_boost: float = 0.35,
        name: str = "bm25_index",
    ) -> None:
        if k1 < 0.0:
            raise ValueError("k1 must be non-negative")
        if not (0.0 <= b <= 1.0):
            raise ValueError("b must be in [0, 1]")
        if delta < 0.0:
            raise ValueError("delta must be non-negative")
        self._analyzer = analyzer or TextAnalyzer()
        self.k1 = k1
        self.b = b
        self.delta = delta
        self.phrase_boost = phrase_boost
        self._name = name
        self._lock = threading.RLock()

        self._records: dict[str, IndexRecord] = {}
        self._doc_lengths: dict[str, int] = {}
        self._doc_terms: dict[str, Counter[str]] = {}
        self._postings: dict[str, dict[str, int]] = defaultdict(dict)
        self._total_tokens = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)

    @property
    def avg_doc_length(self) -> float:
        with self._lock:
            if not self._records:
                return 0.0
            return self._total_tokens / len(self._records)

    def _remove_unlocked(self, record_id: str) -> bool:
        old_terms = self._doc_terms.pop(record_id, None)
        if old_terms is None:
            return False
        self._records.pop(record_id, None)
        self._total_tokens -= self._doc_lengths.pop(record_id, 0)
        for term in old_terms:
            posting = self._postings.get(term)
            if posting is not None:
                posting.pop(record_id, None)
                if not posting:
                    del self._postings[term]
        return True

    def upsert(self, records: Sequence[IndexRecord]) -> int:
        """Index or replace lexical records."""
        written = 0
        with self._lock:
            for record in records:
                self._remove_unlocked(record.record_id)
                tokens = self._analyzer.analyze(record.text)
                counts = Counter(tokens)
                self._records[record.record_id] = record
                self._doc_terms[record.record_id] = counts
                self._doc_lengths[record.record_id] = len(tokens)
                self._total_tokens += len(tokens)
                for term, tf in counts.items():
                    self._postings[term][record.record_id] = tf
                written += 1
        return written

    def delete(self, record_ids: Sequence[str]) -> int:
        """Delete records and clean up empty postings lists."""
        removed = 0
        with self._lock:
            for rid in record_ids:
                if self._remove_unlocked(rid):
                    removed += 1
        return removed

    def _idf(self, doc_freq: int, total_docs: int) -> float:
        return math.log(1.0 + (total_docs - doc_freq + 0.5) / (doc_freq + 0.5))

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        predicate: FilterPredicate | None = None,
    ) -> list[SearchHit]:
        """Rank indexed documents against ``query`` using BM25 / BM25+."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query_terms = self._analyzer.analyze(query)
        if not query_terms:
            return []
        phrase = query.strip().lower()
        check_phrase = self.phrase_boost > 0.0 and len(query_terms) > 1 and len(phrase) >= 4

        with self._lock:
            n_docs = len(self._records)
            if n_docs == 0:
                return []
            avgdl = max(self._total_tokens / n_docs, 1.0)
            term_weights = Counter(query_terms)
            scores: dict[str, float] = defaultdict(float)

            for term, q_tf in term_weights.items():
                posting = self._postings.get(term)
                if not posting:
                    continue
                idf = self._idf(len(posting), n_docs)
                for rid, tf in posting.items():
                    record = self._records[rid]
                    if predicate is not None and not predicate(record.metadata):
                        continue
                    dl = self._doc_lengths[rid]
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                    bm25_tf = ((tf * (self.k1 + 1.0)) / denom) + self.delta
                    scores[rid] += idf * bm25_tf * q_tf

            if check_phrase:
                for rid in list(scores):
                    if phrase in self._records[rid].text.lower():
                        scores[rid] *= 1.0 + self.phrase_boost

            top = heapq.nlargest(top_k, scores.items(), key=lambda kv: (kv[1], kv[0]))
            return [
                SearchHit(
                    record_id=rid,
                    score=round(score, 6),
                    text=self._records[rid].text,
                    doc_id=self._records[rid].doc_id,
                    metadata=dict(self._records[rid].metadata),
                    score_components={"bm25": round(score, 6)},
                    source=self._name,
                )
                for rid, score in top
            ]

    def term_document_frequency(self, term: str) -> int:
        analyzed = self._analyzer.analyze(term)
        if not analyzed:
            return 0
        with self._lock:
            return len(self._postings.get(analyzed[0], {}))

    def stats(self) -> IndexStats:
        with self._lock:
            avgdl = (self._total_tokens / len(self._records)) if self._records else 0.0
            return IndexStats(
                name=self._name,
                record_count=len(self._records),
                vocab_size=len(self._postings),
                avg_doc_length=round(avgdl, 2),
                metadata={"k1": self.k1, "b": self.b, "delta": self.delta},
            )
