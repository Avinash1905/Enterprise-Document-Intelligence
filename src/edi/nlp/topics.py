"""Keyword, RAKE keyphrase, and TF-IDF topic extraction."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from edi.nlp.base import DocumentView, NLPContext

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'-]{1,}")
_DELIM_RE = re.compile(r"[.,;:!?()\[\]{}\"/\\\n]+")

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
        "will", "with", "this", "these", "those", "but", "not", "can", "may", "shall",
        "such", "any", "all", "our", "your", "their", "we", "they", "you", "he", "she",
        "into", "over", "under", "than", "then", "also", "been", "being", "about",
    }
)


@dataclass(frozen=True, slots=True)
class ScoredTerm:
    """Single keyword or multi-word keyphrase with relevance score."""

    term: str
    score: float
    frequency: int = 1


@dataclass(frozen=True, slots=True)
class TopicCluster:
    """Group of related documents characterized by top TF-IDF terms."""

    topic_id: int
    label: str
    top_terms: tuple[str, ...]
    doc_ids: tuple[str, ...]
    metadata: dict[str, float] = field(default_factory=dict)


def _tokenize(text: str) -> list[str]:
    return [tok.lower().strip("'-") for tok in _WORD_RE.findall(text)]


class TFIDFModel:
    """Pure-Python smoothed TF-IDF model with sublinear term frequency scaling."""

    def __init__(self, *, min_df: int = 1, max_df_ratio: float = 0.95, sublinear_tf: bool = True) -> None:
        if min_df < 1:
            raise ValueError("min_df must be >= 1")
        if not (0.0 < max_df_ratio <= 1.0):
            raise ValueError("max_df_ratio must be in (0, 1]")
        self.min_df = min_df
        self.max_df_ratio = max_df_ratio
        self.sublinear_tf = sublinear_tf
        self._idf: dict[str, float] = {}
        self._doc_count = 0

    @property
    def vocabulary(self) -> frozenset[str]:
        return frozenset(self._idf.keys())

    def fit(self, documents: Sequence[str]) -> TFIDFModel:
        if not documents:
            raise ValueError("documents must be non-empty")
        n_docs = len(documents)
        self._doc_count = n_docs
        df: Counter[str] = Counter()
        for doc in documents:
            unique_terms = {t for t in _tokenize(doc) if t and t not in _STOPWORDS and len(t) > 2}
            df.update(unique_terms)

        max_df = max(self.min_df, int(math.ceil(self.max_df_ratio * n_docs)))
        self._idf = {}
        for term, count in df.items():
            if count < self.min_df or (n_docs > 2 and count > max_df):
                continue
            self._idf[term] = math.log((1.0 + n_docs) / (1.0 + count)) + 1.0
        return self

    def transform_one(self, text: str) -> dict[str, float]:
        if not self._idf:
            return {}
        counts = Counter(t for t in _tokenize(text) if t in self._idf)
        if not counts:
            return {}
        weights: dict[str, float] = {}
        for term, freq in counts.items():
            tf = (1.0 + math.log(freq)) if self.sublinear_tf else float(freq)
            weights[term] = tf * self._idf[term]
        norm = math.sqrt(sum(v * v for v in weights.values())) or 1.0
        return {term: val / norm for term, val in weights.items()}

    def top_keywords(self, text: str, *, top_k: int = 10) -> list[ScoredTerm]:
        counts = Counter(t for t in _tokenize(text) if t in self._idf)
        weights = self.transform_one(text)
        ranked = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [
            ScoredTerm(term=term, score=round(score, 4), frequency=counts[term])
            for term, score in ranked
        ]


class RAKEKeyphraseExtractor:
    """Rapid Automatic Keyword Extraction (RAKE) for multi-word keyphrases."""

    def __init__(
        self,
        *,
        max_phrase_words: int = 4,
        min_word_length: int = 3,
        stopwords: frozenset[str] = _STOPWORDS,
    ) -> None:
        self.max_phrase_words = max_phrase_words
        self.min_word_length = min_word_length
        self.stopwords = stopwords

    def _candidate_phrases(self, text: str) -> list[list[str]]:
        phrases: list[list[str]] = []
        for segment in _DELIM_RE.split(text):
            current: list[str] = []
            for tok in _tokenize(segment):
                if not tok or tok in self.stopwords or len(tok) < self.min_word_length or tok.isdigit():
                    if current:
                        phrases.append(current)
                        current = []
                else:
                    current.append(tok)
                    if len(current) >= self.max_phrase_words:
                        phrases.append(current)
                        current = []
            if current:
                phrases.append(current)
        return phrases

    def extract(self, text: str, *, top_k: int = 10) -> list[ScoredTerm]:
        phrases = self._candidate_phrases(text)
        if not phrases:
            return []

        word_freq: Counter[str] = Counter()
        word_deg: Counter[str] = Counter()
        phrase_freq: Counter[str] = Counter()

        for words in phrases:
            joined = " ".join(words)
            phrase_freq[joined] += 1
            degree = len(words) - 1
            for w in words:
                word_freq[w] += 1
                word_deg[w] += degree

        word_score = {
            w: (word_deg[w] + word_freq[w]) / max(word_freq[w], 1)
            for w in word_freq
        }

        scored: dict[str, float] = {}
        for phrase in phrase_freq:
            scored[phrase] = sum(word_score[w] for w in phrase.split())

        ranked = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [
            ScoredTerm(term=phrase, score=round(score, 4), frequency=phrase_freq[phrase])
            for phrase, score in ranked
        ]


def _sparse_cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    return sum(a[k] * b[k] for k in common)


class TopicExtractor:
    """Clusters documents into TF-IDF topics using greedy centroid assignment."""

    def __init__(
        self,
        *,
        similarity_threshold: float = 0.22,
        terms_per_topic: int = 5,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.terms_per_topic = terms_per_topic

    def extract_topics(self, corpus: Sequence[tuple[str, str]]) -> list[TopicCluster]:
        if not corpus:
            return []
        texts = [text for _, text in corpus]
        model = TFIDFModel(min_df=1).fit(texts)
        vectors = [(doc_id, model.transform_one(text)) for doc_id, text in corpus]

        clusters: list[tuple[list[str], dict[str, float]]] = []
        for doc_id, vec in vectors:
            best_idx = -1
            best_sim = -1.0
            for idx, (_, centroid) in enumerate(clusters):
                sim = _sparse_cosine(vec, centroid)
                if sim > best_sim:
                    best_sim = sim
                    best_idx = idx
            if best_idx >= 0 and best_sim >= self.similarity_threshold:
                ids, centroid = clusters[best_idx]
                ids.append(doc_id)
                merged: dict[str, float] = defaultdict(float, centroid)
                for k, v in vec.items():
                    merged[k] += v
                norm = math.sqrt(sum(v * v for v in merged.values())) or 1.0
                clusters[best_idx] = (ids, {k: v / norm for k, v in merged.items()})
            else:
                clusters.append(([doc_id], dict(vec)))

        results: list[TopicCluster] = []
        for idx, (doc_ids, centroid) in enumerate(clusters):
            top = sorted(centroid.items(), key=lambda kv: (-kv[1], kv[0]))[: self.terms_per_topic]
            terms = tuple(t for t, _ in top)
            label = " / ".join(terms[:3]) if terms else f"topic-{idx}"
            results.append(
                TopicCluster(
                    topic_id=idx,
                    label=label,
                    top_terms=terms,
                    doc_ids=tuple(doc_ids),
                    metadata={"cohesion_size": float(len(doc_ids))},
                )
            )
        return results


class KeyphraseStage:
    """NLP pipeline stage extracting RAKE keyphrases into document metadata."""

    def __init__(self, *, top_k: int = 8) -> None:
        self._extractor = RAKEKeyphraseExtractor()
        self._top_k = top_k

    @property
    def name(self) -> str:
        return "keyphrase_extraction"

    def process(self, doc: DocumentView, context: NLPContext) -> DocumentView:
        terms = self._extractor.extract(doc.text, top_k=self._top_k)
        doc.metadata["keyphrases"] = [
            {"term": t.term, "score": t.score, "frequency": t.frequency} for t in terms
        ]
        return doc
