"""Standalone TF-IDF Retrieval-Augmented Generation (RAG) quickstart recipe."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
        "it", "of", "on", "or", "that", "the", "this", "to", "was", "were", "with",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization with stopword removal."""
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS and len(tok) > 1]


@dataclass(frozen=True)
class Chunk:
    """Retrievable document chunk retaining source provenance."""

    chunk_id: str
    doc_id: str
    text: str
    position: int


@dataclass(frozen=True)
class RetrievalHit:
    """Scored chunk returned by the TF-IDF retriever."""

    chunk: Chunk
    score: float
    matched_terms: tuple[str, ...]


@dataclass(frozen=True)
class RagAnswer:
    """Extractive answer bundle grounded with inline citations."""

    query: str
    summary: str
    citations: tuple[str, ...]
    hits: tuple[RetrievalHit, ...]


def chunk_document(doc_id: str, text: str, max_words: int = 80, overlap_words: int = 16) -> list[Chunk]:
    """Split text into overlapping word-bounded chunks."""
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must satisfy 0 <= overlap_words < max_words")
    words = text.split()
    if not words:
        return []
    step = max_words - overlap_words
    chunks: list[Chunk] = []
    for idx, start in enumerate(range(0, len(words), step)):
        slice_words = words[start : start + max_words]
        if not slice_words:
            break
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}#c{idx:03d}",
                doc_id=doc_id,
                text=" ".join(slice_words),
                position=idx,
            )
        )
        if start + max_words >= len(words):
            break
    return chunks


@dataclass
class TfidfRetriever:
    """Pure-Python cosine-similarity retriever over TF-IDF sparse vectors."""

    chunks: list[Chunk] = field(default_factory=list)
    _idf: dict[str, float] = field(default_factory=dict, init=False)
    _vectors: list[dict[str, float]] = field(default_factory=list, init=False)
    _norms: list[float] = field(default_factory=list, init=False)

    def build(self, corpus: dict[str, str], max_words: int = 80, overlap_words: int = 16) -> None:
        self.chunks = []
        for doc_id, text in sorted(corpus.items()):
            self.chunks.extend(chunk_document(doc_id, text, max_words=max_words, overlap_words=overlap_words))
        doc_freq: Counter[str] = Counter()
        term_counts: list[Counter[str]] = []
        for chunk in self.chunks:
            counts = Counter(tokenize(chunk.text))
            term_counts.append(counts)
            for term in counts:
                doc_freq[term] += 1
        total_docs = max(len(self.chunks), 1)
        self._idf = {
            term: math.log((1 + total_docs) / (1 + df)) + 1.0 for term, df in doc_freq.items()
        }
        self._vectors = []
        self._norms = []
        for counts in term_counts:
            vec = {term: (1.0 + math.log(tf)) * self._idf[term] for term, tf in counts.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._vectors.append(vec)
            self._norms.append(norm)

    def search(self, query: str, top_k: int = 3) -> list[RetrievalHit]:
        q_counts = Counter(tokenize(query))
        if not q_counts or not self.chunks:
            return []
        q_vec = {
            term: (1.0 + math.log(tf)) * self._idf[term]
            for term, tf in q_counts.items()
            if term in self._idf
        }
        if not q_vec:
            return []
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        scored: list[RetrievalHit] = []
        for chunk, vec, norm in zip(self.chunks, self._vectors, self._norms):
            shared = sorted(term for term in q_vec if term in vec)
            if not shared:
                continue
            dot = sum(q_vec[t] * vec[t] for t in shared)
            score = dot / (q_norm * norm)
            scored.append(RetrievalHit(chunk=chunk, score=round(score, 4), matched_terms=tuple(shared)))
        scored.sort(key=lambda hit: (-hit.score, hit.chunk.chunk_id))
        return scored[:top_k]


def run_rag_quickstart(corpus: dict[str, str], query: str, top_k: int = 3) -> RagAnswer:
    """Index a corpus, retrieve top chunks, and assemble an extractive cited answer."""
    retriever = TfidfRetriever()
    retriever.build(corpus)
    hits = retriever.search(query, top_k=top_k)
    if not hits:
        return RagAnswer(query=query, summary="No relevant passages found.", citations=(), hits=())
    snippets = [f"[{i}] {hit.chunk.text[:220].strip()}" for i, hit in enumerate(hits, start=1)]
    citations = tuple(hit.chunk.chunk_id for hit in hits)
    return RagAnswer(query=query, summary=" ".join(snippets), citations=citations, hits=tuple(hits))
