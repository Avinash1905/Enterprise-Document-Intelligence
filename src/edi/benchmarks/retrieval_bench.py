"""Retrieval benchmark comparing BM25 and linear-scan keyword overlap scoring."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from edi.benchmarks import run_timed_benchmark


_WORD_RE = re.compile(r"[a-z0-9]+")
_TOPICS: tuple[tuple[str, str], ...] = (
    ("gdpr", "erasure retention lawful basis subject privacy consent"),
    ("invoice", "subtotal line item vendor currency tax remittance"),
    ("contract", "indemnification liability termination confidentiality jurisdiction"),
    ("ocr", "dpi bounding box deskew confidence page layout"),
    ("security", "rbac audit ledger hash chain bearer rotation"),
)


def build_synthetic_corpus(doc_count: int = 120) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Build a deterministic multi-topic corpus and matching single-topic queries."""
    corpus: dict[str, str] = {}
    for idx in range(doc_count):
        topic_name, topic_terms = _TOPICS[idx % len(_TOPICS)]
        corpus[f"doc-{idx:04d}"] = (
            f"Record {idx} covers {topic_name} operations. "
            f"Key controls include {topic_terms} plus section_{idx}."
        )
    queries = [
        (f"{topic_name} {terms.split()[0]} {terms.split()[1]}", topic_name)
        for topic_name, terms in _TOPICS
    ]
    return corpus, queries


class Bm25Scorer:
    """Pure-stdlib Okapi BM25 retriever over an in-memory corpus."""

    def __init__(self, corpus: dict[str, str], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_ids = sorted(corpus)
        self.term_freqs: list[Counter[str]] = []
        self.lengths: list[int] = []
        df: Counter[str] = Counter()

        for doc_id in self.doc_ids:
            tokens = _WORD_RE.findall(corpus[doc_id].lower())
            tf = Counter(tokens)
            self.term_freqs.append(tf)
            self.lengths.append(len(tokens))
            for term in tf:
                df[term] += 1

        n = max(len(self.doc_ids), 1)
        self.avgdl = sum(self.lengths) / n if n else 1.0
        self.idf = {term: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        q_terms = _WORD_RE.findall(query.lower())
        scored: list[tuple[str, float]] = []
        for doc_id, tf, dl in zip(self.doc_ids, self.term_freqs, self.lengths):
            score = 0.0
            for term in q_terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += self.idf.get(term, 0.0) * (freq * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scored.append((doc_id, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]


def keyword_overlap_search(corpus: dict[str, str], query: str, top_k: int = 5) -> list[tuple[str, float]]:
    """Baseline Jaccard-like token overlap scorer."""
    q_set = set(_WORD_RE.findall(query.lower()))
    if not q_set:
        return []
    scored: list[tuple[str, float]] = []
    for doc_id, text in corpus.items():
        d_set = set(_WORD_RE.findall(text.lower()))
        overlap = len(q_set & d_set)
        if overlap:
            scored.append((doc_id, overlap / len(q_set)))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:top_k]


def run_retrieval_benchmark(
    *,
    doc_count: int = 120,
    query_count: int = 25,
    top_k: int = 5,
    iterations: int = 5,
) -> dict[str, Any]:
    """Benchmark BM25 vs keyword overlap scoring latency and topic hit-rate."""
    corpus, base_queries = build_synthetic_corpus(doc_count=doc_count)
    queries = [base_queries[i % len(base_queries)] for i in range(query_count)]
    bm25 = Bm25Scorer(corpus)

    def _hit_rate(results: list[list[tuple[str, float]]], topics: list[str]) -> float:
        hits = 0
        for ranked, topic in zip(results, topics):
            if any(topic in corpus[doc_id].lower() for doc_id, _ in ranked):
                hits += 1
        return round(hits / max(len(topics), 1), 4)

    bm25_last: list[list[tuple[str, float]]] = []
    kw_last: list[list[tuple[str, float]]] = []
    expected_topics = [topic for _, topic in queries]

    def _eval_bm25() -> None:
        bm25_last.clear()
        for q_text, _ in queries:
            bm25_last.append(bm25.search(q_text, top_k=top_k))

    def _eval_kw() -> None:
        kw_last.clear()
        for q_text, _ in queries:
            kw_last.append(keyword_overlap_search(corpus, q_text, top_k=top_k))

    bm25_res = run_timed_benchmark(
        "bm25_retrieval",
        _eval_bm25,
        iterations=iterations,
        units_per_iteration=float(query_count),
        metadata={"doc_count": doc_count, "query_count": query_count, "top_k": top_k},
    )
    kw_res = run_timed_benchmark(
        "keyword_overlap_retrieval",
        _eval_kw,
        iterations=iterations,
        units_per_iteration=float(query_count),
        metadata={"doc_count": doc_count, "query_count": query_count, "top_k": top_k},
    )
    return {
        "bm25": {**bm25_res.to_dict(), "topic_hit_rate": _hit_rate(bm25_last, expected_topics)},
        "keyword_overlap": {**kw_res.to_dict(), "topic_hit_rate": _hit_rate(kw_last, expected_topics)},
    }
