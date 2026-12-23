"""Unit tests for BM25, cosine vector search, metadata filters, and hybrid RRF."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class IndexedChunk:
    chunk_id: str
    tenant_id: str
    text: str
    vector: tuple[float, ...]
    classification: str = "internal"
    kind: str = "text"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_rank(
    docs: list[IndexedChunk],
    query: str,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[str, float]]:
    if not docs:
        return []
    q_terms = tokenize(query)
    tokenized = [tokenize(d.text) for d in docs]
    avgdl = sum(len(t) for t in tokenized) / float(len(tokenized))
    df: Counter[str] = Counter()
    for tokens in tokenized:
        df.update(set(tokens))

    n_docs = len(docs)
    scores: list[tuple[str, float]] = []
    for doc, tokens in zip(docs, tokenized):
        tf = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for term in q_terms:
            if tf[term] == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf[term] + k1 * (1.0 - b + b * dl / max(avgdl, 1e-9))
            score += idf * (tf[term] * (k1 + 1.0)) / denom
        scores.append((doc.chunk_id, score))
    return sorted(scores, key=lambda pair: (-pair[1], pair[0]))


def cosine_sim(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return (dot / (na * nb)) if (na > 0.0 and nb > 0.0) else 0.0


def filter_chunks(
    docs: list[IndexedChunk],
    *,
    tenant_id: str,
    allowed_classifications: set[str] | None = None,
    kinds: set[str] | None = None,
) -> list[IndexedChunk]:
    result = [d for d in docs if d.tenant_id == tenant_id]
    if allowed_classifications is not None:
        result = [d for d in result if d.classification in allowed_classifications]
    if kinds is not None:
        result = [d for d in result if d.kind in kinds]
    return result


def rrf_fuse(rankings: list[list[str]], *, rrf_k: int = 60) -> list[tuple[str, float]]:
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / float(rrf_k + rank)
    return sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))


@pytest.fixture()
def sample_index() -> list[IndexedChunk]:
    return [
        IndexedChunk("c1", "t1", "AES-256 encryption protects stored documents", (0.9, 0.1, 0.0), "internal", "policy"),
        IndexedChunk("c2", "t1", "Invoice payment terms are net 30 days", (0.1, 0.9, 0.0), "confidential", "invoice"),
        IndexedChunk("c3", "t1", "Hybrid search combines BM25 and dense vectors", (0.6, 0.2, 0.8), "internal", "policy"),
        IndexedChunk("c4", "t2", "AES-256 encryption key rotation schedule", (0.95, 0.05, 0.0), "restricted", "policy"),
    ]


def test_bm25_ranks_most_relevant_chunk_first(sample_index: list[IndexedChunk]) -> None:
    t1_docs = filter_chunks(sample_index, tenant_id="t1")
    ranked = bm25_rank(t1_docs, "invoice payment net 30")
    assert ranked[0][0] == "c2"
    assert ranked[0][1] > ranked[1][1]


def test_tenant_and_classification_filters_isolate_data(sample_index: list[IndexedChunk]) -> None:
    t1_internal = filter_chunks(
        sample_index,
        tenant_id="t1",
        allowed_classifications={"internal"},
        kinds={"policy"},
    )
    ids = {c.chunk_id for c in t1_internal}
    assert ids == {"c1", "c3"}
    assert "c4" not in ids


def test_cosine_vector_search_orders_by_similarity(sample_index: list[IndexedChunk]) -> None:
    t1_docs = filter_chunks(sample_index, tenant_id="t1")
    query_vec = (0.05, 0.95, 0.0)
    ranked = sorted(
        ((c.chunk_id, cosine_sim(query_vec, c.vector)) for c in t1_docs),
        key=lambda p: -p[1],
    )
    assert ranked[0][0] == "c2"


def test_rrf_fusion_boosts_consensus_hits() -> None:
    bm25_order = ["c1", "c3", "c2"]
    vec_order = ["c3", "c1", "c2"]
    fused = rrf_fuse([bm25_order, vec_order], rrf_k=60)
    assert fused[2][0] == "c2"
    assert {fused[0][0], fused[1][0]} == {"c1", "c3"}
    assert fused[0][1] == pytest.approx(fused[1][1])
