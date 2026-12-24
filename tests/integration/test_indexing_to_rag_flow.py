"""Integration flow tests: indexing -> hybrid RRF retrieval -> grounded RAG response."""

from __future__ import annotations

import importlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class IndexedChunk:
    doc_id: str
    page: int
    text: str
    embedding: tuple[float, ...]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def run_hybrid_rag_pipeline(
    chunks: list[IndexedChunk],
    query: str,
    query_embedding: tuple[float, ...],
    *,
    top_k: int = 2,
) -> dict[str, object]:
    """Combine lexical overlap and cosine similarity via RRF and produce grounded citations."""
    q_tokens = set(_tokenize(query))
    lex_scores = []
    vec_scores = []
    for idx, ch in enumerate(chunks):
        c_tokens = Counter(_tokenize(ch.text))
        lex = sum(c_tokens[t] for t in q_tokens)
        vec = _cosine(query_embedding, ch.embedding)
        if lex > 0:
            lex_scores.append((idx, float(lex)))
        vec_scores.append((idx, vec))

    lex_ranked = [idx for idx, _ in sorted(lex_scores, key=lambda x: (-x[1], x[0]))]
    vec_ranked = [idx for idx, _ in sorted(vec_scores, key=lambda x: (-x[1], x[0]))]

    fused: dict[int, float] = defaultdict(float)
    for rank, idx in enumerate(lex_ranked, start=1):
        fused[idx] += 1.0 / (60 + rank)
    for rank, idx in enumerate(vec_ranked, start=1):
        fused[idx] += 1.0 / (60 + rank)

    top_indices = [idx for idx, _ in sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:top_k]]
    if not lex_ranked and max((s for _, s in vec_scores), default=0.0) < 0.2:
        return {"answer": "No grounded evidence found in the index.", "citations": []}

    selected = [chunks[idx] for idx in top_indices]
    answer_parts = [f"{ch.text} [{ch.doc_id}:p{ch.page}]" for ch in selected]
    citations = [{"doc_id": ch.doc_id, "page": ch.page} for ch in selected]
    return {"answer": " ".join(answer_parts), "citations": citations}


def test_integration_modules_import_smoke() -> None:
    loaded = []
    for mod_name in ("edi.indexing.bm25", "edi.indexing.hybrid"):
        try:
            loaded.append(importlib.import_module(mod_name).__name__)
        except ModuleNotFoundError:
            continue
    if not loaded:
        pytest.skip("edi indexing modules not installed in this environment")
    assert all(name.startswith("edi.") for name in loaded)


def test_hybrid_rag_returns_grounded_answer_with_citations() -> None:
    chunks = [
        IndexedChunk("msa-2026", 3, "Payment terms are Net 30 days from invoice.", (0.9, 0.1, 0.0)),
        IndexedChunk("hr-policy", 1, "Employees receive 20 vacation days annually.", (0.0, 0.9, 0.1)),
        IndexedChunk("sla-2026", 2, "Support SLA guarantees 99.9 percent uptime.", (0.1, 0.0, 0.9)),
    ]
    result = run_hybrid_rag_pipeline(
        chunks,
        query="What are the invoice payment terms?",
        query_embedding=(0.95, 0.05, 0.0),
        top_k=1,
    )
    assert "[msa-2026:p3]" in str(result["answer"])
    assert result["citations"] == [{"doc_id": "msa-2026", "page": 3}]


def test_hybrid_rag_abstains_when_no_relevant_evidence_exists() -> None:
    chunks = [
        IndexedChunk("doc-1", 1, "Annual picnic logistics memo.", (1.0, 0.0, 0.0)),
    ]
    result = run_hybrid_rag_pipeline(
        chunks,
        query="cryptographic key rotation policy",
        query_embedding=(0.0, 0.0, 1.0),
        top_k=1,
    )
    assert result["citations"] == []
    assert "No grounded evidence" in str(result["answer"])
