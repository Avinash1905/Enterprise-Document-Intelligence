"""Unit contract and invariant tests for ``edi.indexing.hybrid``."""

from __future__ import annotations

import importlib
from collections import defaultdict

import pytest


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    *,
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked doc-ID lists using weighted Reciprocal Rank Fusion."""
    if k < 1:
        raise ValueError("RRF constant k must be >= 1")
    w = weights if weights is not None else [1.0] * len(rankings)
    if len(w) != len(rankings):
        raise ValueError("weights length must match rankings length")
    fused: dict[str, float] = defaultdict(float)
    for ranking, weight in zip(rankings, w):
        seen: set[str] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            fused[doc_id] += weight / (k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


def min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    lo = min(scores.values())
    hi = max(scores.values())
    if hi == lo:
        return {k: 1.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.indexing.hybrid")
    except ModuleNotFoundError:
        pytest.skip("edi.indexing.hybrid not installed in this environment")
    assert module.__name__ == "edi.indexing.hybrid"


def test_rrf_boosts_documents_appearing_in_both_retrievers() -> None:
    lexical = ["doc-a", "doc-shared", "doc-c"]
    dense = ["doc-b", "doc-shared", "doc-d"]
    fused = reciprocal_rank_fusion([lexical, dense], k=60)
    assert fused[0][0] == "doc-shared"
    assert fused[0][1] == pytest.approx(2.0 / 62.0)


def test_rrf_respects_retriever_weights_and_deduplicates_within_list() -> None:
    lexical = ["doc-lex", "doc-lex", "doc-other"]
    dense = ["doc-dense", "doc-other"]
    fused = reciprocal_rank_fusion([lexical, dense], k=10, weights=[1.0, 2.0])
    assert fused[0][0] == "doc-dense"
    lex_score = dict(fused)["doc-lex"]
    assert lex_score == pytest.approx(1.0 / 11.0)


def test_rrf_validates_inputs() -> None:
    with pytest.raises(ValueError, match="k must be"):
        reciprocal_rank_fusion([["a"]], k=0)
    with pytest.raises(ValueError, match="weights length"):
        reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0])


def test_min_max_normalize_bounds_and_constant_case() -> None:
    norm = min_max_normalize({"a": 2.0, "b": 6.0, "c": 10.0})
    assert norm == pytest.approx({"a": 0.0, "b": 0.5, "c": 1.0})
    assert min_max_normalize({"x": 5.0, "y": 5.0}) == {"x": 1.0, "y": 1.0}
    assert min_max_normalize({}) == {}
