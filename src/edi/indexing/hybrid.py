"""Hybrid retrieval combining vector and lexical indexes via RRF or weighted fusion."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from enum import Enum

from edi.indexing.base import (
    FilterPredicate,
    LexicalIndex,
    SearchHit,
    SearchQuery,
    SearchResponse,
    VectorIndex,
    normalize_hit_scores,
)


class FusionMethod(str, Enum):
    """Supported hybrid ranking fusion strategies."""

    RRF = "rrf"
    WEIGHTED = "weighted"


def reciprocal_rank_fusion(
    ranked_lists: Sequence[tuple[str, Sequence[SearchHit]]],
    *,
    k: int = 60,
    weights: dict[str, float] | None = None,
    top_k: int = 10,
) -> list[SearchHit]:
    """Fuse multiple ranked lists using Weighted Reciprocal Rank Fusion (RRF)."""
    if k <= 0:
        raise ValueError("RRF constant k must be positive")
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    fused_scores: dict[str, float] = {}
    components: dict[str, dict[str, float]] = {}
    best_hit: dict[str, SearchHit] = {}

    for list_name, hits in ranked_lists:
        weight = weights.get(list_name, 1.0) if weights is not None else 1.0
        for rank, hit in enumerate(hits, start=1):
            contribution = weight / (k + rank)
            fused_scores[hit.record_id] = fused_scores.get(hit.record_id, 0.0) + contribution
            comp = components.setdefault(hit.record_id, {})
            comp[f"{list_name}_rrf"] = round(contribution, 6)
            comp[f"{list_name}_rank"] = float(rank)
            comp[f"{list_name}_raw"] = hit.score
            if hit.record_id not in best_hit:
                best_hit[hit.record_id] = hit

    ordered = sorted(fused_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    return [
        SearchHit(
            record_id=rid,
            score=round(score, 6),
            text=best_hit[rid].text,
            doc_id=best_hit[rid].doc_id,
            metadata=dict(best_hit[rid].metadata),
            score_components=components[rid],
            source="hybrid_rrf",
        )
        for rid, score in ordered
    ]


def weighted_score_fusion(
    vector_hits: Sequence[SearchHit],
    lexical_hits: Sequence[SearchHit],
    *,
    alpha: float = 0.6,
    top_k: int = 10,
) -> list[SearchHit]:
    """Blend min-max normalized dense and lexical scores via ``alpha * vec + (1 - alpha) * lex``."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be within [0, 1]")
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    vec_norm = normalize_hit_scores(vector_hits)
    lex_norm = normalize_hit_scores(lexical_hits)
    lookup: dict[str, SearchHit] = {h.record_id: h for h in lexical_hits}
    lookup.update({h.record_id: h for h in vector_hits})

    all_ids = set(vec_norm) | set(lex_norm)
    fused: list[tuple[str, float, dict[str, float]]] = []
    for rid in all_ids:
        v_score = vec_norm.get(rid, 0.0)
        l_score = lex_norm.get(rid, 0.0)
        combined = alpha * v_score + (1.0 - alpha) * l_score
        fused.append(
            (
                rid,
                combined,
                {
                    "vector_norm": round(v_score, 6),
                    "lexical_norm": round(l_score, 6),
                },
            )
        )
    fused.sort(key=lambda item: (-item[1], item[0]))
    return [
        SearchHit(
            record_id=rid,
            score=round(score, 6),
            text=lookup[rid].text,
            doc_id=lookup[rid].doc_id,
            metadata=dict(lookup[rid].metadata),
            score_components=comp,
            source="hybrid_weighted",
        )
        for rid, score, comp in fused[:top_k]
    ]


class HybridRetriever:
    """Orchestrates parallel-ready vector and lexical retrieval with fusion."""

    def __init__(
        self,
        vector_index: VectorIndex,
        lexical_index: LexicalIndex,
        *,
        fusion: FusionMethod = FusionMethod.RRF,
        alpha: float = 0.6,
        rrf_k: int = 60,
        candidate_multiplier: int = 3,
        filter_compiler: Callable[[dict[str, object]], FilterPredicate] | None = None,
    ) -> None:
        if candidate_multiplier < 1:
            raise ValueError("candidate_multiplier must be >= 1")
        self._vector_index = vector_index
        self._lexical_index = lexical_index
        self._fusion = fusion
        self._alpha = alpha
        self._rrf_k = rrf_k
        self._candidate_multiplier = candidate_multiplier
        self._filter_compiler = filter_compiler

    def _compile_predicate(self, query: SearchQuery) -> FilterPredicate | None:
        if not query.metadata_filter:
            return None
        if self._filter_compiler is None:
            raw_filter = query.metadata_filter
            return lambda meta: all(meta.get(k) == v for k, v in raw_filter.items())
        return self._filter_compiler(query.metadata_filter)

    def search(self, query: SearchQuery) -> SearchResponse:
        started = time.perf_counter()
        predicate = self._compile_predicate(query)
        fetch_k = query.top_k * self._candidate_multiplier

        vec_hits: list[SearchHit] = []
        lex_hits: list[SearchHit] = []
        if query.vector is not None:
            vec_hits = self._vector_index.search(query.vector, top_k=fetch_k, predicate=predicate)
        if query.text.strip():
            lex_hits = self._lexical_index.search(query.text, top_k=fetch_k, predicate=predicate)

        if vec_hits and lex_hits:
            if self._fusion is FusionMethod.RRF:
                fused = reciprocal_rank_fusion(
                    [("vector", vec_hits), ("lexical", lex_hits)],
                    k=self._rrf_k,
                    weights={"vector": self._alpha, "lexical": 1.0 - self._alpha},
                    top_k=query.top_k,
                )
            else:
                fused = weighted_score_fusion(
                    vec_hits,
                    lex_hits,
                    alpha=self._alpha,
                    top_k=query.top_k,
                )
        elif vec_hits:
            fused = vec_hits[: query.top_k]
        else:
            fused = lex_hits[: query.top_k]

        if query.min_score is not None:
            fused = [h for h in fused if h.score >= query.min_score]
        if not query.include_text:
            fused = [
                SearchHit(
                    record_id=h.record_id,
                    score=h.score,
                    text="",
                    doc_id=h.doc_id,
                    metadata=h.metadata,
                    score_components=h.score_components,
                    source=h.source,
                )
                for h in fused
            ]

        total_candidates = len({h.record_id for h in vec_hits} | {h.record_id for h in lex_hits})
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return SearchResponse(
            hits=tuple(fused),
            total_candidates=total_candidates,
            took_ms=round(elapsed_ms, 3),
            query_metadata={
                "fusion": self._fusion.value,
                "vector_candidates": len(vec_hits),
                "lexical_candidates": len(lex_hits),
            },
        )
