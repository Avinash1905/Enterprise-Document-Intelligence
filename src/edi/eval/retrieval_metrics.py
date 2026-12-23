"""Information retrieval evaluation metrics for EDI search and RAG pipelines.

Provides standard ranking metrics supporting both binary relevance sets and
graded relevance scores (for DCG/NDCG). All metric functions are pure,
deterministic, and free of third-party dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence


RelevanceInput = set[str] | frozenset[str] | Mapping[str, float]


@dataclass(frozen=True)
class QueryRanking:
    """Single query evaluation input containing ranked ids and relevance labels."""

    query_id: str
    retrieved_ids: tuple[str, ...]
    relevant: RelevanceInput
    query_text: str = ""
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.query_id.strip():
            raise ValueError("query_id must not be empty")
        object.__setattr__(self, "retrieved_ids", tuple(self.retrieved_ids))


@dataclass(frozen=True)
class QueryScore:
    """Per-query retrieval metric breakdown at a specific cutoff ``k``."""

    query_id: str
    k: int
    precision: float
    recall: float
    f1: float
    hit_rate: float
    reciprocal_rank: float
    average_precision: float
    ndcg: float
    relevant_count: int
    retrieved_relevant_count: int


@dataclass(frozen=True)
class RetrievalReport:
    """Aggregated retrieval metrics across a batch of evaluated queries."""

    k: int
    query_count: int
    precision_at_k: float
    recall_at_k: float
    f1_at_k: float
    hit_rate_at_k: float
    mrr: float
    map_score: float
    ndcg_at_k: float
    per_query: tuple[QueryScore, ...]

    def as_dict(self) -> dict[str, float | int]:
        """Return summary metrics as a flat JSON-serializable mapping."""
        return {
            "k": self.k,
            "query_count": self.query_count,
            "precision_at_k": round(self.precision_at_k, 6),
            "recall_at_k": round(self.recall_at_k, 6),
            "f1_at_k": round(self.f1_at_k, 6),
            "hit_rate_at_k": round(self.hit_rate_at_k, 6),
            "mrr": round(self.mrr, 6),
            "map": round(self.map_score, 6),
            "ndcg_at_k": round(self.ndcg_at_k, 6),
        }


def _validate_k(k: int) -> None:
    if k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")


def _to_relevance_map(relevant: RelevanceInput) -> dict[str, float]:
    if isinstance(relevant, Mapping):
        return {
            doc_id: float(score)
            for doc_id, score in relevant.items()
            if float(score) > 0.0
        }
    return {doc_id: 1.0 for doc_id in relevant}


def _dedupe_preserve_order(items: Sequence[str], limit: int | None = None) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
        if limit is not None and len(result) >= limit:
            break
    return result


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant: RelevanceInput,
    k: int,
) -> float:
    """Compute Precision@K over deduplicated top-``k`` results."""
    _validate_k(k)
    rel_map = _to_relevance_map(relevant)
    top_k = _dedupe_preserve_order(retrieved_ids, limit=k)
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in rel_map)
    return hits / float(k)


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant: RelevanceInput,
    k: int,
) -> float:
    """Compute Recall@K over deduplicated top-``k`` results."""
    _validate_k(k)
    rel_map = _to_relevance_map(relevant)
    if not rel_map:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids, limit=k)
    hits = sum(1 for doc_id in top_k if doc_id in rel_map)
    return hits / float(len(rel_map))


def f1_at_k(
    retrieved_ids: Sequence[str],
    relevant: RelevanceInput,
    k: int,
) -> float:
    """Compute harmonic mean of Precision@K and Recall@K."""
    p = precision_at_k(retrieved_ids, relevant, k)
    r = recall_at_k(retrieved_ids, relevant, k)
    if p + r == 0.0:
        return 0.0
    return 2.0 * p * r / (p + r)


def hit_rate_at_k(
    retrieved_ids: Sequence[str],
    relevant: RelevanceInput,
    k: int,
) -> float:
    """Return 1.0 if at least one relevant document appears in top-``k``, else 0.0."""
    _validate_k(k)
    rel_map = _to_relevance_map(relevant)
    if not rel_map:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids, limit=k)
    return 1.0 if any(doc_id in rel_map for doc_id in top_k) else 0.0


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant: RelevanceInput,
    k: int | None = None,
) -> float:
    """Compute reciprocal rank of the first relevant result (1/rank)."""
    if k is not None:
        _validate_k(k)
    rel_map = _to_relevance_map(relevant)
    if not rel_map:
        return 0.0
    ranking = _dedupe_preserve_order(retrieved_ids, limit=k)
    for idx, doc_id in enumerate(ranking, start=1):
        if doc_id in rel_map:
            return 1.0 / float(idx)
    return 0.0


def average_precision(
    retrieved_ids: Sequence[str],
    relevant: RelevanceInput,
    k: int | None = None,
) -> float:
    """Compute Average Precision (AP@K) normalized by ``min(len(relevant), k)``."""
    if k is not None:
        _validate_k(k)
    rel_map = _to_relevance_map(relevant)
    if not rel_map:
        return 0.0
    ranking = _dedupe_preserve_order(retrieved_ids, limit=k)
    hits = 0
    running_sum = 0.0
    for idx, doc_id in enumerate(ranking, start=1):
        if doc_id in rel_map:
            hits += 1
            running_sum += hits / float(idx)
    denom = float(len(rel_map) if k is None else min(len(rel_map), k))
    return running_sum / denom if denom > 0.0 else 0.0


def dcg_at_k(
    retrieved_ids: Sequence[str],
    relevant: RelevanceInput,
    k: int,
    *,
    exponential_gain: bool = True,
) -> float:
    """Compute Discounted Cumulative Gain at ``k``."""
    _validate_k(k)
    rel_map = _to_relevance_map(relevant)
    top_k = _dedupe_preserve_order(retrieved_ids, limit=k)
    total = 0.0
    for idx, doc_id in enumerate(top_k, start=1):
        rel = rel_map.get(doc_id, 0.0)
        if rel <= 0.0:
            continue
        gain = (math.pow(2.0, rel) - 1.0) if exponential_gain else rel
        discount = math.log2(idx + 1.0)
        total += gain / discount
    return total


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant: RelevanceInput,
    k: int,
    *,
    exponential_gain: bool = True,
) -> float:
    """Compute Normalized Discounted Cumulative Gain (NDCG@K)."""
    _validate_k(k)
    rel_map = _to_relevance_map(relevant)
    if not rel_map:
        return 0.0
    ideal_ranking = sorted(rel_map.keys(), key=lambda d: (-rel_map[d], d))[:k]
    idcg = dcg_at_k(ideal_ranking, rel_map, k, exponential_gain=exponential_gain)
    if idcg <= 0.0:
        return 0.0
    actual_dcg = dcg_at_k(retrieved_ids, rel_map, k, exponential_gain=exponential_gain)
    return actual_dcg / idcg


def evaluate_query(ranking: QueryRanking, k: int = 10) -> QueryScore:
    """Evaluate all retrieval metrics for a single ``QueryRanking`` at cutoff ``k``."""
    _validate_k(k)
    rel_map = _to_relevance_map(ranking.relevant)
    top_k = _dedupe_preserve_order(ranking.retrieved_ids, limit=k)
    hits = sum(1 for doc_id in top_k if doc_id in rel_map)
    p = hits / float(k)
    r = (hits / float(len(rel_map))) if rel_map else 0.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0
    hr = 1.0 if hits > 0 else 0.0
    return QueryScore(
        query_id=ranking.query_id,
        k=k,
        precision=p,
        recall=r,
        f1=f1,
        hit_rate=hr,
        reciprocal_rank=reciprocal_rank(ranking.retrieved_ids, rel_map, k=k),
        average_precision=average_precision(ranking.retrieved_ids, rel_map, k=k),
        ndcg=ndcg_at_k(ranking.retrieved_ids, rel_map, k=k),
        relevant_count=len(rel_map),
        retrieved_relevant_count=hits,
    )


def evaluate_retrieval_batch(
    rankings: Sequence[QueryRanking],
    k: int = 10,
) -> RetrievalReport:
    """Aggregate retrieval metrics across a sequence of ``QueryRanking`` items."""
    _validate_k(k)
    if not rankings:
        return RetrievalReport(
            k=k,
            query_count=0,
            precision_at_k=0.0,
            recall_at_k=0.0,
            f1_at_k=0.0,
            hit_rate_at_k=0.0,
            mrr=0.0,
            map_score=0.0,
            ndcg_at_k=0.0,
            per_query=(),
        )
    scores = tuple(evaluate_query(item, k=k) for item in rankings)
    n = float(len(scores))
    return RetrievalReport(
        k=k,
        query_count=len(scores),
        precision_at_k=sum(s.precision for s in scores) / n,
        recall_at_k=sum(s.recall for s in scores) / n,
        f1_at_k=sum(s.f1 for s in scores) / n,
        hit_rate_at_k=sum(s.hit_rate for s in scores) / n,
        mrr=sum(s.reciprocal_rank for s in scores) / n,
        map_score=sum(s.average_precision for s in scores) / n,
        ndcg_at_k=sum(s.ndcg for s in scores) / n,
        per_query=scores,
    )
