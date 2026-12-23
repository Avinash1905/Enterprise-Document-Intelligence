"""Evaluation utilities for Enterprise Document Intelligence (EDI)."""

from edi.eval.retrieval_metrics import (
    QueryRanking,
    QueryScore,
    RetrievalReport,
    average_precision,
    dcg_at_k,
    evaluate_query,
    evaluate_retrieval_batch,
    f1_at_k,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

__all__ = [
    "QueryRanking",
    "QueryScore",
    "RetrievalReport",
    "average_precision",
    "dcg_at_k",
    "evaluate_query",
    "evaluate_retrieval_batch",
    "f1_at_k",
    "hit_rate_at_k",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
]
