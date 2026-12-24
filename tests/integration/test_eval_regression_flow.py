"""Integration tests for evaluation metric scoring and regression gating."""

from __future__ import annotations

import math
import unittest
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalCase:
    """Single golden evaluation query with expected relevant document IDs."""

    query_id: str
    relevant_ids: frozenset[str]
    ranked_ids: tuple[str, ...]


@dataclass(frozen=True)
class RegressionThreshold:
    """Allowed drop relative to a baseline score."""

    metric: str
    max_drop: float
    min_absolute: float


@dataclass(frozen=True)
class MetricComparison:
    """Comparison result between baseline and candidate evaluation runs."""

    metric: str
    baseline: float
    candidate: float
    delta: float
    passed: bool
    reason: str


def recall_at_k(case: RetrievalCase, k: int) -> float:
    """Compute Recall@k for a single retrieval case."""
    if not case.relevant_ids:
        return 1.0
    hits = len(case.relevant_ids.intersection(case.ranked_ids[:k]))
    return hits / len(case.relevant_ids)


def mrr(case: RetrievalCase) -> float:
    """Compute reciprocal rank for the first relevant hit."""
    for rank, doc_id in enumerate(case.ranked_ids, start=1):
        if doc_id in case.relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(case: RetrievalCase, k: int) -> float:
    """Compute binary nDCG@k."""
    if not case.relevant_ids:
        return 1.0
    dcg = 0.0
    for idx, doc_id in enumerate(case.ranked_ids[:k], start=1):
        if doc_id in case.relevant_ids:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(case.relevant_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_suite(cases: list[RetrievalCase], k: int = 5) -> dict[str, float]:
    """Aggregate mean retrieval metrics across a golden test suite."""
    if not cases:
        raise ValueError("evaluation suite must contain at least one case")
    n = len(cases)
    return {
        f"recall@{k}": round(sum(recall_at_k(c, k) for c in cases) / n, 4),
        "mrr": round(sum(mrr(c) for c in cases) / n, 4),
        f"ndcg@{k}": round(sum(ndcg_at_k(c, k) for c in cases) / n, 4),
    }


def check_regressions(
    baseline: dict[str, float],
    candidate: dict[str, float],
    thresholds: list[RegressionThreshold],
) -> list[MetricComparison]:
    """Compare candidate metrics against baseline and enforce regression thresholds."""
    results: list[MetricComparison] = []
    for threshold in thresholds:
        base_val = baseline[threshold.metric]
        cand_val = candidate[threshold.metric]
        delta = round(cand_val - base_val, 4)
        if cand_val < threshold.min_absolute:
            results.append(
                MetricComparison(
                    threshold.metric, base_val, cand_val, delta, False, "below_min_absolute"
                )
            )
        elif -delta > threshold.max_drop:
            results.append(
                MetricComparison(
                    threshold.metric, base_val, cand_val, delta, False, "exceeded_max_drop"
                )
            )
        else:
            results.append(MetricComparison(threshold.metric, base_val, cand_val, delta, True, "ok"))
    return results


class TestEvalRegressionFlow(unittest.TestCase):
    """End-to-end checks for golden retrieval evaluation and CI gating."""

    def setUp(self) -> None:
        self.baseline_cases = [
            RetrievalCase("q1", frozenset({"d1", "d2"}), ("d1", "d3", "d2", "d4")),
            RetrievalCase("q2", frozenset({"d5"}), ("d5", "d6", "d7")),
            RetrievalCase("q3", frozenset({"d8"}), ("d9", "d8", "d10")),
        ]
        self.thresholds = [
            RegressionThreshold("recall@3", max_drop=0.05, min_absolute=0.80),
            RegressionThreshold("mrr", max_drop=0.05, min_absolute=0.70),
            RegressionThreshold("ndcg@3", max_drop=0.05, min_absolute=0.75),
        ]

    def test_non_regressing_candidate_passes_gate(self) -> None:
        baseline = evaluate_suite(self.baseline_cases, k=3)
        candidate_cases = [
            RetrievalCase("q1", frozenset({"d1", "d2"}), ("d1", "d2", "d3")),
            RetrievalCase("q2", frozenset({"d5"}), ("d5", "d6", "d7")),
            RetrievalCase("q3", frozenset({"d8"}), ("d9", "d8", "d10")),
        ]
        candidate = evaluate_suite(candidate_cases, k=3)
        comparisons = check_regressions(baseline, candidate, self.thresholds)
        self.assertTrue(all(c.passed for c in comparisons))

    def test_degraded_ranking_fails_regression_gate(self) -> None:
        baseline = evaluate_suite(self.baseline_cases, k=3)
        degraded_cases = [
            RetrievalCase("q1", frozenset({"d1", "d2"}), ("d3", "d4", "d9", "d1")),
            RetrievalCase("q2", frozenset({"d5"}), ("d6", "d7", "d5")),
            RetrievalCase("q3", frozenset({"d8"}), ("d9", "d10", "d11")),
        ]
        candidate = evaluate_suite(degraded_cases, k=3)
        comparisons = check_regressions(baseline, candidate, self.thresholds)
        failed = [c for c in comparisons if not c.passed]
        self.assertGreaterEqual(len(failed), 2)


if __name__ == "__main__":
    unittest.main()
