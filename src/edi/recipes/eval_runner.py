"""Golden dataset evaluation runner for extraction and retrieval pipelines."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class ExtractionCase:
    """Single golden test case for key-value document extraction."""

    case_id: str
    input_text: str
    expected_fields: dict[str, str]


@dataclass(frozen=True)
class CaseResult:
    """Scoring outcome for an individual extraction test case."""

    case_id: str
    exact_matches: int
    total_fields: int
    mismatches: tuple[str, ...]

    @property
    def accuracy(self) -> float:
        return self.exact_matches / self.total_fields if self.total_fields else 1.0


@dataclass
class EvalSuiteReport:
    """Aggregated precision, recall, F1, and per-case results for an eval run."""

    suite_name: str
    total_cases: int
    field_precision: float
    field_recall: float
    field_f1: float
    exact_case_rate: float
    case_results: list[CaseResult] = field(default_factory=list)


def _normalize_value(value: str) -> str:
    return " ".join(value.strip().lower().split())


def score_extraction_case(
    case: ExtractionCase,
    predicted: dict[str, str],
) -> tuple[CaseResult, int, int, int]:
    """Return CaseResult plus (true_positives, false_positives, false_negatives)."""
    tp = 0
    fp = 0
    fn = 0
    mismatches: list[str] = []

    for key, expected_val in case.expected_fields.items():
        if key not in predicted:
            fn += 1
            mismatches.append(f"{key}: missing (expected {expected_val!r})")
        elif _normalize_value(predicted[key]) == _normalize_value(expected_val):
            tp += 1
        else:
            fp += 1
            fn += 1
            mismatches.append(f"{key}: got {predicted[key]!r}, expected {expected_val!r}")

    for extra_key in predicted:
        if extra_key not in case.expected_fields:
            fp += 1
            mismatches.append(f"{extra_key}: unexpected extra field")

    result = CaseResult(
        case_id=case.case_id,
        exact_matches=tp,
        total_fields=len(case.expected_fields),
        mismatches=tuple(mismatches),
    )
    return result, tp, fp, fn


def run_extraction_eval(
    suite_name: str,
    cases: list[ExtractionCase],
    extractor: Callable[[str], dict[str, str]],
) -> EvalSuiteReport:
    """Run an extractor callable across golden cases and compute micro P/R/F1."""
    if not cases:
        raise ValueError("cases must not be empty")
    total_tp = 0
    total_fp = 0
    total_fn = 0
    exact_cases = 0
    case_results: list[CaseResult] = []

    for case in cases:
        predicted = extractor(case.input_text)
        res, tp, fp, fn = score_extraction_case(case, predicted)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        if not res.mismatches:
            exact_cases += 1
        case_results.append(res)

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return EvalSuiteReport(
        suite_name=suite_name,
        total_cases=len(cases),
        field_precision=round(precision, 4),
        field_recall=round(recall, 4),
        field_f1=round(f1, 4),
        exact_case_rate=round(exact_cases / len(cases), 4),
        case_results=case_results,
    )


def compare_eval_reports(
    baseline: EvalSuiteReport,
    candidate: EvalSuiteReport,
    tolerance: float = 0.01,
) -> dict[str, object]:
    """Compare two EvalSuiteReport runs and flag regressions beyond tolerance."""
    f1_delta = round(candidate.field_f1 - baseline.field_f1, 4)
    exact_delta = round(candidate.exact_case_rate - baseline.exact_case_rate, 4)
    regressed = (f1_delta < -abs(tolerance)) or (
        not math.isclose(exact_delta, 0.0, abs_tol=tolerance) and exact_delta < 0
    )
    return {
        "suite_name": candidate.suite_name,
        "f1_delta": f1_delta,
        "exact_case_rate_delta": exact_delta,
        "regressed": regressed,
        "status": "fail" if regressed else "pass",
    }
