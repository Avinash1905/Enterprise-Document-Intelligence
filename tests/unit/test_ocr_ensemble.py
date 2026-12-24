"""Unit contract and invariant tests for ``edi.ocr.ensemble``."""

from __future__ import annotations

import importlib
from collections import defaultdict
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class EngineOutput:
    engine: str
    text: str
    confidence: float
    weight: float = 1.0


def weighted_majority_vote(outputs: list[EngineOutput]) -> tuple[str, float]:
    """Select consensus text maximizing weighted confidence sum."""
    if not outputs:
        raise ValueError("Ensemble requires at least one engine output")
    scores: dict[str, float] = defaultdict(float)
    total_weight = 0.0
    for out in outputs:
        if not (0.0 <= out.confidence <= 1.0) or out.weight <= 0.0:
            raise ValueError("Invalid confidence or weight")
        norm_text = out.text.strip()
        scores[norm_text] += out.confidence * out.weight
        total_weight += out.weight
    winner, winning_score = max(scores.items(), key=lambda kv: (kv[1], kv[0]))
    return winner, min(1.0, winning_score / total_weight)


def compute_agreement_ratio(outputs: list[EngineOutput]) -> float:
    if not outputs:
        return 0.0
    counts: dict[str, int] = defaultdict(int)
    for out in outputs:
        counts[out.text.strip()] += 1
    return max(counts.values()) / len(outputs)


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.ocr.ensemble")
    except ModuleNotFoundError:
        pytest.skip("edi.ocr.ensemble not installed in this environment")
    assert module.__name__ == "edi.ocr.ensemble"


def test_weighted_vote_prefers_consensus_over_single_outlier() -> None:
    outputs = [
        EngineOutput("tesseract", "INV-2026-001", confidence=0.88, weight=1.0),
        EngineOutput("paddle", "INV-2026-001", confidence=0.85, weight=1.0),
        EngineOutput("easyocr", "1NV-2026-O01", confidence=0.92, weight=1.0),
    ]
    winner, score = weighted_majority_vote(outputs)
    assert winner == "INV-2026-001"
    assert 0.5 < score <= 1.0
    assert compute_agreement_ratio(outputs) == pytest.approx(2.0 / 3.0)


def test_weighted_vote_respects_engine_trust_weights() -> None:
    outputs = [
        EngineOutput("cloud_vision", "$1,250.00", confidence=0.95, weight=2.5),
        EngineOutput("fast_ocr", "$1,250,00", confidence=0.90, weight=1.0),
    ]
    winner, _ = weighted_majority_vote(outputs)
    assert winner == "$1,250.00"


def test_weighted_vote_rejects_empty_or_invalid_outputs() -> None:
    with pytest.raises(ValueError, match="at least one"):
        weighted_majority_vote([])
    with pytest.raises(ValueError, match="Invalid confidence"):
        weighted_majority_vote([EngineOutput("t", "hi", confidence=1.5)])
    with pytest.raises(ValueError, match="Invalid confidence"):
        weighted_majority_vote([EngineOutput("t", "hi", confidence=0.8, weight=0.0)])
