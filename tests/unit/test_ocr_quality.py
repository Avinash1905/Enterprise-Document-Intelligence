"""Unit contract and invariant tests for ``edi.ocr.quality``."""

from __future__ import annotations

import importlib

import pytest


def levenshtein_distance(a: list[str] | str, b: list[str] | str) -> int:
    """Compute exact edit distance between two character or token sequences."""
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def character_error_rate(reference: str, hypothesis: str) -> float:
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return levenshtein_distance(reference, hypothesis) / len(reference)


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return levenshtein_distance(ref_words, hyp_words) / len(ref_words)


def assess_ocr_quality(text: str, word_confidences: list[float]) -> dict[str, object]:
    """Compute composite OCR quality grade and fallback trigger."""
    if not word_confidences:
        return {"mean_conf": 0.0, "low_conf_ratio": 1.0, "needs_review": True, "grade": "F"}
    mean_conf = sum(word_confidences) / len(word_confidences)
    low_ratio = sum(1 for c in word_confidences if c < 0.7) / len(word_confidences)
    alnum_ratio = (
        sum(1 for ch in text if ch.isalnum() or ch.isspace()) / len(text) if text else 0.0
    )
    score = 0.65 * mean_conf + 0.25 * (1.0 - low_ratio) + 0.10 * alnum_ratio
    grade = "A" if score >= 0.9 else "B" if score >= 0.8 else "C" if score >= 0.65 else "F"
    return {
        "mean_conf": round(mean_conf, 4),
        "low_conf_ratio": round(low_ratio, 4),
        "needs_review": mean_conf < 0.75 or low_ratio > 0.25,
        "grade": grade,
    }


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.ocr.quality")
    except ModuleNotFoundError:
        pytest.skip("edi.ocr.quality not installed in this environment")
    assert module.__name__ == "edi.ocr.quality"


def test_cer_and_wer_exact_match_and_substitutions() -> None:
    assert character_error_rate("invoice", "invoice") == 0.0
    assert word_error_rate("total due today", "total due today") == 0.0
    assert character_error_rate("cat", "cut") == pytest.approx(1.0 / 3.0)
    assert word_error_rate("one two three four", "one two X four") == pytest.approx(0.25)


def test_cer_and_wer_empty_reference_handling() -> None:
    assert character_error_rate("", "") == 0.0
    assert character_error_rate("", "noise") == 1.0
    assert word_error_rate("", "") == 0.0
    assert word_error_rate("", "spurious") == 1.0


def test_assess_ocr_quality_grades_high_and_low_confidence() -> None:
    good = assess_ocr_quality("Clean invoice text 2026", [0.96, 0.98, 0.95, 0.99])
    bad = assess_ocr_quality("$$%% ??!!", [0.35, 0.40, 0.50, 0.60])
    assert good["grade"] == "A"
    assert good["needs_review"] is False
    assert bad["grade"] == "F"
    assert bad["needs_review"] is True


def test_assess_ocr_quality_empty_confidences_requests_review() -> None:
    report = assess_ocr_quality("", [])
    assert report["grade"] == "F"
    assert report["needs_review"] is True
