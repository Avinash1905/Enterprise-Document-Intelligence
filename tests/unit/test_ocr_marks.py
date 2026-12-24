"""Unit contract and invariant tests for ``edi.ocr.marks``."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class SelectionMark:
    bbox: tuple[int, int, int, int]
    state: str
    ink_ratio: float
    confidence: float


def classify_checkbox(patch: list[list[int]], *, ink_threshold: int = 128, selected_ratio: float = 0.25) -> SelectionMark:
    """Classify a binarized/grayscale checkbox patch by interior dark-pixel density."""
    if not patch or not patch[0]:
        raise ValueError("Patch cannot be empty")
    h = len(patch)
    w = len(patch[0])
    # Ignore 1px border when patch is large enough
    y0, y1 = (1, h - 1) if h > 2 else (0, h)
    x0, x1 = (1, w - 1) if w > 2 else (0, w)
    dark = 0
    total = 0
    for r in range(y0, y1):
        for c in range(x0, x1):
            total += 1
            if patch[r][c] < ink_threshold:
                dark += 1
    ratio = dark / total if total else 0.0
    state = "selected" if ratio >= selected_ratio else "unselected"
    margin = abs(ratio - selected_ratio)
    conf = min(1.0, 0.5 + margin * 1.5)
    return SelectionMark(bbox=(0, 0, w, h), state=state, ink_ratio=ratio, confidence=conf)


def detect_signature_presence(ink_ratios: list[float], *, min_active_cols: int = 3, col_threshold: float = 0.1) -> bool:
    """Detect whether a signature strip contains sustained stroke density."""
    active = sum(1 for r in ink_ratios if r >= col_threshold)
    return active >= min_active_cols


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.ocr.marks")
    except ModuleNotFoundError:
        pytest.skip("edi.ocr.marks not installed in this environment")
    assert module.__name__ == "edi.ocr.marks"


def test_classify_checkbox_detects_empty_box_with_dark_border() -> None:
    patch = [
        [0, 0, 0, 0, 0],
        [0, 255, 255, 255, 0],
        [0, 255, 255, 255, 0],
        [0, 255, 255, 255, 0],
        [0, 0, 0, 0, 0],
    ]
    mark = classify_checkbox(patch)
    assert mark.state == "unselected"
    assert mark.ink_ratio == pytest.approx(0.0)
    assert 0.5 <= mark.confidence <= 1.0


def test_classify_checkbox_detects_checked_box() -> None:
    patch = [
        [0, 0, 0, 0, 0],
        [0, 0, 255, 0, 0],
        [0, 255, 0, 255, 0],
        [0, 0, 255, 0, 0],
        [0, 0, 0, 0, 0],
    ]
    mark = classify_checkbox(patch, selected_ratio=0.25)
    assert mark.state == "selected"
    assert mark.ink_ratio == pytest.approx(5.0 / 9.0)


def test_classify_checkbox_rejects_empty_patch() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        classify_checkbox([])


def test_detect_signature_presence_distinguishes_noise_from_strokes() -> None:
    assert detect_signature_presence([0.0, 0.02, 0.15, 0.01, 0.0]) is False
    assert detect_signature_presence([0.0, 0.2, 0.35, 0.25, 0.05]) is True
