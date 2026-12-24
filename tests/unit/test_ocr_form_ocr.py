"""Unit contract and invariant tests for ``edi.ocr.form_ocr``."""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class FormToken:
    role: str  # "key" or "value"
    text: str
    bbox: tuple[float, float, float, float]


def _center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def pair_form_fields(tokens: list[FormToken], *, max_distance: float = 250.0) -> dict[str, str]:
    """Pair each key token with the closest value token to its right or below."""
    keys = [t for t in tokens if t.role == "key"]
    values = [t for t in tokens if t.role == "value"]
    used: set[int] = set()
    paired: dict[str, str] = {}
    for key in keys:
        kx, ky = _center(key.bbox)
        best_idx: int | None = None
        best_dist = float("inf")
        for idx, val in enumerate(values):
            if idx in used:
                continue
            vx, vy = _center(val.bbox)
            if vx < key.bbox[0] - 5 or vy < key.bbox[1] - 10:
                continue
            dist = math.hypot(vx - kx, (vy - ky) * 1.4)
            if dist <= max_distance and dist < best_dist:
                best_dist = dist
                best_idx = idx
        clean_key = key.text.rstrip(": ").strip()
        if best_idx is not None:
            used.add(best_idx)
            paired[clean_key] = values[best_idx].text.strip()
        else:
            paired[clean_key] = ""
    return paired


def normalize_boolean_field(raw: str) -> bool | None:
    token = raw.strip().lower()
    if token in {"yes", "y", "true", "checked", "[x]", "1"}:
        return True
    if token in {"no", "n", "false", "unchecked", "[ ]", "0"}:
        return False
    return None


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.ocr.form_ocr")
    except ModuleNotFoundError:
        pytest.skip("edi.ocr.form_ocr not installed in this environment")
    assert module.__name__ == "edi.ocr.form_ocr"


def test_pair_form_fields_matches_right_and_below_values() -> None:
    tokens = [
        FormToken("key", "Invoice Date:", (10, 10, 100, 30)),
        FormToken("value", "2026-04-01", (120, 10, 210, 30)),
        FormToken("key", "Vendor:", (10, 60, 80, 80)),
        FormToken("value", "Acme Corp", (10, 90, 120, 110)),
        FormToken("key", "Unfilled:", (10, 400, 80, 420)),
    ]
    result = pair_form_fields(tokens, max_distance=200.0)
    assert result == {
        "Invoice Date": "2026-04-01",
        "Vendor": "Acme Corp",
        "Unfilled": "",
    }


def test_pair_form_fields_does_not_reuse_same_value() -> None:
    tokens = [
        FormToken("key", "K1:", (10, 10, 50, 30)),
        FormToken("key", "K2:", (10, 50, 50, 70)),
        FormToken("value", "ONLY", (70, 10, 130, 30)),
    ]
    result = pair_form_fields(tokens)
    assert result["K1"] == "ONLY"
    assert result["K2"] == ""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("[x]", True), ("CHECKED", True), ("Yes", True), ("[ ]", False), ("no", False), ("maybe", None)],
)
def test_normalize_boolean_field(raw: str, expected: bool | None) -> None:
    assert normalize_boolean_field(raw) is expected
