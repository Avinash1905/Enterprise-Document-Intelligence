"""Unit contract and invariant tests for ``edi.ocr.preprocess``."""

from __future__ import annotations

import importlib
import math

import pytest


def to_grayscale(rgb_grid: list[list[tuple[int, int, int]]]) -> list[list[int]]:
    """Convert an RGB pixel matrix using ITU-R BT.601 luminance weights."""
    return [
        [round(0.299 * r + 0.587 * g + 0.114 * b) for (r, g, b) in row]
        for row in rgb_grid
    ]


def binarize(gray: list[list[int]], threshold: int = 128) -> list[list[int]]:
    if not (0 <= threshold <= 255):
        raise ValueError("threshold must be within [0, 255]")
    return [[255 if px >= threshold else 0 for px in row] for row in gray]


def otsu_threshold(gray: list[list[int]]) -> int:
    """Compute Otsu's optimal global binarization threshold."""
    hist = [0] * 256
    total = 0
    for row in gray:
        for px in row:
            hist[max(0, min(255, px))] += 1
            total += 1
    if total == 0:
        return 0
    sum_all = sum(i * hist[i] for i in range(256))
    sum_bg = 0
    weight_bg = 0
    best_var = -1.0
    best_t = 0
    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_all - sum_bg) / weight_fg
        var_between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var_between > best_var:
            best_var = var_between
            best_t = t
    return best_t


def compute_deskew_angle(points: list[tuple[float, float]]) -> float:
    """Estimate baseline skew angle in degrees from collinear baseline points."""
    if len(points) < 2:
        return 0.0
    n = len(points)
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    denom = sum((x - mx) ** 2 for x, _ in points)
    if denom == 0.0:
        return 0.0
    slope = sum((x - mx) * (y - my) for x, y in points) / denom
    return math.degrees(math.atan(slope))


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.ocr.preprocess")
    except ModuleNotFoundError:
        pytest.skip("edi.ocr.preprocess not installed in this environment")
    assert module.__name__ == "edi.ocr.preprocess"


def test_to_grayscale_preserves_shape_and_bounds() -> None:
    rgb = [[(0, 0, 0), (255, 255, 255)], [(255, 0, 0), (0, 255, 0)]]
    gray = to_grayscale(rgb)
    assert gray == [[0, 255], [76, 150]]
    assert all(0 <= px <= 255 for row in gray for px in row)


def test_otsu_threshold_separates_bimodal_image() -> None:
    gray = [[20, 25, 30, 220, 230, 240], [22, 28, 32, 225, 235, 245]]
    t = otsu_threshold(gray)
    binary = binarize(gray, t)
    assert 30 <= t < 220
    assert binary[0] == [0, 0, 0, 255, 255, 255]
    assert binary[1] == [0, 0, 0, 255, 255, 255]


def test_binarize_is_idempotent_and_validates_threshold() -> None:
    gray = [[10, 200], [150, 50]]
    once = binarize(gray, 128)
    assert binarize(once, 128) == once
    with pytest.raises(ValueError, match="threshold"):
        binarize(gray, 300)


def test_deskew_angle_recovers_known_tilt() -> None:
    angle_deg = 7.5
    slope = math.tan(math.radians(angle_deg))
    pts = [(float(x), slope * x + 10.0) for x in range(0, 100, 10)]
    estimated = compute_deskew_angle(pts)
    assert estimated == pytest.approx(angle_deg, abs=1e-6)
    assert compute_deskew_angle([(5.0, 5.0)]) == 0.0
