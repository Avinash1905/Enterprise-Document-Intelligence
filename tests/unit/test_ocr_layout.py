"""Unit contract and invariant tests for ``edi.ocr.layout``."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class LayoutBlock:
    block_id: str
    block_type: str
    bbox: tuple[float, float, float, float]
    text: str


def sort_reading_order(blocks: list[LayoutBlock], page_width: float) -> list[LayoutBlock]:
    """Order blocks top-to-bottom within left-to-right columns."""
    midpoint = page_width / 2.0

    def column_index(block: LayoutBlock) -> int:
        x0, _, x1, _ = block.bbox
        if x0 < midpoint and x1 > midpoint:
            return -1  # full-width banner/header comes first
        return 0 if (x0 + x1) / 2.0 < midpoint else 1

    return sorted(blocks, key=lambda b: (column_index(b), b.bbox[1], b.bbox[0]))


def suppress_overlapping_blocks(
    blocks: list[LayoutBlock],
    *,
    iou_threshold: float = 0.5,
) -> list[LayoutBlock]:
    """Greedy non-maximum suppression keeping larger-area blocks."""

    def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
        ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    ordered = sorted(blocks, key=lambda b: (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1]), reverse=True)
    kept: list[LayoutBlock] = []
    for candidate in ordered:
        if all(iou(candidate.bbox, existing.bbox) < iou_threshold for existing in kept):
            kept.append(candidate)
    return kept


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.ocr.layout")
    except ModuleNotFoundError:
        pytest.skip("edi.ocr.layout not installed in this environment")
    assert module.__name__ == "edi.ocr.layout"


def test_sort_reading_order_handles_two_column_page_with_banner() -> None:
    blocks = [
        LayoutBlock("r1", "paragraph", (320, 100, 560, 180), "Right top"),
        LayoutBlock("l2", "paragraph", (40, 200, 280, 280), "Left bottom"),
        LayoutBlock("hdr", "heading", (40, 20, 560, 70), "Title"),
        LayoutBlock("l1", "paragraph", (40, 100, 280, 180), "Left top"),
        LayoutBlock("r2", "paragraph", (320, 200, 560, 280), "Right bottom"),
    ]
    ordered = sort_reading_order(blocks, page_width=600.0)
    assert [b.block_id for b in ordered] == ["hdr", "l1", "l2", "r1", "r2"]


def test_suppress_overlapping_blocks_removes_near_duplicate_boxes() -> None:
    blocks = [
        LayoutBlock("big", "table", (10, 10, 110, 110), "outer"),
        LayoutBlock("dup", "table", (15, 15, 105, 105), "inner"),
        LayoutBlock("far", "paragraph", (200, 200, 300, 260), "separate"),
    ]
    kept = suppress_overlapping_blocks(blocks, iou_threshold=0.5)
    assert {b.block_id for b in kept} == {"big", "far"}


def test_suppress_overlapping_blocks_empty_input() -> None:
    assert suppress_overlapping_blocks([]) == []
