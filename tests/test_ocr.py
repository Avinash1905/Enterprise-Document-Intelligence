"""Unit tests for OCR preprocessing, layout analysis, and quality scoring."""

from __future__ import annotations

from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class BBox:
    x0: float
    y0: float
    x1: float
    y1: float

    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)

    def normalized(self, page_w: float, page_h: float) -> "BBox":
        if page_w <= 0 or page_h <= 0:
            raise ValueError("Page dimensions must be positive")
        return BBox(
            x0=max(0.0, min(1.0, self.x0 / page_w)),
            y0=max(0.0, min(1.0, self.y0 / page_h)),
            x1=max(0.0, min(1.0, self.x1 / page_w)),
            y1=max(0.0, min(1.0, self.y1 / page_h)),
        )


def bbox_iou(a: BBox, b: BBox) -> float:
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = a.area() + b.area() - inter
    return (inter / union) if union > 0.0 else 0.0


@dataclass(frozen=True)
class LayoutBlock:
    block_id: str
    bbox: BBox
    text: str
    confidence: float


def sort_reading_order(blocks: list[LayoutBlock], column_split_x: float = 0.5) -> list[LayoutBlock]:
    """Sort two-column layouts left-column top-to-bottom, then right-column."""
    def key(block: LayoutBlock) -> tuple[int, float, float]:
        center_x = (block.bbox.x0 + block.bbox.x1) / 2.0
        col = 0 if center_x < column_split_x else 1
        return (col, round(block.bbox.y0, 3), round(block.bbox.x0, 3))

    return sorted(blocks, key=key)


def character_error_rate(reference: str, hypothesis: str) -> float:
    if not reference:
        return 0.0 if not hypothesis else 1.0
    prev = list(range(len(hypothesis) + 1))
    for i, r_ch in enumerate(reference, start=1):
        curr = [i]
        for j, h_ch in enumerate(hypothesis, start=1):
            cost = 0 if r_ch == h_ch else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1] / float(len(reference))


def preprocess_advice(*, dpi: int, skew_degrees: float, contrast: float) -> list[str]:
    actions: list[str] = []
    if dpi < 200:
        actions.append("upscale_to_300dpi")
    if abs(skew_degrees) > 1.0:
        actions.append("deskew")
    if contrast < 0.35:
        actions.append("adaptive_threshold")
    return actions


def score_ocr_quality(blocks: list[LayoutBlock]) -> dict[str, float | bool]:
    if not blocks:
        return {"mean_confidence": 0.0, "low_conf_ratio": 1.0, "needs_review": True}
    total_chars = sum(max(1, len(b.text)) for b in blocks)
    weighted = sum(b.confidence * max(1, len(b.text)) for b in blocks) / float(total_chars)
    low_conf = sum(1 for b in blocks if b.confidence < 0.75) / float(len(blocks))
    return {
        "mean_confidence": round(weighted, 4),
        "low_conf_ratio": round(low_conf, 4),
        "needs_review": weighted < 0.85 or low_conf > 0.25,
    }


def test_bbox_normalization_and_clamping() -> None:
    raw = BBox(x0=-10, y0=50, x1=500, y1=1100)
    norm = raw.normalized(page_w=1000, page_h=1000)
    assert norm == BBox(x0=0.0, y0=0.05, x1=0.5, y1=1.0)
    assert pytest.approx(norm.area(), rel=1e-6) == 0.475


def test_bbox_iou_identical_disjoint_and_partial() -> None:
    a = BBox(0.0, 0.0, 0.4, 0.4)
    assert bbox_iou(a, a) == pytest.approx(1.0)
    assert bbox_iou(a, BBox(0.5, 0.5, 0.9, 0.9)) == 0.0
    partial = bbox_iou(BBox(0.0, 0.0, 0.2, 0.2), BBox(0.1, 0.0, 0.3, 0.2))
    assert partial == pytest.approx(1.0 / 3.0)


def test_sort_reading_order_two_columns() -> None:
    blocks = [
        LayoutBlock("r2", BBox(0.55, 0.40, 0.95, 0.50), "Right 2", 0.95),
        LayoutBlock("l2", BBox(0.05, 0.35, 0.45, 0.45), "Left 2", 0.94),
        LayoutBlock("r1", BBox(0.55, 0.10, 0.95, 0.20), "Right 1", 0.98),
        LayoutBlock("l1", BBox(0.05, 0.08, 0.45, 0.18), "Left 1", 0.99),
    ]
    ordered = [b.block_id for b in sort_reading_order(blocks)]
    assert ordered == ["l1", "l2", "r1", "r2"]


def test_preprocess_advice_flags_degraded_scans() -> None:
    assert preprocess_advice(dpi=300, skew_degrees=0.2, contrast=0.7) == []
    assert preprocess_advice(dpi=150, skew_degrees=-3.5, contrast=0.2) == [
        "upscale_to_300dpi",
        "deskew",
        "adaptive_threshold",
    ]


def test_character_error_rate_and_quality_review_flag() -> None:
    assert character_error_rate("INVOICE", "INVOICE") == 0.0
    assert character_error_rate("INVOICE", "INV01CE") == pytest.approx(2.0 / 7.0)

    report = score_ocr_quality(
        [
            LayoutBlock("b1", BBox(0, 0, 1, 0.2), "Clear heading text", 0.96),
            LayoutBlock("b2", BBox(0, 0.3, 1, 0.5), "blurry", 0.52),
        ]
    )
    assert report["low_conf_ratio"] == 0.5
    assert report["needs_review"] is True
