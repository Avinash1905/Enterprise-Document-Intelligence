"""Geometry validator for OCR layout bounding boxes and overlap detection."""

from __future__ import annotations

import math
from dataclasses import dataclass

from edi.validators import ValidationReport


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned bounding box with coordinates (x0, y0, x1, y1)."""

    box_id: str
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float = 1.0

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)


def compute_iou(first: BoundingBox, second: BoundingBox) -> float:
    """Compute Intersection-over-Union (IoU) between two bounding boxes."""
    inter_x0 = max(first.x0, second.x0)
    inter_y0 = max(first.y0, second.y0)
    inter_x1 = min(first.x1, second.x1)
    inter_y1 = min(first.y1, second.y1)
    inter_w = max(0.0, inter_x1 - inter_x0)
    inter_h = max(0.0, inter_y1 - inter_y0)
    inter_area = inter_w * inter_h
    union_area = first.area + second.area - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def validate_bbox(
    box: BoundingBox,
    *,
    page_width: float = 1.0,
    page_height: float = 1.0,
    tolerance: float = 1e-4,
    min_confidence: float = 0.0,
) -> ValidationReport:
    """Validate coordinate finiteness, orientation, page bounds, and confidence."""
    report = ValidationReport(validator="bbox_validator")
    path = f"$.boxes[{box.box_id}]"
    coords = (box.x0, box.y0, box.x1, box.y1)
    if any(not math.isfinite(c) for c in coords):
        report.add("BBOX_NON_FINITE", "coordinates must be finite numbers", path=path)
        return report

    if box.x1 <= box.x0:
        report.add("BBOX_INVALID_X", f"x1 ({box.x1}) must exceed x0 ({box.x0})", path=path)
    if box.y1 <= box.y0:
        report.add("BBOX_INVALID_Y", f"y1 ({box.y1}) must exceed y0 ({box.y0})", path=path)

    if box.x0 < -tolerance or box.y0 < -tolerance:
        report.add("BBOX_NEGATIVE_ORIGIN", "bounding box starts outside page origin", path=path)
    if box.x1 > page_width + tolerance or box.y1 > page_height + tolerance:
        report.add(
            "BBOX_OUT_OF_BOUNDS",
            f"box exceeds page dimensions ({page_width}x{page_height})",
            path=path,
        )

    if not math.isfinite(box.confidence) or not (0.0 <= box.confidence <= 1.0):
        report.add("BBOX_BAD_CONFIDENCE", "confidence must be within [0.0, 1.0]", path=path)
    elif box.confidence < min_confidence:
        report.add(
            "BBOX_LOW_CONFIDENCE",
            f"confidence {box.confidence:.3f} below threshold {min_confidence:.3f}",
            path=path,
            severity="warning",
        )
    return report


def validate_page_boxes(
    boxes: list[BoundingBox],
    *,
    page_width: float = 1.0,
    page_height: float = 1.0,
    max_iou: float = 0.85,
    min_confidence: float = 0.5,
) -> ValidationReport:
    """Validate all bounding boxes on a page and flag severe duplicate overlaps."""
    report = ValidationReport(validator="bbox_validator")
    seen_ids: set[str] = set()
    for box in boxes:
        if box.box_id in seen_ids:
            report.add("BBOX_DUPLICATE_ID", f"duplicate box_id '{box.box_id}'", path=f"$.boxes[{box.box_id}]")
        seen_ids.add(box.box_id)
        report.merge(
            validate_bbox(
                box,
                page_width=page_width,
                page_height=page_height,
                min_confidence=min_confidence,
            )
        )

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            iou = compute_iou(boxes[i], boxes[j])
            if iou > max_iou:
                report.add(
                    "BBOX_EXCESSIVE_OVERLAP",
                    f"boxes '{boxes[i].box_id}' and '{boxes[j].box_id}' overlap with IoU={iou:.3f}",
                    path=f"$.boxes[{boxes[j].box_id}]",
                    severity="warning",
                )
    return report
