"""Signature, stamp, and checkbox detection over binary images and OCR text."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
import re
from typing import Literal

from edi.ocr.base import BoundingBox, OCRPageResult
from edi.ocr.preprocess import GrayscaleImage

MarkKind = Literal["checkbox", "signature", "stamp"]

_TEXT_CHECKBOX_RE = re.compile(r"(\[\s*([xX✓✔✔︎*]?)\s*\]|([☑☒☐]))\s*([^\[\]☑☒☐]{1,80})")


@dataclass
class MarkDetectorConfig:
    """Geometric thresholds for visual mark classification."""

    ink_threshold: int = 160
    checkbox_min_px: int = 10
    checkbox_max_px: int = 64
    checkbox_max_aspect: float = 1.45
    checkbox_checked_fill_ratio: float = 0.28
    signature_min_width: int = 60
    signature_min_height: int = 18
    signature_max_height: int = 220
    signature_min_aspect: float = 2.0
    signature_max_density: float = 0.32
    stamp_min_px: int = 45
    stamp_max_px: int = 320
    stamp_max_aspect: float = 1.65
    stamp_min_density: float = 0.08
    stamp_max_density: float = 0.65


@dataclass
class DetectedMark:
    """Detected visual or textual mark on a document page."""

    kind: MarkKind
    bbox: BoundingBox
    confidence: float
    page_number: int = 1
    checked: bool | None = None
    label: str = ""
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class _ConnectedComponent:
    x0: int
    y0: int
    x1: int
    y1: int
    pixel_count: int
    border_ink: int
    interior_ink: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0 + 1

    @property
    def height(self) -> int:
        return self.y1 - self.y0 + 1

    @property
    def area(self) -> int:
        return max(1, self.width * self.height)

    @property
    def density(self) -> float:
        return self.pixel_count / self.area

    @property
    def aspect_ratio(self) -> float:
        short = max(1, min(self.width, self.height))
        long = max(self.width, self.height)
        return long / short

    def to_bbox(self) -> BoundingBox:
        return BoundingBox(float(self.x0), float(self.y0), float(self.x1 + 1), float(self.y1 + 1))


def find_connected_components(
    image: GrayscaleImage,
    *,
    ink_threshold: int = 160,
    min_pixels: int = 12,
) -> list[_ConnectedComponent]:
    """Extract 8-connected foreground ink components via iterative BFS."""
    w, h = image.width, image.height
    src = image.pixels
    visited = bytearray(w * h)
    components: list[_ConnectedComponent] = []

    neighbors = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))

    for sy in range(h):
        row = sy * w
        for sx in range(w):
            start_idx = row + sx
            if visited[start_idx] or src[start_idx] > ink_threshold:
                continue

            queue: deque[tuple[int, int]] = deque([(sx, sy)])
            visited[start_idx] = 1
            x0 = x1 = sx
            y0 = y1 = sy
            pixels: list[tuple[int, int]] = []

            while queue:
                cx, cy = queue.popleft()
                pixels.append((cx, cy))
                if cx < x0:
                    x0 = cx
                if cx > x1:
                    x1 = cx
                if cy < y0:
                    y0 = cy
                if cy > y1:
                    y1 = cy

                for dx, dy in neighbors:
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < w and 0 <= ny < h:
                        n_idx = ny * w + nx
                        if not visited[n_idx] and src[n_idx] <= ink_threshold:
                            visited[n_idx] = 1
                            queue.append((nx, ny))

            if len(pixels) < min_pixels:
                continue

            # Measure ink distribution on outer frame vs interior to separate boxes/stamps.
            bw = max(1, (x1 - x0 + 1) // 5)
            bh = max(1, (y1 - y0 + 1) // 5)
            border_ink = 0
            interior_ink = 0
            for px, py in pixels:
                if px < x0 + bw or px > x1 - bw or py < y0 + bh or py > y1 - bh:
                    border_ink += 1
                else:
                    interior_ink += 1

            components.append(
                _ConnectedComponent(
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    pixel_count=len(pixels),
                    border_ink=border_ink,
                    interior_ink=interior_ink,
                )
            )

    return components


class MarkDetector:
    """Detect checkboxes, handwritten signatures, and stamps."""

    def __init__(self, config: MarkDetectorConfig | None = None) -> None:
        self.config = config or MarkDetectorConfig()

    def _classify_checkbox(self, comp: _ConnectedComponent, page_number: int) -> DetectedMark | None:
        cfg = self.config
        if not (cfg.checkbox_min_px <= comp.width <= cfg.checkbox_max_px):
            return None
        if not (cfg.checkbox_min_px <= comp.height <= cfg.checkbox_max_px):
            return None
        if comp.aspect_ratio > cfg.checkbox_max_aspect:
            return None

        border_ratio = comp.border_ink / max(1, comp.pixel_count)
        if border_ratio < 0.55:
            return None

        inner_w = max(1, comp.width - 2 * max(1, comp.width // 5))
        inner_h = max(1, comp.height - 2 * max(1, comp.height // 5))
        interior_density = comp.interior_ink / max(1, inner_w * inner_h)
        is_checked = interior_density >= cfg.checkbox_checked_fill_ratio
        conf = min(0.96, 0.65 + (0.2 if border_ratio > 0.72 else 0.05) + (0.1 if abs(comp.aspect_ratio - 1.0) < 0.2 else 0.0))

        return DetectedMark(
            kind="checkbox",
            bbox=comp.to_bbox(),
            confidence=conf,
            page_number=page_number,
            checked=is_checked,
            metrics={
                "border_ratio": round(border_ratio, 3),
                "interior_density": round(interior_density, 3),
                "aspect_ratio": round(comp.aspect_ratio, 3),
            },
        )

    def _classify_signature(self, comp: _ConnectedComponent, page_number: int) -> DetectedMark | None:
        cfg = self.config
        if comp.width < cfg.signature_min_width:
            return None
        if not (cfg.signature_min_height <= comp.height <= cfg.signature_max_height):
            return None
        aspect = comp.width / max(1, comp.height)
        if aspect < cfg.signature_min_aspect:
            return None
        if not (0.015 <= comp.density <= cfg.signature_max_density):
            return None

        conf = min(0.9, 0.5 + min(0.25, (aspect - cfg.signature_min_aspect) * 0.08) + (0.15 if 0.03 <= comp.density <= 0.18 else 0.0))
        return DetectedMark(
            kind="signature",
            bbox=comp.to_bbox(),
            confidence=conf,
            page_number=page_number,
            metrics={
                "density": round(comp.density, 3),
                "aspect_ratio": round(aspect, 3),
                "ink_pixels": float(comp.pixel_count),
            },
        )

    def _classify_stamp(self, comp: _ConnectedComponent, page_number: int) -> DetectedMark | None:
        cfg = self.config
        if not (cfg.stamp_min_px <= comp.width <= cfg.stamp_max_px):
            return None
        if not (cfg.stamp_min_px <= comp.height <= cfg.stamp_max_px):
            return None
        if comp.aspect_ratio > cfg.stamp_max_aspect:
            return None
        if not (cfg.stamp_min_density <= comp.density <= cfg.stamp_max_density):
            return None

        border_ratio = comp.border_ink / max(1, comp.pixel_count)
        if border_ratio < 0.35 or comp.interior_ink < 10:
            return None

        conf = min(0.92, 0.55 + (0.2 if border_ratio > 0.5 else 0.05) + (0.12 if comp.aspect_ratio < 1.25 else 0.0))
        return DetectedMark(
            kind="stamp",
            bbox=comp.to_bbox(),
            confidence=conf,
            page_number=page_number,
            metrics={
                "density": round(comp.density, 3),
                "border_ratio": round(border_ratio, 3),
                "aspect_ratio": round(comp.aspect_ratio, 3),
            },
        )

    def detect_in_image(self, image: GrayscaleImage, *, page_number: int = 1) -> list[DetectedMark]:
        """Scan a grayscale/binary image for visual checkboxes, signatures, and stamps."""
        components = find_connected_components(image, ink_threshold=self.config.ink_threshold)
        marks: list[DetectedMark] = []
        for comp in components:
            cb = self._classify_checkbox(comp, page_number)
            if cb is not None:
                marks.append(cb)
                continue
            stamp = self._classify_stamp(comp, page_number)
            if stamp is not None:
                marks.append(stamp)
                continue
            sig = self._classify_signature(comp, page_number)
            if sig is not None:
                marks.append(sig)
        return marks

    def detect_text_checkboxes(self, page: OCRPageResult) -> list[DetectedMark]:
        """Extract checkboxes rendered as ASCII or Unicode glyphs in OCR text lines."""
        marks: list[DetectedMark] = []
        for line in page.all_lines:
            text = line.text
            for match in _TEXT_CHECKBOX_RE.finditer(text):
                bracket_mark = match.group(2)
                unicode_glyph = match.group(3)
                label = (match.group(4) or "").strip()
                if unicode_glyph:
                    checked = unicode_glyph in {"☑", "☒"}
                else:
                    checked = bool(bracket_mark and bracket_mark.strip())
                marks.append(
                    DetectedMark(
                        kind="checkbox",
                        bbox=line.bbox or BoundingBox(0.0, 0.0, 0.0, 0.0),
                        confidence=min(0.95, line.confidence or 0.8),
                        page_number=page.page_number,
                        checked=checked,
                        label=label,
                        metrics={"source": 1.0},
                    )
                )
        return marks

    def detect_all(
        self,
        image: GrayscaleImage | None,
        page: OCRPageResult,
    ) -> list[DetectedMark]:
        """Combine visual image marks and text-anchored checkbox detections."""
        marks = self.detect_text_checkboxes(page)
        if image is not None:
            marks.extend(self.detect_in_image(image, page_number=page.page_number))
        return marks
