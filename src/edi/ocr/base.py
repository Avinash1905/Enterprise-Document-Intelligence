"""Core OCR engine protocols, geometry primitives, and result schemas."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum
import math
from pathlib import Path
import time
from typing import Any, Protocol, runtime_checkable


class OCREngineError(RuntimeError):
    """Base exception raised by OCR engine adapters."""


class OCREngineUnavailableError(OCREngineError):
    """Raised when an OCR backend binary, package, or endpoint is unavailable."""


class OCRInvalidInputError(OCREngineError):
    """Raised when OCR input data or configuration is invalid."""


class BlockType(str, Enum):
    """Semantic classification of a detected OCR region."""

    TEXT = "text"
    HEADING = "heading"
    TITLE = "title"
    TABLE = "table"
    FORM = "form"
    LIST = "list"
    HEADER = "header"
    FOOTER = "footer"
    CAPTION = "caption"
    FIGURE = "figure"
    SIGNATURE = "signature"
    STAMP = "stamp"
    CHECKBOX = "checkbox"
    CODE = "code"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned bounding box in page coordinates ``(x0, y0, x1, y1)``."""

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        if any(math.isnan(v) or math.isinf(v) for v in (self.x0, self.y0, self.x1, self.y1)):
            raise ValueError("BoundingBox coordinates must be finite numbers")
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError(
                f"Invalid BoundingBox ({self.x0}, {self.y0}, {self.x1}, {self.y1}): "
                "max coordinates must be >= min coordinates"
            )

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)

    def intersection_area(self, other: BoundingBox) -> float:
        ix0 = max(self.x0, other.x0)
        iy0 = max(self.y0, other.y0)
        ix1 = min(self.x1, other.x1)
        iy1 = min(self.y1, other.y1)
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        return (ix1 - ix0) * (iy1 - iy0)

    def iou(self, other: BoundingBox) -> float:
        inter = self.intersection_area(other)
        if inter == 0.0:
            return 0.0
        union = self.area + other.area - inter
        return inter / union if union > 0.0 else 0.0

    def contains(self, other: BoundingBox, tolerance: float = 0.0) -> bool:
        return (
            self.x0 - tolerance <= other.x0
            and self.y0 - tolerance <= other.y0
            and self.x1 + tolerance >= other.x1
            and self.y1 + tolerance >= other.y1
        )

    def overlaps_vertically(self, other: BoundingBox) -> bool:
        return min(self.y1, other.y1) > max(self.y0, other.y0)

    def overlaps_horizontally(self, other: BoundingBox) -> bool:
        return min(self.x1, other.x1) > max(self.x0, other.x0)

    def vertical_overlap_ratio(self, other: BoundingBox) -> float:
        overlap = max(0.0, min(self.y1, other.y1) - max(self.y0, other.y0))
        min_height = min(self.height, other.height)
        return overlap / min_height if min_height > 0.0 else 0.0

    def clamp(self, max_width: float, max_height: float) -> BoundingBox:
        x0 = min(max(self.x0, 0.0), max_width)
        y0 = min(max(self.y0, 0.0), max_height)
        x1 = min(max(self.x1, x0), max_width)
        y1 = min(max(self.y1, y0), max_height)
        return BoundingBox(x0, y0, x1, y1)

    def normalize(self, width: float, height: float) -> BoundingBox:
        if width <= 0.0 or height <= 0.0:
            raise ValueError("Page width and height must be positive to normalize")
        return BoundingBox(self.x0 / width, self.y0 / height, self.x1 / width, self.y1 / height)

    def scale(self, sx: float, sy: float | None = None) -> BoundingBox:
        sy_val = sx if sy is None else sy
        return BoundingBox(self.x0 * sx, self.y0 * sy_val, self.x1 * sx, self.y1 * sy_val)

    @classmethod
    def union(cls, boxes: Iterable[BoundingBox]) -> BoundingBox:
        items = list(boxes)
        if not items:
            return cls(0.0, 0.0, 0.0, 0.0)
        return cls(
            x0=min(b.x0 for b in items),
            y0=min(b.y0 for b in items),
            x1=max(b.x1 for b in items),
            y1=max(b.y1 for b in items),
        )

    def to_dict(self) -> dict[str, float]:
        return {"x0": self.x0, "y0": self.y0, "x1": self.x1, "y1": self.y1}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BoundingBox:
        return cls(float(data["x0"]), float(data["y0"]), float(data["x1"]), float(data["y1"]))


@dataclass(frozen=True)
class Polygon:
    """Ordered sequence of 2D vertices representing a rotated OCR region."""

    points: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        if len(self.points) < 3:
            raise ValueError("Polygon requires at least 3 vertices")

    def to_bbox(self) -> BoundingBox:
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return BoundingBox(min(xs), min(ys), max(xs), max(ys))


def _clamp_confidence(value: float) -> float:
    if math.isnan(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


@dataclass
class OCRToken:
    """Word- or token-level OCR output with spatial bounds and confidence."""

    text: str
    bbox: BoundingBox
    confidence: float = 1.0
    line_index: int = 0
    word_index: int = 0
    language: str | None = None
    font_hint: str | None = None
    is_handwritten: bool = False
    polygon: Polygon | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.confidence = _clamp_confidence(self.confidence)


@dataclass
class OCRLine:
    """Single text line composed of ordered OCR tokens."""

    tokens: list[OCRToken]
    bbox: BoundingBox | None = None
    confidence: float | None = None
    angle: float = 0.0
    baseline: tuple[float, float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.bbox is None:
            self.bbox = BoundingBox.union(t.bbox for t in self.tokens)
        if self.confidence is None:
            if self.tokens:
                total_weight = sum(max(1, len(t.text)) for t in self.tokens)
                self.confidence = (
                    sum(t.confidence * max(1, len(t.text)) for t in self.tokens) / total_weight
                )
            else:
                self.confidence = 0.0
        else:
            self.confidence = _clamp_confidence(self.confidence)

    @property
    def text(self) -> str:
        return " ".join(t.text for t in self.tokens if t.text)


@dataclass
class OCRBlock:
    """Logical layout region grouping lines under a semantic block type."""

    lines: list[OCRLine]
    block_type: BlockType = BlockType.TEXT
    bbox: BoundingBox | None = None
    confidence: float | None = None
    reading_order: int = 0
    language: str | None = None
    block_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.bbox is None:
            line_boxes = [line.bbox for line in self.lines if line.bbox is not None]
            self.bbox = BoundingBox.union(line_boxes)
        if self.confidence is None:
            if self.lines:
                total = sum(max(1, len(line.text)) for line in self.lines)
                self.confidence = (
                    sum((line.confidence or 0.0) * max(1, len(line.text)) for line in self.lines)
                    / total
                )
            else:
                self.confidence = 0.0
        else:
            self.confidence = _clamp_confidence(self.confidence)

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines if line.text)

    @property
    def tokens(self) -> list[OCRToken]:
        result: list[OCRToken] = []
        for line in self.lines:
            result.extend(line.tokens)
        return result


@dataclass
class OCRPageResult:
    """Normalized OCR output for a single document page."""

    page_number: int
    width: float
    height: float
    blocks: list[OCRBlock] = field(default_factory=list)
    engine_name: str = "unknown"
    language: str = "eng"
    dpi: int = 300
    rotation: float = 0.0
    processing_time_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def raw_text(self) -> str:
        ordered = sorted(self.blocks, key=lambda b: b.reading_order)
        return "\n\n".join(b.text for b in ordered if b.text)

    @property
    def all_lines(self) -> list[OCRLine]:
        return [line for block in self.blocks for line in block.lines]

    @property
    def all_tokens(self) -> list[OCRToken]:
        return [token for block in self.blocks for line in block.lines for token in line.tokens]

    @property
    def average_confidence(self) -> float:
        tokens = self.all_tokens
        if not tokens:
            return 0.0
        total_chars = sum(max(1, len(t.text)) for t in tokens)
        return sum(t.confidence * max(1, len(t.text)) for t in tokens) / total_chars


@dataclass
class OCRDocumentResult:
    """Normalized OCR output across all pages of a document."""

    document_id: str
    pages: list[OCRPageResult] = field(default_factory=list)
    engine_name: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return "\n\n\f\n\n".join(p.raw_text for p in sorted(self.pages, key=lambda x: x.page_number))

    @property
    def average_confidence(self) -> float:
        tokens = [t for p in self.pages for t in p.all_tokens]
        if not tokens:
            return 0.0
        total_chars = sum(max(1, len(t.text)) for t in tokens)
        return sum(t.confidence * max(1, len(t.text)) for t in tokens) / total_chars


@dataclass
class OCRConfig:
    """Shared execution options passed to OCR engines."""

    languages: tuple[str, ...] = ("eng",)
    dpi: int = 300
    detect_orientation: bool = True
    timeout_seconds: float = 30.0
    min_confidence: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.languages:
            raise OCRInvalidInputError("At least one OCR language must be specified")
        if self.dpi <= 0:
            raise OCRInvalidInputError("DPI must be positive")
        if self.timeout_seconds <= 0:
            raise OCRInvalidInputError("timeout_seconds must be positive")
        self.min_confidence = _clamp_confidence(self.min_confidence)


@runtime_checkable
class OCREngine(Protocol):
    """Protocol implemented by every OCR backend adapter."""

    @property
    def name(self) -> str: ...

    def is_available(self) -> bool: ...

    def recognize_bytes(
        self,
        image_bytes: bytes,
        *,
        page_number: int = 1,
        config: OCRConfig | None = None,
    ) -> OCRPageResult: ...

    def recognize_path(
        self,
        path: str | Path,
        *,
        page_number: int = 1,
        config: OCRConfig | None = None,
    ) -> OCRPageResult: ...


class BaseOCREngine(ABC):
    """Abstract base class providing common validation and timing for OCR engines."""

    engine_name: str = "base"

    @property
    def name(self) -> str:
        return self.engine_name

    @abstractmethod
    def is_available(self) -> bool:
        """Return True when the engine backend can accept recognition requests."""

    @abstractmethod
    def _recognize_impl(
        self,
        image_bytes: bytes,
        *,
        page_number: int,
        config: OCRConfig,
    ) -> OCRPageResult:
        """Engine-specific recognition implementation."""

    def recognize_bytes(
        self,
        image_bytes: bytes,
        *,
        page_number: int = 1,
        config: OCRConfig | None = None,
    ) -> OCRPageResult:
        if not image_bytes:
            raise OCRInvalidInputError("image_bytes must not be empty")
        if page_number < 1:
            raise OCRInvalidInputError("page_number must be >= 1")
        if not self.is_available():
            raise OCREngineUnavailableError(f"OCR engine '{self.name}' is not available")
        effective_config = config or OCRConfig()
        start = time.perf_counter()
        result = self._recognize_impl(image_bytes, page_number=page_number, config=effective_config)
        result.processing_time_ms = (time.perf_counter() - start) * 1000.0
        if result.engine_name == "unknown":
            result.engine_name = self.name
        return result

    def recognize_path(
        self,
        path: str | Path,
        *,
        page_number: int = 1,
        config: OCRConfig | None = None,
    ) -> OCRPageResult:
        file_path = Path(path)
        if not file_path.is_file():
            raise OCRInvalidInputError(f"Image file not found: {file_path}")
        return self.recognize_bytes(
            file_path.read_bytes(),
            page_number=page_number,
            config=config,
        )

    def recognize_document(
        self,
        document_id: str,
        pages: Sequence[bytes],
        *,
        config: OCRConfig | None = None,
    ) -> OCRDocumentResult:
        results = [
            self.recognize_bytes(page_bytes, page_number=idx, config=config)
            for idx, page_bytes in enumerate(pages, start=1)
        ]
        return OCRDocumentResult(document_id=document_id, pages=results, engine_name=self.name)


class OCREngineRegistry:
    """Thread-friendly registry mapping names to OCR engine instances."""

    def __init__(self) -> None:
        self._engines: dict[str, OCREngine] = {}
        self._default_name: str | None = None

    def register(self, engine: OCREngine, *, default: bool = False) -> None:
        self._engines[engine.name] = engine
        if default or self._default_name is None:
            self._default_name = engine.name

    def get(self, name: str | None = None) -> OCREngine:
        target = name or self._default_name
        if target is None or target not in self._engines:
            raise OCREngineUnavailableError(f"OCR engine not registered: {target!r}")
        return self._engines[target]

    def list_engines(self) -> list[str]:
        return sorted(self._engines.keys())

    def list_available(self) -> list[str]:
        return sorted(name for name, eng in self._engines.items() if eng.is_available())
