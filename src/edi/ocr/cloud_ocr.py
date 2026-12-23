"""PaddleOCR and cloud OCR fallback adapters with retry and circuit breaker."""

from __future__ import annotations

import base64
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import json
import time
from typing import Any, Literal
import urllib.error
import urllib.request

from edi.ocr.base import (
    BaseOCREngine,
    BlockType,
    BoundingBox,
    OCRBlock,
    OCRConfig,
    OCREngine,
    OCREngineError,
    OCREngineUnavailableError,
    OCRLine,
    OCRPageResult,
    OCRToken,
    Polygon,
)

try:
    from paddleocr import PaddleOCR as _PaddleOCR  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _PaddleOCR = None


CloudProvider = Literal["azure", "aws_textract", "google_vision", "generic"]


@dataclass
class RetryPolicy:
    """Exponential backoff retry policy for transient cloud OCR failures."""

    max_retries: int = 2
    base_delay_seconds: float = 0.25
    max_delay_seconds: float = 4.0
    backoff_multiplier: float = 2.0

    def delay_for_attempt(self, attempt: int) -> float:
        delay = self.base_delay_seconds * (self.backoff_multiplier ** max(0, attempt))
        return min(delay, self.max_delay_seconds)


class CircuitBreaker:
    """Simple circuit breaker preventing cascading failures against a cloud backend."""

    def __init__(self, failure_threshold: int = 5, recovery_timeout_seconds: float = 30.0) -> None:
        self.failure_threshold = max(1, failure_threshold)
        self.recovery_timeout_seconds = max(0.0, recovery_timeout_seconds)
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> str:
        if self._opened_at is None:
            return "closed"
        if time.monotonic() - self._opened_at >= self.recovery_timeout_seconds:
            return "half_open"
        return "open"

    def allow_request(self) -> bool:
        return self.state != "open"

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._opened_at = time.monotonic()


def normalize_paddle_result(
    raw_lines: Sequence[Any],
    *,
    page_number: int = 1,
    width: float = 0.0,
    height: float = 0.0,
    language: str = "en",
) -> OCRPageResult:
    """Convert PaddleOCR line tuples ``[quad, (text, conf)]`` into ``OCRPageResult``."""
    lines: list[OCRLine] = []
    for line_idx, entry in enumerate(raw_lines):
        if not entry or len(entry) < 2:
            continue
        quad, rec = entry[0], entry[1]
        if not isinstance(rec, (tuple, list)) or len(rec) < 2:
            continue
        text = str(rec[0]).strip()
        conf = float(rec[1])
        if not text:
            continue
        points = tuple((float(p[0]), float(p[1])) for p in quad)
        polygon = Polygon(points) if len(points) >= 3 else None
        bbox = polygon.to_bbox() if polygon else BoundingBox(0.0, 0.0, 0.0, 0.0)
        token = OCRToken(
            text=text,
            bbox=bbox,
            confidence=conf,
            line_index=line_idx,
            word_index=0,
            language=language,
            polygon=polygon,
        )
        lines.append(OCRLine(tokens=[token], bbox=bbox))

    block = OCRBlock(lines=lines, block_type=BlockType.TEXT, reading_order=0, language=language) if lines else None
    blocks = [block] if block is not None else []
    if width <= 0.0 or height <= 0.0:
        union = BoundingBox.union(b.bbox for b in blocks if b.bbox is not None)
        width = max(width, union.x1)
        height = max(height, union.y1)
    return OCRPageResult(
        page_number=page_number,
        width=width,
        height=height,
        blocks=blocks,
        engine_name="paddleocr",
        language=language,
    )


def normalize_textract_response(
    payload: dict[str, Any],
    *,
    page_number: int = 1,
    width: float = 1000.0,
    height: float = 1000.0,
    language: str = "eng",
) -> OCRPageResult:
    """Normalize an AWS Textract ``Blocks`` response into ``OCRPageResult``."""
    raw_blocks = payload.get("Blocks", [])
    by_id: dict[str, dict[str, Any]] = {b["Id"]: b for b in raw_blocks if "Id" in b}
    lines: list[OCRLine] = []

    def _bbox_from_geo(block: dict[str, Any]) -> BoundingBox:
        geo = block.get("Geometry", {}).get("BoundingBox", {})
        left = float(geo.get("Left", 0.0)) * width
        top = float(geo.get("Top", 0.0)) * height
        bw = float(geo.get("Width", 0.0)) * width
        bh = float(geo.get("Height", 0.0)) * height
        return BoundingBox(left, top, left + max(0.0, bw), top + max(0.0, bh))

    line_idx = 0
    for block in raw_blocks:
        if block.get("BlockType") != "LINE":
            continue
        child_ids: list[str] = []
        for rel in block.get("Relationships", []):
            if rel.get("Type") == "CHILD":
                child_ids.extend(rel.get("Ids", []))
        tokens: list[OCRToken] = []
        for w_idx, cid in enumerate(child_ids):
            word = by_id.get(cid)
            if not word or word.get("BlockType") != "WORD":
                continue
            w_text = str(word.get("Text", "")).strip()
            if not w_text:
                continue
            tokens.append(
                OCRToken(
                    text=w_text,
                    bbox=_bbox_from_geo(word),
                    confidence=float(word.get("Confidence", 0.0)) / 100.0,
                    line_index=line_idx,
                    word_index=w_idx,
                    language=language,
                )
            )
        if not tokens:
            line_text = str(block.get("Text", "")).strip()
            if line_text:
                tokens.append(
                    OCRToken(
                        text=line_text,
                        bbox=_bbox_from_geo(block),
                        confidence=float(block.get("Confidence", 0.0)) / 100.0,
                        line_index=line_idx,
                        word_index=0,
                        language=language,
                    )
                )
        if tokens:
            lines.append(OCRLine(tokens=tokens, bbox=_bbox_from_geo(block)))
            line_idx += 1

    ocr_blocks = [OCRBlock(lines=lines, block_type=BlockType.TEXT, reading_order=0, language=language)] if lines else []
    return OCRPageResult(
        page_number=page_number,
        width=width,
        height=height,
        blocks=ocr_blocks,
        engine_name="aws_textract",
        language=language,
    )


def normalize_google_vision_response(
    payload: dict[str, Any],
    *,
    page_number: int = 1,
    language: str = "eng",
) -> OCRPageResult:
    """Normalize a Google Cloud Vision ``fullTextAnnotation`` payload."""
    annotation = payload.get("fullTextAnnotation") or payload.get("responses", [{}])[0].get("fullTextAnnotation", {})
    pages = annotation.get("pages", [])
    if not pages:
        return OCRPageResult(page_number=page_number, width=0.0, height=0.0, engine_name="google_vision", language=language)

    page = pages[0]
    width = float(page.get("width", 0.0))
    height = float(page.get("height", 0.0))
    blocks: list[OCRBlock] = []

    def _vertices_bbox(node: dict[str, Any]) -> BoundingBox:
        verts = node.get("boundingBox", {}).get("vertices", [])
        if not verts:
            return BoundingBox(0.0, 0.0, 0.0, 0.0)
        xs = [float(v.get("x", 0.0)) for v in verts]
        ys = [float(v.get("y", 0.0)) for v in verts]
        return BoundingBox(min(xs), min(ys), max(xs), max(ys))

    for b_idx, block in enumerate(page.get("blocks", [])):
        lines: list[OCRLine] = []
        for p_idx, para in enumerate(block.get("paragraphs", [])):
            tokens: list[OCRToken] = []
            for w_idx, word in enumerate(para.get("words", [])):
                symbols = word.get("symbols", [])
                text = "".join(str(s.get("text", "")) for s in symbols).strip()
                if not text:
                    continue
                conf = float(word.get("confidence", 0.9))
                tokens.append(
                    OCRToken(
                        text=text,
                        bbox=_vertices_bbox(word),
                        confidence=conf,
                        line_index=p_idx,
                        word_index=w_idx,
                        language=language,
                    )
                )
            if tokens:
                lines.append(OCRLine(tokens=tokens, bbox=_vertices_bbox(para)))
        if lines:
            blocks.append(OCRBlock(lines=lines, block_type=BlockType.TEXT, bbox=_vertices_bbox(block), reading_order=b_idx))

    return OCRPageResult(
        page_number=page_number,
        width=width,
        height=height,
        blocks=blocks,
        engine_name="google_vision",
        language=language,
    )


def normalize_azure_response(
    payload: dict[str, Any],
    *,
    page_number: int = 1,
    language: str = "eng",
) -> OCRPageResult:
    """Normalize an Azure Document Intelligence / Read API JSON payload."""
    analyze = payload.get("analyzeResult", payload)
    pages = analyze.get("pages", [])
    if not pages:
        return OCRPageResult(page_number=page_number, width=0.0, height=0.0, engine_name="azure_ocr", language=language)

    page = pages[0]
    width = float(page.get("width", 0.0))
    height = float(page.get("height", 0.0))

    def _poly_bbox(poly: Sequence[float]) -> BoundingBox:
        if len(poly) < 4:
            return BoundingBox(0.0, 0.0, 0.0, 0.0)
        xs = [float(poly[i]) for i in range(0, len(poly), 2)]
        ys = [float(poly[i]) for i in range(1, len(poly), 2)]
        return BoundingBox(min(xs), min(ys), max(xs), max(ys))

    lines: list[OCRLine] = []
    words = page.get("words", [])
    for l_idx, line in enumerate(page.get("lines", [])):
        text = str(line.get("content", "")).strip()
        bbox = _poly_bbox(line.get("polygon", []))
        line_tokens: list[OCRToken] = []
        for w_idx, w in enumerate(words):
            wb = _poly_bbox(w.get("polygon", []))
            if bbox.area > 0 and bbox.intersection_area(wb) / max(1e-6, wb.area) > 0.5:
                line_tokens.append(
                    OCRToken(
                        text=str(w.get("content", "")),
                        bbox=wb,
                        confidence=float(w.get("confidence", 0.0)),
                        line_index=l_idx,
                        word_index=w_idx,
                        language=language,
                    )
                )
        if not line_tokens and text:
            line_tokens.append(OCRToken(text=text, bbox=bbox, confidence=0.85, line_index=l_idx, word_index=0))
        if line_tokens:
            lines.append(OCRLine(tokens=line_tokens, bbox=bbox))

    blocks = [OCRBlock(lines=lines, block_type=BlockType.TEXT, reading_order=0, language=language)] if lines else []
    return OCRPageResult(
        page_number=page_number,
        width=width,
        height=height,
        blocks=blocks,
        engine_name="azure_ocr",
        language=language,
    )


class PaddleOCREngine(BaseOCREngine):
    """Adapter around the optional ``paddleocr`` Python package."""

    engine_name = "paddleocr"

    def __init__(self, *, use_angle_cls: bool = True, lang: str = "en") -> None:
        self.use_angle_cls = use_angle_cls
        self.lang = lang
        self._client: Any | None = None

    def is_available(self) -> bool:
        return _PaddleOCR is not None

    def _get_client(self) -> Any:
        if _PaddleOCR is None:
            raise OCREngineUnavailableError("paddleocr package is not installed")
        if self._client is None:
            self._client = _PaddleOCR(use_angle_cls=self.use_angle_cls, lang=self.lang, show_log=False)
        return self._client

    def _recognize_impl(
        self,
        image_bytes: bytes,
        *,
        page_number: int,
        config: OCRConfig,
    ) -> OCRPageResult:
        client = self._get_client()
        raw = client.ocr(image_bytes, cls=self.use_angle_cls)
        page_lines = raw[0] if raw and isinstance(raw, list) and isinstance(raw[0], list) else []
        return normalize_paddle_result(
            page_lines,
            page_number=page_number,
            language=config.languages[0],
        )


TransportFunc = Callable[[str, dict[str, str], bytes, float], dict[str, Any]]


def _default_http_transport(url: str, headers: dict[str, str], body: bytes, timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise OCREngineError(f"Cloud OCR HTTP request failed: {exc}") from exc


@dataclass
class CloudOCRConfig:
    """Endpoint and resilience configuration for a cloud OCR provider."""

    provider: CloudProvider = "azure"
    endpoint: str = ""
    api_key: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    failure_threshold: int = 5
    recovery_timeout_seconds: float = 30.0


class CloudOCREngine(BaseOCREngine):
    """Provider-agnostic cloud OCR adapter with retry and circuit breaking."""

    def __init__(
        self,
        cloud_config: CloudOCRConfig,
        *,
        transport: TransportFunc | None = None,
    ) -> None:
        self.cloud_config = cloud_config
        self.engine_name = f"cloud_{cloud_config.provider}"
        self._transport = transport or _default_http_transport
        self._breaker = CircuitBreaker(
            failure_threshold=cloud_config.failure_threshold,
            recovery_timeout_seconds=cloud_config.recovery_timeout_seconds,
        )

    def is_available(self) -> bool:
        return bool(self.cloud_config.endpoint) and self._breaker.allow_request()

    def _build_payload(self, image_bytes: bytes, config: OCRConfig) -> tuple[dict[str, str], bytes]:
        headers = {"Content-Type": "application/json", **self.cloud_config.headers}
        if self.cloud_config.api_key:
            headers.setdefault("Authorization", f"Bearer {self.cloud_config.api_key}")
        body = json.dumps(
            {
                "image_base64": base64.b64encode(image_bytes).decode("ascii"),
                "languages": list(config.languages),
                "dpi": config.dpi,
            }
        ).encode("utf-8")
        return headers, body

    def _normalize(self, data: dict[str, Any], page_number: int, language: str) -> OCRPageResult:
        provider = self.cloud_config.provider
        if provider == "aws_textract":
            return normalize_textract_response(data, page_number=page_number, language=language)
        if provider == "google_vision":
            return normalize_google_vision_response(data, page_number=page_number, language=language)
        if provider == "azure":
            return normalize_azure_response(data, page_number=page_number, language=language)
        return normalize_azure_response(data, page_number=page_number, language=language)

    def _recognize_impl(
        self,
        image_bytes: bytes,
        *,
        page_number: int,
        config: OCRConfig,
    ) -> OCRPageResult:
        if not self._breaker.allow_request():
            raise OCREngineUnavailableError(f"Circuit breaker open for {self.name}")

        headers, body = self._build_payload(image_bytes, config)
        last_error: Exception | None = None
        policy = self.cloud_config.retry_policy

        for attempt in range(policy.max_retries + 1):
            try:
                response = self._transport(self.cloud_config.endpoint, headers, body, config.timeout_seconds)
                self._breaker.record_success()
                result = self._normalize(response, page_number, config.languages[0])
                result.metadata["attempts"] = attempt + 1
                return result
            except Exception as exc:
                last_error = exc
                self._breaker.record_failure()
                if attempt < policy.max_retries:
                    time.sleep(policy.delay_for_attempt(attempt))

        raise OCREngineError(f"Cloud OCR failed after {policy.max_retries + 1} attempts: {last_error}")


class FallbackOCREngine(BaseOCREngine):
    """Chain multiple OCR engines, escalating when an engine fails or quality is low."""

    engine_name = "fallback_ocr"

    def __init__(
        self,
        engines: Sequence[OCREngine],
        *,
        min_accept_confidence: float = 0.65,
    ) -> None:
        if not engines:
            raise ValueError("FallbackOCREngine requires at least one engine")
        self.engines = list(engines)
        self.min_accept_confidence = min_accept_confidence

    def is_available(self) -> bool:
        return any(eng.is_available() for eng in self.engines)

    def _recognize_impl(
        self,
        image_bytes: bytes,
        *,
        page_number: int,
        config: OCRConfig,
    ) -> OCRPageResult:
        errors: list[str] = []
        best: OCRPageResult | None = None
        for engine in self.engines:
            if not engine.is_available():
                continue
            try:
                candidate = engine.recognize_bytes(image_bytes, page_number=page_number, config=config)
            except OCREngineError as exc:
                errors.append(f"{engine.name}: {exc}")
                continue
            if best is None or candidate.average_confidence > best.average_confidence:
                best = candidate
            if candidate.all_tokens and candidate.average_confidence >= self.min_accept_confidence:
                candidate.metadata["fallback_errors"] = errors
                return candidate

        if best is not None:
            best.metadata["fallback_errors"] = errors
            best.metadata["below_accept_threshold"] = True
            return best
        raise OCREngineError(f"All OCR engines failed: {'; '.join(errors)}")
