"""Key-value form field detection over OCR lines and spatial geometry."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import re

from edi.ocr.base import BoundingBox, OCRLine, OCRPageResult

_INLINE_KV_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9\s/#&().'-]{1,50}?)\s*[:=]\s*(.+?)\s*$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_PHONE_RE = re.compile(r"^\+?[\d\s().-]{7,20}$")
_DATE_RE = re.compile(r"^(?:\d{4}[-/]\d{2}[-/]\d{2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})$")
_CURRENCY_RE = re.compile(r"^[\$€£¥₹]\s*-?\d{1,3}(?:,\d{3})*(?:\.\d{2})?$")
_POSTAL_RE = re.compile(r"^(?:\d{5}(?:-\d{4})?|[A-Za-z]\d[A-Za-z][ -]?\d[A-Za-z]\d)$")
_BOOL_RE = re.compile(r"^(?:yes|no|true|false|checked|unchecked|y|n)$", re.IGNORECASE)
_NUMBER_RE = re.compile(r"^-?\d+(?:,\d{3})*(?:\.\d+)?%?$")

_COMMON_KEY_TERMS = frozenset({
    "name", "date", "address", "city", "state", "zip", "postal", "country",
    "phone", "tel", "mobile", "fax", "email", "invoice", "number", "no", "id",
    "account", "customer", "vendor", "company", "tax", "vat", "ssn", "ein",
    "total", "subtotal", "amount", "balance", "due", "paid", "signature", "title",
    "department", "reference", "ref", "order", "po", "terms", "currency", "status",
})


@dataclass
class FormExtractionConfig:
    """Configuration for spatial and delimiter-based form field extraction."""

    same_line_min_gap_px: float = 20.0
    max_key_words: int = 5
    max_key_chars: int = 48
    max_vertical_distance_mult: float = 1.9
    allow_stacked_pairs: bool = True
    deduplicate_keys: bool = True


@dataclass
class FormField:
    """Extracted key-value pair with spatial bounds and semantic metadata."""

    key: str
    value: str
    normalized_key: str
    value_type: str
    confidence: float
    extraction_method: str
    key_bbox: BoundingBox | None = None
    value_bbox: BoundingBox | None = None
    page_number: int = 1
    metadata: dict[str, object] = field(default_factory=dict)


def normalize_key(key: str) -> str:
    """Convert a raw label string into a snake_case lookup key."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", key.strip().lower()).strip("_")
    return cleaned


def infer_field_type(value: str) -> str:
    """Infer semantic data type from a form field value string."""
    v = value.strip()
    if not v:
        return "empty"
    if _EMAIL_RE.match(v):
        return "email"
    if _DATE_RE.match(v):
        return "date"
    if _CURRENCY_RE.match(v):
        return "currency"
    if _POSTAL_RE.match(v):
        return "postal_code"
    if _BOOL_RE.match(v):
        return "boolean"
    if _NUMBER_RE.match(v):
        return "number"
    if _PHONE_RE.match(v) and sum(ch.isdigit() for ch in v) >= 7:
        return "phone"
    return "text"


def _looks_like_label(text: str, config: FormExtractionConfig) -> tuple[bool, float]:
    """Score whether ``text`` resembles a form field label."""
    stripped = text.strip()
    if not stripped or len(stripped) > config.max_key_chars:
        return False, 0.0
    words = stripped.split()
    if len(words) > config.max_key_words:
        return False, 0.0
    if stripped.endswith((":", "=")):
        return True, 0.92
    lower_tokens = {re.sub(r"[^a-z]", "", w.lower()) for w in words}
    if lower_tokens & _COMMON_KEY_TERMS:
        return True, 0.78
    if stripped.isupper() and any(ch.isalpha() for ch in stripped):
        return True, 0.65
    return False, 0.0


def _split_line_segments(line: OCRLine, min_gap: float) -> list[tuple[str, BoundingBox, float]]:
    if not line.tokens:
        return []
    ordered = sorted(line.tokens, key=lambda t: t.bbox.x0)
    groups = [[ordered[0]]]
    for tok in ordered[1:]:
        if tok.bbox.x0 - groups[-1][-1].bbox.x1 >= min_gap:
            groups.append([tok])
        else:
            groups[-1].append(tok)

    segments: list[tuple[str, BoundingBox, float]] = []
    for grp in groups:
        text = " ".join(t.text for t in grp if t.text).strip()
        if not text:
            continue
        bbox = BoundingBox.union(t.bbox for t in grp)
        conf = sum(t.confidence for t in grp) / len(grp)
        segments.append((text, bbox, conf))
    return segments


class FormFieldDetector:
    """Detect structured key-value pairs from OCR pages or line lists."""

    def __init__(self, config: FormExtractionConfig | None = None) -> None:
        self.config = config or FormExtractionConfig()

    def detect_from_lines(
        self,
        lines: Sequence[OCRLine],
        *,
        page_number: int = 1,
    ) -> list[FormField]:
        cfg = self.config
        fields: list[FormField] = []
        used_line_indices: set[int] = set()

        ordered = sorted(lines, key=lambda ln: (ln.bbox.y0 if ln.bbox else 0.0, ln.bbox.x0 if ln.bbox else 0.0))

        # Pass 1: inline delimited "Key: Value" and same-line spatial gaps.
        for idx, line in enumerate(ordered):
            text = line.text.strip()
            if not text:
                continue

            match = _INLINE_KV_RE.match(text)
            if match:
                raw_key, raw_val = match.group(1).strip(), match.group(2).strip()
                norm_k = normalize_key(raw_key)
                if norm_k and len(raw_key.split()) <= cfg.max_key_words:
                    fields.append(
                        FormField(
                            key=raw_key,
                            value=raw_val,
                            normalized_key=norm_k,
                            value_type=infer_field_type(raw_val),
                            confidence=min(1.0, (line.confidence or 0.8) * 0.98),
                            extraction_method="inline_delimiter",
                            key_bbox=line.bbox,
                            value_bbox=line.bbox,
                            page_number=page_number,
                        )
                    )
                    used_line_indices.add(idx)
                    continue

            segments = _split_line_segments(line, cfg.same_line_min_gap_px)
            if len(segments) >= 2:
                # Pair adjacent segments as (label, value) when the left segment looks like a label.
                s_idx = 0
                matched_any = False
                while s_idx < len(segments) - 1:
                    k_text, k_box, k_conf = segments[s_idx]
                    v_text, v_box, v_conf = segments[s_idx + 1]
                    is_label, label_score = _looks_like_label(k_text, cfg)
                    if is_label:
                        clean_key = k_text.rstrip(":=").strip()
                        norm_k = normalize_key(clean_key)
                        if norm_k:
                            fields.append(
                                FormField(
                                    key=clean_key,
                                    value=v_text,
                                    normalized_key=norm_k,
                                    value_type=infer_field_type(v_text),
                                    confidence=min(1.0, ((k_conf + v_conf) / 2.0) * label_score),
                                    extraction_method="same_line_spatial",
                                    key_bbox=k_box,
                                    value_bbox=v_box,
                                    page_number=page_number,
                                )
                            )
                            matched_any = True
                            s_idx += 2
                            continue
                    s_idx += 1
                if matched_any:
                    used_line_indices.add(idx)

        # Pass 2: stacked label line directly above a value line.
        if cfg.allow_stacked_pairs:
            for idx in range(len(ordered) - 1):
                if idx in used_line_indices or (idx + 1) in used_line_indices:
                    continue
                upper = ordered[idx]
                lower = ordered[idx + 1]
                if upper.bbox is None or lower.bbox is None:
                    continue
                k_text = upper.text.strip()
                v_text = lower.text.strip()
                if not k_text or not v_text:
                    continue
                is_label, label_score = _looks_like_label(k_text, cfg)
                if not is_label or not k_text.endswith((":", "=")):
                    continue
                vertical_gap = lower.bbox.y0 - upper.bbox.y1
                if vertical_gap < 0 or vertical_gap > upper.bbox.height * cfg.max_vertical_distance_mult:
                    continue
                horiz_aligned = abs(upper.bbox.x0 - lower.bbox.x0) <= max(40.0, upper.bbox.width * 0.5)
                if not horiz_aligned:
                    continue
                clean_key = k_text.rstrip(":=").strip()
                norm_k = normalize_key(clean_key)
                if norm_k:
                    fields.append(
                        FormField(
                            key=clean_key,
                            value=v_text,
                            normalized_key=norm_k,
                            value_type=infer_field_type(v_text),
                            confidence=min(1.0, (((upper.confidence or 0.8) + (lower.confidence or 0.8)) / 2.0) * label_score * 0.9),
                            extraction_method="stacked_vertical",
                            key_bbox=upper.bbox,
                            value_bbox=lower.bbox,
                            page_number=page_number,
                        )
                    )
                    used_line_indices.add(idx)
                    used_line_indices.add(idx + 1)

        if cfg.deduplicate_keys:
            best_by_key: dict[str, FormField] = {}
            for field_item in fields:
                existing = best_by_key.get(field_item.normalized_key)
                if existing is None or field_item.confidence > existing.confidence:
                    best_by_key[field_item.normalized_key] = field_item
            return list(best_by_key.values())

        return fields

    def detect_from_page(self, page: OCRPageResult) -> list[FormField]:
        return self.detect_from_lines(page.all_lines, page_number=page.page_number)
