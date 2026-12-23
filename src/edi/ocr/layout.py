"""Layout segmentation, block classification, and reading-order detection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import re
import statistics

from edi.ocr.base import (
    BlockType,
    BoundingBox,
    OCRBlock,
    OCRLine,
    OCRPageResult,
    OCRToken,
)

_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*•◦▪‣]|\d+[.)]|[a-zA-Z][.)])\s+")
_CAPTION_RE = re.compile(r"^(?:fig(?:ure)?|table|exhibit|chart|diagram)\s*\d+[:.\-\s]", re.IGNORECASE)
_PAGE_NUM_RE = re.compile(r"^(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?$", re.IGNORECASE)
_CODE_CUE_RE = re.compile(r"[{};]|=>|def\s+\w+\(|class\s+\w+|import\s+\w+|SELECT\s+.+\s+FROM", re.IGNORECASE)


@dataclass
class LayoutConfig:
    """Thresholds controlling layout segmentation and block classification."""

    header_zone_ratio: float = 0.08
    footer_zone_ratio: float = 0.08
    column_gap_ratio: float = 0.035
    min_column_gap_px: float = 18.0
    paragraph_gap_multiplier: float = 1.65
    heading_height_multiplier: float = 1.28
    title_height_multiplier: float = 1.6
    line_vertical_overlap: float = 0.45
    max_xy_depth: int = 4


@dataclass
class ColumnBand:
    """Horizontal band representing a detected page column."""

    index: int
    x0: float
    x1: float
    lines: list[OCRLine] = field(default_factory=list)


def group_tokens_into_lines(
    tokens: Sequence[OCRToken],
    *,
    vertical_overlap: float = 0.45,
) -> list[OCRLine]:
    """Cluster raw OCR tokens into reading lines ordered left-to-right."""
    if not tokens:
        return []
    sorted_tokens = sorted(tokens, key=lambda t: (t.bbox.center[1], t.bbox.x0))
    rows: list[list[OCRToken]] = []
    row_boxes: list[BoundingBox] = []

    for token in sorted_tokens:
        placed = False
        for idx, rbox in enumerate(row_boxes):
            if rbox.vertical_overlap_ratio(token.bbox) >= vertical_overlap:
                rows[idx].append(token)
                row_boxes[idx] = BoundingBox.union((rbox, token.bbox))
                placed = True
                break
        if not placed:
            rows.append([token])
            row_boxes.append(token.bbox)

    lines: list[OCRLine] = []
    for row in rows:
        ordered = sorted(row, key=lambda t: t.bbox.x0)
        lines.append(OCRLine(tokens=ordered))
    return sorted(lines, key=lambda ln: (ln.bbox.y0 if ln.bbox else 0.0, ln.bbox.x0 if ln.bbox else 0.0))


def _find_vertical_gutters(
    lines: Sequence[OCRLine],
    page_width: float,
    min_gap: float,
) -> list[tuple[float, float]]:
    """Find empty horizontal x-intervals spanning all provided lines."""
    intervals: list[tuple[float, float]] = []
    for line in lines:
        if line.bbox is not None and line.bbox.width > 0:
            intervals.append((line.bbox.x0, line.bbox.x1))
    if not intervals:
        return []

    intervals.sort()
    merged: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
    for x0, x1 in intervals[1:]:
        if x0 <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], x1)
        else:
            merged.append([x0, x1])

    gutters: list[tuple[float, float]] = []
    for i in range(len(merged) - 1):
        gap_start = merged[i][1]
        gap_end = merged[i + 1][0]
        if gap_end - gap_start >= min_gap:
            # Ignore narrow margin artifacts near page edges.
            if gap_start > page_width * 0.12 and gap_end < page_width * 0.88:
                gutters.append((gap_start, gap_end))
    return gutters


def detect_columns(
    lines: Sequence[OCRLine],
    page_width: float,
    *,
    column_gap_ratio: float = 0.035,
    min_column_gap_px: float = 18.0,
) -> list[ColumnBand]:
    """Detect vertical column bands using horizontal interval projection."""
    if not lines:
        return []
    min_gap = max(min_column_gap_px, page_width * column_gap_ratio)

    # Filter out full-width spanning lines (e.g. centered titles) during gutter detection.
    non_spanning = [
        ln for ln in lines
        if ln.bbox is not None and ln.bbox.width < page_width * 0.72
    ]
    gutters = _find_vertical_gutters(non_spanning or lines, page_width, min_gap)
    if not gutters:
        x0 = min(ln.bbox.x0 for ln in lines if ln.bbox is not None)
        x1 = max(ln.bbox.x1 for ln in lines if ln.bbox is not None)
        return [ColumnBand(index=0, x0=x0, x1=x1, lines=list(lines))]

    cuts = [0.0] + [(g0 + g1) / 2.0 for g0, g1 in gutters] + [page_width]
    bands = [ColumnBand(index=i, x0=cuts[i], x1=cuts[i + 1]) for i in range(len(cuts) - 1)]

    for line in lines:
        if line.bbox is None:
            continue
        if line.bbox.width >= page_width * 0.72:
            # Spanning lines attach to the leading column band.
            bands[0].lines.append(line)
            continue
        cx = line.bbox.center[0]
        assigned = bands[-1]
        for band in bands:
            if band.x0 <= cx <= band.x1:
                assigned = band
                break
        assigned.lines.append(line)

    return [b for b in bands if b.lines]


def _estimate_body_line_height(lines: Sequence[OCRLine]) -> float:
    heights = [ln.bbox.height for ln in lines if ln.bbox is not None and ln.bbox.height > 0]
    if not heights:
        return 12.0
    return float(statistics.median(heights))


def _estimate_line_spacing(lines: Sequence[OCRLine], body_height: float) -> float:
    ordered = sorted(lines, key=lambda ln: ln.bbox.y0 if ln.bbox else 0.0)
    gaps: list[float] = []
    for prev, curr in zip(ordered, ordered[1:]):
        if prev.bbox is None or curr.bbox is None:
            continue
        gap = curr.bbox.y0 - prev.bbox.y1
        if 0.0 <= gap <= body_height * 3.0:
            gaps.append(gap)
    if not gaps:
        return body_height * 0.45
    return float(statistics.median(gaps))


def segment_column_into_blocks(
    lines: Sequence[OCRLine],
    body_height: float,
    config: LayoutConfig,
) -> list[list[OCRLine]]:
    """Group ordered lines within a column into paragraph-like line clusters."""
    if not lines:
        return []
    ordered = sorted(lines, key=lambda ln: ln.bbox.y0 if ln.bbox else 0.0)
    typical_gap = _estimate_line_spacing(ordered, body_height)
    split_threshold = max(body_height * 0.65, typical_gap * config.paragraph_gap_multiplier)

    clusters: list[list[OCRLine]] = [[ordered[0]]]
    for curr in ordered[1:]:
        prev = clusters[-1][-1]
        if prev.bbox is None or curr.bbox is None:
            clusters[-1].append(curr)
            continue
        gap = curr.bbox.y0 - prev.bbox.y1
        height_jump = curr.bbox.height > prev.bbox.height * 1.25 or prev.bbox.height > curr.bbox.height * 1.25
        is_list_start = bool(_LIST_ITEM_RE.match(curr.text)) and not bool(_LIST_ITEM_RE.match(prev.text))
        if gap > split_threshold or height_jump or is_list_start:
            clusters.append([curr])
        else:
            clusters[-1].append(curr)
    return clusters


def classify_block(
    lines: Sequence[OCRLine],
    *,
    page_height: float,
    body_height: float,
    config: LayoutConfig,
) -> BlockType:
    """Assign a semantic :class:`BlockType` to a clustered group of lines."""
    if not lines:
        return BlockType.UNKNOWN

    bbox = BoundingBox.union(ln.bbox for ln in lines if ln.bbox is not None)
    text = "\n".join(ln.text for ln in lines if ln.text).strip()
    if not text:
        return BlockType.UNKNOWN

    if page_height > 0:
        if bbox.y1 <= page_height * config.header_zone_ratio and len(lines) <= 2:
            return BlockType.HEADER
        if bbox.y0 >= page_height * (1.0 - config.footer_zone_ratio) and len(lines) <= 2:
            return BlockType.FOOTER
        if _PAGE_NUM_RE.match(text) and (
            bbox.y0 >= page_height * 0.85 or bbox.y1 <= page_height * 0.15
        ):
            return BlockType.FOOTER

    if _CAPTION_RE.match(text):
        return BlockType.CAPTION

    list_matches = sum(1 for ln in lines if _LIST_ITEM_RE.match(ln.text))
    if list_matches >= max(1, len(lines) // 2 + (len(lines) % 2)):
        return BlockType.LIST

    avg_height = statistics.mean(
        ln.bbox.height for ln in lines if ln.bbox is not None and ln.bbox.height > 0
    ) if any(ln.bbox is not None and ln.bbox.height > 0 for ln in lines) else body_height

    if len(lines) <= 2 and len(text) <= 120:
        if avg_height >= body_height * config.title_height_multiplier:
            return BlockType.TITLE
        if avg_height >= body_height * config.heading_height_multiplier:
            return BlockType.HEADING

    code_hits = sum(1 for ln in lines if _CODE_CUE_RE.search(ln.text))
    if code_hits >= max(2, int(len(lines) * 0.6)):
        return BlockType.CODE

    return BlockType.TEXT


def order_blocks(blocks: Sequence[OCRBlock], page_width: float) -> list[OCRBlock]:
    """Sort blocks into human reading order: headers, spanning titles, columns, footers."""
    headers: list[OCRBlock] = []
    footers: list[OCRBlock] = []
    spanning: list[OCRBlock] = []
    body: list[OCRBlock] = []

    for block in blocks:
        if block.block_type == BlockType.HEADER:
            headers.append(block)
        elif block.block_type == BlockType.FOOTER:
            footers.append(block)
        elif block.bbox is not None and page_width > 0 and block.bbox.width >= page_width * 0.72:
            spanning.append(block)
        else:
            body.append(block)

    def _top_left(b: OCRBlock) -> tuple[float, float]:
        if b.bbox is None:
            return (0.0, 0.0)
        return (b.bbox.y0, b.bbox.x0)

    headers.sort(key=_top_left)
    spanning.sort(key=_top_left)
    footers.sort(key=_top_left)

    # Order body blocks by column band then vertical position.
    body.sort(key=lambda b: (b.metadata.get("column_index", 0), b.bbox.y0 if b.bbox else 0.0))

    # Interleave spanning titles that appear above body blocks before the columns.
    top_spanning = [
        b for b in spanning
        if not body or (b.bbox is not None and b.bbox.y1 <= min(x.bbox.y0 for x in body if x.bbox is not None))
    ]
    remaining_spanning = [b for b in spanning if b not in top_spanning]

    ordered = headers + top_spanning + body + remaining_spanning + footers
    for idx, block in enumerate(ordered):
        block.reading_order = idx
    return ordered


class LayoutAnalyzer:
    """Segment OCR pages into typed, reading-ordered layout blocks."""

    def __init__(self, config: LayoutConfig | None = None) -> None:
        self.config = config or LayoutConfig()

    def analyze_tokens(
        self,
        tokens: Sequence[OCRToken],
        *,
        page_number: int = 1,
        width: float = 0.0,
        height: float = 0.0,
        engine_name: str = "layout_analyzer",
        language: str = "eng",
    ) -> OCRPageResult:
        """Build a segmented, reading-ordered :class:`OCRPageResult` from flat tokens."""
        lines = group_tokens_into_lines(tokens, vertical_overlap=self.config.line_vertical_overlap)
        if not lines:
            return OCRPageResult(page_number=page_number, width=width, height=height, engine_name=engine_name, language=language)

        union = BoundingBox.union(ln.bbox for ln in lines if ln.bbox is not None)
        page_w = width if width > 0 else union.x1
        page_h = height if height > 0 else union.y1
        body_height = _estimate_body_line_height(lines)

        columns = detect_columns(
            lines,
            page_w,
            column_gap_ratio=self.config.column_gap_ratio,
            min_column_gap_px=self.config.min_column_gap_px,
        )

        blocks: list[OCRBlock] = []
        for col in columns:
            clusters = segment_column_into_blocks(col.lines, body_height, self.config)
            for cluster in clusters:
                b_type = classify_block(
                    cluster,
                    page_height=page_h,
                    body_height=body_height,
                    config=self.config,
                )
                blocks.append(
                    OCRBlock(
                        lines=cluster,
                        block_type=b_type,
                        language=language,
                        metadata={"column_index": col.index},
                    )
                )

        ordered = order_blocks(blocks, page_w)
        return OCRPageResult(
            page_number=page_number,
            width=page_w,
            height=page_h,
            blocks=ordered,
            engine_name=engine_name,
            language=language,
            metadata={"column_count": len(columns), "body_line_height": body_height},
        )

    def analyze_page(self, page: OCRPageResult) -> OCRPageResult:
        """Re-segment and order an existing :class:`OCRPageResult`."""
        result = self.analyze_tokens(
            page.all_tokens,
            page_number=page.page_number,
            width=page.width,
            height=page.height,
            engine_name=page.engine_name,
            language=page.language,
        )
        result.dpi = page.dpi
        result.rotation = page.rotation
        result.metadata = {**page.metadata, **result.metadata}
        return result
