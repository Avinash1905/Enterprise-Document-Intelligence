"""OCR table grid reconstruction from positioned word tokens."""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import dataclass, field
import io
import re

from edi.ocr.base import BoundingBox, OCRPageResult, OCRToken

_CURRENCY_RE = re.compile(r"^[\$€£¥₹]?\s*-?\d{1,3}(?:,\d{3})*(?:\.\d{2})?$")
_NUMBER_RE = re.compile(r"^-?\d+(?:\.\d+)?%?$")
_DATE_RE = re.compile(r"^(?:\d{4}[-/]\d{2}[-/]\d{2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})$")


@dataclass
class TableOCRConfig:
    """Heuristics governing table detection and grid alignment."""

    min_rows: int = 2
    min_cols: int = 2
    row_vertical_overlap: float = 0.4
    min_col_gap_px: float = 12.0
    gutter_occupancy_ratio: float = 0.2
    header_detection: bool = True


@dataclass
class TableCell:
    """Reconstructed cell within a table grid."""

    row: int
    col: int
    text: str
    bbox: BoundingBox
    confidence: float = 1.0
    col_span: int = 1
    row_span: int = 1
    is_header: bool = False


@dataclass
class ReconstructedTable:
    """Structured table extracted from OCR token geometry."""

    page_number: int
    bbox: BoundingBox
    num_rows: int
    num_cols: int
    cells: list[TableCell] = field(default_factory=list)
    column_boundaries: list[tuple[float, float]] = field(default_factory=list)
    has_header: bool = False
    column_types: list[str] = field(default_factory=list)
    confidence: float = 1.0

    def to_matrix(self) -> list[list[str]]:
        """Render table cells into a dense row-major matrix of strings."""
        matrix = [["" for _ in range(self.num_cols)] for _ in range(self.num_rows)]
        for cell in self.cells:
            if 0 <= cell.row < self.num_rows and 0 <= cell.col < self.num_cols:
                matrix[cell.row][cell.col] = cell.text
        return matrix

    def to_dicts(self) -> list[dict[str, str]]:
        """Convert rows into dicts keyed by header cells when available."""
        matrix = self.to_matrix()
        if not matrix:
            return []
        if self.has_header and len(matrix) >= 2:
            headers = [h.strip() or f"col_{i}" for i, h in enumerate(matrix[0])]
            data_rows = matrix[1:]
        else:
            headers = [f"col_{i}" for i in range(self.num_cols)]
            data_rows = matrix
        return [dict(zip(headers, row)) for row in data_rows]

    def to_csv(self) -> str:
        """Serialize the table matrix as CSV text."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        for row in self.to_matrix():
            writer.writerow(row)
        return buf.getvalue()

    def to_markdown(self) -> str:
        """Serialize the table as a GitHub-Flavored Markdown table."""
        matrix = self.to_matrix()
        if not matrix:
            return ""
        header = matrix[0]
        sep = ["---" for _ in header]
        lines = [
            "| " + " | ".join(c.replace("|", "\\|") for c in header) + " |",
            "| " + " | ".join(sep) + " |",
        ]
        for row in matrix[1:]:
            lines.append("| " + " | ".join(c.replace("|", "\\|") for c in row) + " |")
        return "\n".join(lines)


def _infer_value_type(value: str) -> str:
    text = value.strip()
    if not text:
        return "empty"
    if _DATE_RE.match(text):
        return "date"
    if _CURRENCY_RE.match(text):
        return "currency"
    if _NUMBER_RE.match(text):
        return "number"
    return "text"


def _infer_column_types(matrix: Sequence[Sequence[str]], has_header: bool) -> list[str]:
    if not matrix:
        return []
    num_cols = len(matrix[0])
    start_row = 1 if has_header and len(matrix) > 1 else 0
    col_types: list[str] = []
    for c in range(num_cols):
        counts: dict[str, int] = {}
        for r in range(start_row, len(matrix)):
            kind = _infer_value_type(matrix[r][c])
            if kind == "empty":
                continue
            counts[kind] = counts.get(kind, 0) + 1
        if not counts:
            col_types.append("empty")
        else:
            col_types.append(max(counts.items(), key=lambda kv: kv[1])[0])
    return col_types


def _cluster_rows(tokens: Sequence[OCRToken], overlap_threshold: float) -> list[list[OCRToken]]:
    sorted_tokens = sorted(tokens, key=lambda t: (t.bbox.center[1], t.bbox.x0))
    rows: list[list[OCRToken]] = []
    row_boxes: list[BoundingBox] = []

    for token in sorted_tokens:
        placed = False
        for i, rbox in enumerate(row_boxes):
            if rbox.vertical_overlap_ratio(token.bbox) >= overlap_threshold:
                rows[i].append(token)
                row_boxes[i] = BoundingBox.union((rbox, token.bbox))
                placed = True
                break
        if not placed:
            rows.append([token])
            row_boxes.append(token.bbox)

    for row in rows:
        row.sort(key=lambda t: t.bbox.x0)
    return rows


def _group_row_segments(row: Sequence[OCRToken], min_gap: float) -> list[list[OCRToken]]:
    """Split a row of tokens into visual cell phrases separated by horizontal gaps."""
    if not row:
        return []
    segments: list[list[OCRToken]] = [[row[0]]]
    for tok in row[1:]:
        prev = segments[-1][-1]
        if tok.bbox.x0 - prev.bbox.x1 >= min_gap:
            segments.append([tok])
        else:
            segments[-1].append(tok)
    return segments


def _detect_column_boundaries(
    rows: Sequence[Sequence[OCRToken]],
    min_gap: float,
    occupancy_ratio: float,
) -> list[tuple[float, float]]:
    """Detect column x-intervals from vertical projection occupancy across rows."""
    all_tokens = [t for r in rows for t in r]
    if not all_tokens:
        return []

    min_x = int(min(t.bbox.x0 for t in all_tokens))
    max_x = int(max(t.bbox.x1 for t in all_tokens)) + 1
    span = max(1, max_x - min_x)

    # Sample at 1-pixel buckets (downscaled if table is very wide).
    scale = 1.0 if span <= 2400 else 2400.0 / span
    bins = max(1, int(span * scale) + 1)
    occupancy = [0] * bins

    for row in rows:
        row_bins = [False] * bins
        for seg in _group_row_segments(row, min_gap):
            seg_box = BoundingBox.union(t.bbox for t in seg)
            b0 = max(0, min(bins - 1, int((seg_box.x0 - min_x) * scale)))
            b1 = max(b0, min(bins - 1, int((seg_box.x1 - min_x) * scale)))
            for b in range(b0, b1 + 1):
                row_bins[b] = True
        for b, hit in enumerate(row_bins):
            if hit:
                occupancy[b] += 1

    threshold = max(1, int(len(rows) * occupancy_ratio))
    in_col = [occ >= threshold for occ in occupancy]

    boundaries: list[tuple[float, float]] = []
    start: int | None = None
    for idx, active in enumerate(in_col):
        if active and start is None:
            start = idx
        elif not active and start is not None:
            boundaries.append((min_x + start / scale, min_x + idx / scale))
            start = None
    if start is not None:
        boundaries.append((min_x + start / scale, min_x + len(in_col) / scale))

    # Merge columns separated by tiny gaps below min_gap.
    if not boundaries:
        return [(float(min_x), float(max_x))]
    merged: list[tuple[float, float]] = [boundaries[0]]
    for x0, x1 in boundaries[1:]:
        px0, px1 = merged[-1]
        if x0 - px1 < min_gap * 0.75:
            merged[-1] = (px0, x1)
        else:
            merged.append((x0, x1))
    return merged


def _assign_column_span(
    seg_box: BoundingBox,
    boundaries: Sequence[tuple[float, float]],
) -> tuple[int, int]:
    """Return ``(start_col, col_span)`` for a visual cell segment."""
    overlaps: list[int] = []
    for idx, (cx0, cx1) in enumerate(boundaries):
        if min(seg_box.x1, cx1) > max(seg_box.x0, cx0):
            overlaps.append(idx)
    if overlaps:
        return overlaps[0], len(overlaps)
    # Fallback to nearest column center.
    center_x = seg_box.center[0]
    nearest = min(
        range(len(boundaries)),
        key=lambda i: abs((boundaries[i][0] + boundaries[i][1]) / 2.0 - center_x),
    )
    return nearest, 1


def _detect_header_row(matrix: Sequence[Sequence[str]]) -> bool:
    if len(matrix) < 2:
        return False
    first_row = matrix[0]
    data_rows = matrix[1:]
    first_non_numeric = sum(
        1 for v in first_row if v.strip() and _infer_value_type(v) == "text"
    )
    data_numeric = sum(
        1 for r in data_rows for v in r if _infer_value_type(v) in {"number", "currency", "date"}
    )
    first_filled = sum(1 for v in first_row if v.strip())
    if first_filled == 0:
        return False
    return (first_non_numeric / first_filled) >= 0.7 and data_numeric > 0


class TableReconstructor:
    """Reconstruct structured table grids from positioned OCR tokens."""

    def __init__(self, config: TableOCRConfig | None = None) -> None:
        self.config = config or TableOCRConfig()

    def reconstruct_from_tokens(
        self,
        tokens: Sequence[OCRToken],
        *,
        page_number: int = 1,
    ) -> ReconstructedTable | None:
        """Attempt to reconstruct a table grid from a collection of OCR tokens."""
        cfg = self.config
        if not tokens:
            return None
        rows = _cluster_rows(tokens, cfg.row_vertical_overlap)
        if len(rows) < cfg.min_rows:
            return None

        boundaries = _detect_column_boundaries(rows, cfg.min_col_gap_px, cfg.gutter_occupancy_ratio)
        if len(boundaries) < cfg.min_cols:
            return None

        # Verify at least two rows populate multiple columns.
        multi_col_rows = 0
        grid_cells: dict[tuple[int, int], list[OCRToken]] = {}
        spans: dict[tuple[int, int], int] = {}

        for r_idx, row in enumerate(rows):
            seen_cols: set[int] = set()
            for seg in _group_row_segments(row, cfg.min_col_gap_px):
                seg_box = BoundingBox.union(t.bbox for t in seg)
                col_idx, col_span = _assign_column_span(seg_box, boundaries)
                key = (r_idx, col_idx)
                grid_cells.setdefault(key, []).extend(seg)
                spans[key] = max(spans.get(key, 1), col_span)
                seen_cols.add(col_idx)
            if len(seen_cols) >= cfg.min_cols:
                multi_col_rows += 1

        if multi_col_rows < min(cfg.min_rows, 2):
            return None

        cells: list[TableCell] = []
        confs: list[float] = []
        for (r_idx, c_idx), cell_tokens in sorted(grid_cells.items()):
            ordered = sorted(cell_tokens, key=lambda t: (t.bbox.y0, t.bbox.x0))
            text = " ".join(t.text for t in ordered if t.text).strip()
            bbox = BoundingBox.union(t.bbox for t in ordered)
            conf = sum(t.confidence for t in ordered) / len(ordered)
            confs.append(conf)
            cells.append(
                TableCell(
                    row=r_idx,
                    col=c_idx,
                    text=text,
                    bbox=bbox,
                    confidence=conf,
                    col_span=spans.get((r_idx, c_idx), 1),
                )
            )

        table_bbox = BoundingBox.union(c.bbox for c in cells)
        table = ReconstructedTable(
            page_number=page_number,
            bbox=table_bbox,
            num_rows=len(rows),
            num_cols=len(boundaries),
            cells=cells,
            column_boundaries=boundaries,
            confidence=sum(confs) / len(confs) if confs else 0.0,
        )
        matrix = table.to_matrix()
        has_header = cfg.header_detection and _detect_header_row(matrix)
        table.has_header = has_header
        if has_header:
            for cell in table.cells:
                if cell.row == 0:
                    cell.is_header = True
        table.column_types = _infer_column_types(matrix, has_header)
        return table

    def extract_from_page(self, page: OCRPageResult) -> list[ReconstructedTable]:
        """Extract candidate tables from each multi-line block or the full page."""
        tables: list[ReconstructedTable] = []
        for block in page.blocks:
            if len(block.lines) >= self.config.min_rows:
                candidate = self.reconstruct_from_tokens(block.tokens, page_number=page.page_number)
                if candidate is not None:
                    tables.append(candidate)
        if not tables:
            fallback = self.reconstruct_from_tokens(page.all_tokens, page_number=page.page_number)
            if fallback is not None:
                tables.append(fallback)
        return tables
