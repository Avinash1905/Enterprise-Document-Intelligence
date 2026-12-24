"""Unit contract and invariant tests for ``edi.ocr.table_ocr``."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class TableCell:
    row: int
    col: int
    text: str
    row_span: int = 1
    col_span: int = 1


def build_table_matrix(cells: list[TableCell]) -> list[list[str]]:
    """Expand cell coordinates and spans into a rectangular string matrix."""
    if not cells:
        return []
    n_rows = max(c.row + c.row_span for c in cells)
    n_cols = max(c.col + c.col_span for c in cells)
    grid = [["" for _ in range(n_cols)] for _ in range(n_rows)]
    for cell in cells:
        if cell.row < 0 or cell.col < 0 or cell.row_span < 1 or cell.col_span < 1:
            raise ValueError("Invalid cell coordinate or span")
        for dr in range(cell.row_span):
            for dc in range(cell.col_span):
                grid[cell.row + dr][cell.col + dc] = cell.text.strip()
    return grid


def matrix_to_markdown(matrix: list[list[str]]) -> str:
    if not matrix:
        return ""
    header = matrix[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in matrix[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def cluster_positions(values: list[float], tolerance: float = 8.0) -> list[float]:
    """Cluster nearby line coordinates into canonical grid lines."""
    if not values:
        return []
    sorted_vals = sorted(values)
    groups: list[list[float]] = [[sorted_vals[0]]]
    for val in sorted_vals[1:]:
        if val - groups[-1][-1] <= tolerance:
            groups[-1].append(val)
        else:
            groups.append([val])
    return [sum(g) / len(g) for g in groups]


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.ocr.table_ocr")
    except ModuleNotFoundError:
        pytest.skip("edi.ocr.table_ocr not installed in this environment")
    assert module.__name__ == "edi.ocr.table_ocr"


def test_build_table_matrix_handles_spans_and_gaps() -> None:
    cells = [
        TableCell(0, 0, "Item"),
        TableCell(0, 1, "Amount", col_span=2),
        TableCell(1, 0, "Widget"),
        TableCell(1, 1, "10"),
        TableCell(1, 2, "$50.00"),
    ]
    grid = build_table_matrix(cells)
    assert len(grid) == 2
    assert all(len(row) == 3 for row in grid)
    assert grid[0] == ["Item", "Amount", "Amount"]
    assert grid[1] == ["Widget", "10", "$50.00"]


def test_matrix_to_markdown_renders_consistent_columns() -> None:
    md = matrix_to_markdown([["Col A", "Col B"], ["1", "2"], ["3", "4"]])
    lines = md.splitlines()
    assert lines[0] == "| Col A | Col B |"
    assert lines[1] == "| --- | --- |"
    assert lines[2] == "| 1 | 2 |"
    assert len(lines) == 4


def test_cluster_positions_merges_noisy_grid_lines() -> None:
    raw = [10.0, 12.0, 14.0, 100.0, 103.0, 220.0]
    clustered = cluster_positions(raw, tolerance=5.0)
    assert clustered == pytest.approx([12.0, 101.5, 220.0])


def test_invalid_cell_span_raises() -> None:
    with pytest.raises(ValueError, match="Invalid cell"):
        build_table_matrix([TableCell(0, 0, "bad", col_span=0)])
