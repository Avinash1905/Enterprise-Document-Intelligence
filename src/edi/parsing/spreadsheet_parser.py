"""Pure-stdlib XLSX, CSV, and TSV parser with per-column schema inference."""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import dataclass, field
import io
import re
import xml.etree.ElementTree as ET
import zipfile

from edi.parsing.base import (
    BaseDocumentParser,
    DocumentMetadata,
    DocumentNode,
    DocumentParsingError,
    NodeType,
    ParsedDocument,
    TableData,
)

_S_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_CELL_REF_RE = re.compile(r"^([A-Za-z]+)(\d+)$")
_INT_RE = re.compile(r"^-?\d+$")
_FLOAT_RE = re.compile(r"^-?\d{1,3}(?:,\d{3})*\.\d+$|^-?\d+\.\d+$")
_CURRENCY_RE = re.compile(r"^[\$€£¥₹]\s*-?\d{1,3}(?:,\d{3})*(?:\.\d+)?$")
_DATE_RE = re.compile(r"^(?:\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?|\d{1,2}/\d{1,2}/\d{2,4})$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_BOOL_VALS = frozenset({"true", "false", "yes", "no"})


def _s(tag: str) -> str:
    return f"{{{_S_NS}}}{tag}"


def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters.upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


@dataclass
class ColumnSchema:
    """Inferred schema summary for a single spreadsheet column."""

    name: str
    inferred_type: str
    null_ratio: float
    unique_count: int
    sample_values: list[str] = field(default_factory=list)
    min_value: float | None = None
    max_value: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "inferred_type": self.inferred_type,
            "null_ratio": round(self.null_ratio, 4),
            "unique_count": self.unique_count,
            "sample_values": list(self.sample_values),
            "min_value": self.min_value,
            "max_value": self.max_value,
        }


def _classify_scalar(value: str) -> str:
    v = value.strip()
    if not v or v.lower() in {"null", "none", "n/a", "na", "-"}:
        return "null"
    if v.lower() in _BOOL_VALS:
        return "boolean"
    if _EMAIL_RE.match(v):
        return "email"
    if _DATE_RE.match(v):
        return "date"
    if _CURRENCY_RE.match(v):
        return "currency"
    if _INT_RE.match(v):
        return "integer"
    if _FLOAT_RE.match(v):
        return "float"
    return "string"


def _to_float_if_numeric(value: str) -> float | None:
    cleaned = value.strip().replace(",", "").lstrip("$€£¥₹").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def infer_table_schema(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[ColumnSchema]:
    """Infer data type, nullability, cardinality, and numeric bounds per column."""
    if not headers:
        return []
    total_rows = len(rows)
    schemas: list[ColumnSchema] = []

    for c_idx, name in enumerate(headers):
        values = [row[c_idx].strip() if c_idx < len(row) else "" for row in rows]
        type_counts: dict[str, int] = {}
        nulls = 0
        non_null_vals: list[str] = []
        numeric_vals: list[float] = []

        for val in values:
            kind = _classify_scalar(val)
            if kind == "null":
                nulls += 1
                continue
            type_counts[kind] = type_counts.get(kind, 0) + 1
            non_null_vals.append(val)
            if kind in {"integer", "float", "currency"}:
                num = _to_float_if_numeric(val)
                if num is not None:
                    numeric_vals.append(num)

        if not type_counts:
            inferred = "empty"
        elif len(type_counts) == 1:
            inferred = next(iter(type_counts))
        elif set(type_counts.keys()) == {"integer", "float"}:
            inferred = "float"
        else:
            top_type, top_count = max(type_counts.items(), key=lambda kv: kv[1])
            inferred = top_type if top_count / max(1, len(non_null_vals)) >= 0.75 else "mixed"

        unique = list(dict.fromkeys(non_null_vals))
        schemas.append(
            ColumnSchema(
                name=name,
                inferred_type=inferred,
                null_ratio=nulls / total_rows if total_rows else 1.0,
                unique_count=len(unique),
                sample_values=unique[:5],
                min_value=min(numeric_vals) if numeric_vals else None,
                max_value=max(numeric_vals) if numeric_vals else None,
            )
        )
    return schemas


def _parse_csv_bytes(data: bytes, source_name: str | None, mime_type: str) -> ParsedDocument:
    text = data.decode("utf-8-sig", errors="replace")
    sample = text[:4096]
    delimiter = "\t" if mime_type == "text/tab-separated-values" else ","
    if mime_type != "text/tab-separated-values":
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            delimiter = dialect.delimiter
        except csv.Error:
            delimiter = ","

    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    raw_rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not raw_rows:
        return ParsedDocument(
            metadata=DocumentMetadata(mime_type=mime_type, source_name=source_name, page_count=1),
            nodes=[],
            parser_name="spreadsheet_csv",
        )

    headers = [h.strip() or f"col_{i}" for i, h in enumerate(raw_rows[0])]
    data_rows = raw_rows[1:]
    schemas = infer_table_schema(headers, data_rows)
    table = TableData(
        headers=headers,
        rows=data_rows,
        name=source_name or "sheet_1",
        column_types={s.name: s.inferred_type for s in schemas},
    )
    sheet_node = DocumentNode(
        node_type=NodeType.SHEET,
        attributes={"name": table.name, "row_count": len(data_rows), "schema": [s.to_dict() for s in schemas]},
        children=[DocumentNode(node_type=NodeType.TABLE, table=table)],
    )
    return ParsedDocument(
        metadata=DocumentMetadata(mime_type=mime_type, source_name=source_name, page_count=1),
        nodes=[sheet_node],
        parser_name="spreadsheet_csv",
    )


def _read_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    strings: list[str] = []
    for si in root.findall(_s("si")):
        parts = [t.text or "" for t in si.iter(_s("t"))]
        strings.append("".join(parts))
    return strings


def _read_sheet_targets(zf: zipfile.ZipFile) -> list[tuple[str, str]]:
    """Return list of ``(sheet_name, archive_path)`` pairs."""
    if "xl/workbook.xml" not in zf.namelist():
        sheet_files = sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
        return [(f"Sheet{i}", path) for i, path in enumerate(sheet_files, start=1)]

    rel_map: dict[str, str] = {}
    rels_path = "xl/_rels/workbook.xml.rels"
    if rels_path in zf.namelist():
        rels_root = ET.fromstring(zf.read(rels_path))
        for rel in rels_root:
            r_id = rel.attrib.get("Id")
            target = rel.attrib.get("Target", "")
            if r_id and target:
                clean = target.lstrip("/")
                if not clean.startswith("xl/"):
                    clean = f"xl/{clean}"
                rel_map[r_id] = clean

    wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
    sheets: list[tuple[str, str]] = []
    for idx, sheet in enumerate(wb_root.iter(_s("sheet")), start=1):
        name = sheet.attrib.get("name", f"Sheet{idx}")
        r_id = sheet.attrib.get(f"{{{_R_NS}}}id", "")
        target = rel_map.get(r_id, f"xl/worksheets/sheet{idx}.xml")
        if target in zf.namelist():
            sheets.append((name, target))
    return sheets


def _parse_sheet_xml(xml_bytes: bytes, shared_strings: Sequence[str]) -> list[list[str]]:
    root = ET.fromstring(xml_bytes)
    grid: dict[int, dict[int, str]] = {}
    max_col = -1

    for r_idx_fallback, row_el in enumerate(root.iter(_s("row"))):
        row_num = int(row_el.attrib.get("r", r_idx_fallback + 1)) - 1
        row_map = grid.setdefault(row_num, {})
        for c_idx_fallback, cell_el in enumerate(row_el.findall(_s("c"))):
            ref = cell_el.attrib.get("r", "")
            match = _CELL_REF_RE.match(ref)
            col_num = _col_letters_to_index(match.group(1)) if match else c_idx_fallback
            cell_type = cell_el.attrib.get("t", "")

            val_text = ""
            if cell_type == "inlineStr":
                val_text = "".join(t.text or "" for t in cell_el.iter(_s("t")))
            else:
                v_el = cell_el.find(_s("v"))
                if v_el is not None and v_el.text is not None:
                    raw = v_el.text
                    if cell_type == "s":
                        try:
                            val_text = shared_strings[int(raw)]
                        except (ValueError, IndexError):
                            val_text = raw
                    elif cell_type == "b":
                        val_text = "true" if raw == "1" else "false"
                    else:
                        val_text = raw
            row_map[col_num] = val_text
            if col_num > max_col:
                max_col = col_num

    if not grid or max_col < 0:
        return []

    rows: list[list[str]] = []
    for r_num in sorted(grid.keys()):
        row_map = grid[r_num]
        rows.append([row_map.get(c, "") for c in range(max_col + 1)])
    return rows


def _parse_xlsx_bytes(data: bytes, source_name: str | None, mime_type: str) -> ParsedDocument:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise DocumentParsingError(f"Invalid XLSX zip archive: {exc}") from exc

    nodes: list[DocumentNode] = []
    with zf:
        shared = _read_shared_strings(zf)
        targets = _read_sheet_targets(zf)
        if not targets:
            raise DocumentParsingError("XLSX archive contains no worksheet XML files")

        for sheet_name, path in targets:
            rows = _parse_sheet_xml(zf.read(path), shared)
            if not rows:
                continue
            headers = [h.strip() or f"col_{i}" for i, h in enumerate(rows[0])]
            data_rows = rows[1:]
            schemas = infer_table_schema(headers, data_rows)
            table = TableData(
                headers=headers,
                rows=data_rows,
                name=sheet_name,
                column_types={s.name: s.inferred_type for s in schemas},
            )
            nodes.append(
                DocumentNode(
                    node_type=NodeType.SHEET,
                    attributes={"name": sheet_name, "row_count": len(data_rows), "schema": [s.to_dict() for s in schemas]},
                    children=[DocumentNode(node_type=NodeType.TABLE, table=table)],
                )
            )

    return ParsedDocument(
        metadata=DocumentMetadata(mime_type=mime_type, source_name=source_name, page_count=len(nodes)),
        nodes=nodes,
        parser_name="spreadsheet_xlsx",
    )


class SpreadsheetParser(BaseDocumentParser):
    """Parse XLSX, CSV, and TSV files into sheet/table AST nodes with inferred schemas."""

    parser_name = "spreadsheet"
    mime_types = (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "text/csv",
        "text/tab-separated-values",
    )
    extensions = (".xlsx", ".csv", ".tsv")

    def _parse_impl(
        self,
        data: bytes,
        *,
        source_name: str | None,
        mime_type: str,
    ) -> ParsedDocument:
        if data.startswith(b"PK\x03\x04") or mime_type.endswith("spreadsheetml.sheet"):
            return _parse_xlsx_bytes(data, source_name, mime_type)
        return _parse_csv_bytes(data, source_name, mime_type)
