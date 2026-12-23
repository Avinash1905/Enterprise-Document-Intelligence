"""Pure-stdlib DOCX parser preserving headings, lists, tables, and metadata."""

from __future__ import annotations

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

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_DC_NS = "http://purl.org/dc/elements/1.1/"
_CP_NS = "http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
_DCTERMS_NS = "http://purl.org/dc/terms/"

_HEADING_STYLE_RE = re.compile(r"^heading\s*(\d)$", re.IGNORECASE)


def _w(tag: str) -> str:
    return f"{{{_W_NS}}}{tag}"


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _extract_paragraph_text(p_el: ET.Element) -> str:
    parts: list[str] = []
    for el in p_el.iter():
        name = _local(el.tag)
        if name == "t" and el.text:
            parts.append(el.text)
        elif name == "tab":
            parts.append("\t")
        elif name == "br":
            parts.append("\n")
    return "".join(parts).strip()


def _detect_style(p_el: ET.Element) -> tuple[str, int | None, int | None]:
    """Return ``(style_name, heading_level, list_level)`` for a paragraph element."""
    p_pr = p_el.find(_w("pPr"))
    if p_pr is None:
        return "", None, None

    style_name = ""
    heading_level: int | None = None
    p_style = p_pr.find(_w("pStyle"))
    if p_style is not None:
        style_name = p_style.attrib.get(_w("val"), "")
        if style_name.lower() == "title":
            heading_level = 1
        elif style_name.lower() == "subtitle":
            heading_level = 2
        else:
            match = _HEADING_STYLE_RE.match(style_name)
            if match:
                heading_level = int(match.group(1))

    list_level: int | None = None
    num_pr = p_pr.find(_w("numPr"))
    if num_pr is not None:
        ilvl = num_pr.find(_w("ilvl"))
        list_level = int(ilvl.attrib.get(_w("val"), "0")) if ilvl is not None else 0

    return style_name, heading_level, list_level


def _parse_table(tbl_el: ET.Element) -> TableData:
    rows: list[list[str]] = []
    max_cols = 0
    for tr_el in tbl_el.findall(_w("tr")):
        row: list[str] = []
        for tc_el in tr_el.findall(_w("tc")):
            cell_paras = [_extract_paragraph_text(p) for p in tc_el.findall(_w("p"))]
            cell_text = "\n".join(p for p in cell_paras if p).strip()
            col_span = 1
            tc_pr = tc_el.find(_w("tcPr"))
            if tc_pr is not None:
                grid_span = tc_pr.find(_w("gridSpan"))
                if grid_span is not None:
                    try:
                        col_span = max(1, int(grid_span.attrib.get(_w("val"), "1")))
                    except ValueError:
                        col_span = 1
            row.append(cell_text)
            for _ in range(col_span - 1):
                row.append("")
        if row:
            rows.append(row)
            max_cols = max(max_cols, len(row))

    for row in rows:
        if len(row) < max_cols:
            row.extend([""] * (max_cols - len(row)))

    if len(rows) >= 2:
        return TableData(headers=rows[0], rows=rows[1:])
    if len(rows) == 1:
        return TableData(headers=rows[0], rows=[])
    return TableData()


def _parse_core_properties(zf: zipfile.ZipFile) -> dict[str, str]:
    if "docProps/core.xml" not in zf.namelist():
        return {}
    try:
        root = ET.fromstring(zf.read("docProps/core.xml"))
    except ET.ParseError:
        return {}

    def _find_text(tag: str) -> str | None:
        el = root.find(tag)
        return el.text.strip() if el is not None and el.text else None

    props = {
        "title": _find_text(f"{{{_DC_NS}}}title"),
        "author": _find_text(f"{{{_DC_NS}}}creator"),
        "subject": _find_text(f"{{{_DC_NS}}}subject"),
        "created_at": _find_text(f"{{{_DCTERMS_NS}}}created"),
        "modified_at": _find_text(f"{{{_DCTERMS_NS}}}modified"),
        "language": _find_text(f"{{{_DC_NS}}}language"),
        "keywords": _find_text(f"{{{_CP_NS}}}keywords"),
    }
    return {k: v for k, v in props.items() if v}


def _parse_body_nodes(body: ET.Element) -> list[DocumentNode]:
    nodes: list[DocumentNode] = []
    active_list: DocumentNode | None = None

    for child in list(body):
        tag = _local(child.tag)
        if tag == "p":
            text = _extract_paragraph_text(child)
            if not text:
                continue
            style_name, heading_level, list_level = _detect_style(child)
            if list_level is not None:
                if active_list is None:
                    active_list = DocumentNode(node_type=NodeType.LIST)
                    nodes.append(active_list)
                active_list.children.append(
                    DocumentNode(
                        node_type=NodeType.LIST_ITEM,
                        text=text,
                        level=list_level,
                        attributes={"style": style_name} if style_name else {},
                    )
                )
                continue

            active_list = None
            if heading_level is not None:
                nodes.append(
                    DocumentNode(
                        node_type=NodeType.HEADING,
                        text=text,
                        level=heading_level,
                        attributes={"style": style_name} if style_name else {},
                    )
                )
            elif "quote" in style_name.lower():
                nodes.append(DocumentNode(node_type=NodeType.QUOTE, text=text))
            elif "code" in style_name.lower():
                nodes.append(DocumentNode(node_type=NodeType.CODE, text=text))
            else:
                nodes.append(
                    DocumentNode(
                        node_type=NodeType.PARAGRAPH,
                        text=text,
                        attributes={"style": style_name} if style_name else {},
                    )
                )
        elif tag == "tbl":
            active_list = None
            table_data = _parse_table(child)
            nodes.append(DocumentNode(node_type=NodeType.TABLE, table=table_data))

    return nodes


def _extract_headers_footers(zf: zipfile.ZipFile) -> tuple[list[str], list[str]]:
    headers: list[str] = []
    footers: list[str] = []
    for name in sorted(zf.namelist()):
        if not name.startswith("word/") or not name.endswith(".xml"):
            continue
        is_header = "header" in name.lower()
        is_footer = "footer" in name.lower()
        if not (is_header or is_footer):
            continue
        try:
            root = ET.fromstring(zf.read(name))
        except ET.ParseError:
            continue
        text = " ".join(filter(None, (_extract_paragraph_text(p) for p in root.iter(_w("p"))))).strip()
        if text:
            (headers if is_header else footers).append(text)
    return headers, footers


class DOCXParser(BaseDocumentParser):
    """Parse OOXML ``.docx`` files without requiring third-party libraries."""

    parser_name = "docx"
    mime_types = ("application/vnd.openxmlformats-officedocument.wordprocessingml.document",)
    extensions = (".docx",)

    def _parse_impl(
        self,
        data: bytes,
        *,
        source_name: str | None,
        mime_type: str,
    ) -> ParsedDocument:
        try:
            zf = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile as exc:
            raise DocumentParsingError(f"Invalid DOCX zip archive: {exc}") from exc

        with zf:
            if "word/document.xml" not in zf.namelist():
                raise DocumentParsingError("DOCX archive is missing word/document.xml")

            props = _parse_core_properties(zf)
            try:
                doc_root = ET.fromstring(zf.read("word/document.xml"))
            except ET.ParseError as exc:
                raise DocumentParsingError(f"Malformed word/document.xml: {exc}") from exc

            body = doc_root.find(_w("body"))
            if body is None:
                raise DocumentParsingError("DOCX document.xml is missing w:body")

            nodes = _parse_body_nodes(body)
            headers, footers = _extract_headers_footers(zf)

            extra: dict[str, object] = {}
            if "keywords" in props:
                extra["keywords"] = props["keywords"]
            if headers:
                extra["headers"] = headers
            if footers:
                extra["footers"] = footers

            metadata = DocumentMetadata(
                title=props.get("title"),
                author=props.get("author"),
                subject=props.get("subject"),
                created_at=props.get("created_at"),
                modified_at=props.get("modified_at"),
                language=props.get("language"),
                mime_type=mime_type,
                source_name=source_name,
                extra=extra,
            )
            return ParsedDocument(metadata=metadata, nodes=nodes, parser_name="docx")
