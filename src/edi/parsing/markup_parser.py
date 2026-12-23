"""Structured parsers for HTML, XML, and Markdown documents."""

from __future__ import annotations

from html.parser import HTMLParser
import re
import xml.etree.ElementTree as ET

from edi.parsing.base import (
    BaseDocumentParser,
    DocumentMetadata,
    DocumentNode,
    DocumentParsingError,
    NodeType,
    ParsedDocument,
    SourceSpan,
    TableData,
)

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_UL_RE = re.compile(r"^\s*[-*+]\s+(.+)$")
_OL_RE = re.compile(r"^\s*\d+[.)]\s+(.+)$")
_FENCE_RE = re.compile(r"^```([A-Za-z0-9_+-]*)\s*$")
_TABLE_SEP_RE = re.compile(r"^\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?$")


class _ASTHTMLBuilder(HTMLParser):
    """Stream-parse HTML into normalized AST nodes while stripping scripts/styles."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg"})
    _HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.nodes: list[DocumentNode] = []
        self.title: str | None = None
        self.meta: dict[str, str] = {}

        self._skip_depth = 0
        self._in_title = False
        self._title_buf: list[str] = []

        self._active_tag: str | None = None
        self._active_buf: list[str] = []
        self._active_level = 0
        self._list_stack: list[DocumentNode] = []

        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._cell_is_header = False
        self._cell_buf: list[str] = []
        self._current_row: list[str] = []
        self._row_has_th = False
        self._table_headers: list[str] = []
        self._table_rows: list[list[str]] = []

    def _flush_text_node(self) -> None:
        if not self._active_tag:
            return
        raw = "".join(self._active_buf)
        text = raw.strip("\r\n") if self._active_tag == "pre" else re.sub(r"\s+", " ", raw).strip()
        if text:
            if self._active_tag in self._HEADINGS:
                self.nodes.append(DocumentNode(node_type=NodeType.HEADING, text=text, level=self._active_level))
            elif self._active_tag == "p":
                self.nodes.append(DocumentNode(node_type=NodeType.PARAGRAPH, text=text))
            elif self._active_tag == "blockquote":
                self.nodes.append(DocumentNode(node_type=NodeType.QUOTE, text=text))
            elif self._active_tag == "pre":
                self.nodes.append(DocumentNode(node_type=NodeType.CODE, text=text))
            elif self._active_tag == "li":
                item = DocumentNode(node_type=NodeType.LIST_ITEM, text=text, level=len(self._list_stack))
                if self._list_stack:
                    self._list_stack[-1].children.append(item)
                else:
                    self.nodes.append(item)
        self._active_tag = None
        self._active_buf = []
        self._active_level = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        if t == "title":
            self._in_title = True
            self._title_buf = []
        elif t == "meta":
            name = attr_map.get("name") or attr_map.get("property") or ""
            content = attr_map.get("content", "")
            if name and content:
                self.meta[name.lower()] = content
        elif t in self._HEADINGS:
            self._flush_text_node()
            self._active_tag = t
            self._active_level = int(t[1])
            self._active_buf = []
        elif t in {"p", "blockquote", "pre"}:
            self._flush_text_node()
            self._active_tag = t
            self._active_buf = []
        elif t in {"ul", "ol"}:
            self._flush_text_node()
            lst = DocumentNode(node_type=NodeType.LIST, attributes={"ordered": t == "ol"})
            if self._list_stack:
                self._list_stack[-1].children.append(lst)
            else:
                self.nodes.append(lst)
            self._list_stack.append(lst)
        elif t == "li":
            self._flush_text_node()
            self._active_tag = "li"
            self._active_buf = []
        elif t == "table":
            self._flush_text_node()
            self._in_table = True
            self._table_headers = []
            self._table_rows = []
        elif t == "tr" and self._in_table:
            self._in_row = True
            self._current_row = []
            self._row_has_th = False
        elif t in {"td", "th"} and self._in_row:
            self._in_cell = True
            self._cell_is_header = t == "th"
            self._cell_buf = []
        elif t == "br" and self._active_tag:
            self._active_buf.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return

        if t == "title" and self._in_title:
            self._in_title = False
            self.title = re.sub(r"\s+", " ", "".join(self._title_buf)).strip() or None
        elif t == self._active_tag:
            self._flush_text_node()
        elif t in {"ul", "ol"} and self._list_stack:
            self._flush_text_node()
            self._list_stack.pop()
        elif t in {"td", "th"} and self._in_cell:
            self._in_cell = False
            cell_text = re.sub(r"\s+", " ", "".join(self._cell_buf)).strip()
            self._current_row.append(cell_text)
            if self._cell_is_header:
                self._row_has_th = True
        elif t == "tr" and self._in_row:
            self._in_row = False
            if self._current_row:
                if self._row_has_th and not self._table_headers:
                    self._table_headers = self._current_row
                else:
                    self._table_rows.append(self._current_row)
        elif t == "table" and self._in_table:
            self._in_table = False
            headers = self._table_headers
            rows = self._table_rows
            if not headers and rows:
                headers = rows[0]
                rows = rows[1:]
            if headers or rows:
                self.nodes.append(
                    DocumentNode(node_type=NodeType.TABLE, table=TableData(headers=headers, rows=rows))
                )

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self._title_buf.append(data)
        elif self._in_cell:
            self._cell_buf.append(data)
        elif self._active_tag:
            self._active_buf.append(data)


def parse_html(html_text: str, *, source_name: str | None = None) -> ParsedDocument:
    """Parse HTML text into a normalized :class:`ParsedDocument`."""
    builder = _ASTHTMLBuilder()
    builder.feed(html_text)
    builder.close()
    metadata = DocumentMetadata(
        title=builder.title,
        author=builder.meta.get("author"),
        subject=builder.meta.get("description"),
        mime_type="text/html",
        source_name=source_name,
        extra={"meta": builder.meta} if builder.meta else {},
    )
    return ParsedDocument(metadata=metadata, nodes=builder.nodes, parser_name="markup_html")


def _xml_to_node(el: ET.Element, depth: int = 0) -> DocumentNode:
    tag = el.tag.rsplit("}", 1)[-1]
    text = (el.text or "").strip()
    children = [_xml_to_node(child, depth + 1) for child in list(el)]
    attrs = {k.rsplit("}", 1)[-1]: v for k, v in el.attrib.items()}
    attrs["tag"] = tag
    if children:
        return DocumentNode(node_type=NodeType.SECTION, text=text, level=depth, children=children, attributes=attrs)
    return DocumentNode(node_type=NodeType.KEY_VALUE, text=text, level=depth, attributes={**attrs, "key": tag})


def parse_xml(xml_text: str, *, source_name: str | None = None) -> ParsedDocument:
    """Parse XML text into a hierarchical AST."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise DocumentParsingError(f"Malformed XML: {exc}") from exc
    root_tag = root.tag.rsplit("}", 1)[-1]
    node = _xml_to_node(root)
    return ParsedDocument(
        metadata=DocumentMetadata(title=root_tag, mime_type="application/xml", source_name=source_name),
        nodes=[node],
        parser_name="markup_xml",
    )


def _split_md_row(line: str) -> list[str]:
    stripped = line.strip().strip("|")
    return [cell.strip() for cell in stripped.split("|")]


def parse_markdown(md_text: str, *, source_name: str | None = None) -> ParsedDocument:
    """Parse Markdown (with optional YAML frontmatter) into a normalized AST."""
    lines = md_text.splitlines()
    frontmatter: dict[str, str] = {}
    start_idx = 0

    if lines and lines[0].strip() == "---":
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                for fm_line in lines[1:idx]:
                    if ":" in fm_line:
                        k, v = fm_line.split(":", 1)
                        frontmatter[k.strip().lower()] = v.strip().strip("\"'")
                start_idx = idx + 1
                break

    nodes: list[DocumentNode] = []
    i = start_idx
    n = len(lines)
    title: str | None = frontmatter.get("title")

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        fence_match = _FENCE_RE.match(stripped)
        if fence_match:
            lang = fence_match.group(1)
            code_start = i + 1
            i += 1
            code_lines: list[str] = []
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            nodes.append(
                DocumentNode(
                    node_type=NodeType.CODE,
                    text="\n".join(code_lines),
                    source=SourceSpan(start_line=code_start, end_line=i),
                    attributes={"language": lang} if lang else {},
                )
            )
            i += 1
            continue

        heading_match = _ATX_HEADING_RE.match(stripped)
        if heading_match:
            lvl = len(heading_match.group(1))
            text = heading_match.group(2).strip()
            if title is None and lvl == 1:
                title = text
            nodes.append(
                DocumentNode(
                    node_type=NodeType.HEADING,
                    text=text,
                    level=lvl,
                    source=SourceSpan(start_line=i + 1, end_line=i + 1),
                )
            )
            i += 1
            continue

        if i + 1 < n and "|" in line and _TABLE_SEP_RE.match(lines[i + 1].strip()):
            headers = _split_md_row(line)
            table_start = i + 1
            i += 2
            rows: list[list[str]] = []
            while i < n and "|" in lines[i] and lines[i].strip():
                rows.append(_split_md_row(lines[i]))
                i += 1
            nodes.append(
                DocumentNode(
                    node_type=NodeType.TABLE,
                    table=TableData(headers=headers, rows=rows),
                    source=SourceSpan(start_line=table_start, end_line=i),
                )
            )
            continue

        if stripped.startswith(">"):
            q_start = i + 1
            q_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            nodes.append(
                DocumentNode(
                    node_type=NodeType.QUOTE,
                    text="\n".join(q_lines),
                    source=SourceSpan(start_line=q_start, end_line=i),
                )
            )
            continue

        ul_match = _UL_RE.match(line)
        ol_match = _OL_RE.match(line)
        if ul_match or ol_match:
            ordered = bool(ol_match)
            pattern = _OL_RE if ordered else _UL_RE
            l_start = i + 1
            items: list[DocumentNode] = []
            while i < n:
                m = pattern.match(lines[i])
                if not m:
                    break
                items.append(DocumentNode(node_type=NodeType.LIST_ITEM, text=m.group(1).strip()))
                i += 1
            nodes.append(
                DocumentNode(
                    node_type=NodeType.LIST,
                    children=items,
                    source=SourceSpan(start_line=l_start, end_line=i),
                    attributes={"ordered": ordered},
                )
            )
            continue

        p_start = i + 1
        para_lines: list[str] = []
        while i < n and lines[i].strip():
            peek = lines[i].strip()
            if _ATX_HEADING_RE.match(peek) or _FENCE_RE.match(peek) or peek.startswith(">"):
                break
            if _UL_RE.match(lines[i]) or _OL_RE.match(lines[i]):
                break
            para_lines.append(peek)
            i += 1
        if para_lines:
            nodes.append(
                DocumentNode(
                    node_type=NodeType.PARAGRAPH,
                    text=" ".join(para_lines),
                    source=SourceSpan(start_line=p_start, end_line=i),
                )
            )

    metadata = DocumentMetadata(
        title=title,
        author=frontmatter.get("author"),
        created_at=frontmatter.get("date"),
        mime_type="text/markdown",
        source_name=source_name,
        extra={"frontmatter": frontmatter} if frontmatter else {},
    )
    return ParsedDocument(metadata=metadata, nodes=nodes, parser_name="markup_markdown")


class MarkupParser(BaseDocumentParser):
    """Unified parser for HTML, XML, and Markdown documents."""

    parser_name = "markup"
    mime_types = ("text/html", "application/xml", "text/xml", "text/markdown")
    extensions = (".html", ".htm", ".xml", ".md", ".markdown")

    def _parse_impl(
        self,
        data: bytes,
        *,
        source_name: str | None,
        mime_type: str,
    ) -> ParsedDocument:
        text = data.decode("utf-8", errors="replace")
        if mime_type == "text/html" or (source_name and source_name.lower().endswith((".html", ".htm"))):
            return parse_html(text, source_name=source_name)
        if mime_type in {"application/xml", "text/xml"} or (source_name and source_name.lower().endswith(".xml")):
            return parse_xml(text, source_name=source_name)
        return parse_markdown(text, source_name=source_name)
