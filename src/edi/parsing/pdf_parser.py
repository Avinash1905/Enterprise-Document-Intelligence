"""PDF parser extracting metadata, bookmarks/outlines, and text blocks."""

from __future__ import annotations

import io
import re
from typing import Any
import zlib

from edi.parsing.base import (
    BaseDocumentParser,
    DocumentMetadata,
    DocumentNode,
    DocumentParsingError,
    NodeType,
    ParsedDocument,
    SourceSpan,
)

try:
    from pypdf import PdfReader as _PdfReader  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _PdfReader = None

_INFO_FIELD_RE = {
    "title": re.compile(rb"/Title\s*\(((?:\\.|[^\\()])*)\)"),
    "author": re.compile(rb"/Author\s*\(((?:\\.|[^\\()])*)\)"),
    "subject": re.compile(rb"/Subject\s*\(((?:\\.|[^\\()])*)\)"),
    "creator": re.compile(rb"/Creator\s*\(((?:\\.|[^\\()])*)\)"),
    "producer": re.compile(rb"/Producer\s*\(((?:\\.|[^\\()])*)\)"),
    "created_at": re.compile(rb"/CreationDate\s*\(((?:\\.|[^\\()])*)\)"),
    "modified_at": re.compile(rb"/ModDate\s*\(((?:\\.|[^\\()])*)\)"),
}
_PAGE_OBJ_RE = re.compile(rb"/Type\s*/Page(?![sA-Za-z])")
_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.DOTALL)
_DICT_BEFORE_STREAM_RE = re.compile(rb"<<(?:(?!>>).){0,1200}>>\s*$", re.DOTALL)
_BT_ET_RE = re.compile(rb"\bBT\b(.*?)\bET\b", re.DOTALL)
_TJ_LITERAL_RE = re.compile(rb"\(((?:\\.|[^\\()])*)\)\s*Tj")
_TJ_ARRAY_RE = re.compile(rb"\[(.*?)\]\s*TJ", re.DOTALL)
_STR_TOKEN_RE = re.compile(rb"\(((?:\\.|[^\\()])*)\)|<([0-9A-Fa-f\s]+)>")
_OUTLINE_TITLE_RE = re.compile(rb"/Title\s*\(((?:\\.|[^\\()])*)\)\s*[^>]{0,240}/(?:Dest|A)\b")


def unescape_pdf_string(raw: bytes) -> str:
    """Decode PDF literal string escapes (octal, newline, backslash, parens)."""
    out = bytearray()
    i = 0
    n = len(raw)
    escapes = {
        ord("n"): 10,
        ord("r"): 13,
        ord("t"): 9,
        ord("b"): 8,
        ord("f"): 12,
        ord("("): ord("("),
        ord(")"): ord(")"),
        ord("\\"): ord("\\"),
    }
    while i < n:
        ch = raw[i]
        if ch == ord("\\") and i + 1 < n:
            nxt = raw[i + 1]
            if nxt in escapes:
                out.append(escapes[nxt])
                i += 2
                continue
            if 48 <= nxt <= 55:
                oct_digits = raw[i + 1:i + 4]
                digits = bytes(b for b in oct_digits if 48 <= b <= 55)
                out.append(int(digits, 8) & 0xFF)
                i += 1 + len(digits)
                continue
            if nxt in (10, 13):
                i += 2
                if nxt == 13 and i < n and raw[i] == 10:
                    i += 1
                continue
        out.append(ch)
        i += 1

    if out.startswith(b"\xfe\xff"):
        return out[2:].decode("utf-16-be", errors="replace")
    return out.decode("latin-1", errors="replace")


def _decode_hex_pdf_string(hex_bytes: bytes) -> str:
    cleaned = re.sub(rb"\s+", b"", hex_bytes)
    if len(cleaned) % 2 == 1:
        cleaned += b"0"
    try:
        raw = bytes.fromhex(cleaned.decode("ascii"))
    except ValueError:
        return ""
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", errors="replace")
    return raw.decode("latin-1", errors="replace")


def _extract_text_from_content_stream(stream_bytes: bytes) -> list[str]:
    blocks: list[str] = []
    for bt_match in _BT_ET_RE.finditer(stream_bytes):
        segment = bt_match.group(1)
        pieces: list[str] = []
        for tj_match in _TJ_LITERAL_RE.finditer(segment):
            pieces.append(unescape_pdf_string(tj_match.group(1)))
        for arr_match in _TJ_ARRAY_RE.finditer(segment):
            arr_text: list[str] = []
            for tok in _STR_TOKEN_RE.finditer(arr_match.group(1)):
                if tok.group(1) is not None:
                    arr_text.append(unescape_pdf_string(tok.group(1)))
                elif tok.group(2) is not None:
                    arr_text.append(_decode_hex_pdf_string(tok.group(2)))
            joined = "".join(arr_text).strip()
            if joined:
                pieces.append(joined)
        text = " ".join(p.strip() for p in pieces if p.strip())
        if text:
            blocks.append(text)
    return blocks


def _extract_fallback(data: bytes, mime_type: str) -> ParsedDocument:
    warnings: list[str] = []
    meta_vals: dict[str, str] = {}
    for key, pattern in _INFO_FIELD_RE.items():
        match = pattern.search(data)
        if match:
            meta_vals[key] = unescape_pdf_string(match.group(1)).strip()

    page_count = len(_PAGE_OBJ_RE.findall(data))
    nodes: list[DocumentNode] = []

    # Extract bookmarks / outlines referencing destinations or actions.
    seen_bookmarks: set[str] = set()
    for b_match in _OUTLINE_TITLE_RE.finditer(data):
        title = unescape_pdf_string(b_match.group(1)).strip()
        if title and title not in seen_bookmarks:
            seen_bookmarks.add(title)
            nodes.append(
                DocumentNode(
                    node_type=NodeType.BOOKMARK,
                    text=title,
                    level=1,
                )
            )

    # Extract text blocks from raw or FlateDecode streams.
    stream_idx = 0
    for s_match in _STREAM_RE.finditer(data):
        raw_stream = s_match.group(1)
        prefix = data[max(0, s_match.start() - 1200):s_match.start()]
        header_match = _DICT_BEFORE_STREAM_RE.search(prefix)
        header = header_match.group(0) if header_match else prefix[-256:]
        decoded = raw_stream
        if b"/FlateDecode" in header or b"/Fl " in header:
            try:
                decoded = zlib.decompress(raw_stream)
            except zlib.error:
                warnings.append(f"Failed to decompress FlateDecode stream #{stream_idx}")
                stream_idx += 1
                continue
        if b"BT" in decoded and b"ET" in decoded:
            page_hint = min(page_count, stream_idx + 1) if page_count else stream_idx + 1
            for text_block in _extract_text_from_content_stream(decoded):
                nodes.append(
                    DocumentNode(
                        node_type=NodeType.PARAGRAPH,
                        text=text_block,
                        source=SourceSpan(page=page_hint),
                    )
                )
        stream_idx += 1

    metadata = DocumentMetadata(
        title=meta_vals.get("title"),
        author=meta_vals.get("author"),
        subject=meta_vals.get("subject"),
        created_at=meta_vals.get("created_at"),
        modified_at=meta_vals.get("modified_at"),
        mime_type=mime_type,
        page_count=page_count or None,
        extra={
            k: v for k, v in meta_vals.items() if k in {"creator", "producer"}
        },
    )
    if not any(n.node_type == NodeType.PARAGRAPH for n in nodes):
        warnings.append("No embedded text streams found; document may require OCR.")
    return ParsedDocument(metadata=metadata, nodes=nodes, parser_name="pdf_fallback", warnings=warnings)


def _walk_pypdf_outlines(outlines: Any, level: int = 1) -> list[DocumentNode]:
    nodes: list[DocumentNode] = []
    if not isinstance(outlines, list):
        return nodes
    for item in outlines:
        if isinstance(item, list):
            nodes.extend(_walk_pypdf_outlines(item, level=level + 1))
        else:
            title = getattr(item, "title", None) or (item.get("/Title") if isinstance(item, dict) else None)
            if title:
                nodes.append(DocumentNode(node_type=NodeType.BOOKMARK, text=str(title), level=level))
    return nodes


def _extract_with_pypdf(data: bytes, mime_type: str) -> ParsedDocument:
    reader = _PdfReader(io.BytesIO(data))
    info = reader.metadata or {}
    metadata = DocumentMetadata(
        title=str(info.title) if getattr(info, "title", None) else None,
        author=str(info.author) if getattr(info, "author", None) else None,
        subject=str(info.subject) if getattr(info, "subject", None) else None,
        created_at=str(info.get("/CreationDate")) if info.get("/CreationDate") else None,
        modified_at=str(info.get("/ModDate")) if info.get("/ModDate") else None,
        mime_type=mime_type,
        page_count=len(reader.pages),
        extra={
            k: str(info.get(pdf_key))
            for k, pdf_key in (("creator", "/Creator"), ("producer", "/Producer"))
            if info.get(pdf_key)
        },
    )
    nodes: list[DocumentNode] = []
    try:
        nodes.extend(_walk_pypdf_outlines(reader.outline))
    except Exception:
        pass

    warnings: list[str] = []
    for p_idx, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:
            warnings.append(f"Failed extracting text from page {p_idx}: {exc}")
            continue
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        for para in paragraphs:
            nodes.append(
                DocumentNode(
                    node_type=NodeType.PARAGRAPH,
                    text=para,
                    source=SourceSpan(page=p_idx),
                )
            )
        if p_idx < len(reader.pages):
            nodes.append(DocumentNode(node_type=NodeType.PAGE_BREAK, source=SourceSpan(page=p_idx)))

    return ParsedDocument(metadata=metadata, nodes=nodes, parser_name="pdf_pypdf", warnings=warnings)


class PDFParser(BaseDocumentParser):
    """Parse PDF bytes into metadata, bookmarks, and page-tagged text nodes."""

    parser_name = "pdf"
    mime_types = ("application/pdf",)
    extensions = (".pdf",)

    def __init__(self, *, prefer_pypdf: bool = True) -> None:
        self.prefer_pypdf = prefer_pypdf

    def _parse_impl(
        self,
        data: bytes,
        *,
        source_name: str | None,
        mime_type: str,
    ) -> ParsedDocument:
        if not data.lstrip().startswith(b"%PDF-"):
            raise DocumentParsingError("Input does not have a valid %PDF- header")
        if self.prefer_pypdf and _PdfReader is not None:
            return _extract_with_pypdf(data, mime_type)
        return _extract_fallback(data, mime_type)
