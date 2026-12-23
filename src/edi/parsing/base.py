"""Normalized document AST, parser protocols, and format-dispatch registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


class DocumentParsingError(RuntimeError):
    """Raised when parsing a document fails."""


class ParserNotFoundError(DocumentParsingError):
    """Raised when no registered parser supports the requested format."""


class NodeType(str, Enum):
    """Semantic node kinds in the normalized document AST."""

    DOCUMENT = "document"
    SECTION = "section"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    LIST_ITEM = "list_item"
    TABLE = "table"
    CODE = "code"
    QUOTE = "quote"
    KEY_VALUE = "key_value"
    IMAGE = "image"
    SLIDE = "slide"
    SHEET = "sheet"
    NOTES = "notes"
    EMAIL_MESSAGE = "email_message"
    BOOKMARK = "bookmark"
    CLAUSE = "clause"
    PAGE_BREAK = "page_break"
    OTHER = "other"


@dataclass(frozen=True)
class SourceSpan:
    """Origin coordinates linking an AST node back to the source artifact."""

    page: int | None = None
    start_line: int | None = None
    end_line: int | None = None
    char_offset: int | None = None
    bbox: tuple[float, float, float, float] | None = None


@dataclass
class TableData:
    """Structured tabular payload attached to table or spreadsheet AST nodes."""

    headers: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    name: str | None = None
    column_types: dict[str, str] = field(default_factory=dict)

    def to_markdown(self) -> str:
        cols = self.headers or (
            [f"col_{i}" for i in range(len(self.rows[0]))] if self.rows else []
        )
        if not cols:
            return ""
        lines = [
            "| " + " | ".join(str(c).replace("|", "\\|") for c in cols) + " |",
            "| " + " | ".join("---" for _ in cols) + " |",
        ]
        for row in self.rows:
            padded = list(row) + [""] * max(0, len(cols) - len(row))
            lines.append("| " + " | ".join(str(c).replace("|", "\\|") for c in padded[:len(cols)]) + " |")
        return "\n".join(lines)

    def to_dicts(self) -> list[dict[str, str]]:
        if not self.headers:
            return []
        return [dict(zip(self.headers, row)) for row in self.rows]


@dataclass
class DocumentNode:
    """Recursive AST node representing a logical element of a parsed document."""

    node_type: NodeType
    text: str = ""
    level: int = 0
    children: list[DocumentNode] = field(default_factory=list)
    table: TableData | None = None
    source: SourceSpan | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def iter_descendants(self) -> Iterator[DocumentNode]:
        """Depth-first pre-order traversal of this node and all descendants."""
        yield self
        for child in self.children:
            yield from child.iter_descendants()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": self.node_type.value,
            "text": self.text,
        }
        if self.level:
            payload["level"] = self.level
        if self.attributes:
            payload["attributes"] = dict(self.attributes)
        if self.source is not None:
            payload["source"] = {
                "page": self.source.page,
                "start_line": self.source.start_line,
                "end_line": self.source.end_line,
            }
        if self.table is not None:
            payload["table"] = {
                "name": self.table.name,
                "headers": list(self.table.headers),
                "rows": [list(r) for r in self.table.rows],
                "column_types": dict(self.table.column_types),
            }
        if self.children:
            payload["children"] = [c.to_dict() for c in self.children]
        return payload


@dataclass
class DocumentMetadata:
    """Normalized metadata shared across parsed document formats."""

    title: str | None = None
    author: str | None = None
    subject: str | None = None
    created_at: str | None = None
    modified_at: str | None = None
    language: str | None = None
    mime_type: str = "application/octet-stream"
    source_name: str | None = None
    page_count: int | None = None
    word_count: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    """Normalized output returned by every document parser."""

    metadata: DocumentMetadata
    nodes: list[DocumentNode] = field(default_factory=list)
    parser_name: str = "unknown"
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.metadata.word_count == 0 and self.nodes:
            self.metadata.word_count = len(self.to_plain_text().split())

    def iter_nodes(self) -> Iterator[DocumentNode]:
        for node in self.nodes:
            yield from node.iter_descendants()

    def find_by_type(self, node_type: NodeType) -> list[DocumentNode]:
        return [n for n in self.iter_nodes() if n.node_type == node_type]

    def to_plain_text(self) -> str:
        parts: list[str] = []
        for node in self.iter_nodes():
            if node.node_type == NodeType.TABLE and node.table is not None:
                if node.table.headers:
                    parts.append(" | ".join(node.table.headers))
                for row in node.table.rows:
                    parts.append(" | ".join(row))
            elif node.text.strip():
                parts.append(node.text.strip())
        return "\n".join(parts)

    def to_markdown(self) -> str:
        lines: list[str] = []
        for node in self.nodes:
            lines.extend(_render_node_md(node))
        return "\n\n".join(line for line in lines if line.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "parser": self.parser_name,
            "metadata": {
                "title": self.metadata.title,
                "author": self.metadata.author,
                "subject": self.metadata.subject,
                "created_at": self.metadata.created_at,
                "modified_at": self.metadata.modified_at,
                "language": self.metadata.language,
                "mime_type": self.metadata.mime_type,
                "source_name": self.metadata.source_name,
                "page_count": self.metadata.page_count,
                "word_count": self.metadata.word_count,
                "extra": dict(self.metadata.extra),
            },
            "nodes": [n.to_dict() for n in self.nodes],
            "warnings": list(self.warnings),
        }


def _render_node_md(node: DocumentNode) -> list[str]:
    out: list[str] = []
    if node.node_type == NodeType.HEADING:
        lvl = max(1, min(6, node.level or 1))
        out.append(f"{'#' * lvl} {node.text.strip()}")
    elif node.node_type == NodeType.CODE:
        lang = str(node.attributes.get("language", ""))
        out.append(f"```{lang}\n{node.text}\n```")
    elif node.node_type == NodeType.QUOTE:
        out.append("\n".join(f"> {ln}" for ln in node.text.splitlines()))
    elif node.node_type == NodeType.TABLE and node.table is not None:
        out.append(node.table.to_markdown())
    elif node.node_type == NodeType.LIST:
        items = [f"- {c.text.strip()}" for c in node.children if c.text.strip()]
        if items:
            out.append("\n".join(items))
        return out
    elif node.node_type == NodeType.LIST_ITEM:
        out.append(f"- {node.text.strip()}")
    elif node.node_type == NodeType.KEY_VALUE:
        key = node.attributes.get("key", "")
        out.append(f"**{key}**: {node.text.strip()}" if key else node.text.strip())
    elif node.node_type in {NodeType.SLIDE, NodeType.SHEET}:
        label = node.attributes.get("title") or node.attributes.get("name") or node.node_type.value.title()
        out.append(f"## {label}")
    elif node.text.strip():
        out.append(node.text.strip())

    for child in node.children:
        out.extend(_render_node_md(child))
    return out


def sniff_mime_type(data: bytes, filename: str | None = None) -> str:
    """Detect a document's MIME type using magic bytes and filename extension."""
    if data.startswith(b"%PDF-"):
        return "application/pdf"
    if data.startswith(b"PK\x03\x04"):
        if filename:
            ext = Path(filename).suffix.lower()
            if ext == ".docx":
                return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            if ext == ".xlsx":
                return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            if ext == ".pptx":
                return "application/vnd.openxmlformats-officedocument.presentationml.presentation"
        return "application/zip"
    if data.lstrip().startswith((b"<!DOCTYPE html", b"<html", b"<HTML")):
        return "text/html"
    if data.lstrip().startswith(b"<?xml"):
        return "application/xml"
    if filename:
        ext = Path(filename).suffix.lower()
        mapping = {
            ".pdf": "application/pdf",
            ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            ".csv": "text/csv",
            ".tsv": "text/tab-separated-values",
            ".html": "text/html",
            ".htm": "text/html",
            ".xml": "application/xml",
            ".md": "text/markdown",
            ".markdown": "text/markdown",
            ".eml": "message/rfc822",
            ".txt": "text/plain",
        }
        if ext in mapping:
            return mapping[ext]
    return "application/octet-stream"


@runtime_checkable
class DocumentParser(Protocol):
    """Protocol implemented by all format-specific document parsers."""

    @property
    def name(self) -> str: ...

    @property
    def supported_mime_types(self) -> tuple[str, ...]: ...

    @property
    def supported_extensions(self) -> tuple[str, ...]: ...

    def parse_bytes(
        self,
        data: bytes,
        *,
        source_name: str | None = None,
        mime_type: str | None = None,
    ) -> ParsedDocument: ...


class BaseDocumentParser(ABC):
    """Abstract base class validating input bytes and attaching metadata."""

    parser_name: str = "base"
    mime_types: tuple[str, ...] = ()
    extensions: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return self.parser_name

    @property
    def supported_mime_types(self) -> tuple[str, ...]:
        return self.mime_types

    @property
    def supported_extensions(self) -> tuple[str, ...]:
        return self.extensions

    @abstractmethod
    def _parse_impl(
        self,
        data: bytes,
        *,
        source_name: str | None,
        mime_type: str,
    ) -> ParsedDocument:
        """Format-specific parser implementation."""

    def parse_bytes(
        self,
        data: bytes,
        *,
        source_name: str | None = None,
        mime_type: str | None = None,
    ) -> ParsedDocument:
        if not data:
            raise DocumentParsingError(f"Parser '{self.name}' received empty input")
        resolved_mime = mime_type or sniff_mime_type(data, source_name)
        doc = self._parse_impl(data, source_name=source_name, mime_type=resolved_mime)
        if doc.parser_name == "unknown":
            doc.parser_name = self.name
        if not doc.metadata.source_name and source_name:
            doc.metadata.source_name = source_name
        if doc.metadata.mime_type == "application/octet-stream":
            doc.metadata.mime_type = resolved_mime
        return doc

    def parse_path(self, path: str | Path) -> ParsedDocument:
        file_path = Path(path)
        if not file_path.is_file():
            raise DocumentParsingError(f"Document file not found: {file_path}")
        return self.parse_bytes(file_path.read_bytes(), source_name=file_path.name)


class ParserRegistry:
    """Registry routing documents to parsers by MIME type, extension, or magic bytes."""

    def __init__(self) -> None:
        self._by_name: dict[str, DocumentParser] = {}
        self._by_mime: dict[str, DocumentParser] = {}
        self._by_ext: dict[str, DocumentParser] = {}

    def register(self, parser: DocumentParser) -> None:
        self._by_name[parser.name] = parser
        for mime in parser.supported_mime_types:
            self._by_mime[mime.lower()] = parser
        for ext in parser.supported_extensions:
            normalized = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
            self._by_ext[normalized] = parser

    def resolve(
        self,
        *,
        mime_type: str | None = None,
        filename: str | None = None,
        data: bytes | None = None,
    ) -> DocumentParser:
        if mime_type and mime_type.lower() in self._by_mime:
            return self._by_mime[mime_type.lower()]
        if filename:
            ext = Path(filename).suffix.lower()
            if ext in self._by_ext:
                return self._by_ext[ext]
        if data is not None:
            sniffed = sniff_mime_type(data, filename)
            if sniffed.lower() in self._by_mime:
                return self._by_mime[sniffed.lower()]
        raise ParserNotFoundError(
            f"No parser registered for mime_type={mime_type!r}, filename={filename!r}"
        )

    def parse_bytes(
        self,
        data: bytes,
        *,
        source_name: str | None = None,
        mime_type: str | None = None,
    ) -> ParsedDocument:
        parser = self.resolve(mime_type=mime_type, filename=source_name, data=data)
        return parser.parse_bytes(data, source_name=source_name, mime_type=mime_type)

    def list_parsers(self) -> list[str]:
        return sorted(self._by_name.keys())
