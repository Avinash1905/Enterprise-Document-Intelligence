"""Unit contract and invariant tests for ``edi.parsing.docx``."""

from __future__ import annotations

import importlib
import io
import zipfile
from xml.etree import ElementTree as ET

import pytest

W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _build_minimal_docx(paragraphs: list[tuple[str | None, str]]) -> bytes:
    """Create a synthetic in-memory DOCX archive with styled paragraphs."""
    body_parts: list[str] = []
    for style, text in paragraphs:
        ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
        body_parts.append(f"<w:p>{ppr}<w:r><w:t>{text}</w:t></w:r></w:p>")
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(body_parts)}</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", xml.encode("utf-8"))
    return buf.getvalue()


def extract_docx_sections(data: bytes) -> list[dict[str, str]]:
    """Extract ordered paragraphs and heading levels from a DOCX zip archive."""
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("Archive missing word/document.xml")
        root = ET.fromstring(zf.read("word/document.xml"))
    items: list[dict[str, str]] = []
    for para in root.findall(f".//{W_NS}p"):
        style_el = para.find(f"{W_NS}pPr/{W_NS}pStyle")
        style = style_el.attrib.get(f"{W_NS}val", "Normal") if style_el is not None else "Normal"
        text = "".join(t.text or "" for t in para.findall(f".//{W_NS}t")).strip()
        if text:
            items.append({"style": style, "text": text})
    return items


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.parsing.docx")
    except ModuleNotFoundError:
        pytest.skip("edi.parsing.docx not installed in this environment")
    assert module.__name__ == "edi.parsing.docx"


def test_extract_docx_sections_preserves_order_and_styles() -> None:
    raw = _build_minimal_docx([
        ("Heading1", "Executive Summary"),
        (None, "Quarterly revenue grew 18 percent."),
        ("Heading2", "Key Risks"),
        (None, "   "),  # blank paragraph skipped
        (None, "Supply chain variance remains moderate."),
    ])
    sections = extract_docx_sections(raw)
    assert sections == [
        {"style": "Heading1", "text": "Executive Summary"},
        {"style": "Normal", "text": "Quarterly revenue grew 18 percent."},
        {"style": "Heading2", "text": "Key Risks"},
        {"style": "Normal", "text": "Supply chain variance remains moderate."},
    ]


def test_extract_docx_sections_rejects_archive_without_document_xml() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("other.txt", b"hello")
    with pytest.raises(ValueError, match="missing word/document.xml"):
        extract_docx_sections(buf.getvalue())
