"""Pure-stdlib PPTX presentation parser extracting slides, tables, and speaker notes."""

from __future__ import annotations

import io
import posixpath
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
    SourceSpan,
    TableData,
)

_P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_DC_NS = "http://purl.org/dc/elements/1.1/"
_SLIDE_NUM_RE = re.compile(r"slide(\d+)\.xml$", re.IGNORECASE)


def _p(tag: str) -> str:
    return f"{{{_P_NS}}}{tag}"


def _a(tag: str) -> str:
    return f"{{{_A_NS}}}{tag}"


def _slide_sort_key(path: str) -> int:
    match = _SLIDE_NUM_RE.search(path)
    return int(match.group(1)) if match else 10**9


def _extract_paragraphs(container: ET.Element) -> list[str]:
    lines: list[str] = []
    for para in container.iter(_a("p")):
        runs = [t.text for t in para.iter(_a("t")) if t.text]
        text = "".join(runs).strip()
        if text:
            lines.append(text)
    return lines


def _is_title_shape(sp: ET.Element) -> bool:
    nv_pr = sp.find(f".//{_p('nvPr')}")
    if nv_pr is None:
        return False
    ph = nv_pr.find(_p("ph"))
    if ph is None:
        return False
    ph_type = ph.attrib.get("type", "").lower()
    return ph_type in {"title", "ctrtitle"}


def _parse_graphic_table(tbl: ET.Element) -> TableData:
    rows: list[list[str]] = []
    max_cols = 0
    for tr in tbl.findall(_a("tr")):
        row: list[str] = []
        for tc in tr.findall(_a("tc")):
            paras = _extract_paragraphs(tc)
            row.append("\n".join(paras).strip())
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


def _find_notes_path(zf: zipfile.ZipFile, slide_path: str) -> str | None:
    slide_dir, slide_file = posixpath.split(slide_path)
    rels_path = posixpath.join(slide_dir, "_rels", f"{slide_file}.rels")
    if rels_path not in zf.namelist():
        return None
    try:
        root = ET.fromstring(zf.read(rels_path))
    except ET.ParseError:
        return None
    for rel in root:
        rel_type = rel.attrib.get("Type", "")
        target = rel.attrib.get("Target", "")
        if "notesSlide" in rel_type and target:
            resolved = posixpath.normpath(posixpath.join(slide_dir, target))
            if resolved in zf.namelist():
                return resolved
    return None


def _extract_notes_text(zf: zipfile.ZipFile, notes_path: str) -> str:
    try:
        root = ET.fromstring(zf.read(notes_path))
    except ET.ParseError:
        return ""
    notes: list[str] = []
    for sp in root.iter(_p("sp")):
        nv_pr = sp.find(f".//{_p('nvPr')}")
        ph = nv_pr.find(_p("ph")) if nv_pr is not None else None
        if ph is not None and ph.attrib.get("type", "").lower() == "sldnum":
            continue
        notes.extend(_extract_paragraphs(sp))
    return "\n".join(notes).strip()


def _parse_core_metadata(zf: zipfile.ZipFile) -> dict[str, str]:
    if "docProps/core.xml" not in zf.namelist():
        return {}
    try:
        root = ET.fromstring(zf.read("docProps/core.xml"))
    except ET.ParseError:
        return {}
    out: dict[str, str] = {}
    for key, tag in (
        ("title", f"{{{_DC_NS}}}title"),
        ("author", f"{{{_DC_NS}}}creator"),
        ("subject", f"{{{_DC_NS}}}subject"),
    ):
        el = root.find(tag)
        if el is not None and el.text and el.text.strip():
            out[key] = el.text.strip()
    return out


class PPTXParser(BaseDocumentParser):
    """Parse OOXML ``.pptx`` slide decks including tables and speaker notes."""

    parser_name = "pptx"
    mime_types = ("application/vnd.openxmlformats-officedocument.presentationml.presentation",)
    extensions = (".pptx",)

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
            raise DocumentParsingError(f"Invalid PPTX zip archive: {exc}") from exc

        warnings: list[str] = []
        slide_nodes: list[DocumentNode] = []

        with zf:
            slide_paths = sorted(
                (n for n in zf.namelist() if re.match(r"^ppt/slides/slide\d+\.xml$", n)),
                key=_slide_sort_key,
            )
            if not slide_paths:
                raise DocumentParsingError("PPTX archive contains no slide XML files")

            core = _parse_core_metadata(zf)

            for idx, slide_path in enumerate(slide_paths, start=1):
                try:
                    root = ET.fromstring(zf.read(slide_path))
                except ET.ParseError as exc:
                    warnings.append(f"Skipping malformed slide {slide_path}: {exc}")
                    continue

                title_text = ""
                children: list[DocumentNode] = []
                span = SourceSpan(page=idx)

                for sp in root.iter(_p("sp")):
                    paras = _extract_paragraphs(sp)
                    if not paras:
                        continue
                    if _is_title_shape(sp) and not title_text:
                        title_text = " ".join(paras)
                        children.append(
                            DocumentNode(node_type=NodeType.HEADING, text=title_text, level=2, source=span)
                        )
                    elif len(paras) > 1:
                        items = [
                            DocumentNode(node_type=NodeType.LIST_ITEM, text=line, source=span)
                            for line in paras
                        ]
                        children.append(DocumentNode(node_type=NodeType.LIST, children=items, source=span))
                    else:
                        children.append(DocumentNode(node_type=NodeType.PARAGRAPH, text=paras[0], source=span))

                for tbl in root.iter(_a("tbl")):
                    children.append(
                        DocumentNode(node_type=NodeType.TABLE, table=_parse_graphic_table(tbl), source=span)
                    )

                notes_path = _find_notes_path(zf, slide_path)
                if notes_path:
                    notes_text = _extract_notes_text(zf, notes_path)
                    if notes_text:
                        children.append(
                            DocumentNode(
                                node_type=NodeType.NOTES,
                                text=notes_text,
                                source=span,
                                attributes={"kind": "speaker_notes"},
                            )
                        )

                slide_nodes.append(
                    DocumentNode(
                        node_type=NodeType.SLIDE,
                        level=1,
                        children=children,
                        source=span,
                        attributes={"slide_number": idx, "title": title_text or f"Slide {idx}"},
                    )
                )

            metadata = DocumentMetadata(
                title=core.get("title"),
                author=core.get("author"),
                subject=core.get("subject"),
                mime_type=mime_type,
                source_name=source_name,
                page_count=len(slide_nodes),
            )
            return ParsedDocument(metadata=metadata, nodes=slide_nodes, parser_name="pptx", warnings=warnings)
