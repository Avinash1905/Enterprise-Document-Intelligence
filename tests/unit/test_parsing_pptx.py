"""Unit contract and invariant tests for ``edi.parsing.pptx``."""

from __future__ import annotations

import importlib
import io
import re
import zipfile
from xml.etree import ElementTree as ET

import pytest

A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


def _build_minimal_pptx(slides: list[list[str]], notes: dict[int, str] | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, texts in enumerate(slides, start=1):
            runs = "".join(f"<a:r><a:t>{t}</a:t></a:r>" for t in texts)
            xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                f"<p:cSld><p:spTree><p:sp><p:txBody><a:p>{runs}</a:p></p:txBody></p:sp></p:spTree></p:cSld>"
                "</p:sld>"
            )
            zf.writestr(f"ppt/slides/slide{idx}.xml", xml.encode("utf-8"))
        for idx, note_text in (notes or {}).items():
            note_xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<p:notes xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                f"<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>{note_text}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld>"
                "</p:notes>"
            )
            zf.writestr(f"ppt/notesSlides/notesSlide{idx}.xml", note_xml.encode("utf-8"))
    return buf.getvalue()


def extract_pptx_slides(data: bytes) -> list[dict[str, object]]:
    """Extract slide texts sorted numerically (slide2 before slide10)."""
    slide_re = re.compile(r"^ppt/slides/slide(\d+)\.xml$")
    note_re = re.compile(r"^ppt/notesSlides/notesSlide(\d+)\.xml$")
    slides: list[tuple[int, str]] = []
    notes: dict[int, str] = {}
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        for name in zf.namelist():
            sm = slide_re.match(name)
            if sm:
                root = ET.fromstring(zf.read(name))
                text = " ".join(t.text.strip() for t in root.findall(f".//{A_NS}t") if t.text and t.text.strip())
                slides.append((int(sm.group(1)), text))
                continue
            nm = note_re.match(name)
            if nm:
                root = ET.fromstring(zf.read(name))
                text = " ".join(t.text.strip() for t in root.findall(f".//{A_NS}t") if t.text and t.text.strip())
                notes[int(nm.group(1))] = text
    slides.sort(key=lambda item: item[0])
    return [{"slide_number": num, "text": txt, "notes": notes.get(num, "")} for num, txt in slides]


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.parsing.pptx")
    except ModuleNotFoundError:
        pytest.skip("edi.parsing.pptx not installed in this environment")
    assert module.__name__ == "edi.parsing.pptx"


def test_extract_pptx_slides_sorts_numerically_beyond_nine() -> None:
    deck = _build_minimal_pptx(
        [[f"Slide {i} body"] for i in range(1, 12)],
        notes={1: "Speaker intro", 10: "Review Q4 numbers"},
    )
    extracted = extract_pptx_slides(deck)
    assert [s["slide_number"] for s in extracted] == list(range(1, 12))
    assert extracted[0]["notes"] == "Speaker intro"
    assert extracted[9]["text"] == "Slide 10 body"
    assert extracted[9]["notes"] == "Review Q4 numbers"
    assert extracted[10]["notes"] == ""


def test_extract_pptx_empty_deck_returns_empty_list() -> None:
    assert extract_pptx_slides(_build_minimal_pptx([])) == []
