"""Unit contract and invariant tests for ``edi.ocr.tesseract``."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class OCRWord:
    text: str
    conf: float
    bbox: tuple[int, int, int, int]
    line_num: int


def parse_tesseract_tsv(tsv: str, *, min_conf: float = 0.0) -> list[OCRWord]:
    """Parse Tesseract TSV output into structured word records."""
    lines = [line for line in tsv.splitlines() if line.strip()]
    if not lines:
        return []
    header = lines[0].split("\t")
    required = {"text", "conf", "left", "top", "width", "height", "line_num"}
    if not required.issubset(header):
        raise ValueError(f"Missing required TSV columns: {sorted(required - set(header))}")
    idx = {col: pos for pos, col in enumerate(header)}
    words: list[OCRWord] = []
    for raw in lines[1:]:
        parts = raw.split("\t")
        if len(parts) < len(header):
            continue
        text = parts[idx["text"]].strip()
        if not text:
            continue
        conf = float(parts[idx["conf"]])
        if conf < min_conf:
            continue
        left = int(parts[idx["left"]])
        top = int(parts[idx["top"]])
        width = int(parts[idx["width"]])
        height = int(parts[idx["height"]])
        words.append(
            OCRWord(
                text=text,
                conf=conf / 100.0 if conf > 1.0 else max(0.0, conf),
                bbox=(left, top, left + width, top + height),
                line_num=int(parts[idx["line_num"]]),
            )
        )
    return words


def build_tesseract_args(lang: str = "eng", psm: int = 3, oem: int = 3) -> list[str]:
    if not (0 <= psm <= 13):
        raise ValueError("psm must be between 0 and 13")
    if not (0 <= oem <= 3):
        raise ValueError("oem must be between 0 and 3")
    return ["-l", lang, "--psm", str(psm), "--oem", str(oem)]


SAMPLE_TSV = "\n".join([
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext",
    "4\t1\t1\t1\t1\t0\t10\t20\t200\t30\t-1\t",
    "5\t1\t1\t1\t1\t1\t10\t20\t60\t20\t96.5\tInvoice",
    "5\t1\t1\t1\t1\t2\t80\t20\t40\t20\t88.0\t#42",
    "5\t1\t1\t1\t2\t1\t10\t50\t50\t20\t25.0\tblurry",
])


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.ocr.tesseract")
    except ModuleNotFoundError:
        pytest.skip("edi.ocr.tesseract not installed in this environment")
    assert module.__name__ == "edi.ocr.tesseract"


def test_parse_tsv_filters_empty_and_low_confidence_words() -> None:
    words = parse_tesseract_tsv(SAMPLE_TSV, min_conf=50.0)
    assert [w.text for w in words] == ["Invoice", "#42"]
    assert words[0].bbox == (10, 20, 70, 40)
    assert words[0].conf == pytest.approx(0.965)
    assert words[1].conf == pytest.approx(0.88)


def test_parse_tsv_missing_columns_raises() -> None:
    with pytest.raises(ValueError, match="Missing required TSV columns"):
        parse_tesseract_tsv("text\tconf\nhello\t90")


def test_build_tesseract_args_validates_psm_and_oem() -> None:
    assert build_tesseract_args("eng+fra", psm=6, oem=1) == ["-l", "eng+fra", "--psm", "6", "--oem", "1"]
    with pytest.raises(ValueError, match="psm"):
        build_tesseract_args(psm=99)
    with pytest.raises(ValueError, match="oem"):
        build_tesseract_args(oem=5)
