"""Tesseract OCR engine adapter with hOCR and TSV parsers."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Literal
import xml.etree.ElementTree as ET

from edi.ocr.base import (
    BaseOCREngine,
    BlockType,
    BoundingBox,
    OCRBlock,
    OCRConfig,
    OCREngineError,
    OCREngineUnavailableError,
    OCRLine,
    OCRPageResult,
    OCRToken,
)

try:
    import pytesseract as _pytesseract  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _pytesseract = None

_BBOX_RE = re.compile(r"\bbbox\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)")
_WCONF_RE = re.compile(r"\bx_wconf\s+(\d+(?:\.\d+)?)")
_LANG_RE = re.compile(r"\blang\s+([A-Za-z0-9_-]+)")
_TEXTANGLE_RE = re.compile(r"\btextangle\s+(-?\d+(?:\.\d+)?)")
_BASELINE_RE = re.compile(r"\bbaseline\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)")


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _parse_bbox(title: str) -> BoundingBox | None:
    match = _BBOX_RE.search(title)
    if not match:
        return None
    x0, y0, x1, y1 = (float(g) for g in match.groups())
    if x1 < x0 or y1 < y0:
        return None
    return BoundingBox(x0, y0, x1, y1)


def _element_text(element: ET.Element) -> str:
    return "".join(element.itertext()).strip()


def _has_class(element: ET.Element, target: str) -> bool:
    classes = element.attrib.get("class", "").split()
    return target in classes


@dataclass
class TesseractConfig:
    """Backend-specific options for running Tesseract."""

    tesseract_cmd: str = "tesseract"
    psm: int = 3
    oem: int = 3
    tessdata_dir: str | None = None
    output_format: Literal["hocr", "tsv"] = "hocr"
    preserve_interword_spaces: bool = False
    extra_config: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (0 <= self.psm <= 13):
            raise ValueError(f"Invalid Tesseract PSM mode: {self.psm}")
        if not (0 <= self.oem <= 3):
            raise ValueError(f"Invalid Tesseract OEM mode: {self.oem}")


def parse_hocr(
    hocr_xml: str | bytes,
    *,
    page_number: int = 1,
    dpi: int = 300,
    language: str = "eng",
) -> OCRPageResult:
    """Parse Tesseract hOCR XHTML into an :class:`OCRPageResult`."""
    payload = hocr_xml.decode("utf-8", errors="replace") if isinstance(hocr_xml, bytes) else hocr_xml
    payload = payload.strip()
    if not payload:
        raise OCREngineError("Empty hOCR payload")

    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise OCREngineError(f"Malformed hOCR XML: {exc}") from exc

    page_el: ET.Element | None = None
    for el in root.iter():
        if _has_class(el, "ocr_page"):
            page_el = el
            break

    page_bbox = _parse_bbox(page_el.attrib.get("title", "")) if page_el is not None else None
    container = page_el if page_el is not None else root

    blocks: list[OCRBlock] = []
    reading_order = 0

    def _collect_lines(area_el: ET.Element, block_lang: str | None) -> list[OCRLine]:
        lines: list[OCRLine] = []
        for idx, line_el in enumerate(area_el.iter()):
            if not _has_class(line_el, "ocr_line"):
                continue
            line_title = line_el.attrib.get("title", "")
            line_bbox = _parse_bbox(line_title)
            angle_match = _TEXTANGLE_RE.search(line_title)
            base_match = _BASELINE_RE.search(line_title)
            angle = float(angle_match.group(1)) if angle_match else 0.0
            baseline = (float(base_match.group(1)), float(base_match.group(2))) if base_match else None

            tokens: list[OCRToken] = []
            w_idx = 0
            for word_el in line_el.iter():
                if not (_has_class(word_el, "ocrx_word") or _has_class(word_el, "ocr_word")):
                    continue
                word_text = _element_text(word_el)
                if not word_text:
                    continue
                word_title = word_el.attrib.get("title", "")
                word_bbox = _parse_bbox(word_title) or line_bbox or BoundingBox(0.0, 0.0, 0.0, 0.0)
                conf_match = _WCONF_RE.search(word_title)
                conf = float(conf_match.group(1)) / 100.0 if conf_match else 0.0
                lang_match = _LANG_RE.search(word_title)
                tokens.append(
                    OCRToken(
                        text=word_text,
                        bbox=word_bbox,
                        confidence=conf,
                        line_index=idx,
                        word_index=w_idx,
                        language=lang_match.group(1) if lang_match else block_lang,
                        metadata={"id": word_el.attrib.get("id", "")},
                    )
                )
                w_idx += 1

            if tokens:
                lines.append(
                    OCRLine(
                        tokens=tokens,
                        bbox=line_bbox,
                        angle=angle,
                        baseline=baseline,
                        metadata={"id": line_el.attrib.get("id", "")},
                    )
                )
        return lines

    area_elements = [el for el in container.iter() if _has_class(el, "ocr_carea") or _has_class(el, "ocr_par")]
    # Prefer ocr_carea containers when present to avoid duplicating nested ocr_par nodes.
    carea_elements = [el for el in area_elements if _has_class(el, "ocr_carea")]
    selected_areas = carea_elements if carea_elements else area_elements
    if not selected_areas:
        selected_areas = [container]

    for area_el in selected_areas:
        area_title = area_el.attrib.get("title", "")
        lang_match = _LANG_RE.search(area_title)
        area_lang = lang_match.group(1) if lang_match else language
        lines = _collect_lines(area_el, area_lang)
        if not lines:
            continue
        block_bbox = _parse_bbox(area_title)
        blocks.append(
            OCRBlock(
                lines=lines,
                block_type=BlockType.TEXT,
                bbox=block_bbox,
                reading_order=reading_order,
                language=area_lang,
                block_id=area_el.attrib.get("id"),
            )
        )
        reading_order += 1

    if page_bbox is not None:
        width, height = page_bbox.width, page_bbox.height
    else:
        all_boxes = [b.bbox for b in blocks if b.bbox is not None]
        union = BoundingBox.union(all_boxes)
        width, height = union.x1, union.y1

    return OCRPageResult(
        page_number=page_number,
        width=width,
        height=height,
        blocks=blocks,
        engine_name="tesseract",
        language=language,
        dpi=dpi,
        metadata={"source_format": "hocr", "root_tag": _local_tag(root.tag)},
    )


def parse_tsv(
    tsv_text: str,
    *,
    page_number: int = 1,
    dpi: int = 300,
    language: str = "eng",
) -> OCRPageResult:
    """Parse Tesseract TSV output into an :class:`OCRPageResult`."""
    reader = csv.DictReader(io.StringIO(tsv_text), delimiter="\t")
    required = {"level", "block_num", "par_num", "line_num", "word_num", "left", "top", "width", "height", "conf", "text"}
    if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
        raise OCREngineError("TSV payload is missing required Tesseract columns")

    page_w = 0.0
    page_h = 0.0
    grouped: dict[tuple[int, int], dict[int, list[OCRToken]]] = {}

    for row in reader:
        try:
            level = int(row["level"])
            left = float(row["left"])
            top = float(row["top"])
            width = float(row["width"])
            height = float(row["height"])
        except (TypeError, ValueError):
            continue

        if level == 1:
            page_w = max(page_w, width)
            page_h = max(page_h, height)
            continue

        if level != 5:
            continue

        text = (row.get("text") or "").strip()
        if not text:
            continue

        try:
            raw_conf = float(row["conf"])
        except (TypeError, ValueError):
            raw_conf = -1.0
        conf = max(0.0, raw_conf / 100.0) if raw_conf >= 0 else 0.0

        block_key = (int(row["block_num"]), int(row["par_num"]))
        line_num = int(row["line_num"])
        word_num = int(row["word_num"])
        token = OCRToken(
            text=text,
            bbox=BoundingBox(left, top, left + max(0.0, width), top + max(0.0, height)),
            confidence=conf,
            line_index=line_num,
            word_index=word_num,
            language=language,
        )
        grouped.setdefault(block_key, {}).setdefault(line_num, []).append(token)

    blocks: list[OCRBlock] = []
    for order, (block_key, lines_map) in enumerate(sorted(grouped.items())):
        lines = [
            OCRLine(tokens=sorted(tokens, key=lambda t: t.word_index))
            for _, tokens in sorted(lines_map.items())
            if tokens
        ]
        if lines:
            blocks.append(
                OCRBlock(
                    lines=lines,
                    block_type=BlockType.TEXT,
                    reading_order=order,
                    language=language,
                    block_id=f"block_{block_key[0]}_{block_key[1]}",
                )
            )

    if page_w == 0.0 or page_h == 0.0:
        union = BoundingBox.union(b.bbox for b in blocks if b.bbox is not None)
        page_w = max(page_w, union.x1)
        page_h = max(page_h, union.y1)

    return OCRPageResult(
        page_number=page_number,
        width=page_w,
        height=page_h,
        blocks=blocks,
        engine_name="tesseract",
        language=language,
        dpi=dpi,
        metadata={"source_format": "tsv"},
    )


class TesseractEngine(BaseOCREngine):
    """Subprocess adapter for the Tesseract CLI (with optional pytesseract discovery)."""

    engine_name = "tesseract"

    def __init__(self, tess_config: TesseractConfig | None = None) -> None:
        self.tess_config = tess_config or TesseractConfig()

    def resolve_binary(self) -> str | None:
        cmd = self.tess_config.tesseract_cmd
        if os.path.isabs(cmd) and os.path.isfile(cmd):
            return cmd
        found = shutil.which(cmd)
        if found:
            return found
        if _pytesseract is not None:
            candidate = getattr(_pytesseract.pytesseract, "tesseract_cmd", None)
            if isinstance(candidate, str):
                return shutil.which(candidate) or (candidate if os.path.isfile(candidate) else None)
        return None

    def is_available(self) -> bool:
        return self.resolve_binary() is not None

    def build_command(self, input_path: str, output_base: str, config: OCRConfig) -> list[str]:
        binary = self.resolve_binary()
        if not binary:
            raise OCREngineUnavailableError("Tesseract executable not found on PATH")
        lang_str = "+".join(config.languages)
        cmd = [
            binary,
            input_path,
            output_base,
            "-l",
            lang_str,
            "--oem",
            str(self.tess_config.oem),
            "--psm",
            str(self.tess_config.psm),
            "--dpi",
            str(config.dpi),
        ]
        if self.tess_config.tessdata_dir:
            cmd.extend(["--tessdata-dir", self.tess_config.tessdata_dir])
        if self.tess_config.preserve_interword_spaces:
            cmd.extend(["-c", "preserve_interword_spaces=1"])
        for key, value in self.tess_config.extra_config.items():
            cmd.extend(["-c", f"{key}={value}"])
        cmd.append(self.tess_config.output_format)
        return cmd

    def _recognize_impl(
        self,
        image_bytes: bytes,
        *,
        page_number: int,
        config: OCRConfig,
    ) -> OCRPageResult:
        suffix = ".pgm" if image_bytes.startswith(b"P5") else ".png"
        with tempfile.TemporaryDirectory(prefix="edi_tess_") as tmpdir:
            in_path = Path(tmpdir) / f"page{suffix}"
            out_base = Path(tmpdir) / "out"
            in_path.write_bytes(image_bytes)
            cmd = self.build_command(str(in_path), str(out_base), config)
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=config.timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise OCREngineError(f"Tesseract timed out after {config.timeout_seconds}s") from exc

            if proc.returncode != 0:
                stderr = (proc.stderr or "").strip()
                raise OCREngineError(f"Tesseract exited with code {proc.returncode}: {stderr}")

            out_file = Path(f"{out_base}.{self.tess_config.output_format}")
            if not out_file.is_file():
                raise OCREngineError(f"Tesseract did not produce expected output file: {out_file}")

            raw = out_file.read_text(encoding="utf-8", errors="replace")
            lang_str = "+".join(config.languages)
            if self.tess_config.output_format == "tsv":
                result = parse_tsv(raw, page_number=page_number, dpi=config.dpi, language=lang_str)
            else:
                result = parse_hocr(raw, page_number=page_number, dpi=config.dpi, language=lang_str)
            result.metadata.update(self._extra_metadata())
            return result

    def _extra_metadata(self) -> dict[str, Any]:
        return {"psm": self.tess_config.psm, "oem": self.tess_config.oem}
