"""Multi-engine OCR ensemble execution and spatial voting merger."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import statistics

from edi.ocr.base import (
    BaseOCREngine,
    BlockType,
    BoundingBox,
    OCRBlock,
    OCRConfig,
    OCREngine,
    OCREngineError,
    OCRLine,
    OCRPageResult,
    OCRToken,
)


@dataclass
class EnsembleConfig:
    """Weights and matching thresholds for merging OCR engine outputs."""

    engine_weights: dict[str, float] = field(default_factory=dict)
    iou_match_threshold: float = 0.35
    agreement_bonus: float = 0.25
    case_sensitive_voting: bool = False
    line_vertical_overlap: float = 0.45
    min_engines_required: int = 1


@dataclass
class _CandidateToken:
    engine_name: str
    weight: float
    token: OCRToken


def levenshtein_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a

    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr[j] = min(
                prev[j] + 1,       # deletion
                curr[j - 1] + 1,   # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[-1]


def normalized_edit_similarity(a: str, b: str) -> float:
    """Return similarity score in ``[0.0, 1.0]`` derived from Levenshtein distance."""
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 1.0
    return 1.0 - (levenshtein_distance(a, b) / max_len)


def _cluster_tokens_by_iou(
    candidates: Sequence[_CandidateToken],
    iou_threshold: float,
) -> list[list[_CandidateToken]]:
    """Group spatially overlapping token detections from different engines."""
    sorted_cands = sorted(candidates, key=lambda c: (-c.token.confidence, c.token.bbox.y0, c.token.bbox.x0))
    clusters: list[list[_CandidateToken]] = []
    anchors: list[BoundingBox] = []

    for cand in sorted_cands:
        best_idx = -1
        best_iou = 0.0
        for idx, anchor in enumerate(anchors):
            score = anchor.iou(cand.token.bbox)
            if score >= iou_threshold and score > best_iou:
                # Avoid merging two detections from the same engine when possible.
                if any(existing.engine_name == cand.engine_name for existing in clusters[idx]):
                    continue
                best_iou = score
                best_idx = idx
        if best_idx >= 0:
            clusters[best_idx].append(cand)
            # Recompute average anchor coordinates.
            boxes = [c.token.bbox for c in clusters[best_idx]]
            anchors[best_idx] = BoundingBox(
                x0=statistics.mean(b.x0 for b in boxes),
                y0=statistics.mean(b.y0 for b in boxes),
                x1=statistics.mean(b.x1 for b in boxes),
                y1=statistics.mean(b.y1 for b in boxes),
            )
        else:
            clusters.append([cand])
            anchors.append(cand.token.bbox)

    return clusters


def _resolve_cluster(
    cluster: Sequence[_CandidateToken],
    config: EnsembleConfig,
    total_engines: int,
) -> OCRToken:
    """Elect consensus token text, confidence, and averaged bounding box."""
    if len(cluster) == 1:
        only = cluster[0]
        # Slightly discount single-engine orphan tokens when multiple engines ran.
        penalty = 0.85 if total_engines > 1 else 1.0
        return OCRToken(
            text=only.token.text,
            bbox=only.token.bbox,
            confidence=only.token.confidence * penalty,
            language=only.token.language,
            metadata={"engines": [only.engine_name], "agreement": 1.0 / max(1, total_engines)},
        )

    def _norm(text: str) -> str:
        return text if config.case_sensitive_voting else text.lower()

    # Score each candidate text using engine weight * confidence + pairwise agreement bonus.
    scores: dict[str, float] = {}
    representatives: dict[str, _CandidateToken] = {}
    for cand in cluster:
        key = _norm(cand.token.text)
        base_vote = cand.weight * max(0.05, cand.token.confidence)
        sim_bonus = 0.0
        for other in cluster:
            if other is cand:
                continue
            sim = normalized_edit_similarity(key, _norm(other.token.text))
            sim_bonus += sim * other.weight * config.agreement_bonus
        scores[key] = scores.get(key, 0.0) + base_vote + sim_bonus
        if key not in representatives or cand.token.confidence > representatives[key].token.confidence:
            representatives[key] = cand

    winning_key = max(scores.items(), key=lambda kv: kv[1])[0]
    winner = representatives[winning_key]

    agreeing_engines = [c for c in cluster if _norm(c.token.text) == winning_key]
    agreement_ratio = len(agreeing_engines) / max(1, total_engines)

    avg_bbox = BoundingBox(
        x0=statistics.mean(c.token.bbox.x0 for c in cluster),
        y0=statistics.mean(c.token.bbox.y0 for c in cluster),
        x1=statistics.mean(c.token.bbox.x1 for c in cluster),
        y1=statistics.mean(c.token.bbox.y1 for c in cluster),
    )
    weighted_conf = sum(c.weight * c.token.confidence for c in agreeing_engines) / max(
        1e-6, sum(c.weight for c in agreeing_engines)
    )
    boosted_conf = min(1.0, weighted_conf * (0.85 + 0.15 * agreement_ratio))

    return OCRToken(
        text=winner.token.text,
        bbox=avg_bbox,
        confidence=boosted_conf,
        language=winner.token.language,
        metadata={
            "engines": [c.engine_name for c in cluster],
            "agreement": round(agreement_ratio, 3),
            "alternatives": list({c.token.text for c in cluster if _norm(c.token.text) != winning_key}),
        },
    )


def _group_merged_lines(tokens: Sequence[OCRToken], vertical_overlap: float) -> list[OCRLine]:
    if not tokens:
        return []
    ordered = sorted(tokens, key=lambda t: (t.bbox.center[1], t.bbox.x0))
    rows: list[list[OCRToken]] = []
    row_boxes: list[BoundingBox] = []
    for tok in ordered:
        placed = False
        for i, rbox in enumerate(row_boxes):
            if rbox.vertical_overlap_ratio(tok.bbox) >= vertical_overlap:
                rows[i].append(tok)
                row_boxes[i] = BoundingBox.union((rbox, tok.bbox))
                placed = True
                break
        if not placed:
            rows.append([tok])
            row_boxes.append(tok.bbox)

    lines: list[OCRLine] = []
    for line_idx, row in enumerate(rows):
        row.sort(key=lambda t: t.bbox.x0)
        for w_idx, tok in enumerate(row):
            tok.line_index = line_idx
            tok.word_index = w_idx
        lines.append(OCRLine(tokens=row))
    return sorted(lines, key=lambda ln: ln.bbox.y0 if ln.bbox else 0.0)


def merge_ocr_pages(
    pages: Sequence[OCRPageResult],
    config: EnsembleConfig | None = None,
) -> OCRPageResult:
    """Merge multiple :class:`OCRPageResult` outputs from different engines via voting."""
    if not pages:
        raise ValueError("merge_ocr_pages requires at least one page result")
    cfg = config or EnsembleConfig()
    if len(pages) == 1:
        return pages[0]

    candidates: list[_CandidateToken] = []
    for page in pages:
        weight = cfg.engine_weights.get(page.engine_name, 1.0)
        for tok in page.all_tokens:
            if tok.text.strip():
                candidates.append(_CandidateToken(page.engine_name, weight, tok))

    clusters = _cluster_tokens_by_iou(candidates, cfg.iou_match_threshold)
    merged_tokens = [_resolve_cluster(c, cfg, len(pages)) for c in clusters]
    lines = _group_merged_lines(merged_tokens, cfg.line_vertical_overlap)
    blocks = [OCRBlock(lines=lines, block_type=BlockType.TEXT, reading_order=0)] if lines else []

    width = max(p.width for p in pages)
    height = max(p.height for p in pages)
    unanimous = sum(1 for t in merged_tokens if t.metadata.get("agreement", 0.0) >= 0.99)
    agreement_rate = unanimous / max(1, len(merged_tokens))

    return OCRPageResult(
        page_number=pages[0].page_number,
        width=width,
        height=height,
        blocks=blocks,
        engine_name="ensemble(" + "+".join(p.engine_name for p in pages) + ")",
        language=pages[0].language,
        dpi=pages[0].dpi,
        metadata={
            "source_engines": [p.engine_name for p in pages],
            "unanimous_token_rate": round(agreement_rate, 4),
            "total_merged_tokens": len(merged_tokens),
        },
    )


class EnsembleOCREngine(BaseOCREngine):
    """Run multiple OCR engines and merge their token outputs via consensus voting."""

    engine_name = "ensemble"

    def __init__(
        self,
        engines: Sequence[OCREngine],
        *,
        config: EnsembleConfig | None = None,
    ) -> None:
        if not engines:
            raise ValueError("EnsembleOCREngine requires at least one engine")
        self.engines = list(engines)
        self.config = config or EnsembleConfig()

    def is_available(self) -> bool:
        available_count = sum(1 for eng in self.engines if eng.is_available())
        return available_count >= self.config.min_engines_required

    def _recognize_impl(
        self,
        image_bytes: bytes,
        *,
        page_number: int,
        config: OCRConfig,
    ) -> OCRPageResult:
        results: list[OCRPageResult] = []
        errors: list[str] = []
        for engine in self.engines:
            if not engine.is_available():
                continue
            try:
                results.append(engine.recognize_bytes(image_bytes, page_number=page_number, config=config))
            except OCREngineError as exc:
                errors.append(f"{engine.name}: {exc}")

        if len(results) < self.config.min_engines_required:
            raise OCREngineError(
                f"Ensemble obtained {len(results)} engine results (minimum {self.config.min_engines_required}); "
                f"errors: {'; '.join(errors)}"
            )

        merged = merge_ocr_pages(results, self.config)
        if errors:
            merged.metadata["engine_errors"] = errors
        return merged
