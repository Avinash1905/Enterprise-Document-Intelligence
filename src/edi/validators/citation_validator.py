"""Validator verifying RAG answer citations resolve and match source passages."""

from __future__ import annotations

import re
from dataclasses import dataclass

from edi.validators import ValidationReport


_INLINE_MARKER_RE = re.compile(r"\[([A-Za-z0-9_#.:-]+)\]")
_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class CitationRef:
    """Explicit citation attached to a generated answer."""

    citation_id: str
    source_id: str
    quote: str | None = None


def _token_overlap(quote: str, source_text: str) -> float:
    q_tokens = set(_WORD_RE.findall(quote.lower()))
    if not q_tokens:
        return 0.0
    s_tokens = set(_WORD_RE.findall(source_text.lower()))
    return len(q_tokens & s_tokens) / len(q_tokens)


def validate_citations(
    answer_text: str,
    citations: list[CitationRef],
    sources: dict[str, str],
    *,
    min_quote_overlap: float = 0.8,
) -> ValidationReport:
    """Verify inline markers, source resolution, and quote faithfulness."""
    report = ValidationReport(validator="citation_validator")
    citation_map: dict[str, CitationRef] = {}
    for ref in citations:
        if ref.citation_id in citation_map:
            report.add(
                "CIT_DUPLICATE_ID",
                f"duplicate citation_id '{ref.citation_id}'",
                path=f"$.citations[{ref.citation_id}]",
            )
        citation_map[ref.citation_id] = ref

    inline_markers = _INLINE_MARKER_RE.findall(answer_text)
    used_ids: set[str] = set()
    for marker in inline_markers:
        if marker not in citation_map:
            report.add(
                "CIT_DANGLING_MARKER",
                f"inline marker '[{marker}]' has no matching citation entry",
                path="$.answer_text",
            )
        else:
            used_ids.add(marker)

    if not inline_markers and citations:
        report.add(
            "CIT_NO_INLINE_MARKERS",
            "citations provided but answer text contains no inline citation markers",
            path="$.answer_text",
            severity="warning",
        )

    for cit_id, ref in citation_map.items():
        path = f"$.citations[{cit_id}]"
        if cit_id not in used_ids:
            report.add(
                "CIT_UNUSED_ENTRY",
                f"citation '{cit_id}' is never referenced in answer_text",
                path=path,
                severity="warning",
            )
        source_text = sources.get(ref.source_id)
        if source_text is None:
            report.add(
                "CIT_UNKNOWN_SOURCE",
                f"source_id '{ref.source_id}' does not exist in retrieved context",
                path=path,
            )
            continue
        if ref.quote:
            exact = ref.quote.strip().lower() in source_text.lower()
            if not exact:
                overlap = _token_overlap(ref.quote, source_text)
                if overlap < min_quote_overlap:
                    report.add(
                        "CIT_UNGROUNDED_QUOTE",
                        f"quote overlap {overlap:.2f} below threshold {min_quote_overlap:.2f}",
                        path=path,
                    )
                else:
                    report.add(
                        "CIT_FUZZY_QUOTE",
                        f"quote not verbatim (token overlap {overlap:.2f})",
                        path=path,
                        severity="warning",
                    )

    return report


def citation_coverage_score(answer_text: str, citations: list[CitationRef], sources: dict[str, str]) -> float:
    """Compute fraction of cited entries that resolve cleanly to known sources."""
    if not citations:
        return 0.0
    valid = sum(1 for ref in citations if ref.source_id in sources)
    _ = answer_text
    return round(valid / len(citations), 4)
