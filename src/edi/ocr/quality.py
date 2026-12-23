"""OCR confidence scoring, anomaly detection, and quality gate enforcement."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
import statistics

from edi.ocr.base import OCRDocumentResult, OCRPageResult

_VOWELS = frozenset("aeiouyAEIOUY")
_REPEATED_CHAR_RE = re.compile(r"(.)\1{4,}")
_ALLOWED_PUNCT = frozenset(".,;:!?'-/()[]$€£¥%@#&+=*\"\\")


class QualityVerdict(str, Enum):
    """Disposition returned by the OCR quality gate."""

    PASS = "pass"
    REVIEW = "review"
    REJECT = "reject"


@dataclass
class QualityPolicy:
    """Thresholds controlling OCR quality acceptance decisions."""

    pass_score: float = 0.78
    review_score: float = 0.55
    min_mean_confidence: float = 0.68
    max_low_conf_ratio: float = 0.25
    low_conf_token_threshold: float = 0.55
    max_garbage_char_ratio: float = 0.12
    min_token_count: int = 5
    require_lexical_plausibility: float = 0.5


@dataclass
class PageQualityReport:
    """Detailed OCR quality metrics and gate verdict for a single page."""

    page_number: int
    overall_score: float
    verdict: QualityVerdict
    mean_confidence: float
    median_confidence: float
    p10_confidence: float
    low_conf_ratio: float
    garbage_char_ratio: float
    lexical_plausibility: float
    repeated_anomaly_count: int
    token_count: int
    char_count: int
    issues: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)


@dataclass
class DocumentQualityReport:
    """Aggregated quality metrics across all pages of a document."""

    document_id: str
    overall_score: float
    verdict: QualityVerdict
    page_reports: list[PageQualityReport] = field(default_factory=list)
    failed_pages: list[int] = field(default_factory=list)
    review_pages: list[int] = field(default_factory=list)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * max(0.0, min(1.0, pct))
    lo = int(pos)
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _token_is_plausible(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    # Pure numeric/currency/date codes are plausible.
    digits = sum(ch.isdigit() for ch in stripped)
    letters = sum(ch.isalpha() for ch in stripped)
    if digits > 0 and letters == 0:
        return True
    if letters == 0:
        return len(stripped) <= 2
    if letters <= 3:
        return True
    vowels = sum(1 for ch in stripped if ch in _VOWELS)
    vowel_ratio = vowels / letters
    return 0.12 <= vowel_ratio <= 0.85 and not _REPEATED_CHAR_RE.search(stripped)


def _garbage_ratio(text: str) -> float:
    non_space = [ch for ch in text if not ch.isspace()]
    if not non_space:
        return 0.0
    bad = sum(
        1 for ch in non_space
        if not (ch.isalnum() or ch in _ALLOWED_PUNCT)
    )
    return bad / len(non_space)


def score_page_quality(
    page: OCRPageResult,
    policy: QualityPolicy | None = None,
) -> PageQualityReport:
    """Compute composite OCR quality metrics and verdict for one page."""
    cfg = policy or QualityPolicy()
    tokens = page.all_tokens
    raw_text = page.raw_text
    token_count = len(tokens)
    char_count = sum(len(t.text) for t in tokens)

    if token_count == 0:
        return PageQualityReport(
            page_number=page.page_number,
            overall_score=0.0,
            verdict=QualityVerdict.REJECT,
            mean_confidence=0.0,
            median_confidence=0.0,
            p10_confidence=0.0,
            low_conf_ratio=1.0,
            garbage_char_ratio=0.0,
            lexical_plausibility=0.0,
            repeated_anomaly_count=0,
            token_count=0,
            char_count=0,
            issues=["no_tokens_detected"],
            recommendations=["Re-run preprocessing (contrast/deskew) or escalate to fallback OCR engine."],
        )

    confs = [t.confidence for t in tokens]
    weights = [max(1, len(t.text)) for t in tokens]
    mean_conf = sum(c * w for c, w in zip(confs, weights)) / sum(weights)
    median_conf = float(statistics.median(confs))
    p10_conf = _percentile(confs, 0.10)
    low_conf_ratio = sum(1 for c in confs if c < cfg.low_conf_token_threshold) / token_count
    garbage = _garbage_ratio(raw_text)
    plausible_count = sum(1 for t in tokens if _token_is_plausible(t.text))
    plausibility = plausible_count / token_count
    repeated_anomalies = len(_REPEATED_CHAR_RE.findall(raw_text))

    # Composite quality score combining confidence, noise, and plausibility.
    score = (
        0.48 * mean_conf
        + 0.18 * (1.0 - low_conf_ratio)
        + 0.20 * plausibility
        + 0.14 * max(0.0, 1.0 - garbage * 4.0)
    )
    if repeated_anomalies > 0:
        score -= min(0.15, repeated_anomalies * 0.03)
    score = max(0.0, min(1.0, score))

    issues: list[str] = []
    recs: list[str] = []
    if token_count < cfg.min_token_count:
        issues.append(f"sparse_text({token_count})")
        recs.append("Check whether page is blank, rotated, or low-DPI scanned.")
    if mean_conf < cfg.min_mean_confidence:
        issues.append(f"low_mean_confidence({mean_conf:.2f})")
        recs.append("Apply Sauvola binarization and 3x3 median denoising, or retry with cloud OCR.")
    if low_conf_ratio > cfg.max_low_conf_ratio:
        issues.append(f"high_low_conf_ratio({low_conf_ratio:.2f})")
        recs.append("Flag low-confidence tokens for human-in-the-loop review.")
    if garbage > cfg.max_garbage_char_ratio:
        issues.append(f"high_garbage_ratio({garbage:.2f})")
        recs.append("Inspect image skew and speckle artifacts.")
    if plausibility < cfg.require_lexical_plausibility:
        issues.append(f"low_lexical_plausibility({plausibility:.2f})")
        recs.append("Verify selected OCR language pack matches document language.")
    if repeated_anomalies > 0:
        issues.append(f"repeated_char_anomalies({repeated_anomalies})")

    if score >= cfg.pass_score and not any(
        tag.startswith(("high_garbage_ratio", "low_mean_confidence")) for tag in issues
    ):
        verdict = QualityVerdict.PASS
    elif score >= cfg.review_score:
        verdict = QualityVerdict.REVIEW
    else:
        verdict = QualityVerdict.REJECT

    return PageQualityReport(
        page_number=page.page_number,
        overall_score=round(score, 4),
        verdict=verdict,
        mean_confidence=round(mean_conf, 4),
        median_confidence=round(median_conf, 4),
        p10_confidence=round(p10_conf, 4),
        low_conf_ratio=round(low_conf_ratio, 4),
        garbage_char_ratio=round(garbage, 4),
        lexical_plausibility=round(plausibility, 4),
        repeated_anomaly_count=repeated_anomalies,
        token_count=token_count,
        char_count=char_count,
        issues=issues,
        recommendations=recs,
    )


class OCRQualityGate:
    """Evaluate single pages and complete documents against an OCR quality policy."""

    def __init__(self, policy: QualityPolicy | None = None) -> None:
        self.policy = policy or QualityPolicy()

    def evaluate_page(self, page: OCRPageResult) -> PageQualityReport:
        return score_page_quality(page, self.policy)

    def evaluate_document(self, document: OCRDocumentResult) -> DocumentQualityReport:
        if not document.pages:
            return DocumentQualityReport(
                document_id=document.document_id,
                overall_score=0.0,
                verdict=QualityVerdict.REJECT,
            )
        reports = [self.evaluate_page(page) for page in document.pages]
        total_weight = sum(max(1, r.token_count) for r in reports)
        weighted_score = sum(r.overall_score * max(1, r.token_count) for r in reports) / total_weight
        failed = [r.page_number for r in reports if r.verdict == QualityVerdict.REJECT]
        review = [r.page_number for r in reports if r.verdict == QualityVerdict.REVIEW]

        if failed or weighted_score < self.policy.review_score:
            verdict = QualityVerdict.REJECT
        elif review or weighted_score < self.policy.pass_score:
            verdict = QualityVerdict.REVIEW
        else:
            verdict = QualityVerdict.PASS

        return DocumentQualityReport(
            document_id=document.document_id,
            overall_score=round(weighted_score, 4),
            verdict=verdict,
            page_reports=reports,
            failed_pages=failed,
            review_pages=review,
        )
