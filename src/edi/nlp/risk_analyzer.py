"""Sentiment scoring, compliance risk-flag detection, and contradiction analysis."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from edi.nlp.base import Annotation, DocumentView, NLPContext, TextSpan
from edi.nlp.summarizer import split_sentences

_WORD_RE = re.compile(r"[A-Za-z']+")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "will", "shall", "may", "can", "all", "any",
        "our", "your", "their", "into", "about", "under", "over", "per",
    }
)

_POSITIVE_LEXICON: dict[str, float] = {
    "compliant": 1.2, "approved": 1.1, "verified": 1.0, "improved": 1.0, "strong": 0.9,
    "secure": 1.2, "resolved": 1.1, "growth": 1.0, "profitable": 1.3, "effective": 0.9,
    "reliable": 1.0, "success": 1.1, "benefit": 0.8, "clear": 0.7, "stable": 0.9,
}
_NEGATIVE_LEXICON: dict[str, float] = {
    "breach": -1.6, "violation": -1.5, "penalty": -1.3, "default": -1.4, "terminated": -1.2,
    "lawsuit": -1.5, "liability": -1.0, "critical": -1.2, "severe": -1.3, "failure": -1.4,
    "fraud": -1.8, "outage": -1.3, "delay": -0.9, "risk": -0.8, "noncompliant": -1.6,
    "unauthorized": -1.5, "dispute": -1.1, "suspended": -1.2,
}
_NEGATORS = frozenset({"not", "no", "never", "neither", "nor", "without", "hardly"})
_INTENSIFIERS = {"very": 1.35, "highly": 1.35, "extremely": 1.5, "materially": 1.3, "slightly": 0.6}
_NUMERIC_CLAIM_RE = re.compile(
    r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(%|percent|days|hours|months|years|usd|dollars|million|billion)\b",
    re.IGNORECASE,
)


class RiskSeverity(str, Enum):
    """Severity tier assigned to risk flags and contradictions."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass(frozen=True, slots=True)
class SentimentScore:
    """Document or sentence sentiment score normalized to ``[-1, 1]``."""

    polarity: float
    label: str
    positive_hits: int
    negative_hits: int


@dataclass(frozen=True, slots=True)
class RiskFlag:
    """Flagged legal, financial, security, or compliance risk clause."""

    rule_id: str
    category: str
    severity: RiskSeverity
    span: TextSpan
    excerpt: str
    recommendation: str


@dataclass(frozen=True, slots=True)
class Contradiction:
    """Potential inconsistency detected between two document sentences."""

    kind: str
    severity: RiskSeverity
    sentence_a: str
    sentence_b: str
    evidence: str
    similarity: float


@dataclass(frozen=True, slots=True)
class RiskReport:
    """Combined sentiment, risk-flag, and contradiction summary."""

    sentiment: SentimentScore
    flags: tuple[RiskFlag, ...]
    contradictions: tuple[Contradiction, ...]
    overall_score: float
    metadata: dict[str, int] = field(default_factory=dict)


class LexiconSentimentAnalyzer:
    """Rule-based sentiment scorer handling negation windows and intensifiers."""

    def __init__(self, *, negation_window: int = 3) -> None:
        self._negation_window = negation_window

    def score(self, text: str) -> SentimentScore:
        tokens = [t.lower() for t in _WORD_RE.findall(text)]
        if not tokens:
            return SentimentScore(polarity=0.0, label="neutral", positive_hits=0, negative_hits=0)

        total = 0.0
        pos_hits = 0
        neg_hits = 0
        for idx, tok in enumerate(tokens):
            base = _POSITIVE_LEXICON.get(tok, _NEGATIVE_LEXICON.get(tok, 0.0))
            if base == 0.0:
                continue
            window_start = max(0, idx - self._negation_window)
            prior = tokens[window_start:idx]
            multiplier = 1.0
            for prev in prior:
                if prev in _INTENSIFIERS:
                    multiplier *= _INTENSIFIERS[prev]
            if any(prev in _NEGATORS for prev in prior):
                base = -base * 0.85
            weighted = base * multiplier
            total += weighted
            if weighted > 0:
                pos_hits += 1
            elif weighted < 0:
                neg_hits += 1

        polarity = max(-1.0, min(1.0, total / max(pos_hits + neg_hits + 2, 1)))
        if polarity >= 0.12:
            label = "positive"
        elif polarity <= -0.12:
            label = "negative"
        else:
            label = "neutral"
        return SentimentScore(
            polarity=round(polarity, 4),
            label=label,
            positive_hits=pos_hits,
            negative_hits=neg_hits,
        )


_RISK_RULES: tuple[tuple[str, str, RiskSeverity, re.Pattern[str], str], ...] = (
    (
        "UNLIMITED_LIABILITY",
        "legal",
        RiskSeverity.CRITICAL,
        re.compile(r"\bunlimited\s+liability\b", re.IGNORECASE),
        "Cap liability to a fixed multiple of annual contract fees.",
    ),
    (
        "AUTO_RENEWAL",
        "legal",
        RiskSeverity.MEDIUM,
        re.compile(r"\bauto(?:matically)?[\s-]+renew(?:al|s|ed)?\b", re.IGNORECASE),
        "Verify notice period and opt-out deadline prior to renewal.",
    ),
    (
        "INDEMNIFY_BROAD",
        "legal",
        RiskSeverity.HIGH,
        re.compile(r"\bindemnify\s+and\s+hold\s+harmless\b", re.IGNORECASE),
        "Confirm mutual indemnification scope and third-party carve-outs.",
    ),
    (
        "SECURITY_BREACH",
        "security",
        RiskSeverity.CRITICAL,
        re.compile(r"\b(?:data\s+breach|unauthorized\s+access|exfiltration)\b", re.IGNORECASE),
        "Trigger incident response review and regulatory notification check.",
    ),
    (
        "REGULATORY_PENALTY",
        "compliance",
        RiskSeverity.HIGH,
        re.compile(r"\b(?:regulatory\s+fine|enforcement\s+action|material\s+weakness)\b", re.IGNORECASE),
        "Escalate to compliance officer for remediation tracking.",
    ),
    (
        "LATE_PAYMENT_PENALTY",
        "financial",
        RiskSeverity.LOW,
        re.compile(r"\blate\s+(?:fee|payment\s+penalty|interest)\b", re.IGNORECASE),
        "Confirm invoice approval SLA prevents overdue penalties.",
    ),
)

_SEVERITY_WEIGHTS: dict[RiskSeverity, float] = {
    RiskSeverity.LOW: 0.12,
    RiskSeverity.MEDIUM: 0.25,
    RiskSeverity.HIGH: 0.45,
    RiskSeverity.CRITICAL: 0.70,
}


class RiskFlagDetector:
    """Detects high-risk contractual, security, financial, and compliance phrases."""

    def detect(self, text: str) -> list[RiskFlag]:
        flags: list[RiskFlag] = []
        for rule_id, category, severity, pattern, rec in _RISK_RULES:
            for match in pattern.finditer(text):
                start = max(0, match.start() - 30)
                end = min(len(text), match.end() + 30)
                flags.append(
                    RiskFlag(
                        rule_id=rule_id,
                        category=category,
                        severity=severity,
                        span=TextSpan(start=match.start(), end=match.end(), text=match.group(0)),
                        excerpt=text[start:end].replace("\n", " ").strip(),
                        recommendation=rec,
                    )
                )
        return sorted(flags, key=lambda f: f.span.start)


def _content_tokens(sentence: str) -> set[str]:
    return {
        tok.lower()
        for tok in _WORD_RE.findall(sentence)
        if len(tok) > 2 and tok.lower() not in _STOPWORDS and tok.lower() not in _NEGATORS
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class ContradictionDetector:
    """Finds potential numeric and polarity contradictions across similar sentences."""

    def __init__(self, *, min_similarity: float = 0.45) -> None:
        self.min_similarity = min_similarity

    def _has_negation(self, sentence: str) -> bool:
        return any(tok.lower() in _NEGATORS for tok in _WORD_RE.findall(sentence))

    def _numeric_claims(self, sentence: str) -> dict[str, set[str]]:
        claims: dict[str, set[str]] = {}
        for match in _NUMERIC_CLAIM_RE.finditer(sentence):
            num = match.group(1).replace(",", "")
            unit = match.group(2).lower()
            unit = "percent" if unit == "%" else unit
            claims.setdefault(unit, set()).add(num)
        return claims

    def detect(self, text: str) -> list[Contradiction]:
        sentences = split_sentences(text)
        if len(sentences) < 2:
            return []
        token_sets = [_content_tokens(s) for s in sentences]
        neg_flags = [self._has_negation(s) for s in sentences]
        num_claims = [self._numeric_claims(s) for s in sentences]
        found: list[Contradiction] = []

        for i in range(len(sentences)):
            for j in range(i + 1, len(sentences)):
                sim = _jaccard(token_sets[i], token_sets[j])
                if sim < self.min_similarity:
                    continue
                if neg_flags[i] != neg_flags[j] and sim >= max(self.min_similarity, 0.60):
                    found.append(
                        Contradiction(
                            kind="polarity_conflict",
                            severity=RiskSeverity.HIGH,
                            sentence_a=sentences[i],
                            sentence_b=sentences[j],
                            evidence="negation_mismatch",
                            similarity=round(sim, 4),
                        )
                    )
                    continue
                shared_units = set(num_claims[i]) & set(num_claims[j])
                for unit in sorted(shared_units):
                    vals_a = num_claims[i][unit]
                    vals_b = num_claims[j][unit]
                    if vals_a != vals_b:
                        found.append(
                            Contradiction(
                                kind="numeric_conflict",
                                severity=RiskSeverity.MEDIUM,
                                sentence_a=sentences[i],
                                sentence_b=sentences[j],
                                evidence=f"{unit}: {sorted(vals_a)} vs {sorted(vals_b)}",
                                similarity=round(sim, 4),
                            )
                        )
                        break
        return found


class RiskAnalyzer:
    """Facade combining sentiment, risk-flag, and contradiction analyzers."""

    def __init__(self) -> None:
        self._sentiment = LexiconSentimentAnalyzer()
        self._flags = RiskFlagDetector()
        self._contradictions = ContradictionDetector()

    def analyze(self, text: str) -> RiskReport:
        sentiment = self._sentiment.score(text)
        flags = self._flags.detect(text)
        contradictions = self._contradictions.detect(text)
        risk_total = sum(_SEVERITY_WEIGHTS[f.severity] for f in flags)
        risk_total += sum(_SEVERITY_WEIGHTS[c.severity] for c in contradictions)
        if sentiment.polarity < -0.25:
            risk_total += abs(sentiment.polarity) * 0.3
        overall = min(1.0, round(risk_total, 4))
        return RiskReport(
            sentiment=sentiment,
            flags=tuple(flags),
            contradictions=tuple(contradictions),
            overall_score=overall,
            metadata={
                "flag_count": len(flags),
                "contradiction_count": len(contradictions),
            },
        )


class RiskAnalysisStage:
    """NLP pipeline stage attaching risk flags and report metadata to documents."""

    def __init__(self, analyzer: RiskAnalyzer | None = None) -> None:
        self._analyzer = analyzer or RiskAnalyzer()

    @property
    def name(self) -> str:
        return "risk_analysis"

    def process(self, doc: DocumentView, context: NLPContext) -> DocumentView:
        report = self._analyzer.analyze(doc.text)
        for flag in report.flags:
            doc.add_annotation(
                Annotation(
                    kind="risk_flag",
                    label=flag.rule_id,
                    span=flag.span,
                    confidence=0.90,
                    source=self.name,
                    metadata={"severity": flag.severity.value, "category": flag.category},
                )
            )
        doc.metadata["sentiment"] = report.sentiment.label
        doc.metadata["sentiment_polarity"] = report.sentiment.polarity
        doc.metadata["risk_score"] = report.overall_score
        doc.metadata["contradiction_count"] = len(report.contradictions)
        return doc
