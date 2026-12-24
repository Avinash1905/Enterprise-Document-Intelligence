"""Legal contract clause segmentation, classification, and risk-scoring recipe."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


_SECTION_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)\s+([A-Z][A-Za-z0-9 &,/()-]{2,80})\s*$")

_CLAUSE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "indemnification": ("indemnify", "indemnification", "hold harmless"),
    "liability": ("limitation of liability", "consequential damages", "liability cap"),
    "termination": ("terminate", "termination", "cure period", "convenience"),
    "confidentiality": ("confidential", "non-disclosure", "proprietary information"),
    "data_protection": ("gdpr", "personal data", "data processing", "subprocessor"),
    "payment": ("payment terms", "net 30", "net 60", "late fee", "invoice"),
    "governing_law": ("governing law", "jurisdiction", "arbitration", "venue"),
    "ip": ("intellectual property", "work made for hire", "license grant"),
}

_HIGH_RISK_PATTERNS: tuple[tuple[str, str, int], ...] = (
    ("unlimited liability", "unlimited_liability", 35),
    ("sole discretion", "unilateral_discretion", 15),
    ("irrevocable", "irrevocable_grant", 15),
    ("without notice", "termination_without_notice", 25),
    ("perpetual", "perpetual_obligation", 20),
    ("auto-renew", "auto_renewal", 10),
    ("exclusive", "exclusivity_lock_in", 15),
    ("uncapped", "uncapped_indemnity", 35),
)

_MANDATORY_CLAUSE_TYPES: tuple[str, ...] = (
    "liability",
    "termination",
    "confidentiality",
    "governing_law",
)


@dataclass(frozen=True)
class RiskSignal:
    """Single risk indicator matched within a contract clause."""

    code: str
    phrase: str
    weight: int


@dataclass(frozen=True)
class ReviewedClause:
    """Segmented contract clause with category and risk annotations."""

    section_number: str
    title: str
    clause_type: str
    body: str
    risk_score: int
    signals: tuple[RiskSignal, ...]


@dataclass
class ContractReviewReport:
    """Aggregated risk assessment for a reviewed contract."""

    clauses: list[ReviewedClause] = field(default_factory=list)
    missing_mandatory: list[str] = field(default_factory=list)
    overall_risk_score: int = 0
    risk_tier: str = "low"

    @property
    def flagged_clauses(self) -> list[ReviewedClause]:
        return [clause for clause in self.clauses if clause.risk_score > 0]


def segment_clauses(contract_text: str) -> list[tuple[str, str, str]]:
    """Split raw contract text into (section_number, title, body) tuples."""
    segments: list[tuple[str, str, str]] = []
    current_num = "0"
    current_title = "Preamble"
    current_lines: list[str] = []

    for line in contract_text.splitlines():
        header = _SECTION_RE.match(line)
        if header:
            body = "\n".join(current_lines).strip()
            if body:
                segments.append((current_num, current_title, body))
            current_num = header.group(1)
            current_title = header.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)

    tail = "\n".join(current_lines).strip()
    if tail:
        segments.append((current_num, current_title, tail))
    return segments


def classify_clause(title: str, body: str) -> str:
    """Assign the best-matching clause taxonomy label."""
    combined = f"{title} {body}".lower()
    best_type = "general"
    best_hits = 0
    for clause_type, keywords in _CLAUSE_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in combined)
        if hits > best_hits:
            best_hits = hits
            best_type = clause_type
    return best_type


def score_clause_risk(body: str) -> tuple[int, tuple[RiskSignal, ...]]:
    """Identify risk phrases and return a bounded risk score (0-100)."""
    lowered = body.lower()
    signals: list[RiskSignal] = []
    total = 0
    for phrase, code, weight in _HIGH_RISK_PATTERNS:
        if phrase in lowered:
            signals.append(RiskSignal(code=code, phrase=phrase, weight=weight))
            total += weight
    return min(100, total), tuple(signals)


def _tier_for_score(score: int) -> str:
    if score >= 60:
        return "high"
    if score >= 25:
        return "medium"
    return "low"


def review_contract(contract_text: str) -> ContractReviewReport:
    """Run full clause segmentation, classification, and risk scoring."""
    reviewed: list[ReviewedClause] = []
    present_types: set[str] = set()
    for section_num, title, body in segment_clauses(contract_text):
        clause_type = classify_clause(title, body)
        score, signals = score_clause_risk(body)
        present_types.add(clause_type)
        reviewed.append(
            ReviewedClause(
                section_number=section_num,
                title=title,
                clause_type=clause_type,
                body=body,
                risk_score=score,
                signals=signals,
            )
        )

    missing = [ctype for ctype in _MANDATORY_CLAUSE_TYPES if ctype not in present_types]
    max_clause_score = max((c.risk_score for c in reviewed), default=0)
    overall = min(100, max_clause_score + 10 * len(missing))
    return ContractReviewReport(
        clauses=reviewed,
        missing_mandatory=missing,
        overall_risk_score=overall,
        risk_tier=_tier_for_score(overall),
    )
