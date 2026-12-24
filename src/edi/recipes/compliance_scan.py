"""Declarative compliance scanning recipe for GDPR, SOC2, and internal policies."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable


@dataclass(frozen=True)
class ComplianceRule:
    """Single policy check evaluated against a document's text and metadata."""

    rule_id: str
    framework: str
    severity: str
    description: str
    mode: str  # "require_pattern" | "forbid_pattern" | "require_metadata"
    pattern: str
    metadata_key: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"require_pattern", "forbid_pattern", "require_metadata"}:
            raise ValueError(f"unsupported rule mode: {self.mode!r}")


@dataclass(frozen=True)
class ComplianceDocument:
    """Lightweight document envelope consumed by the compliance scanner."""

    doc_id: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ComplianceFinding:
    """Violation detected for a specific (document, rule) pair."""

    doc_id: str
    rule_id: str
    framework: str
    severity: str
    message: str
    excerpt: str | None = None


@dataclass
class ComplianceScorecard:
    """Aggregated compliance posture summary across scanned documents."""

    documents_scanned: int
    rules_evaluated: int
    findings: list[ComplianceFinding] = field(default_factory=list)
    by_severity: dict[str, int] = field(default_factory=dict)
    by_framework: dict[str, int] = field(default_factory=dict)
    pass_rate: float = 1.0


DEFAULT_RULES: tuple[ComplianceRule, ...] = (
    ComplianceRule(
        rule_id="GDPR-001",
        framework="GDPR",
        severity="high",
        description="Personal data documents must declare a lawful basis metadata tag.",
        mode="require_metadata",
        pattern=r".+",
        metadata_key="lawful_basis",
    ),
    ComplianceRule(
        rule_id="GDPR-002",
        framework="GDPR",
        severity="medium",
        description="Documents must specify a retention period.",
        mode="require_metadata",
        pattern=r"^\d+d$",
        metadata_key="retention_ttl",
    ),
    ComplianceRule(
        rule_id="SEC-001",
        framework="SOC2",
        severity="critical",
        description="Documents must not contain unmasked API bearer secrets.",
        mode="forbid_pattern",
        pattern=r"(?:sk-[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})",
    ),
    ComplianceRule(
        rule_id="DOC-001",
        framework="INTERNAL",
        severity="low",
        description="Controlled policy documents must include a classification marker.",
        mode="require_pattern",
        pattern=r"\b(?:PUBLIC|INTERNAL|CONFIDENTIAL|RESTRICTED)\b",
    ),
)


def evaluate_rule(doc: ComplianceDocument, rule: ComplianceRule) -> ComplianceFinding | None:
    """Evaluate a single ComplianceRule against one ComplianceDocument."""
    if rule.mode == "require_metadata":
        key = rule.metadata_key or ""
        value = doc.metadata.get(key, "")
        if not value or not re.search(rule.pattern, value):
            return ComplianceFinding(
                doc_id=doc.doc_id,
                rule_id=rule.rule_id,
                framework=rule.framework,
                severity=rule.severity,
                message=f"metadata '{key}' missing or failed pattern '{rule.pattern}'",
            )
        return None

    compiled = re.compile(rule.pattern)
    match = compiled.search(doc.text)
    if rule.mode == "require_pattern" and not match:
        return ComplianceFinding(
            doc_id=doc.doc_id,
            rule_id=rule.rule_id,
            framework=rule.framework,
            severity=rule.severity,
            message=f"required pattern not found: {rule.description}",
        )
    if rule.mode == "forbid_pattern" and match:
        start = max(0, match.start() - 12)
        end = min(len(doc.text), match.end() + 12)
        excerpt = doc.text[start:end].replace(match.group(0), "[REDACTED_MATCH]")
        return ComplianceFinding(
            doc_id=doc.doc_id,
            rule_id=rule.rule_id,
            framework=rule.framework,
            severity=rule.severity,
            message=f"forbidden pattern matched: {rule.description}",
            excerpt=excerpt,
        )
    return None


def scan_corpus(
    documents: Iterable[ComplianceDocument],
    rules: Iterable[ComplianceRule] = DEFAULT_RULES,
) -> ComplianceScorecard:
    """Scan documents against rules and return findings with a pass-rate scorecard."""
    doc_list = list(documents)
    rule_list = list(rules)
    findings: list[ComplianceFinding] = []
    by_severity: dict[str, int] = {}
    by_framework: dict[str, int] = {}

    for doc in doc_list:
        for rule in rule_list:
            finding = evaluate_rule(doc, rule)
            if finding is not None:
                findings.append(finding)
                by_severity[finding.severity] = by_severity.get(finding.severity, 0) + 1
                by_framework[finding.framework] = by_framework.get(finding.framework, 0) + 1

    total_checks = len(doc_list) * len(rule_list)
    passed_checks = total_checks - len(findings)
    pass_rate = round(passed_checks / total_checks, 4) if total_checks > 0 else 1.0
    return ComplianceScorecard(
        documents_scanned=len(doc_list),
        rules_evaluated=len(rule_list),
        findings=findings,
        by_severity=by_severity,
        by_framework=by_framework,
        pass_rate=pass_rate,
    )
