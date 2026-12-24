"""Shared validation contracts and issue aggregation utilities for EDI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


Severity = Literal["error", "warning", "info"]


@dataclass(frozen=True)
class ValidationIssue:
    """Single structured validation finding emitted by any EDI validator."""

    code: str
    message: str
    path: str = "$"
    severity: Severity = "error"

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "severity": self.severity,
            "path": self.path,
            "message": self.message,
        }


@dataclass
class ValidationReport:
    """Aggregated result of executing one or more validation rules."""

    validator: str
    issues: list[ValidationIssue] = field(default_factory=list)

    def add(
        self,
        code: str,
        message: str,
        *,
        path: str = "$",
        severity: Severity = "error",
    ) -> None:
        self.issues.append(ValidationIssue(code=code, message=message, path=path, severity=severity))

    @property
    def errors(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def merge(self, other: ValidationReport) -> None:
        self.issues.extend(other.issues)

    def to_dict(self) -> dict[str, object]:
        return {
            "validator": self.validator,
            "is_valid": self.is_valid,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "issues": [issue.to_dict() for issue in self.issues],
        }


def combine_reports(name: str, reports: list[ValidationReport]) -> ValidationReport:
    """Merge multiple ValidationReport objects into a single composite report."""
    combined = ValidationReport(validator=name)
    for report in reports:
        combined.merge(report)
    return combined


def format_report_text(report: ValidationReport) -> str:
    """Render a compact human-readable validation summary."""
    status = "PASS" if report.is_valid else "FAIL"
    lines = [
        f"[{status}] {report.validator}: {len(report.errors)} error(s), {len(report.warnings)} warning(s)"
    ]
    for issue in report.issues:
        lines.append(f"  - [{issue.severity.upper()}] {issue.code} ({issue.path}): {issue.message}")
    return "\n".join(lines)


__all__ = [
    "Severity",
    "ValidationIssue",
    "ValidationReport",
    "combine_reports",
    "format_report_text",
]
