"""Shared diagnostic result types and suite runner for EDI operations."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal


DiagnosticStatus = Literal["ok", "degraded", "fail"]


@dataclass(frozen=True)
class DiagnosticResult:
    """Single executed diagnostic check outcome."""

    name: str
    status: DiagnosticStatus
    duration_ms: float
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "duration_ms": self.duration_ms,
            "message": self.message,
            "details": self.details,
        }


@dataclass
class DiagnosticReport:
    """Aggregate outcome across multiple diagnostic checks."""

    results: list[DiagnosticResult] = field(default_factory=list)

    @property
    def overall_status(self) -> DiagnosticStatus:
        if any(r.status == "fail" for r in self.results):
            return "fail"
        if any(r.status == "degraded" for r in self.results):
            return "degraded"
        return "ok"

    @property
    def total_duration_ms(self) -> float:
        return round(sum(r.duration_ms for r in self.results), 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "total_duration_ms": self.total_duration_ms,
            "check_count": len(self.results),
            "results": [r.to_dict() for r in self.results],
        }


def run_diagnostic_checks(
    checks: list[tuple[str, Callable[[], tuple[DiagnosticStatus, str, dict[str, Any]]]]],
) -> DiagnosticReport:
    """Execute named diagnostic probes and safely capture unexpected failures."""
    report = DiagnosticReport()
    for name, fn in checks:
        start = time.perf_counter()
        try:
            status, message, details = fn()
        except Exception as exc:  # noqa: BLE001
            elapsed = round((time.perf_counter() - start) * 1000.0, 3)
            report.results.append(
                DiagnosticResult(
                    name=name,
                    status="fail",
                    duration_ms=elapsed,
                    message=f"unexpected error: {exc}",
                    details={"error_type": type(exc).__name__},
                )
            )
            continue
        elapsed = round((time.perf_counter() - start) * 1000.0, 3)
        report.results.append(
            DiagnosticResult(
                name=name,
                status=status,
                duration_ms=elapsed,
                message=message,
                details=details,
            )
        )
    return report


__all__ = [
    "DiagnosticReport",
    "DiagnosticResult",
    "DiagnosticStatus",
    "run_diagnostic_checks",
]
