"""Validator evaluating runtime service metrics against SLA/SLO budgets."""

from __future__ import annotations

from dataclasses import dataclass

from edi.validators import ValidationReport


@dataclass(frozen=True)
class SlaTarget:
    """Service-level objective thresholds for a single EDI component."""

    service: str
    max_p95_ms: float
    max_p99_ms: float
    max_error_rate: float
    min_availability: float
    min_throughput_rps: float = 0.0


@dataclass(frozen=True)
class ObservedMetrics:
    """Observed telemetry snapshot evaluated against an SlaTarget."""

    service: str
    p95_ms: float
    p99_ms: float
    error_rate: float
    availability: float
    throughput_rps: float = 0.0


def error_budget_remaining(target: SlaTarget, observed: ObservedMetrics) -> float:
    """Return fraction of allowed downtime/error budget remaining in [0, 1]."""
    allowed = 1.0 - target.min_availability
    if allowed <= 0.0:
        return 0.0 if observed.availability < 1.0 else 1.0
    consumed = max(0.0, 1.0 - observed.availability)
    return round(max(0.0, 1.0 - consumed / allowed), 4)


def validate_sla_snapshot(target: SlaTarget, observed: ObservedMetrics) -> ValidationReport:
    """Check one telemetry snapshot against its declared SLA target."""
    report = ValidationReport(validator=f"sla_validator:{target.service}")
    path = f"$.services[{target.service}]"

    if target.service != observed.service:
        report.add(
            "SLA_SERVICE_MISMATCH",
            f"target service '{target.service}' != observed '{observed.service}'",
            path=path,
        )

    if observed.p95_ms > observed.p99_ms:
        report.add(
            "SLA_INCONSISTENT_PERCENTILES",
            f"p95 ({observed.p95_ms}ms) exceeds p99 ({observed.p99_ms}ms)",
            path=path,
        )
    if observed.p95_ms > target.max_p95_ms:
        report.add(
            "SLA_P95_BREACH",
            f"p95 latency {observed.p95_ms:.1f}ms > limit {target.max_p95_ms:.1f}ms",
            path=f"{path}.p95_ms",
        )
    if observed.p99_ms > target.max_p99_ms:
        report.add(
            "SLA_P99_BREACH",
            f"p99 latency {observed.p99_ms:.1f}ms > limit {target.max_p99_ms:.1f}ms",
            path=f"{path}.p99_ms",
        )

    if observed.error_rate > target.max_error_rate:
        report.add(
            "SLA_ERROR_RATE_BREACH",
            f"error_rate {observed.error_rate:.4f} > limit {target.max_error_rate:.4f}",
            path=f"{path}.error_rate",
        )
    if observed.availability < target.min_availability:
        report.add(
            "SLA_AVAILABILITY_BREACH",
            f"availability {observed.availability:.5f} < target {target.min_availability:.5f}",
            path=f"{path}.availability",
        )
    else:
        remaining = error_budget_remaining(target, observed)
        if remaining < 0.2:
            report.add(
                "SLA_ERROR_BUDGET_LOW",
                f"remaining error budget is only {remaining * 100:.1f}%",
                path=f"{path}.availability",
                severity="warning",
            )

    if target.min_throughput_rps > 0 and observed.throughput_rps < target.min_throughput_rps:
        report.add(
            "SLA_LOW_THROUGHPUT",
            f"throughput {observed.throughput_rps:.2f} rps < floor {target.min_throughput_rps:.2f} rps",
            path=f"{path}.throughput_rps",
            severity="warning",
        )
    return report


def validate_all_slas(
    targets: dict[str, SlaTarget],
    observations: dict[str, ObservedMetrics],
) -> ValidationReport:
    """Validate a fleet of services and flag missing telemetry snapshots."""
    combined = ValidationReport(validator="sla_validator")
    for service, target in sorted(targets.items()):
        obs = observations.get(service)
        if obs is None:
            combined.add(
                "SLA_MISSING_TELEMETRY",
                f"no telemetry snapshot received for service '{service}'",
                path=f"$.services[{service}]",
            )
            continue
        combined.merge(validate_sla_snapshot(target, obs))
    return combined
