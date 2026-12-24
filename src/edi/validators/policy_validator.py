"""Validator for declarative RBAC access policies and residency constraints."""

from __future__ import annotations

import re
from typing import Any

from edi.validators import ValidationReport


_ALLOWED_EFFECTS: frozenset[str] = frozenset({"allow", "deny"})
_ACTION_RE = re.compile(r"^(?:\*|[a-z][a-z0-9_]*:(?:\*|[a-z][a-z0-9_]*))$")
_KNOWN_REGIONS: frozenset[str] = frozenset(
    {"us-east-1", "us-west-2", "eu-west-1", "eu-central-1", "ap-southeast-1"}
)


def validate_policy_document(policy: dict[str, Any]) -> ValidationReport:
    """Validate policy syntax, wildcard hygiene, shadowing, and residency rules."""
    report = ValidationReport(validator="policy_validator")
    if not isinstance(policy, dict):
        report.add("POL_NOT_OBJECT", "policy must be a JSON object")
        return report

    policy_id = policy.get("policy_id")
    if not isinstance(policy_id, str) or not policy_id.strip():
        report.add("POL_MISSING_ID", "policy_id must be a non-empty string", path="$.policy_id")

    region = policy.get("data_region")
    if region is not None and region not in _KNOWN_REGIONS:
        report.add(
            "POL_UNKNOWN_REGION",
            f"data_region '{region}' is not in approved region catalog",
            path="$.data_region",
        )

    statements = policy.get("statements")
    if not isinstance(statements, list) or not statements:
        report.add("POL_EMPTY_STATEMENTS", "statements must be a non-empty list", path="$.statements")
        return report

    seen_sids: set[str] = set()
    seen_broad_allow = False
    for idx, stmt in enumerate(statements):
        path = f"$.statements[{idx}]"
        if not isinstance(stmt, dict):
            report.add("POL_STMT_NOT_OBJECT", "statement must be an object", path=path)
            continue

        sid = stmt.get("sid")
        if isinstance(sid, str):
            if sid in seen_sids:
                report.add("POL_DUPLICATE_SID", f"duplicate statement sid '{sid}'", path=f"{path}.sid")
            seen_sids.add(sid)

        effect = stmt.get("effect")
        if effect not in _ALLOWED_EFFECTS:
            report.add(
                "POL_BAD_EFFECT",
                f"effect must be 'allow' or 'deny', got {effect!r}",
                path=f"{path}.effect",
            )

        roles = stmt.get("roles")
        if not isinstance(roles, list) or not roles or not all(isinstance(r, str) and r for r in roles):
            report.add("POL_BAD_ROLES", "roles must be a non-empty list of strings", path=f"{path}.roles")

        actions = stmt.get("actions")
        if not isinstance(actions, list) or not actions:
            report.add("POL_BAD_ACTIONS", "actions must be a non-empty list", path=f"{path}.actions")
            continue

        for a_idx, action in enumerate(actions):
            if not isinstance(action, str) or not _ACTION_RE.match(action):
                report.add(
                    "POL_INVALID_ACTION",
                    f"invalid action pattern {action!r}",
                    path=f"{path}.actions[{a_idx}]",
                )
            elif effect == "allow" and action == "*":
                seen_broad_allow = True
                report.add(
                    "POL_WILDCARD_ALLOW",
                    "overly permissive wildcard '*' allow rule detected",
                    path=f"{path}.actions[{a_idx}]",
                    severity="warning",
                )

        if effect == "deny" and seen_broad_allow and roles == ["*"]:
            report.add(
                "POL_PRECEDENCE_REVIEW",
                "deny-all statement appears after a wildcard allow; confirm explicit deny precedence",
                path=path,
                severity="info",
            )

    return report
