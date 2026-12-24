"""Audits installed Python distributions and flags unpinned or missing requirements."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import re
from dataclasses import dataclass, field


_REQ_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:([=<>!~]=?)\s*([0-9A-Za-z.*+-]+))?")


@dataclass(frozen=True)
class DependencyStatus:
    """Observed status of a single declared package requirement."""

    package: str
    required_spec: str
    installed_version: str | None
    status: str  # "ok" | "missing" | "version_mismatch" | "unpinned"


@dataclass
class DependencyAuditReport:
    """Summary of dependency verification against requirement lines."""

    items: list[DependencyStatus] = field(default_factory=list)

    @property
    def missing(self) -> list[DependencyStatus]:
        return [item for item in self.items if item.status == "missing"]

    @property
    def mismatches(self) -> list[DependencyStatus]:
        return [item for item in self.items if item.status == "version_mismatch"]

    @property
    def unpinned(self) -> list[DependencyStatus]:
        return [item for item in self.items if item.status == "unpinned"]

    @property
    def healthy(self) -> bool:
        return not self.missing and not self.mismatches


def _parse_version_tuple(raw: str) -> tuple[int, ...]:
    nums: list[int] = []
    for part in raw.split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        nums.append(int(digits))
    return tuple(nums)


def _satisfies(installed: str, operator: str, target: str) -> bool:
    inst = _parse_version_tuple(installed)
    req = _parse_version_tuple(target)
    if not inst or not req:
        return installed == target
    length = max(len(inst), len(req))
    inst_pad = inst + (0,) * (length - len(inst))
    req_pad = req + (0,) * (length - len(req))
    if operator == "==":
        return inst_pad == req_pad
    if operator == "!=":
        return inst_pad != req_pad
    if operator == ">=":
        return inst_pad >= req_pad
    if operator == ">":
        return inst_pad > req_pad
    if operator == "<=":
        return inst_pad <= req_pad
    if operator == "<":
        return inst_pad < req_pad
    if operator == "~=":
        return inst_pad >= req_pad and inst_pad[: max(1, len(req) - 1)] == req_pad[: max(1, len(req) - 1)]
    return True


def audit_requirements(
    requirement_lines: list[str],
    *,
    installed_map: dict[str, str] | None = None,
) -> DependencyAuditReport:
    """Check requirement strings against installed packages (or a supplied map)."""
    report = DependencyAuditReport()
    for raw_line in requirement_lines:
        stripped = raw_line.split("#", 1)[0].strip()
        if not stripped or stripped.startswith("-"):
            continue
        match = _REQ_RE.match(stripped)
        if not match:
            continue
        pkg, op, target = match.group(1), match.group(2), match.group(3)
        norm_pkg = pkg.lower().replace("_", "-")

        if installed_map is not None:
            installed_ver = installed_map.get(pkg) or installed_map.get(norm_pkg)
        else:
            try:
                installed_ver = importlib_metadata.version(pkg)
            except importlib_metadata.PackageNotFoundError:
                installed_ver = None

        if installed_ver is None:
            report.items.append(DependencyStatus(pkg, f"{op or ''}{target or ''}" or "*", None, "missing"))
        elif not op or not target:
            report.items.append(DependencyStatus(pkg, "*", installed_ver, "unpinned"))
        elif _satisfies(installed_ver, op, target):
            report.items.append(DependencyStatus(pkg, f"{op}{target}", installed_ver, "ok"))
        else:
            report.items.append(DependencyStatus(pkg, f"{op}{target}", installed_ver, "version_mismatch"))
    return report
