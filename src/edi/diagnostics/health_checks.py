"""Liveness, readiness, filesystem, and runtime health probes for EDI."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from edi.diagnostics import DiagnosticReport, DiagnosticStatus, run_diagnostic_checks


def check_python_runtime(
    min_version: tuple[int, int] = (3, 10),
) -> tuple[DiagnosticStatus, str, dict[str, Any]]:
    """Verify interpreter satisfies minimum supported Python version."""
    current = (sys.version_info.major, sys.version_info.minor, sys.version_info.micro)
    details = {"python_version": ".".join(map(str, current)), "min_required": f"{min_version[0]}.{min_version[1]}"}
    if current[:2] < min_version:
        return "fail", f"Python {details['python_version']} < required {details['min_required']}", details
    return "ok", f"Python {details['python_version']} supported", details


def check_disk_headroom(
    target_path: str | Path = ".",
    *,
    warn_free_mb: float = 512.0,
    fail_free_mb: float = 128.0,
) -> tuple[DiagnosticStatus, str, dict[str, Any]]:
    """Check free disk space available on the volume hosting target_path."""
    usage = shutil.disk_usage(Path(target_path))
    free_mb = round(usage.free / (1024 * 1024), 2)
    total_mb = round(usage.total / (1024 * 1024), 2)
    details = {"path": str(target_path), "free_mb": free_mb, "total_mb": total_mb}
    if free_mb < fail_free_mb:
        return "fail", f"critically low disk space: {free_mb} MB free", details
    if free_mb < warn_free_mb:
        return "degraded", f"low disk headroom: {free_mb} MB free", details
    return "ok", f"{free_mb} MB free", details


def check_temp_directory_writable() -> tuple[DiagnosticStatus, str, dict[str, Any]]:
    """Verify the process can create, write, read, and remove temporary files."""
    probe_text = "edi-health-probe"
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as handle:
        handle.write(probe_text)
        handle.seek(0)
        read_back = handle.read()
    ok = read_back == probe_text
    return ("ok" if ok else "fail"), ("temp storage writable" if ok else "temp roundtrip mismatch"), {"ok": ok}


def check_directory_exists(path: str | Path, *, label: str) -> tuple[DiagnosticStatus, str, dict[str, Any]]:
    """Check whether a required runtime directory exists and is accessible."""
    resolved = Path(path)
    exists = resolved.exists() and resolved.is_dir()
    details = {"label": label, "path": str(resolved), "exists": exists}
    if not exists:
        return "degraded", f"directory missing: {resolved}", details
    return "ok", f"directory accessible: {resolved}", details


def run_readiness_suite(
    *,
    storage_path: str | Path = ".",
    required_dirs: dict[str, str | Path] | None = None,
) -> DiagnosticReport:
    """Execute the default EDI readiness health-check suite."""
    probes: list[tuple[str, Any]] = [
        ("python_runtime", check_python_runtime),
        ("disk_headroom", lambda: check_disk_headroom(storage_path)),
        ("temp_writable", check_temp_directory_writable),
    ]
    for label, dir_path in sorted((required_dirs or {}).items()):
        probes.append((f"dir:{label}", lambda p=dir_path, lbl=label: check_directory_exists(p, label=lbl)))
    return run_diagnostic_checks(probes)
