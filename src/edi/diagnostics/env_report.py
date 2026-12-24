"""Generates support-safe, secret-redacted runtime environment reports."""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from typing import Any


_SENSITIVE_KEY_MARKERS: tuple[str, ...] = (
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "API_KEY",
    "PRIVATE_KEY",
    "CREDENTIAL",
    "AUTH",
    "COOKIE",
)


def is_sensitive_env_key(key: str) -> bool:
    """Return True if an environment variable name likely holds a secret."""
    upper = key.upper()
    return any(marker in upper for marker in _SENSITIVE_KEY_MARKERS)


def collect_redacted_env(
    *,
    prefixes: tuple[str, ...] = ("EDI_", "PYTHON", "LC_", "LANG"),
    environ: dict[str, str] | None = None,
) -> dict[str, str]:
    """Filter environment variables by prefix and mask secret-bearing values."""
    source = environ if environ is not None else dict(os.environ)
    collected: dict[str, str] = {}
    for key in sorted(source):
        if prefixes and not any(key.startswith(prefix) for prefix in prefixes):
            continue
        if is_sensitive_env_key(key):
            collected[key] = "[REDACTED]"
        else:
            collected[key] = source[key]
    return collected


def collect_system_info() -> dict[str, Any]:
    """Collect interpreter, OS, CPU count, and tool availability metadata."""
    usage = shutil.disk_usage(".")
    tools = {
        name: bool(shutil.which(name))
        for name in ("git", "python", "python3", "docker", "tesseract")
    }
    return {
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "disk_free_gb": round(usage.free / (1024**3), 2),
        "tools_available": tools,
    }


def build_env_report(
    *,
    prefixes: tuple[str, ...] = ("EDI_", "PYTHON", "LC_", "LANG"),
) -> dict[str, Any]:
    """Assemble a complete secret-redacted diagnostic environment snapshot."""
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "system": collect_system_info(),
        "environment": collect_redacted_env(prefixes=prefixes),
    }


def format_env_report_text(report: dict[str, Any]) -> str:
    """Render an environment snapshot as concise key-value text."""
    sys_info = report.get("system", {})
    lines = [
        f"Generated: {report.get('generated_at', '')}",
        f"Python: {sys_info.get('python_version')} ({sys_info.get('python_implementation')})",
        f"Platform: {sys_info.get('platform')} [{sys_info.get('machine')}]",
        f"CPUs: {sys_info.get('cpu_count')} | Free disk: {sys_info.get('disk_free_gb')} GB",
        "Tools: " + ", ".join(
            f"{k}={'yes' if v else 'no'}" for k, v in sorted((sys_info.get("tools_available") or {}).items())
        ),
        "Environment:",
    ]
    env = report.get("environment") or {}
    if not env:
        lines.append("  (none matched)")
    else:
        for key, value in sorted(env.items()):
            lines.append(f"  {key}={value}")
    return "\n".join(lines)


def export_env_report_json() -> str:
    """Return a JSON string containing the redacted environment report."""
    return json.dumps(build_env_report(), indent=2, sort_keys=True)
