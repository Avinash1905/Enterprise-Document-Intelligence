"""Enterprise Document Intelligence (EDI) top-level package.

Provides package metadata, version parsing, and lightweight runtime information
without eagerly importing optional connector dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata
import platform
import sys
from typing import Any

__all__ = [
    "PackageInfo",
    "__app_name__",
    "__package_name__",
    "__version__",
    "get_package_info",
    "get_version_tuple",
]

__app_name__: str = "Enterprise Document Intelligence"
__package_name__: str = "enterprise-document-intelligence"
__version__: str = "0.1.0"


@dataclass(frozen=True, slots=True)
class PackageInfo:
    """Immutable snapshot of package and Python runtime metadata."""

    app_name: str
    package_name: str
    version: str
    python_version: str
    platform_info: str
    installed_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize package information to a JSON-compatible dictionary."""
        return {
            "app_name": self.app_name,
            "package_name": self.package_name,
            "version": self.version,
            "python_version": self.python_version,
            "platform": self.platform_info,
            "installed_version": self.installed_version,
        }


def _resolve_installed_version() -> str | None:
    try:
        return metadata.version(__package_name__)
    except metadata.PackageNotFoundError:
        return None


def get_version_tuple(version_str: str | None = None) -> tuple[int, ...]:
    """Parse a semantic version string into an integer tuple.

    Pre-release and build metadata suffixes (such as ``-alpha.1`` or ``+build``)
    are stripped before extracting numeric components.
    """
    raw = (version_str or __version__).strip()
    core = raw.split("+", 1)[0].split("-", 1)[0]
    parts: list[int] = []
    for segment in core.split("."):
        digits = "".join(ch for ch in segment if ch.isdigit())
        if not digits:
            raise ValueError(f"Invalid version segment {segment!r} in version {raw!r}")
        parts.append(int(digits))
    if not parts:
        raise ValueError(f"Cannot parse empty version string {raw!r}")
    return tuple(parts)


def get_package_info() -> PackageInfo:
    """Return runtime and package metadata for diagnostics and health endpoints."""
    return PackageInfo(
        app_name=__app_name__,
        package_name=__package_name__,
        version=__version__,
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        platform_info=platform.platform(),
        installed_version=_resolve_installed_version(),
    )
