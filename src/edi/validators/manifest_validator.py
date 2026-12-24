"""Validator for EDI ingestion batch manifests, checksums, and totals."""

from __future__ import annotations

import re
from typing import Any

from edi.validators import ValidationReport


_HEX_SHA256_RE = re.compile(r"^[a-fA-F0-9]{64}$")
_SUPPORTED_VERSIONS: frozenset[str] = frozenset({"1.0", "1.1", "2.0"})


def validate_manifest(
    manifest: dict[str, Any],
    *,
    actual_checksums: dict[str, str] | None = None,
    max_file_bytes: int = 100 * 1024 * 1024,
) -> ValidationReport:
    """Validate batch manifest structure, file sizes, uniqueness, and digests."""
    report = ValidationReport(validator="manifest_validator")
    if not isinstance(manifest, dict):
        report.add("MAN_NOT_OBJECT", "manifest must be a JSON object")
        return report

    version = str(manifest.get("schema_version", ""))
    if version not in _SUPPORTED_VERSIONS:
        report.add(
            "MAN_UNSUPPORTED_VERSION",
            f"unsupported schema_version {version!r}; expected one of {sorted(_SUPPORTED_VERSIONS)}",
            path="$.schema_version",
        )

    batch_id = manifest.get("batch_id")
    if not isinstance(batch_id, str) or not batch_id.strip():
        report.add("MAN_MISSING_BATCH_ID", "batch_id must be a non-empty string", path="$.batch_id")

    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        report.add("MAN_INVALID_ENTRIES", "entries must be a non-empty list", path="$.entries")
        return report

    seen_paths: set[str] = set()
    computed_total_bytes = 0

    for idx, entry in enumerate(entries):
        path = f"$.entries[{idx}]"
        if not isinstance(entry, dict):
            report.add("MAN_ENTRY_NOT_OBJECT", "entry must be an object", path=path)
            continue

        rel_path = entry.get("path")
        if not isinstance(rel_path, str) or not rel_path.strip():
            report.add("MAN_ENTRY_BAD_PATH", "entry path must be a non-empty string", path=f"{path}.path")
        elif rel_path.startswith(("/", "\\")) or ".." in rel_path.split("/"):
            report.add("MAN_ENTRY_UNSAFE_PATH", f"unsafe relative path '{rel_path}'", path=f"{path}.path")
        elif rel_path in seen_paths:
            report.add("MAN_DUPLICATE_PATH", f"duplicate entry path '{rel_path}'", path=f"{path}.path")
        else:
            seen_paths.add(rel_path)

        size_bytes = entry.get("size_bytes")
        if not isinstance(size_bytes, int) or isinstance(size_bytes, bool) or size_bytes < 0:
            report.add("MAN_BAD_SIZE", "size_bytes must be a non-negative integer", path=f"{path}.size_bytes")
        else:
            computed_total_bytes += size_bytes
            if size_bytes > max_file_bytes:
                report.add(
                    "MAN_FILE_TOO_LARGE",
                    f"file exceeds max_file_bytes ({size_bytes} > {max_file_bytes})",
                    path=f"{path}.size_bytes",
                    severity="warning",
                )

        sha256 = entry.get("sha256")
        if not isinstance(sha256, str) or not _HEX_SHA256_RE.match(sha256):
            report.add("MAN_BAD_SHA256", "sha256 must be a 64-character hex digest", path=f"{path}.sha256")
        elif actual_checksums and isinstance(rel_path, str) and rel_path in actual_checksums:
            if actual_checksums[rel_path].lower() != sha256.lower():
                report.add(
                    "MAN_CHECKSUM_MISMATCH",
                    f"checksum mismatch for '{rel_path}'",
                    path=f"{path}.sha256",
                )

    declared_count = manifest.get("file_count")
    if declared_count is not None and declared_count != len(entries):
        report.add(
            "MAN_COUNT_MISMATCH",
            f"declared file_count ({declared_count}) != actual ({len(entries)})",
            path="$.file_count",
        )

    declared_bytes = manifest.get("total_bytes")
    if declared_bytes is not None and declared_bytes != computed_total_bytes:
        report.add(
            "MAN_BYTES_MISMATCH",
            f"declared total_bytes ({declared_bytes}) != actual ({computed_total_bytes})",
            path="$.total_bytes",
        )

    return report
