"""Tamper-evident ZIP audit bundle builder with SHA-256 manifest verification."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class BundleBuildResult:
    """In-memory ZIP evidence archive paired with manifest metadata."""

    archive_bytes: bytes
    manifest: dict[str, Any]
    archive_sha256: str


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_audit_bundle(
    files: dict[str, str | bytes],
    *,
    bundle_id: str,
    tenant_id: str,
    created_by: str = "edi-exporter",
) -> BundleBuildResult:
    """Package evidence files and a deterministic SHA-256 manifest into a ZIP."""
    if not files:
        raise ValueError("audit bundle must include at least one file")

    manifest_entries: list[dict[str, Any]] = []
    buffer = io.BytesIO()
    fixed_dt = (2026, 1, 1, 0, 0, 0)

    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_path in sorted(files):
            if rel_path.startswith(("/", "\\")) or ".." in rel_path.split("/"):
                raise ValueError(f"unsafe bundle path: {rel_path!r}")
            raw = files[rel_path]
            payload = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
            info = zipfile.ZipInfo(filename=rel_path, date_time=fixed_dt)
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, payload)
            manifest_entries.append(
                {
                    "path": rel_path,
                    "size_bytes": len(payload),
                    "sha256": _sha256_hex(payload),
                }
            )

        manifest: dict[str, Any] = {
            "schema_version": "1.0",
            "bundle_id": bundle_id,
            "tenant_id": tenant_id,
            "created_by": created_by,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "file_count": len(manifest_entries),
            "total_bytes": sum(item["size_bytes"] for item in manifest_entries),
            "entries": manifest_entries,
        }
        manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
        info = zipfile.ZipInfo(filename="manifest.json", date_time=fixed_dt)
        info.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(info, manifest_bytes)

    archive_bytes = buffer.getvalue()
    return BundleBuildResult(
        archive_bytes=archive_bytes,
        manifest=manifest,
        archive_sha256=_sha256_hex(archive_bytes),
    )


def verify_audit_bundle(archive_bytes: bytes) -> tuple[bool, list[str]]:
    """Verify every file inside a bundle ZIP matches its manifest SHA-256 digest."""
    errors: list[str] = []
    try:
        zf = zipfile.ZipFile(io.BytesIO(archive_bytes), mode="r")
    except zipfile.BadZipFile:
        return False, ["corrupt ZIP archive"]

    with zf:
        names = set(zf.namelist())
        if "manifest.json" not in names:
            return False, ["missing manifest.json"]
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        entries = manifest.get("entries", [])
        expected_paths = {e["path"] for e in entries}
        for extra in sorted(names - expected_paths - {"manifest.json"}):
            errors.append(f"unexpected unlisted file '{extra}'")
        for entry in entries:
            path = entry["path"]
            if path not in names:
                errors.append(f"missing file '{path}'")
                continue
            actual = _sha256_hex(zf.read(path))
            if actual != entry["sha256"]:
                errors.append(f"checksum mismatch for '{path}'")
    return len(errors) == 0, errors
