"""MIME magic-byte detection, virus-scan hooks, and quarantine storage."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
import json
from pathlib import Path
import socket
import struct
from typing import Protocol
from uuid import uuid4

from edi.core.cache import HashAlgorithm, compute_bytes_hash
from edi.core.models import Document, DocumentStatus, QuarantineRecord
from edi.core.utils import guess_mime_type, is_allowed_mime, normalize_mime_type, sanitize_filename, utc_now
from edi.ingestion.base import FetchedItem

__all__ = [
    "ClamAVScanner",
    "DocumentValidator",
    "EicarSignatureScanner",
    "MimeDetector",
    "QuarantineStore",
    "ScanResult",
    "ScanStatus",
    "ValidationIssue",
    "ValidationResult",
    "VirusScanner",
]

_EICAR_TEST_SIGNATURE = b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
_MAGIC_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"%PDF-", "application/pdf"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
    (b"\x25\x21PS", "application/postscript"),
    (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "application/x-ole-storage"),
    (b"PK\x03\x04", "application/zip"),
    (b"Rar!\x1a\x07", "application/vnd.rar"),
    (b"\x1f\x8b", "application/gzip"),
    (b"MZ", "application/x-msdownload"),
    (b"\x7fELF", "application/x-elf"),
)
_OFFICE_ZIP_MARKERS: tuple[tuple[bytes, str], ...] = (
    (b"word/", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    (b"xl/", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    (b"ppt/", "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
)
_DANGEROUS_MIMES = frozenset(
    {
        "application/x-msdownload",
        "application/x-elf",
        "application/x-sh",
        "application/x-executable",
    }
)


class ScanStatus(StrEnum):
    """Result classification emitted by a :class:`VirusScanner`."""

    CLEAN = "clean"
    INFECTED = "infected"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class ScanResult:
    """Outcome of a single malware scan invocation."""

    status: ScanStatus
    scanner_name: str
    signature: str | None = None
    message: str = ""


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """Structured violation discovered while validating an ingested document."""

    code: str
    message: str
    severity: str = "error"


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Aggregate verdict returned by :meth:`DocumentValidator.validate`."""

    valid: bool
    detected_mime: str
    issues: tuple[ValidationIssue, ...] = ()
    scan_result: ScanResult | None = None
    quarantine_record: QuarantineRecord | None = None


class VirusScanner(Protocol):
    """Pluggable antivirus scanning interface."""

    name: str

    def scan_bytes(self, data: bytes, *, filename: str = "") -> ScanResult: ...


class EicarSignatureScanner:
    """Lightweight deterministic scanner detecting the standard EICAR test string."""

    name = "eicar_signature"

    def scan_bytes(self, data: bytes, *, filename: str = "") -> ScanResult:  # noqa: ARG002
        if _EICAR_TEST_SIGNATURE in data:
            return ScanResult(
                status=ScanStatus.INFECTED,
                scanner_name=self.name,
                signature="EICAR-Test-File",
                message="EICAR antivirus test signature detected",
            )
        return ScanResult(status=ScanStatus.CLEAN, scanner_name=self.name, message="ok")


class ClamAVScanner:
    """Optional ClamAV ``clamd`` INSTREAM TCP scanner with safe error reporting."""

    name = "clamav"

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 3310,
        *,
        timeout_seconds: float = 10.0,
        chunk_size: int = 32 * 1024,
    ) -> None:
        self.host = host
        self.port = port
        self.timeout_seconds = timeout_seconds
        self.chunk_size = chunk_size

    def scan_bytes(self, data: bytes, *, filename: str = "") -> ScanResult:  # noqa: ARG002
        try:
            with socket.create_connection((self.host, self.port), timeout=self.timeout_seconds) as sock:
                sock.sendall(b"zINSTREAM\0")
                for offset in range(0, len(data), self.chunk_size):
                    chunk = data[offset : offset + self.chunk_size]
                    sock.sendall(struct.pack("!I", len(chunk)) + chunk)
                sock.sendall(struct.pack("!I", 0))
                response = sock.recv(4096).decode("utf-8", errors="replace").strip("\x00\r\n ")
        except OSError as exc:
            return ScanResult(
                status=ScanStatus.ERROR,
                scanner_name=self.name,
                message=f"ClamAV connection error: {exc}",
            )

        if response.endswith("OK"):
            return ScanResult(status=ScanStatus.CLEAN, scanner_name=self.name, message=response)
        if "FOUND" in response:
            sig = response.split(":", 1)[-1].replace("FOUND", "").strip()
            return ScanResult(
                status=ScanStatus.INFECTED,
                scanner_name=self.name,
                signature=sig or "unknown",
                message=response,
            )
        return ScanResult(status=ScanStatus.ERROR, scanner_name=self.name, message=response)


class MimeDetector:
    """Detects document MIME types using magic bytes with text/filename fallback."""

    def detect(self, data: bytes, *, filename: str = "") -> str:
        if not data:
            return guess_mime_type(filename) if filename else "application/octet-stream"

        if data.startswith(b"RIFF") and len(data) >= 12 and data[8:12] == b"WEBP":
            return "image/webp"

        for magic, mime in _MAGIC_SIGNATURES:
            if data.startswith(magic):
                if mime == "application/zip":
                    probe = data[:8192]
                    for marker, office_mime in _OFFICE_ZIP_MARKERS:
                        if marker in probe:
                            return office_mime
                return mime

        sample = data[:1024]
        if self._looks_like_text(sample):
            stripped = sample.lstrip()
            if stripped.startswith((b"{", b"[")):
                try:
                    json.loads(data.decode("utf-8"))
                except Exception:
                    pass
                else:
                    return "application/json"
            if stripped.startswith(b"<?xml") or stripped.startswith(b"<xml"):
                return "application/xml"
            guessed = guess_mime_type(filename) if filename else "text/plain"
            return guessed if guessed.startswith("text/") else "text/plain"

        return guess_mime_type(filename) if filename else "application/octet-stream"

    @staticmethod
    def _looks_like_text(sample: bytes) -> bool:
        if b"\x00" in sample:
            return False
        try:
            sample.decode("utf-8")
        except UnicodeDecodeError:
            return False
        return True


class QuarantineStore:
    """Isolated local quarantine store writing payloads and JSON sidecar manifests."""

    def __init__(self, root_dir: str | Path = "./quarantine") -> None:
        self.root_dir = Path(root_dir).resolve()

    def quarantine(
        self,
        *,
        filename: str,
        content: bytes,
        reason: str,
        issues: tuple[str, ...] = (),
        tenant_id: str = "default",
        sha256: str | None = None,
    ) -> QuarantineRecord:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        qid = f"q_{uuid4().hex[:16]}"
        safe_name = sanitize_filename(filename)
        digest = sha256 or compute_bytes_hash(content, algorithm=HashAlgorithm.SHA256)

        payload_path = self.root_dir / f"{qid}.bin"
        manifest_path = self.root_dir / f"{qid}.json"
        payload_path.write_bytes(content)

        record = QuarantineRecord(
            quarantine_id=qid,
            original_filename=safe_name,
            sha256=digest,
            quarantine_path=str(payload_path),
            reason=reason,
            issues=issues,
            tenant_id=tenant_id,
            quarantined_at=utc_now(),
        )
        manifest_path.write_text(json.dumps(record.to_dict(), indent=2), encoding="utf-8")
        return record


class DocumentValidator:
    """Validates size, magic-byte MIME type, and malware scan status; quarantines failures."""

    def __init__(
        self,
        *,
        allowed_mime_types: tuple[str, ...] = (),
        max_file_size_bytes: int = 100 * 1024 * 1024,
        scanner: VirusScanner | None = None,
        quarantine_store: QuarantineStore | None = None,
        fail_on_scan_error: bool = True,
        mime_detector: MimeDetector | None = None,
    ) -> None:
        self.allowed_mime_types = allowed_mime_types
        self.max_file_size_bytes = max_file_size_bytes
        self.scanner: VirusScanner = scanner or EicarSignatureScanner()
        self.quarantine_store = quarantine_store
        self.fail_on_scan_error = fail_on_scan_error
        self.mime_detector = mime_detector or MimeDetector()

    def validate(
        self,
        content: bytes,
        *,
        filename: str,
        declared_mime: str | None = None,
        tenant_id: str = "default",
        sha256: str | None = None,
    ) -> ValidationResult:
        issues: list[ValidationIssue] = []

        if len(content) == 0:
            issues.append(ValidationIssue(code="EMPTY_FILE", message="Document payload is empty"))
        elif len(content) > self.max_file_size_bytes:
            issues.append(
                ValidationIssue(
                    code="FILE_TOO_LARGE",
                    message=f"File size {len(content)} exceeds limit {self.max_file_size_bytes}",
                )
            )

        detected = normalize_mime_type(self.mime_detector.detect(content, filename=filename))
        if detected in _DANGEROUS_MIMES:
            issues.append(
                ValidationIssue(
                    code="EXECUTABLE_CONTENT",
                    message=f"Executable content type '{detected}' is blocked",
                )
            )

        if self.allowed_mime_types and not is_allowed_mime(detected, self.allowed_mime_types):
            issues.append(
                ValidationIssue(
                    code="UNSUPPORTED_MIME",
                    message=f"Detected MIME type '{detected}' is not allowed",
                )
            )

        if declared_mime:
            norm_declared = normalize_mime_type(declared_mime)
            if (
                norm_declared != "application/octet-stream"
                and detected != "application/octet-stream"
                and norm_declared != detected
            ):
                issues.append(
                    ValidationIssue(
                        code="MIME_MISMATCH",
                        message=f"Declared MIME '{norm_declared}' differs from detected '{detected}'",
                        severity="warning",
                    )
                )

        scan_result = self.scanner.scan_bytes(content, filename=filename)
        if scan_result.status is ScanStatus.INFECTED:
            issues.append(
                ValidationIssue(
                    code="VIRUS_DETECTED",
                    message=f"Malware detected by {scan_result.scanner_name}: {scan_result.signature}",
                )
            )
        elif scan_result.status is ScanStatus.ERROR and self.fail_on_scan_error:
            issues.append(
                ValidationIssue(
                    code="SCAN_ERROR",
                    message=f"Virus scan failed: {scan_result.message}",
                )
            )

        blocking_issues = [i for i in issues if i.severity == "error"]
        is_valid = not blocking_issues
        q_record: QuarantineRecord | None = None
        if not is_valid and self.quarantine_store is not None:
            q_record = self.quarantine_store.quarantine(
                filename=filename,
                content=content,
                reason=blocking_issues[0].code,
                issues=tuple(f"{i.code}: {i.message}" for i in blocking_issues),
                tenant_id=tenant_id,
                sha256=sha256,
            )

        return ValidationResult(
            valid=is_valid,
            detected_mime=detected,
            issues=tuple(issues),
            scan_result=scan_result,
            quarantine_record=q_record,
        )

    def on_item_fetched(self, item: FetchedItem, document: Document) -> DocumentStatus | None:
        """``IngestionHook`` adapter validating and quarantining unsafe payloads."""
        result = self.validate(
            item.content,
            filename=document.metadata.filename,
            declared_mime=item.content_type,
            tenant_id=document.metadata.tenant_id,
            sha256=item.sha256,
        )
        document.metadata.mime_type = result.detected_mime
        if not result.valid:
            document.metadata.attributes["validation_issues"] = [
                {"code": i.code, "message": i.message, "severity": i.severity}
                for i in result.issues
            ]
            if result.quarantine_record is not None:
                document.metadata.attributes["quarantine_id"] = (
                    result.quarantine_record.quarantine_id
                )
            return DocumentStatus.QUARANTINED
        return None
