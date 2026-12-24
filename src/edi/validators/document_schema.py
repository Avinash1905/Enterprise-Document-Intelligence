"""Validator for canonical EDI document envelopes and page collections."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from edi.validators import ValidationReport


_DOC_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,127}$")
_SHA256_RE = re.compile(r"^[a-fA-F0-9]{64}$")
_ALLOWED_MIME_TYPES: frozenset[str] = frozenset(
    {
        "application/pdf",
        "text/plain",
        "text/markdown",
        "text/html",
        "image/png",
        "image/jpeg",
        "image/tiff",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }
)
_REQUIRED_KEYS: tuple[str, ...] = ("doc_id", "tenant_id", "filename", "mime_type", "pages")


def _is_valid_iso8601(value: str) -> bool:
    candidate = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        datetime.fromisoformat(candidate)
        return True
    except ValueError:
        return False


def validate_document_envelope(doc: dict[str, Any]) -> ValidationReport:
    """Validate structural integrity and metadata invariants of a document dict."""
    report = ValidationReport(validator="document_schema")
    if not isinstance(doc, dict):
        report.add("DOC_NOT_OBJECT", "document payload must be a JSON object")
        return report

    for key in _REQUIRED_KEYS:
        if key not in doc:
            report.add("DOC_MISSING_FIELD", f"missing required field '{key}'", path=f"$.{key}")

    doc_id = doc.get("doc_id")
    if isinstance(doc_id, str):
        if not _DOC_ID_RE.match(doc_id):
            report.add("DOC_INVALID_ID", f"invalid doc_id format: {doc_id!r}", path="$.doc_id")
    elif "doc_id" in doc:
        report.add("DOC_BAD_TYPE", "doc_id must be a string", path="$.doc_id")

    tenant_id = doc.get("tenant_id")
    if "tenant_id" in doc and (not isinstance(tenant_id, str) or not tenant_id.strip()):
        report.add("DOC_INVALID_TENANT", "tenant_id must be a non-empty string", path="$.tenant_id")

    filename = doc.get("filename")
    if isinstance(filename, str):
        if "/" in filename or "\\" in filename or ".." in filename:
            report.add("DOC_UNSAFE_FILENAME", "filename must not contain path separators", path="$.filename")
        elif not filename.strip():
            report.add("DOC_EMPTY_FILENAME", "filename must not be blank", path="$.filename")
    elif "filename" in doc:
        report.add("DOC_BAD_TYPE", "filename must be a string", path="$.filename")

    mime_type = doc.get("mime_type")
    if isinstance(mime_type, str) and mime_type not in _ALLOWED_MIME_TYPES:
        report.add(
            "DOC_UNSUPPORTED_MIME",
            f"unsupported mime_type: {mime_type!r}",
            path="$.mime_type",
            severity="warning",
        )

    checksum = doc.get("sha256")
    if checksum is not None and (not isinstance(checksum, str) or not _SHA256_RE.match(checksum)):
        report.add("DOC_INVALID_SHA256", "sha256 must be a 64-character hex string", path="$.sha256")

    created_at = doc.get("created_at")
    if created_at is not None and (not isinstance(created_at, str) or not _is_valid_iso8601(created_at)):
        report.add("DOC_INVALID_TIMESTAMP", "created_at must be valid ISO-8601", path="$.created_at")

    pages = doc.get("pages")
    if "pages" in doc:
        if not isinstance(pages, list) or not pages:
            report.add("DOC_INVALID_PAGES", "pages must be a non-empty list", path="$.pages")
        else:
            seen_numbers: set[int] = set()
            for idx, page in enumerate(pages):
                path = f"$.pages[{idx}]"
                if not isinstance(page, dict):
                    report.add("PAGE_NOT_OBJECT", "page entry must be an object", path=path)
                    continue
                page_num = page.get("page_number")
                if not isinstance(page_num, int) or page_num < 1:
                    report.add("PAGE_BAD_NUMBER", "page_number must be an integer >= 1", path=f"{path}.page_number")
                elif page_num in seen_numbers:
                    report.add("PAGE_DUPLICATE", f"duplicate page_number {page_num}", path=f"{path}.page_number")
                else:
                    seen_numbers.add(page_num)
                if not isinstance(page.get("text", ""), str):
                    report.add("PAGE_BAD_TEXT", "page text must be a string", path=f"{path}.text")

    metadata = doc.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        report.add("DOC_BAD_METADATA", "metadata must be an object", path="$.metadata")

    return report


def validate_document_batch(documents: list[dict[str, Any]]) -> list[ValidationReport]:
    """Validate a list of document envelopes and return one report per item."""
    return [validate_document_envelope(doc) for doc in documents]
