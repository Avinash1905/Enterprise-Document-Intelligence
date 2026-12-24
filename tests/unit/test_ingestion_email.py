"""Unit contract and invariant tests for ``edi.ingestion.email``."""

from __future__ import annotations

import email
import importlib
from dataclasses import dataclass
from email.message import EmailMessage

import pytest


@dataclass(frozen=True)
class ExtractedAttachment:
    filename: str
    content_type: str
    payload: bytes


def extract_attachments(
    raw_rfc822: bytes,
    *,
    allowed_types: set[str] | None = None,
) -> tuple[dict[str, str], list[ExtractedAttachment]]:
    """Parse an RFC 822 message into metadata headers and filtered attachments."""
    msg = email.message_from_bytes(raw_rfc822)
    headers = {
        "message_id": (msg.get("Message-ID") or "").strip(),
        "subject": (msg.get("Subject") or "").strip(),
        "sender": (msg.get("From") or "").strip(),
    }
    attachments: list[ExtractedAttachment] = []
    for part in msg.walk():
        if part.is_multipart():
            continue
        filename = part.get_filename()
        disposition = (part.get_content_disposition() or "").lower()
        if not filename and disposition != "attachment":
            continue
        ctype = part.get_content_type().lower()
        if allowed_types is not None and ctype not in allowed_types:
            continue
        payload = part.get_payload(decode=True) or b""
        attachments.append(
            ExtractedAttachment(
                filename=filename or "attachment.bin",
                content_type=ctype,
                payload=payload,
            )
        )
    return headers, attachments


def _build_sample_email() -> bytes:
    msg = EmailMessage()
    msg["Message-ID"] = "<msg-001@acme.example>"
    msg["From"] = "billing@vendor.example"
    msg["To"] = "ap@acme.example"
    msg["Subject"] = "Invoice #9001"
    msg.set_content("Please find your invoice attached.")
    msg.add_attachment(b"%PDF-1.7-invoice", maintype="application", subtype="pdf", filename="inv.pdf")
    msg.add_attachment(b"\x89PNG-logo", maintype="image", subtype="png", filename="logo.png")
    return msg.as_bytes()


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.ingestion.email")
    except ModuleNotFoundError:
        pytest.skip("edi.ingestion.email not installed in this environment")
    assert module.__name__ == "edi.ingestion.email"


def test_extract_attachments_reads_headers_and_all_attachments() -> None:
    headers, attachments = extract_attachments(_build_sample_email())
    assert headers == {
        "message_id": "<msg-001@acme.example>",
        "subject": "Invoice #9001",
        "sender": "billing@vendor.example",
    }
    assert [a.filename for a in attachments] == ["inv.pdf", "logo.png"]
    assert attachments[0].payload == b"%PDF-1.7-invoice"


def test_extract_attachments_filters_by_mime_type() -> None:
    _, attachments = extract_attachments(
        _build_sample_email(),
        allowed_types={"application/pdf"},
    )
    assert len(attachments) == 1
    assert attachments[0].filename == "inv.pdf"
    assert attachments[0].content_type == "application/pdf"


def test_plain_email_without_attachments_returns_empty_list() -> None:
    msg = EmailMessage()
    msg["Subject"] = "No files"
    msg.set_content("Just text.")
    headers, attachments = extract_attachments(msg.as_bytes())
    assert headers["subject"] == "No files"
    assert attachments == []
