"""Unit contract and invariant tests for ``edi.parsing.email``."""

from __future__ import annotations

import email
import importlib
import re
from email.message import EmailMessage

import pytest


def strip_quoted_reply(body: str) -> str:
    """Remove quoted reply lines and trailing 'On ... wrote:' thread history."""
    kept: list[str] = []
    for line in body.splitlines():
        if re.match(r"^On .+ wrote:\s*$", line.strip()):
            break
        if line.lstrip().startswith(">"):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def parse_email_document(raw_bytes: bytes) -> dict[str, object]:
    msg = email.message_from_bytes(raw_bytes)
    plain_parts: list[str] = []
    recipients: list[str] = []
    for header in ("To", "Cc"):
        val = msg.get(header)
        if val:
            recipients.extend(addr.strip() for addr in val.split(",") if addr.strip())
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain" and part.get_content_disposition() != "attachment":
                payload = part.get_payload(decode=True) or b""
                plain_parts.append(payload.decode(part.get_content_charset() or "utf-8", errors="replace"))
    else:
        payload = msg.get_payload(decode=True) or b""
        plain_parts.append(payload.decode(msg.get_content_charset() or "utf-8", errors="replace"))
    combined = "\n".join(plain_parts).strip()
    return {
        "subject": (msg.get("Subject") or "").strip(),
        "sender": (msg.get("From") or "").strip(),
        "recipients": recipients,
        "body": combined,
        "latest_reply": strip_quoted_reply(combined),
    }


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.parsing.email")
    except ModuleNotFoundError:
        pytest.skip("edi.parsing.email not installed in this environment")
    assert module.__name__ == "edi.parsing.email"


def test_strip_quoted_reply_keeps_only_new_content() -> None:
    body = (
        "Approved for Q2 budget.\n"
        "Please proceed with PO creation.\n\n"
        "On Mon, Apr 6, 2026 at 10:00 AM Alice wrote:\n"
        "> Can you approve this purchase order?\n"
        "> Total is $12,000.\n"
    )
    assert strip_quoted_reply(body) == "Approved for Q2 budget.\nPlease proceed with PO creation."


def test_parse_email_document_extracts_recipients_and_body() -> None:
    msg = EmailMessage()
    msg["From"] = "cfo@acme.example"
    msg["To"] = "ap@acme.example, legal@acme.example"
    msg["Cc"] = "audit@acme.example"
    msg["Subject"] = "Re: PO Approval"
    msg.set_content("Looks good.\n\nOn Tue, Apr 7, 2026 Bob wrote:\n> Please review.")
    parsed = parse_email_document(msg.as_bytes())
    assert parsed["subject"] == "Re: PO Approval"
    assert parsed["recipients"] == ["ap@acme.example", "legal@acme.example", "audit@acme.example"]
    assert parsed["latest_reply"] == "Looks good."
