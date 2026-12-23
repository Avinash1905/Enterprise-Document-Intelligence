"""Email (EML/MSG) parser, quote/signature stripper, and thread reconstructor."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from html import unescape
import re

from edi.parsing.base import (
    BaseDocumentParser,
    DocumentMetadata,
    DocumentNode,
    DocumentParsingError,
    NodeType,
    ParsedDocument,
)

_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_ON_WROTE_RE = re.compile(r"^\s*On\s+.+wrote:\s*$", re.IGNORECASE)
_FORWARDED_RE = re.compile(r"^\s*-{2,}\s*(?:Original Message|Forwarded message)\s*-{2,}\s*$", re.IGNORECASE)
_OUTLOOK_HEADER_RE = re.compile(r"^\s*(?:From|Sent|To|Subject):\s+.+", re.IGNORECASE)
_SIG_DELIM_RE = re.compile(r"^\s*--\s*$")
_TAG_STRIP_RE = re.compile(r"<[^>]+>")


@dataclass
class EmailAttachment:
    """Metadata describing an email attachment part."""

    filename: str
    content_type: str
    size_bytes: int


@dataclass
class ParsedEmail:
    """Structured representation of a single parsed email message."""

    message_id: str
    subject: str
    sender: str
    recipients: list[str] = field(default_factory=list)
    cc: list[str] = field(default_factory=list)
    date: str | None = None
    in_reply_to: str | None = None
    references: list[str] = field(default_factory=list)
    body_text: str = ""
    clean_body: str = ""
    quoted_text: str = ""
    signature: str = ""
    attachments: list[EmailAttachment] = field(default_factory=list)


def strip_quoted_reply(text: str) -> tuple[str, str, str]:
    """Split an email body into ``(clean_body, quoted_text, signature)``."""
    lines = text.replace("\r\n", "\n").splitlines()
    clean_lines: list[str] = []
    quoted_lines: list[str] = []
    sig_lines: list[str] = []

    mode = "body"
    for idx, line in enumerate(lines):
        if mode == "body":
            if _SIG_DELIM_RE.match(line):
                mode = "sig"
                sig_lines.append(line)
                continue
            if _ON_WROTE_RE.match(line) or _FORWARDED_RE.match(line):
                mode = "quote"
                quoted_lines.append(line)
                continue
            if line.lstrip().startswith(">"):
                mode = "quote"
                quoted_lines.append(line)
                continue
            # Detect Outlook-style reply divider header blocks ("From: ... \n Sent: ...").
            if _OUTLOOK_HEADER_RE.match(line) and idx + 1 < len(lines) and _OUTLOOK_HEADER_RE.match(lines[idx + 1]):
                mode = "quote"
                quoted_lines.append(line)
                continue
            clean_lines.append(line)
        elif mode == "sig":
            if _ON_WROTE_RE.match(line) or line.lstrip().startswith(">"):
                mode = "quote"
                quoted_lines.append(line)
            else:
                sig_lines.append(line)
        else:
            quoted_lines.append(line)

    return (
        "\n".join(clean_lines).strip(),
        "\n".join(quoted_lines).strip(),
        "\n".join(sig_lines).strip(),
    )


def _split_addresses(header_val: str | None) -> list[str]:
    if not header_val:
        return []
    return [addr.strip() for addr in header_val.split(",") if addr.strip()]


def _html_to_text(html_body: str) -> str:
    cleaned = re.sub(r"(?is)<(script|style).*?>.*?</\1>", "", html_body)
    cleaned = re.sub(r"(?i)<br\s*/?>", "\n", cleaned)
    cleaned = re.sub(r"(?i)</p>", "\n\n", cleaned)
    return unescape(_TAG_STRIP_RE.sub("", cleaned)).strip()


def _extract_eml_message(data: bytes) -> ParsedEmail:
    msg = BytesParser(policy=policy.default).parsebytes(data)
    if not isinstance(msg, EmailMessage):
        raise DocumentParsingError("Failed to parse RFC-822 message")

    plain_parts: list[str] = []
    html_parts: list[str] = []
    attachments: list[EmailAttachment] = []

    if msg.is_multipart():
        for part in msg.walk():
            disposition = (part.get_content_disposition() or "").lower()
            filename = part.get_filename()
            ctype = part.get_content_type()
            if disposition == "attachment" or filename:
                payload = part.get_payload(decode=True) or b""
                attachments.append(
                    EmailAttachment(
                        filename=filename or "unnamed_attachment",
                        content_type=ctype,
                        size_bytes=len(payload),
                    )
                )
                continue
            if ctype == "text/plain":
                plain_parts.append(part.get_content())
            elif ctype == "text/html":
                html_parts.append(part.get_content())
    else:
        ctype = msg.get_content_type()
        content = msg.get_content()
        if isinstance(content, bytes):
            content = content.decode("utf-8", errors="replace")
        if ctype == "text/html":
            html_parts.append(content)
        else:
            plain_parts.append(content)

    body_text = "\n\n".join(plain_parts).strip()
    if not body_text and html_parts:
        body_text = _html_to_text("\n\n".join(html_parts))

    clean_body, quoted_text, signature = strip_quoted_reply(body_text)
    refs_header = msg.get("References", "")
    references = [tok.strip() for tok in refs_header.split() if tok.strip()]

    return ParsedEmail(
        message_id=(msg.get("Message-ID") or "").strip(),
        subject=(msg.get("Subject") or "").strip(),
        sender=(msg.get("From") or "").strip(),
        recipients=_split_addresses(msg.get("To")),
        cc=_split_addresses(msg.get("Cc")),
        date=(msg.get("Date") or None),
        in_reply_to=(msg.get("In-Reply-To") or "").strip() or None,
        references=references,
        body_text=body_text,
        clean_body=clean_body,
        quoted_text=quoted_text,
        signature=signature,
        attachments=attachments,
    )


def _extract_msg_fallback(data: bytes) -> ParsedEmail:
    """Best-effort UTF-16LE / ASCII text recovery for Outlook OLE ``.msg`` binaries."""
    utf16_runs = re.findall(rb"(?:[\x20-\x7e]\x00){8,}", data)
    strings: list[str] = []
    for run in utf16_runs:
        decoded = run.decode("utf-16-le", errors="ignore").strip()
        if decoded and decoded not in strings:
            strings.append(decoded)

    subject = ""
    sender = ""
    body_candidates: list[str] = []
    for s in strings:
        if not sender and "@" in s and len(s) < 120:
            sender = s
        elif not subject and 4 <= len(s) <= 120 and not s.startswith("__substg"):
            subject = s
        elif len(s) > 40 and not s.startswith("__substg"):
            body_candidates.append(s)

    body = "\n\n".join(body_candidates)
    clean_body, quoted_text, signature = strip_quoted_reply(body)
    return ParsedEmail(
        message_id="",
        subject=subject,
        sender=sender,
        body_text=body,
        clean_body=clean_body,
        quoted_text=quoted_text,
        signature=signature,
    )


def _normalize_subject(subject: str) -> str:
    return re.sub(r"^(?:re|fwd?|fw)\s*:\s*", "", subject.strip(), flags=re.IGNORECASE).strip().lower()


def group_email_thread(emails: Sequence[ParsedEmail]) -> list[list[ParsedEmail]]:
    """Group messages into conversation threads using References, In-Reply-To, and subject."""
    if not emails:
        return []
    id_to_thread: dict[str, int] = {}
    subject_to_thread: dict[str, int] = {}
    threads: list[list[ParsedEmail]] = []

    for email_item in emails:
        target_idx: int | None = None
        for ref_id in [email_item.in_reply_to, *email_item.references]:
            if ref_id and ref_id in id_to_thread:
                target_idx = id_to_thread[ref_id]
                break
        norm_subj = _normalize_subject(email_item.subject)
        if target_idx is None and norm_subj and norm_subj in subject_to_thread:
            target_idx = subject_to_thread[norm_subj]

        if target_idx is None:
            target_idx = len(threads)
            threads.append([])
        threads[target_idx].append(email_item)
        if email_item.message_id:
            id_to_thread[email_item.message_id] = target_idx
        if norm_subj:
            subject_to_thread[norm_subj] = target_idx
    return threads


class EmailParser(BaseDocumentParser):
    """Parse RFC-822 ``.eml`` files and perform best-effort Outlook ``.msg`` extraction."""

    parser_name = "email"
    mime_types = ("message/rfc822", "application/vnd.ms-outlook")
    extensions = (".eml", ".msg")

    def _parse_impl(
        self,
        data: bytes,
        *,
        source_name: str | None,
        mime_type: str,
    ) -> ParsedDocument:
        warnings: list[str] = []
        if data.startswith(_OLE_MAGIC) or (source_name and source_name.lower().endswith(".msg")):
            parsed = _extract_msg_fallback(data)
            warnings.append("Used best-effort OLE .msg fallback extraction.")
        else:
            parsed = _extract_eml_message(data)

        children: list[DocumentNode] = []
        if parsed.clean_body:
            children.append(DocumentNode(node_type=NodeType.PARAGRAPH, text=parsed.clean_body))
        if parsed.quoted_text:
            children.append(
                DocumentNode(
                    node_type=NodeType.QUOTE,
                    text=parsed.quoted_text,
                    attributes={"kind": "quoted_reply"},
                )
            )

        email_node = DocumentNode(
            node_type=NodeType.EMAIL_MESSAGE,
            text=parsed.clean_body,
            children=children,
            attributes={
                "message_id": parsed.message_id,
                "subject": parsed.subject,
                "from": parsed.sender,
                "to": parsed.recipients,
                "cc": parsed.cc,
                "date": parsed.date,
                "in_reply_to": parsed.in_reply_to,
                "references": parsed.references,
                "signature": parsed.signature,
                "attachments": [
                    {
                        "filename": a.filename,
                        "content_type": a.content_type,
                        "size_bytes": a.size_bytes,
                    }
                    for a in parsed.attachments
                ],
            },
        )
        metadata = DocumentMetadata(
            title=parsed.subject or None,
            author=parsed.sender or None,
            created_at=parsed.date,
            mime_type=mime_type,
            source_name=source_name,
            page_count=1,
            extra={"attachment_count": len(parsed.attachments)},
        )
        return ParsedDocument(metadata=metadata, nodes=[email_node], parser_name="email", warnings=warnings)
