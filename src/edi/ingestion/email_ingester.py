"""IMAP and EML email attachment parser and ingestion connector."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from email import policy as email_policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import parsedate_to_datetime
import imaplib
from pathlib import Path
from typing import Any, Protocol

from edi.core.exceptions import AuthenticationError, ConnectorError, NotFoundError
from edi.core.models import IngestionSourceType
from edi.core.utils import ensure_utc, guess_mime_type, normalize_mime_type, sanitize_filename
from edi.ingestion.base import BaseConnector, FetchedItem, SourceItem

__all__ = [
    "EmailIngester",
    "EmailIngesterConfig",
    "EmailParser",
    "IMAPClientProtocol",
    "ParsedAttachment",
    "ParsedEmailMessage",
    "parse_eml_file",
]


class IMAPClientProtocol(Protocol):
    """Minimal subset of :class:`imaplib.IMAP4_SSL` required by :class:`EmailIngester`."""

    def login(self, user: str, password: str) -> tuple[str, list[Any]]: ...

    def select(self, mailbox: str = "INBOX", readonly: bool = False) -> tuple[str, list[Any]]: ...

    def search(self, charset: str | None, *criteria: str) -> tuple[str, list[Any]]: ...

    def fetch(self, message_set: str, message_parts: str) -> tuple[str, list[Any]]: ...

    def store(self, message_set: str, command: str, flags: str) -> tuple[str, list[Any]]: ...

    def logout(self) -> tuple[str, list[Any]]: ...


@dataclass(frozen=True, slots=True)
class EmailIngesterConfig:
    """Configuration for polling an IMAP mailbox or reading local ``.eml`` files."""

    host: str = ""
    port: int = 993
    username: str = ""
    password: str = ""
    use_ssl: bool = True
    mailbox: str = "INBOX"
    search_criteria: str = "UNSEEN"
    mark_seen_on_ack: bool = True
    allowed_senders: tuple[str, ...] = ()
    allowed_mime_types: tuple[str, ...] = ()
    max_attachment_bytes: int = 50 * 1024 * 1024
    include_inline_images: bool = False


@dataclass(frozen=True, slots=True)
class ParsedAttachment:
    """Single extracted attachment from a MIME email message."""

    filename: str
    content_type: str
    payload: bytes
    content_id: str | None = None
    is_inline: bool = False

    @property
    def size_bytes(self) -> int:
        return len(self.payload)


@dataclass(frozen=True, slots=True)
class ParsedEmailMessage:
    """Structured representation of a parsed RFC-5322 email message."""

    message_id: str
    subject: str
    sender: str
    recipients: tuple[str, ...]
    date: datetime | None
    body_text: str
    body_html: str
    attachments: tuple[ParsedAttachment, ...] = ()
    headers: dict[str, str] = field(default_factory=dict)


class EmailParser:
    """Parses raw RFC-5322 bytes into :class:`ParsedEmailMessage` objects."""

    def __init__(
        self,
        *,
        allowed_mime_types: tuple[str, ...] = (),
        max_attachment_bytes: int = 50 * 1024 * 1024,
        include_inline_images: bool = False,
    ) -> None:
        self.allowed_mime_types = tuple(normalize_mime_type(m) for m in allowed_mime_types)
        self.max_attachment_bytes = max_attachment_bytes
        self.include_inline_images = include_inline_images

    def parse_bytes(self, raw: bytes) -> ParsedEmailMessage:
        msg = BytesParser(policy=email_policy.default).parsebytes(raw)
        if not isinstance(msg, EmailMessage):
            raise ConnectorError("Parsed email object is not an EmailMessage")

        body_parts_text: list[str] = []
        body_parts_html: list[str] = []
        attachments: list[ParsedAttachment] = []

        for part in msg.walk():
            if part.is_multipart():
                continue
            disposition = (part.get_content_disposition() or "").lower()
            content_type = normalize_mime_type(part.get_content_type())
            filename = part.get_filename()
            is_inline = disposition == "inline"

            treat_as_attachment = (
                disposition == "attachment"
                or bool(filename)
                or (is_inline and self.include_inline_images and content_type.startswith("image/"))
            )

            if treat_as_attachment:
                payload = part.get_payload(decode=True) or b""
                if len(payload) > self.max_attachment_bytes:
                    continue
                if self.allowed_mime_types and content_type not in self.allowed_mime_types:
                    continue
                resolved_name = sanitize_filename(
                    filename or f"attachment_{len(attachments) + 1}"
                )
                resolved_ct = (
                    content_type
                    if content_type and content_type != "application/octet-stream"
                    else guess_mime_type(resolved_name)
                )
                cid = part.get("Content-ID")
                attachments.append(
                    ParsedAttachment(
                        filename=resolved_name,
                        content_type=resolved_ct,
                        payload=payload,
                        content_id=cid.strip("<>") if cid else None,
                        is_inline=is_inline,
                    )
                )
                continue

            if content_type == "text/plain":
                text = part.get_content()
                if isinstance(text, str):
                    body_parts_text.append(text)
            elif content_type == "text/html":
                html = part.get_content()
                if isinstance(html, str):
                    body_parts_html.append(html)

        raw_date = msg.get("Date")
        parsed_date: datetime | None = None
        if raw_date:
            try:
                parsed_date = ensure_utc(parsedate_to_datetime(raw_date))
            except (TypeError, ValueError):
                parsed_date = None

        to_header = str(msg.get("To", "")).strip()
        recipients = tuple(addr.strip() for addr in to_header.split(",") if addr.strip())
        msg_id = str(msg.get("Message-ID", "")).strip().strip("<>")

        return ParsedEmailMessage(
            message_id=msg_id,
            subject=str(msg.get("Subject", "")).strip(),
            sender=str(msg.get("From", "")).strip(),
            recipients=recipients,
            date=parsed_date,
            body_text="\n".join(body_parts_text),
            body_html="\n".join(body_parts_html),
            attachments=tuple(attachments),
            headers={k: str(v) for k, v in msg.items()},
        )


def parse_eml_file(path: str | Path, *, parser: EmailParser | None = None) -> ParsedEmailMessage:
    """Read and parse a local ``.eml`` file into structured message + attachments."""
    eml_path = Path(path)
    if not eml_path.is_file():
        raise NotFoundError(f"EML file not found: {eml_path}")
    active_parser = parser or EmailParser()
    return active_parser.parse_bytes(eml_path.read_bytes())


class EmailIngester(BaseConnector):
    """Ingestion connector extracting document attachments from IMAP messages."""

    def __init__(
        self,
        config: EmailIngesterConfig,
        *,
        client: IMAPClientProtocol | None = None,
        name: str = "email_imap",
    ) -> None:
        super().__init__(name=name, source_type=IngestionSourceType.EMAIL)
        self.config = config
        self._client = client
        self._parser = EmailParser(
            allowed_mime_types=config.allowed_mime_types,
            max_attachment_bytes=config.max_attachment_bytes,
            include_inline_images=config.include_inline_images,
        )
        self._cache: dict[str, FetchedItem] = {}

    def connect(self) -> None:
        if self._client is None:
            if not self.config.host:
                raise ConnectorError("EmailIngesterConfig.host is required for IMAP connections")
            try:
                client: IMAPClientProtocol = (
                    imaplib.IMAP4_SSL(self.config.host, self.config.port)
                    if self.config.use_ssl
                    else imaplib.IMAP4(self.config.host, self.config.port)
                )
                status, _ = client.login(self.config.username, self.config.password)
                if status != "OK":
                    raise AuthenticationError("IMAP login failed")
            except AuthenticationError:
                raise
            except Exception as exc:
                raise ConnectorError(f"Failed connecting to IMAP server: {exc}", cause=exc) from exc
            self._client = client
        self._client.select(self.config.mailbox)
        super().connect()

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.logout()
            except Exception:
                pass
        super().close()

    def _sender_allowed(self, sender: str) -> bool:
        if not self.config.allowed_senders:
            return True
        lower = sender.lower()
        return any(entry.lower() in lower for entry in self.config.allowed_senders)

    def _extract_raw_message(self, fetch_data: list[Any]) -> bytes | None:
        for entry in fetch_data:
            if isinstance(entry, tuple) and len(entry) >= 2 and isinstance(entry[1], (bytes, bytearray)):
                return bytes(entry[1])
        return None

    def list_items(self, *, limit: int | None = None) -> Iterator[SourceItem]:
        self._ensure_connected()
        assert self._client is not None
        status, data = self._client.search(None, self.config.search_criteria)
        if status != "OK" or not data or not data[0]:
            return
        msg_nums = data[0].split() if isinstance(data[0], (bytes, bytearray)) else str(data[0]).split()
        yielded = 0

        for raw_num in msg_nums:
            uid = raw_num.decode("ascii") if isinstance(raw_num, (bytes, bytearray)) else str(raw_num)
            f_status, f_data = self._client.fetch(uid, "(RFC822)")
            if f_status != "OK":
                continue
            raw_msg = self._extract_raw_message(f_data)
            if not raw_msg:
                continue
            parsed = self._parser.parse_bytes(raw_msg)
            if not self._sender_allowed(parsed.sender):
                continue

            for idx, attachment in enumerate(parsed.attachments):
                source_id = f"{uid}:{idx}"
                source = SourceItem(
                    source_id=source_id,
                    source_uri=f"imap://{self.config.host}/{self.config.mailbox}/{uid}#{attachment.filename}",
                    source_type=IngestionSourceType.EMAIL,
                    filename=attachment.filename,
                    size_bytes=attachment.size_bytes,
                    mime_type=attachment.content_type,
                    modified_at=parsed.date,
                    metadata={
                        "message_uid": uid,
                        "message_id": parsed.message_id,
                        "subject": parsed.subject,
                        "sender": parsed.sender,
                        "attachment_index": idx,
                    },
                )
                self._cache[source_id] = FetchedItem(
                    source=source,
                    content=attachment.payload,
                    content_type=attachment.content_type,
                )
                yield source
                yielded += 1
                if limit is not None and yielded >= limit:
                    return

    def fetch_item(self, item: SourceItem) -> FetchedItem:
        self._ensure_connected()
        cached = self._cache.get(item.source_id)
        if cached is not None:
            return cached
        uid, _, idx_str = item.source_id.partition(":")
        assert self._client is not None
        f_status, f_data = self._client.fetch(uid, "(RFC822)")
        if f_status != "OK":
            raise ConnectorError(f"Failed fetching IMAP message {uid}")
        raw_msg = self._extract_raw_message(f_data)
        if not raw_msg:
            raise NotFoundError(f"IMAP message {uid} body missing")
        parsed = self._parser.parse_bytes(raw_msg)
        idx = int(idx_str) if idx_str.isdigit() else 0
        if idx >= len(parsed.attachments):
            raise NotFoundError(f"Attachment {idx} missing in IMAP message {uid}")
        att = parsed.attachments[idx]
        return FetchedItem(source=item, content=att.payload, content_type=att.content_type)

    def acknowledge(self, item: SourceItem) -> None:
        if not self.config.mark_seen_on_ack or self._client is None:
            return
        uid = item.metadata.get("message_uid") or item.source_id.partition(":")[0]
        self._client.store(str(uid), "+FLAGS", "\\Seen")
