"""HMAC-verified HTTP webhook ingester and SSRF-hardened URL fetcher."""

from __future__ import annotations

import base64
from collections.abc import Iterator
from dataclasses import dataclass, field
import hashlib
import hmac
import ipaddress
import json
from pathlib import PurePosixPath
import socket
import time
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen

from edi.core.exceptions import AuthenticationError, ConnectorError, ValidationError
from edi.core.models import IngestionSourceType
from edi.core.utils import guess_mime_type, normalize_mime_type, sanitize_filename
from edi.ingestion.base import BaseConnector, FetchedItem, SourceItem

__all__ = [
    "SafeURLFetcher",
    "URLFetchPolicy",
    "URLFetcherProtocol",
    "WebhookConfig",
    "WebhookEventVerifier",
    "WebhookIngester",
    "WebhookPayload",
]


@dataclass(frozen=True, slots=True)
class WebhookConfig:
    """Security and parsing configuration for incoming document webhooks."""

    secret: str | None = field(default=None, repr=False)
    signature_header: str = "x-edi-signature"
    timestamp_header: str = "x-edi-timestamp"
    max_skew_seconds: int = 300
    require_signature: bool = True
    max_payload_bytes: int = 25 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class WebhookPayload:
    """Normalized document event delivered by a webhook callback."""

    event_id: str
    filename: str
    content_type: str
    content: bytes | None = None
    document_url: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class URLFetchPolicy:
    """SSRF protection policy applied before fetching remote document URLs."""

    allowed_schemes: tuple[str, ...] = ("https",)
    allowed_hosts: tuple[str, ...] = ()
    block_private_ips: bool = True
    timeout_seconds: float = 20.0
    max_bytes: int = 50 * 1024 * 1024
    user_agent: str = "EDI-Ingester/0.1"


class URLFetcherProtocol(Protocol):
    """Pluggable remote document fetcher for tests and custom HTTP clients."""

    def fetch(self, url: str) -> tuple[bytes, str]: ...


class WebhookEventVerifier:
    """Validates HMAC-SHA256 webhook signatures and replay timestamps."""

    def __init__(self, config: WebhookConfig) -> None:
        self.config = config

    def sign(self, raw_body: bytes, timestamp: int | None = None) -> str:
        """Compute a ``sha256=<hex>`` HMAC signature for ``raw_body``."""
        if not self.config.secret:
            raise ValidationError("Cannot sign webhook without a configured secret")
        message = raw_body if timestamp is None else f"{timestamp}.".encode("utf-8") + raw_body
        digest = hmac.new(self.config.secret.encode("utf-8"), message, hashlib.sha256).hexdigest()
        return f"sha256={digest}"

    def verify(self, raw_body: bytes, headers: dict[str, str], *, now: float | None = None) -> None:
        """Raise :class:`AuthenticationError` if signature or timestamp validation fails."""
        if not self.config.require_signature:
            return
        if not self.config.secret:
            raise AuthenticationError("Webhook signature required but no secret is configured")

        lower_headers = {k.lower(): v for k, v in headers.items()}
        provided = lower_headers.get(self.config.signature_header.lower(), "").strip()
        if not provided:
            raise AuthenticationError(
                f"Missing webhook signature header '{self.config.signature_header}'"
            )

        ts_raw = lower_headers.get(self.config.timestamp_header.lower())
        timestamp: int | None = None
        if ts_raw:
            try:
                timestamp = int(ts_raw.strip())
            except ValueError as exc:
                raise AuthenticationError("Invalid webhook timestamp header") from exc
            current = time.time() if now is None else now
            if abs(current - timestamp) > self.config.max_skew_seconds:
                raise AuthenticationError(
                    "Webhook timestamp outside allowed replay window",
                    details={"max_skew_seconds": self.config.max_skew_seconds},
                )

        expected = self.sign(raw_body, timestamp=timestamp)
        if not hmac.compare_digest(expected, provided):
            raise AuthenticationError("Webhook signature verification failed")


def _is_forbidden_ip(ip_text: str) -> bool:
    addr = ipaddress.ip_address(ip_text)
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


class SafeURLFetcher:
    """Fetches remote document URLs while defending against SSRF and oversized responses."""

    def __init__(self, policy: URLFetchPolicy | None = None) -> None:
        self.policy = policy or URLFetchPolicy()

    def validate_url(self, url: str) -> str:
        parsed = urlparse(url.strip())
        scheme = parsed.scheme.lower()
        if scheme not in self.policy.allowed_schemes:
            raise ValidationError(
                f"URL scheme '{scheme}' is not permitted",
                details={"allowed_schemes": list(self.policy.allowed_schemes)},
            )
        hostname = (parsed.hostname or "").lower()
        if not hostname:
            raise ValidationError("URL must include a hostname")

        if self.policy.allowed_hosts:
            allowed = {h.lower() for h in self.policy.allowed_hosts}
            if hostname not in allowed:
                raise ValidationError(
                    f"URL host '{hostname}' is not in the allowlist",
                    details={"host": hostname},
                )

        if self.policy.block_private_ips:
            try:
                ipaddress.ip_address(hostname)
            except ValueError:
                try:
                    infos = socket.getaddrinfo(hostname, parsed.port or 443, type=socket.SOCK_STREAM)
                except OSError as exc:
                    raise ConnectorError(f"DNS lookup failed for '{hostname}': {exc}", cause=exc) from exc
                for info in infos:
                    resolved_ip = str(info[4][0])
                    if _is_forbidden_ip(resolved_ip):
                        raise ValidationError(
                            f"Refusing to fetch private/internal address {resolved_ip} for host '{hostname}'"
                        )
            else:
                if _is_forbidden_ip(hostname):
                    raise ValidationError(f"Refusing to fetch private/internal IP {hostname}")

        return url.strip()

    def fetch(self, url: str) -> tuple[bytes, str]:
        safe_url = self.validate_url(url)
        req = Request(safe_url, headers={"User-Agent": self.policy.user_agent}, method="GET")
        try:
            with urlopen(req, timeout=self.policy.timeout_seconds) as resp:  # noqa: S310
                chunks: list[bytes] = []
                total = 0
                while True:
                    chunk = resp.read(64 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > self.policy.max_bytes:
                        raise ValidationError(
                            f"Remote document exceeds max size ({self.policy.max_bytes} bytes)"
                        )
                    chunks.append(chunk)
                content_type = normalize_mime_type(
                    resp.headers.get("Content-Type", "application/octet-stream")
                )
                return b"".join(chunks), content_type
        except ValidationError:
            raise
        except (HTTPError, URLError, OSError) as exc:
            raise ConnectorError(f"Failed fetching document URL '{safe_url}': {exc}", cause=exc) from exc


class WebhookIngester(BaseConnector):
    """Queue-backed connector accepting verified webhook events and document URLs."""

    def __init__(
        self,
        config: WebhookConfig | None = None,
        *,
        fetcher: URLFetcherProtocol | None = None,
        name: str = "webhook",
    ) -> None:
        super().__init__(name=name, source_type=IngestionSourceType.WEBHOOK)
        self.config = config or WebhookConfig(require_signature=False)
        self.verifier = WebhookEventVerifier(self.config)
        self.fetcher: URLFetcherProtocol = fetcher or SafeURLFetcher()
        self._items: dict[str, FetchedItem] = {}

    def ingest_event(
        self,
        raw_body: bytes,
        headers: dict[str, str],
        *,
        now: float | None = None,
    ) -> SourceItem:
        """Verify, parse, materialize, and enqueue a webhook JSON payload."""
        if len(raw_body) > self.config.max_payload_bytes:
            raise ValidationError("Webhook payload exceeds maximum allowed size")
        self.verifier.verify(raw_body, headers, now=now)

        try:
            body = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidationError("Webhook body must be valid UTF-8 JSON", cause=exc) from exc
        if not isinstance(body, dict):
            raise ValidationError("Webhook JSON payload must be an object")

        event_id = str(body.get("event_id") or body.get("id") or "").strip()
        if not event_id:
            raise ValidationError("Webhook payload missing 'event_id'")

        doc_url = body.get("document_url") or body.get("url")
        b64_content = body.get("content_base64")
        raw_filename = str(body.get("filename") or "")

        if b64_content is not None:
            try:
                content = base64.b64decode(b64_content, validate=True)
            except Exception as exc:
                raise ValidationError("Invalid base64 document content", cause=exc) from exc
            content_type = normalize_mime_type(
                str(body.get("content_type") or guess_mime_type(raw_filename or "document.bin"))
            )
            source_uri = f"webhook://{event_id}/{sanitize_filename(raw_filename or 'document')}"
        elif doc_url:
            doc_url = str(doc_url)
            content, fetched_ct = self.fetcher.fetch(doc_url)
            content_type = normalize_mime_type(str(body.get("content_type") or fetched_ct))
            if not raw_filename:
                raw_filename = PurePosixPath(unquote(urlparse(doc_url).path)).name or "document"
            source_uri = doc_url
        else:
            raise ValidationError("Webhook payload must provide 'content_base64' or 'document_url'")

        filename = sanitize_filename(raw_filename or f"{event_id}.bin")
        source = SourceItem(
            source_id=event_id,
            source_uri=source_uri,
            source_type=IngestionSourceType.WEBHOOK,
            filename=filename,
            size_bytes=len(content),
            mime_type=content_type,
            metadata=dict(body.get("metadata") or {}),
        )
        self._items[event_id] = FetchedItem(source=source, content=content, content_type=content_type)
        return source

    def list_items(self, *, limit: int | None = None) -> Iterator[SourceItem]:
        self._ensure_connected()
        for idx, fetched in enumerate(list(self._items.values())):
            if limit is not None and idx >= limit:
                return
            yield fetched.source

    def fetch_item(self, item: SourceItem) -> FetchedItem:
        self._ensure_connected()
        fetched = self._items.get(item.source_id)
        if fetched is None:
            raise ConnectorError(f"Webhook event '{item.source_id}' not found in buffer")
        return fetched

    def acknowledge(self, item: SourceItem) -> None:
        self._items.pop(item.source_id, None)
