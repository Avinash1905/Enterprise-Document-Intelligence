"""SharePoint and generic WebDAV document library ingestion connector."""

from __future__ import annotations

import base64
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import PurePosixPath
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urlparse
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET

from edi.core.exceptions import AuthenticationError, ConfigurationError, ConnectorError, NotFoundError
from edi.core.models import IngestionSourceType
from edi.core.utils import ensure_utc, guess_mime_type, normalize_mime_type
from edi.ingestion.base import BaseConnector, FetchedItem, SourceItem

__all__ = [
    "SharePointConfig",
    "SharePointWebDAVConnector",
    "UrllibWebDAVTransport",
    "WebDAVItem",
    "WebDAVResponse",
    "WebDAVTransportProtocol",
    "parse_propfind_xml",
]

_PROPFIND_BODY = (
    b'<?xml version="1.0" encoding="utf-8"?>'
    b'<d:propfind xmlns:d="DAV:">'
    b"  <d:prop>"
    b"    <d:displayname/>"
    b"    <d:getcontentlength/>"
    b"    <d:getcontenttype/>"
    b"    <d:getetag/>"
    b"    <d:getlastmodified/>"
    b"    <d:resourcetype/>"
    b"  </d:prop>"
    b"</d:propfind>"
)
_DAV_NS = "{DAV:}"


@dataclass(frozen=True, slots=True)
class WebDAVResponse:
    """Minimal HTTP response returned by a WebDAV transport."""

    status_code: int
    body: bytes
    headers: dict[str, str]


class WebDAVTransportProtocol(Protocol):
    """Pluggable HTTP transport supporting WebDAV verbs."""

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        data: bytes | None = None,
        timeout: float = 30.0,
    ) -> WebDAVResponse: ...


@dataclass(frozen=True, slots=True)
class SharePointConfig:
    """Configuration for SharePoint Online or generic WebDAV document libraries."""

    base_url: str
    library_path: str = "/"
    username: str | None = None
    password: str | None = None
    bearer_token: str | None = None
    depth: int = 1
    timeout_seconds: float = 30.0
    include_suffixes: tuple[str, ...] = ()
    archive_path: str | None = None
    verify_tls: bool = True

    def __post_init__(self) -> None:
        parsed = urlparse(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ConfigurationError(f"Invalid WebDAV/SharePoint base_url: {self.base_url!r}")
        if self.depth not in {0, 1}:
            raise ConfigurationError("SharePointConfig.depth must be 0 or 1")

    def build_auth_headers(self) -> dict[str, str]:
        if self.bearer_token:
            return {"Authorization": f"Bearer {self.bearer_token}"}
        if self.username is not None and self.password is not None:
            raw = f"{self.username}:{self.password}".encode("utf-8")
            encoded = base64.b64encode(raw).decode("ascii")
            return {"Authorization": f"Basic {encoded}"}
        return {}


@dataclass(frozen=True, slots=True)
class WebDAVItem:
    """Parsed entry from a WebDAV ``PROPFIND`` multi-status XML document."""

    href: str
    display_name: str
    is_collection: bool
    size_bytes: int = 0
    content_type: str | None = None
    etag: str | None = None
    last_modified: datetime | None = None


def _parse_http_date(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        return ensure_utc(parsedate_to_datetime(raw.strip()))
    except (TypeError, ValueError):
        return None


def parse_propfind_xml(xml_bytes: bytes) -> list[WebDAVItem]:
    """Parse a WebDAV RFC 4918 ``207 Multi-Status`` response body."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise ConnectorError(f"Malformed WebDAV PROPFIND XML: {exc}", cause=exc) from exc

    items: list[WebDAVItem] = []
    for response in root.findall(f".//{_DAV_NS}response"):
        href_el = response.find(f"{_DAV_NS}href")
        if href_el is None or not href_el.text:
            continue
        href = unquote(href_el.text.strip())
        prop = response.find(f".//{_DAV_NS}prop")
        if prop is None:
            continue

        res_type = prop.find(f"{_DAV_NS}resourcetype")
        is_collection = res_type is not None and res_type.find(f"{_DAV_NS}collection") is not None

        display_el = prop.find(f"{_DAV_NS}displayname")
        display_name = (
            display_el.text.strip()
            if display_el is not None and display_el.text
            else PurePosixPath(href.rstrip("/")).name
        )

        size_el = prop.find(f"{_DAV_NS}getcontentlength")
        size_bytes = 0
        if size_el is not None and size_el.text and size_el.text.strip().isdigit():
            size_bytes = int(size_el.text.strip())

        ct_el = prop.find(f"{_DAV_NS}getcontenttype")
        content_type = (
            normalize_mime_type(ct_el.text) if ct_el is not None and ct_el.text else None
        )

        etag_el = prop.find(f"{_DAV_NS}getetag")
        etag = etag_el.text.strip().strip('"') if etag_el is not None and etag_el.text else None

        mod_el = prop.find(f"{_DAV_NS}getlastmodified")
        last_modified = _parse_http_date(mod_el.text if mod_el is not None else None)

        items.append(
            WebDAVItem(
                href=href,
                display_name=display_name,
                is_collection=is_collection,
                size_bytes=size_bytes,
                content_type=content_type,
                etag=etag,
                last_modified=last_modified,
            )
        )
    return items


class UrllibWebDAVTransport:
    """Zero-dependency HTTP/WebDAV transport built on :mod:`urllib.request`."""

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        data: bytes | None = None,
        timeout: float = 30.0,
    ) -> WebDAVResponse:
        req = Request(url, data=data, headers=headers or {}, method=method.upper())
        try:
            with urlopen(req, timeout=timeout) as resp:  # noqa: S310
                body = resp.read()
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                return WebDAVResponse(status_code=int(resp.status), body=body, headers=resp_headers)
        except HTTPError as exc:
            err_body = exc.read() if hasattr(exc, "read") else b""
            resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            return WebDAVResponse(status_code=int(exc.code), body=err_body, headers=resp_headers)
        except URLError as exc:
            raise ConnectorError(f"WebDAV request failed for {url}: {exc}", cause=exc) from exc


class SharePointWebDAVConnector(BaseConnector):
    """Connector ingesting files from SharePoint or WebDAV libraries."""

    def __init__(
        self,
        config: SharePointConfig,
        *,
        transport: WebDAVTransportProtocol | None = None,
        name: str = "sharepoint",
    ) -> None:
        super().__init__(name=name, source_type=IngestionSourceType.SHAREPOINT)
        self.config = config
        self._transport: WebDAVTransportProtocol = transport or UrllibWebDAVTransport()

    def _build_url(self, path: str) -> str:
        parsed = urlparse(self.config.base_url)
        if path.startswith(("http://", "https://")):
            return path
        encoded_path = quote(path if path.startswith("/") else f"/{path}", safe="/:@")
        return f"{parsed.scheme}://{parsed.netloc}{encoded_path}"

    def _handle_status(self, response: WebDAVResponse, url: str) -> None:
        if response.status_code in {401, 403}:
            raise AuthenticationError(
                f"WebDAV access denied ({response.status_code}) for {url}",
                details={"status_code": response.status_code, "url": url},
            )
        if response.status_code == 404:
            raise NotFoundError(f"WebDAV resource not found: {url}", details={"url": url})
        if response.status_code >= 400:
            raise ConnectorError(
                f"WebDAV error {response.status_code} for {url}",
                details={"status_code": response.status_code, "url": url},
            )

    def _probe(self) -> None:
        url = self._build_url(self.config.library_path)
        headers = {**self.config.build_auth_headers(), "Depth": "0", "Content-Type": "application/xml"}
        resp = self._transport.request(
            "PROPFIND", url, headers=headers, data=_PROPFIND_BODY, timeout=self.config.timeout_seconds
        )
        self._handle_status(resp, url)

    def _matches_suffix(self, filename: str) -> bool:
        if not self.config.include_suffixes:
            return True
        lower = filename.lower()
        return any(lower.endswith(s.lower()) for s in self.config.include_suffixes)

    def list_items(self, *, limit: int | None = None) -> Iterator[SourceItem]:
        self._ensure_connected()
        url = self._build_url(self.config.library_path)
        headers = {
            **self.config.build_auth_headers(),
            "Depth": str(self.config.depth),
            "Content-Type": "application/xml; charset=utf-8",
        }
        resp = self._transport.request(
            "PROPFIND", url, headers=headers, data=_PROPFIND_BODY, timeout=self.config.timeout_seconds
        )
        self._handle_status(resp, url)

        yielded = 0
        for entry in parse_propfind_xml(resp.body):
            if entry.is_collection:
                continue
            filename = entry.display_name or PurePosixPath(entry.href).name
            if not filename or not self._matches_suffix(filename):
                continue
            item_url = self._build_url(entry.href)
            yield SourceItem(
                source_id=entry.href,
                source_uri=item_url,
                source_type=IngestionSourceType.SHAREPOINT,
                filename=filename,
                size_bytes=entry.size_bytes,
                mime_type=entry.content_type or guess_mime_type(filename),
                etag=entry.etag,
                modified_at=entry.last_modified,
                metadata={"href": entry.href},
            )
            yielded += 1
            if limit is not None and yielded >= limit:
                return

    def fetch_item(self, item: SourceItem) -> FetchedItem:
        self._ensure_connected()
        url = self._build_url(item.source_id)
        resp = self._transport.request(
            "GET",
            url,
            headers=self.config.build_auth_headers(),
            timeout=self.config.timeout_seconds,
        )
        self._handle_status(resp, url)
        raw_ct = resp.headers.get("content-type")
        content_type = (
            normalize_mime_type(raw_ct) if raw_ct else (item.mime_type or guess_mime_type(item.filename))
        )
        return FetchedItem(source=item, content=resp.body, content_type=content_type)

    def acknowledge(self, item: SourceItem) -> None:
        if not self.config.archive_path:
            return
        self._ensure_connected()
        src_url = self._build_url(item.source_id)
        dest_href = f"{self.config.archive_path.rstrip('/')}/{PurePosixPath(item.filename).name}"
        dest_url = self._build_url(dest_href)
        headers: dict[str, Any] = {
            **self.config.build_auth_headers(),
            "Destination": dest_url,
            "Overwrite": "T",
        }
        resp = self._transport.request("MOVE", src_url, headers=headers, timeout=self.config.timeout_seconds)
        self._handle_status(resp, src_url)
