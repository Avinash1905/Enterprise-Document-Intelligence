"""Azure Blob Storage ingestion connector with guarded SDK dependency."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any, Protocol

from edi.core.exceptions import ConfigurationError, ConnectorError, NotFoundError
from edi.core.models import IngestionSourceType
from edi.core.utils import ensure_utc, guess_mime_type, normalize_mime_type
from edi.ingestion.base import BaseConnector, FetchedItem, SourceItem

try:
    from azure.core.exceptions import ResourceNotFoundError
    from azure.storage.blob import BlobServiceClient

    _HAS_AZURE_SDK = True
except ImportError:  # pragma: no cover - optional dependency
    BlobServiceClient = None  # type: ignore[assignment,misc]
    ResourceNotFoundError = Exception  # type: ignore[assignment,misc]
    _HAS_AZURE_SDK = False

__all__ = [
    "AzureBlobConfig",
    "AzureBlobConnector",
    "AzureBlobMeta",
    "AzureContainerClientProtocol",
]


class AzureBlobDownloaderProtocol(Protocol):
    def readall(self) -> bytes: ...


class AzureBlobClientProtocol(Protocol):
    def download_blob(self) -> AzureBlobDownloaderProtocol: ...

    def start_copy_from_url(self, source_url: str) -> Any: ...

    def delete_blob(self) -> Any: ...

    @property
    def url(self) -> str: ...


class AzureContainerClientProtocol(Protocol):
    """Minimal contract matching ``azure.storage.blob.ContainerClient``."""

    url: str

    def list_blobs(self, name_starts_with: str | None = None) -> Iterable[Any]: ...

    def get_blob_client(self, blob: str) -> AzureBlobClientProtocol: ...

    def get_container_properties(self) -> Any: ...


@dataclass(frozen=True, slots=True)
class AzureBlobConfig:
    """Configuration for connecting to an Azure Blob Storage container."""

    container: str
    prefix: str = ""
    connection_string: str | None = None
    account_url: str | None = None
    credential: str | None = None
    include_suffixes: tuple[str, ...] = ()
    archive_prefix: str | None = None
    delete_after_ack: bool = False
    max_file_size_bytes: int | None = None

    def __post_init__(self) -> None:
        if not self.container.strip():
            raise ConfigurationError("AzureBlobConfig.container must not be empty")


@dataclass(frozen=True, slots=True)
class AzureBlobMeta:
    """Normalized metadata for a listed Azure blob."""

    container: str
    name: str
    size_bytes: int
    etag: str | None = None
    content_type: str | None = None
    last_modified: datetime | None = None
    blob_tier: str | None = None


def _create_default_container_client(config: AzureBlobConfig) -> AzureContainerClientProtocol:
    if not _HAS_AZURE_SDK or BlobServiceClient is None:
        raise ConfigurationError(
            "azure-storage-blob is required for AzureBlobConnector when no client is injected. "
            "Install with: pip install 'enterprise-document-intelligence[azure]'"
        )
    if config.connection_string:
        service = BlobServiceClient.from_connection_string(config.connection_string)
    elif config.account_url:
        service = BlobServiceClient(account_url=config.account_url, credential=config.credential)
    else:
        raise ConfigurationError(
            "AzureBlobConfig requires either connection_string or account_url"
        )
    return service.get_container_client(config.container)  # type: ignore[return-value]


def _read_attr(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class AzureBlobConnector(BaseConnector):
    """Ingestion connector for Azure Blob Storage containers."""

    def __init__(
        self,
        config: AzureBlobConfig,
        *,
        container_client: AzureContainerClientProtocol | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(
            name=name or f"azure_blob:{config.container}",
            source_type=IngestionSourceType.AZURE_BLOB,
        )
        self.config = config
        self._container_client = container_client

    def _get_client(self) -> AzureContainerClientProtocol:
        if self._container_client is None:
            self._container_client = _create_default_container_client(self.config)
        return self._container_client

    def _probe(self) -> None:
        client = self._get_client()
        try:
            client.get_container_properties()
        except Exception as exc:
            raise ConnectorError(
                f"Unable to access Azure container '{self.config.container}': {exc}",
                cause=exc,
                details={"container": self.config.container},
            ) from exc

    def _matches_suffix(self, blob_name: str) -> bool:
        if not self.config.include_suffixes:
            return True
        lower = blob_name.lower()
        return any(lower.endswith(s.lower()) for s in self.config.include_suffixes)

    def _build_uri(self, blob_name: str) -> str:
        base_url = getattr(self._get_client(), "url", "").rstrip("/")
        if base_url:
            return f"{base_url}/{blob_name.lstrip('/')}"
        return f"az://{self.config.container}/{blob_name.lstrip('/')}"

    def iter_blobs(self, *, limit: int | None = None) -> Iterator[AzureBlobMeta]:
        """Iterate normalized blob metadata matching configured filters."""
        self._ensure_connected()
        client = self._get_client()
        yielded = 0
        try:
            blobs = client.list_blobs(name_starts_with=self.config.prefix or None)
            for blob in blobs:
                name = str(_read_attr(blob, "name", ""))
                if not name or name.endswith("/"):
                    continue
                size = int(_read_attr(blob, "size", 0) or 0)
                if self.config.max_file_size_bytes is not None and size > self.config.max_file_size_bytes:
                    continue
                if not self._matches_suffix(name):
                    continue
                content_settings = _read_attr(blob, "content_settings")
                raw_ct = _read_attr(content_settings, "content_type") if content_settings else None
                last_mod = _read_attr(blob, "last_modified")
                etag = _read_attr(blob, "etag")
                yield AzureBlobMeta(
                    container=self.config.container,
                    name=name,
                    size_bytes=size,
                    etag=str(etag).strip('"') if etag else None,
                    content_type=normalize_mime_type(str(raw_ct)) if raw_ct else None,
                    last_modified=ensure_utc(last_mod) if isinstance(last_mod, datetime) else None,
                    blob_tier=_read_attr(blob, "blob_tier"),
                )
                yielded += 1
                if limit is not None and yielded >= limit:
                    return
        except ConnectorError:
            raise
        except Exception as exc:
            raise ConnectorError(
                f"Failed listing Azure blobs in '{self.config.container}': {exc}",
                cause=exc,
                details={"container": self.config.container, "prefix": self.config.prefix},
            ) from exc

    def list_items(self, *, limit: int | None = None) -> Iterator[SourceItem]:
        for meta in self.iter_blobs(limit=limit):
            filename = PurePosixPath(meta.name).name or meta.name
            yield SourceItem(
                source_id=meta.name,
                source_uri=self._build_uri(meta.name),
                source_type=IngestionSourceType.AZURE_BLOB,
                filename=filename,
                size_bytes=meta.size_bytes,
                mime_type=meta.content_type or guess_mime_type(filename),
                etag=meta.etag,
                modified_at=meta.last_modified,
                metadata={
                    "container": meta.container,
                    "blob_name": meta.name,
                    "blob_tier": meta.blob_tier,
                },
            )

    def fetch_item(self, item: SourceItem) -> FetchedItem:
        self._ensure_connected()
        blob_client = self._get_client().get_blob_client(item.source_id)
        try:
            downloader = blob_client.download_blob()
            data = downloader.readall()
        except ResourceNotFoundError as exc:
            raise NotFoundError(
                f"Azure blob not found: {self.config.container}/{item.source_id}",
                cause=exc,
            ) from exc
        except Exception as exc:
            raise ConnectorError(
                f"Failed downloading Azure blob '{item.source_id}': {exc}",
                cause=exc,
                details={"container": self.config.container, "blob": item.source_id},
            ) from exc
        return FetchedItem(
            source=item,
            content=data,
            content_type=item.mime_type or guess_mime_type(item.filename),
        )

    def acknowledge(self, item: SourceItem) -> None:
        self._ensure_connected()
        client = self._get_client()
        source_blob = client.get_blob_client(item.source_id)
        if self.config.archive_prefix:
            rel_name = (
                item.source_id[len(self.config.prefix) :]
                if self.config.prefix and item.source_id.startswith(self.config.prefix)
                else item.source_id
            )
            dest_name = f"{self.config.archive_prefix.rstrip('/')}/{rel_name.lstrip('/')}"
            dest_blob = client.get_blob_client(dest_name)
            dest_blob.start_copy_from_url(source_blob.url)
            source_blob.delete_blob()
        elif self.config.delete_after_ack:
            source_blob.delete_blob()
