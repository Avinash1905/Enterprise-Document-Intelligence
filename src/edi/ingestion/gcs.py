"""Google Cloud Storage (GCS) ingestion connector with guarded SDK dependency."""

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
    from google.cloud import storage as _gcs_storage

    _HAS_GCS = True
except ImportError:  # pragma: no cover - optional dependency
    _gcs_storage = None
    _HAS_GCS = False

__all__ = [
    "GCSBucketProtocol",
    "GCSClientProtocol",
    "GCSConnector",
    "GCSConnectorConfig",
    "GCSObjectMeta",
    "parse_gs_uri",
]


class GCSBlobProtocol(Protocol):
    name: str
    size: int | None
    etag: str | None
    content_type: str | None
    updated: datetime | None
    generation: int | None

    def download_as_bytes(self) -> bytes: ...

    def delete(self) -> Any: ...


class GCSBucketProtocol(Protocol):
    name: str

    def blob(self, blob_name: str) -> GCSBlobProtocol: ...

    def copy_blob(self, blob: Any, destination_bucket: Any, new_name: str) -> Any: ...

    def exists(self) -> bool: ...


class GCSClientProtocol(Protocol):
    """Minimal contract matching ``google.cloud.storage.Client``."""

    def bucket(self, bucket_name: str) -> GCSBucketProtocol: ...

    def list_blobs(self, bucket_or_name: Any, prefix: str | None = None) -> Iterable[Any]: ...


@dataclass(frozen=True, slots=True)
class GCSConnectorConfig:
    """Configuration for ingesting objects from a Google Cloud Storage bucket."""

    bucket: str
    prefix: str = ""
    project: str | None = None
    credentials_path: str | None = None
    include_suffixes: tuple[str, ...] = ()
    archive_prefix: str | None = None
    delete_after_ack: bool = False
    max_file_size_bytes: int | None = None

    def __post_init__(self) -> None:
        if not self.bucket.strip():
            raise ConfigurationError("GCSConnectorConfig.bucket must not be empty")


@dataclass(frozen=True, slots=True)
class GCSObjectMeta:
    """Normalized metadata for a GCS object."""

    bucket: str
    name: str
    size_bytes: int
    etag: str | None = None
    content_type: str | None = None
    updated: datetime | None = None
    generation: int | None = None


def parse_gs_uri(uri: str) -> tuple[str, str]:
    """Parse ``gs://bucket/object`` into ``(bucket, object_name)``."""
    cleaned = uri.strip()
    if not cleaned.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got {uri!r}")
    rest = cleaned[5:]
    bucket, _, obj_name = rest.partition("/")
    if not bucket:
        raise ValueError(f"Missing bucket name in URI {uri!r}")
    return bucket, obj_name


def _create_default_client(config: GCSConnectorConfig) -> GCSClientProtocol:
    if not _HAS_GCS or _gcs_storage is None:
        raise ConfigurationError(
            "google-cloud-storage is required for GCSConnector when no client is injected. "
            "Install with: pip install 'enterprise-document-intelligence[gcs]'"
        )
    if config.credentials_path:
        return _gcs_storage.Client.from_service_account_json(  # type: ignore[no-any-return]
            config.credentials_path,
            project=config.project,
        )
    return _gcs_storage.Client(project=config.project)  # type: ignore[no-any-return]


class GCSConnector(BaseConnector):
    """Ingestion connector for Google Cloud Storage buckets."""

    def __init__(
        self,
        config: GCSConnectorConfig,
        *,
        client: GCSClientProtocol | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(
            name=name or f"gcs:{config.bucket}",
            source_type=IngestionSourceType.GCS,
        )
        self.config = config
        self._client = client

    def _get_client(self) -> GCSClientProtocol:
        if self._client is None:
            self._client = _create_default_client(self.config)
        return self._client

    def _probe(self) -> None:
        bucket = self._get_client().bucket(self.config.bucket)
        try:
            exists = bucket.exists()
        except Exception as exc:
            raise ConnectorError(
                f"Failed probing GCS bucket '{self.config.bucket}': {exc}",
                cause=exc,
                details={"bucket": self.config.bucket},
            ) from exc
        if not exists:
            raise NotFoundError(f"GCS bucket does not exist: {self.config.bucket}")

    def _matches_suffix(self, blob_name: str) -> bool:
        if not self.config.include_suffixes:
            return True
        lower = blob_name.lower()
        return any(lower.endswith(s.lower()) for s in self.config.include_suffixes)

    def iter_objects(self, *, limit: int | None = None) -> Iterator[GCSObjectMeta]:
        """Iterate GCS object descriptors matching configured filters."""
        self._ensure_connected()
        client = self._get_client()
        yielded = 0
        try:
            blobs = client.list_blobs(self.config.bucket, prefix=self.config.prefix or None)
            for blob in blobs:
                name = str(getattr(blob, "name", ""))
                if not name or name.endswith("/"):
                    continue
                size = int(getattr(blob, "size", 0) or 0)
                if self.config.max_file_size_bytes is not None and size > self.config.max_file_size_bytes:
                    continue
                if not self._matches_suffix(name):
                    continue
                raw_ct = getattr(blob, "content_type", None)
                updated = getattr(blob, "updated", None)
                generation = getattr(blob, "generation", None)
                yield GCSObjectMeta(
                    bucket=self.config.bucket,
                    name=name,
                    size_bytes=size,
                    etag=str(blob.etag) if getattr(blob, "etag", None) else None,
                    content_type=normalize_mime_type(str(raw_ct)) if raw_ct else None,
                    updated=ensure_utc(updated) if isinstance(updated, datetime) else None,
                    generation=int(generation) if generation is not None else None,
                )
                yielded += 1
                if limit is not None and yielded >= limit:
                    return
        except ConnectorError:
            raise
        except Exception as exc:
            raise ConnectorError(
                f"Failed listing GCS bucket '{self.config.bucket}': {exc}",
                cause=exc,
                details={"bucket": self.config.bucket, "prefix": self.config.prefix},
            ) from exc

    def list_items(self, *, limit: int | None = None) -> Iterator[SourceItem]:
        for meta in self.iter_objects(limit=limit):
            filename = PurePosixPath(meta.name).name or meta.name
            yield SourceItem(
                source_id=meta.name,
                source_uri=f"gs://{meta.bucket}/{meta.name}",
                source_type=IngestionSourceType.GCS,
                filename=filename,
                size_bytes=meta.size_bytes,
                mime_type=meta.content_type or guess_mime_type(filename),
                etag=meta.etag,
                modified_at=meta.updated,
                metadata={
                    "bucket": meta.bucket,
                    "object_name": meta.name,
                    "generation": meta.generation,
                },
            )

    def fetch_item(self, item: SourceItem) -> FetchedItem:
        self._ensure_connected()
        bucket = self._get_client().bucket(self.config.bucket)
        blob = bucket.blob(item.source_id)
        try:
            data = blob.download_as_bytes()
        except Exception as exc:
            if type(exc).__name__ in {"NotFound", "FileNotFoundError"}:
                raise NotFoundError(
                    f"GCS object not found: gs://{self.config.bucket}/{item.source_id}",
                    cause=exc,
                ) from exc
            raise ConnectorError(
                f"Failed downloading GCS object '{item.source_id}': {exc}",
                cause=exc,
                details={"bucket": self.config.bucket, "object_name": item.source_id},
            ) from exc
        return FetchedItem(
            source=item,
            content=data,
            content_type=item.mime_type or guess_mime_type(item.filename),
        )

    def acknowledge(self, item: SourceItem) -> None:
        self._ensure_connected()
        bucket = self._get_client().bucket(self.config.bucket)
        blob = bucket.blob(item.source_id)
        if self.config.archive_prefix:
            rel_name = (
                item.source_id[len(self.config.prefix) :]
                if self.config.prefix and item.source_id.startswith(self.config.prefix)
                else item.source_id
            )
            dest_name = f"{self.config.archive_prefix.rstrip('/')}/{rel_name.lstrip('/')}"
            bucket.copy_blob(blob, bucket, dest_name)
            blob.delete()
        elif self.config.delete_after_ack:
            blob.delete()
