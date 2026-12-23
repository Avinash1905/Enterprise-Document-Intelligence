"""S3-compatible object storage ingestion connector (AWS S3, MinIO, R2)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any, Protocol

from edi.core.exceptions import ConfigurationError, ConnectorError, NotFoundError
from edi.core.models import IngestionSourceType
from edi.core.utils import ensure_utc, guess_mime_type, normalize_mime_type
from edi.ingestion.base import BaseConnector, FetchedItem, SourceItem

try:
    import boto3 as _boto3
    from botocore.exceptions import BotoCoreError, ClientError

    _HAS_BOTO3 = True
except ImportError:  # pragma: no cover - optional dependency
    _boto3 = None
    BotoCoreError = Exception  # type: ignore[assignment,misc]
    ClientError = Exception  # type: ignore[assignment,misc]
    _HAS_BOTO3 = False

__all__ = [
    "S3ClientProtocol",
    "S3Connector",
    "S3ConnectorConfig",
    "S3ObjectMeta",
    "parse_s3_uri",
]


class S3ClientProtocol(Protocol):
    """Minimal boto3 S3 client contract enabling clean dependency injection in tests."""

    def list_objects_v2(self, **kwargs: Any) -> dict[str, Any]: ...

    def get_object(self, **kwargs: Any) -> dict[str, Any]: ...

    def head_bucket(self, **kwargs: Any) -> Any: ...

    def copy_object(self, **kwargs: Any) -> Any: ...

    def delete_object(self, **kwargs: Any) -> Any: ...


@dataclass(frozen=True, slots=True)
class S3ConnectorConfig:
    """Configuration for connecting to an S3 or S3-compatible bucket."""

    bucket: str
    prefix: str = ""
    region_name: str = "us-east-1"
    endpoint_url: str | None = None
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_session_token: str | None = None
    page_size: int = 1000
    include_suffixes: tuple[str, ...] = ()
    archive_prefix: str | None = None
    delete_after_ack: bool = False
    max_file_size_bytes: int | None = None

    def __post_init__(self) -> None:
        if not self.bucket.strip():
            raise ConfigurationError("S3ConnectorConfig.bucket must not be empty")
        if not 1 <= self.page_size <= 1000:
            raise ConfigurationError("S3ConnectorConfig.page_size must be between 1 and 1000")


@dataclass(frozen=True, slots=True)
class S3ObjectMeta:
    """Normalized metadata for a listed S3 object."""

    bucket: str
    key: str
    size_bytes: int
    etag: str | None = None
    last_modified: datetime | None = None
    storage_class: str | None = None


def parse_s3_uri(uri: str) -> tuple[str, str]:
    """Parse ``s3://bucket/key`` into ``(bucket, key)``."""
    cleaned = uri.strip()
    if not cleaned.startswith("s3://"):
        raise ValueError(f"Expected s3:// URI, got {uri!r}")
    rest = cleaned[5:]
    bucket, _, key = rest.partition("/")
    if not bucket:
        raise ValueError(f"Missing bucket name in URI {uri!r}")
    return bucket, key


def _create_default_client(config: S3ConnectorConfig) -> S3ClientProtocol:
    if not _HAS_BOTO3 or _boto3 is None:
        raise ConfigurationError(
            "boto3 is required for S3Connector when no client is injected. "
            "Install with: pip install 'enterprise-document-intelligence[s3]'"
        )
    kwargs: dict[str, Any] = {"region_name": config.region_name}
    if config.endpoint_url:
        kwargs["endpoint_url"] = config.endpoint_url
    if config.aws_access_key_id:
        kwargs["aws_access_key_id"] = config.aws_access_key_id
    if config.aws_secret_access_key:
        kwargs["aws_secret_access_key"] = config.aws_secret_access_key
    if config.aws_session_token:
        kwargs["aws_session_token"] = config.aws_session_token
    return _boto3.client("s3", **kwargs)  # type: ignore[no-any-return]


def _extract_error_code(exc: BaseException) -> str | None:
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        err = response.get("Error", {})
        if isinstance(err, dict):
            code = err.get("Code")
            return str(code) if code is not None else None
    return None


class S3Connector(BaseConnector):
    """Ingestion connector for AWS S3 and compatible object storage services."""

    def __init__(
        self,
        config: S3ConnectorConfig,
        *,
        client: S3ClientProtocol | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(
            name=name or f"s3:{config.bucket}",
            source_type=IngestionSourceType.S3,
        )
        self.config = config
        self._client = client

    def _get_client(self) -> S3ClientProtocol:
        if self._client is None:
            self._client = _create_default_client(self.config)
        return self._client

    def _probe(self) -> None:
        client = self._get_client()
        try:
            client.head_bucket(Bucket=self.config.bucket)
        except Exception as exc:
            raise ConnectorError(
                f"Unable to access S3 bucket '{self.config.bucket}': {exc}",
                cause=exc,
                details={"bucket": self.config.bucket, "code": _extract_error_code(exc)},
            ) from exc

    def _matches_suffix(self, key: str) -> bool:
        if not self.config.include_suffixes:
            return True
        lower = key.lower()
        return any(lower.endswith(s.lower()) for s in self.config.include_suffixes)

    def iter_objects(self, *, limit: int | None = None) -> Iterator[S3ObjectMeta]:
        """Iterate normalized object metadata across paginated ``list_objects_v2`` calls."""
        self._ensure_connected()
        client = self._get_client()
        token: str | None = None
        yielded = 0

        while True:
            params: dict[str, Any] = {
                "Bucket": self.config.bucket,
                "Prefix": self.config.prefix,
                "MaxKeys": self.config.page_size,
            }
            if token:
                params["ContinuationToken"] = token
            try:
                response = client.list_objects_v2(**params)
            except (BotoCoreError, ClientError, OSError) as exc:
                raise ConnectorError(
                    f"Failed listing S3 bucket '{self.config.bucket}': {exc}",
                    cause=exc,
                    details={"bucket": self.config.bucket, "prefix": self.config.prefix},
                ) from exc

            for obj in response.get("Contents", []):
                key = str(obj.get("Key", ""))
                if not key or key.endswith("/"):
                    continue
                size = int(obj.get("Size", 0))
                if self.config.max_file_size_bytes is not None and size > self.config.max_file_size_bytes:
                    continue
                if not self._matches_suffix(key):
                    continue
                last_mod = obj.get("LastModified")
                yield S3ObjectMeta(
                    bucket=self.config.bucket,
                    key=key,
                    size_bytes=size,
                    etag=str(obj["ETag"]).strip('"') if obj.get("ETag") else None,
                    last_modified=ensure_utc(last_mod) if isinstance(last_mod, datetime) else None,
                    storage_class=obj.get("StorageClass"),
                )
                yielded += 1
                if limit is not None and yielded >= limit:
                    return

            if not response.get("IsTruncated"):
                return
            token = response.get("NextContinuationToken")
            if not token:
                return

    def list_items(self, *, limit: int | None = None) -> Iterator[SourceItem]:
        for meta in self.iter_objects(limit=limit):
            filename = PurePosixPath(meta.key).name or meta.key
            yield SourceItem(
                source_id=meta.key,
                source_uri=f"s3://{meta.bucket}/{meta.key}",
                source_type=IngestionSourceType.S3,
                filename=filename,
                size_bytes=meta.size_bytes,
                mime_type=guess_mime_type(filename),
                etag=meta.etag,
                modified_at=meta.last_modified,
                metadata={
                    "bucket": meta.bucket,
                    "key": meta.key,
                    "storage_class": meta.storage_class,
                },
            )

    def fetch_item(self, item: SourceItem) -> FetchedItem:
        self._ensure_connected()
        client = self._get_client()
        try:
            response = client.get_object(Bucket=self.config.bucket, Key=item.source_id)
            body = response["Body"]
            data = body.read() if hasattr(body, "read") else bytes(body)
        except Exception as exc:
            code = _extract_error_code(exc)
            if code in {"NoSuchKey", "404"}:
                raise NotFoundError(
                    f"S3 object not found: s3://{self.config.bucket}/{item.source_id}",
                    cause=exc,
                ) from exc
            raise ConnectorError(
                f"Failed to download S3 object '{item.source_id}': {exc}",
                cause=exc,
                details={"bucket": self.config.bucket, "key": item.source_id, "code": code},
            ) from exc

        raw_ct = response.get("ContentType")
        content_type = (
            normalize_mime_type(str(raw_ct)) if raw_ct else (item.mime_type or guess_mime_type(item.filename))
        )
        return FetchedItem(source=item, content=data, content_type=content_type)

    def acknowledge(self, item: SourceItem) -> None:
        self._ensure_connected()
        client = self._get_client()
        if self.config.archive_prefix:
            rel_name = item.source_id[len(self.config.prefix) :] if self.config.prefix and item.source_id.startswith(self.config.prefix) else item.source_id
            dest_key = f"{self.config.archive_prefix.rstrip('/')}/{rel_name.lstrip('/')}"
            client.copy_object(
                Bucket=self.config.bucket,
                CopySource={"Bucket": self.config.bucket, "Key": item.source_id},
                Key=dest_key,
            )
            client.delete_object(Bucket=self.config.bucket, Key=item.source_id)
        elif self.config.delete_after_ack:
            client.delete_object(Bucket=self.config.bucket, Key=item.source_id)
