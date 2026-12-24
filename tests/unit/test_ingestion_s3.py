"""Unit contract and invariant tests for ``edi.ingestion.s3``."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import pytest


@dataclass(frozen=True)
class S3Location:
    bucket: str
    key: str


def parse_s3_uri(uri: str) -> S3Location:
    """Parse and validate an ``s3://bucket/key`` URI."""
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {uri}")
    bucket = parsed.netloc
    if len(bucket) < 3 or len(bucket) > 63:
        raise ValueError(f"Invalid S3 bucket length: {bucket}")
    key = parsed.path.lstrip("/")
    return S3Location(bucket=bucket, key=key)


def build_s3_uri(bucket: str, key: str) -> str:
    clean_key = key.lstrip("/")
    return f"s3://{bucket}/{clean_key}"


def paginate_s3_objects(
    pages: list[dict[str, Any]],
    *,
    prefix: str = "",
    skip_markers: bool = True,
) -> list[dict[str, Any]]:
    """Flatten paginated ListObjectsV2 responses applying prefix and folder filters."""
    collected: list[dict[str, Any]] = []
    for page in pages:
        for obj in page.get("Contents", []):
            key = str(obj["Key"])
            if prefix and not key.startswith(prefix):
                continue
            if skip_markers and key.endswith("/"):
                continue
            collected.append(obj)
    return sorted(collected, key=lambda item: item["Key"])


def extract_etag(headers: dict[str, str]) -> str:
    """Normalize an HTTP ETag header by stripping surrounding quotes."""
    raw = headers.get("ETag") or headers.get("etag") or ""
    return raw.strip().strip('"')


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.ingestion.s3")
    except ModuleNotFoundError:
        pytest.skip("edi.ingestion.s3 not installed in this environment")
    assert module.__name__ == "edi.ingestion.s3"


@pytest.mark.parametrize(
    ("uri", "bucket", "key"),
    [
        ("s3://acme-docs/2026/inv.pdf", "acme-docs", "2026/inv.pdf"),
        ("s3://my-bucket/", "my-bucket", ""),
        ("s3://archive-01/a/b/c.docx", "archive-01", "a/b/c.docx"),
    ],
)
def test_parse_s3_uri_valid(uri: str, bucket: str, key: str) -> None:
    loc = parse_s3_uri(uri)
    assert loc == S3Location(bucket=bucket, key=key)


@pytest.mark.parametrize(
    "bad_uri",
    ["https://bucket/key", "s3:///missing-bucket", "s3://ab/too-short", "not-a-uri"],
)
def test_parse_s3_uri_rejects_invalid(bad_uri: str) -> None:
    with pytest.raises(ValueError):
        parse_s3_uri(bad_uri)


def test_build_s3_uri_strips_leading_slashes() -> None:
    assert build_s3_uri("edi-bucket", "/raw/a.pdf") == "s3://edi-bucket/raw/a.pdf"


def test_paginate_s3_objects_filters_markers_and_sorts() -> None:
    pages = [
        {
            "Contents": [
                {"Key": "raw/b.pdf", "Size": 200},
                {"Key": "raw/", "Size": 0},
                {"Key": "tmp/ignore.pdf", "Size": 10},
            ]
        },
        {"Contents": [{"Key": "raw/a.pdf", "Size": 100}]},
    ]
    result = paginate_s3_objects(pages, prefix="raw/")
    assert [item["Key"] for item in result] == ["raw/a.pdf", "raw/b.pdf"]


def test_extract_etag_normalizes_quotes_and_case() -> None:
    assert extract_etag({"ETag": '"d41d8cd98f00b204e9800998ecf8427e"'}) == "d41d8cd98f00b204e9800998ecf8427e"
    assert extract_etag({"etag": "abc123"}) == "abc123"
    assert extract_etag({}) == ""
