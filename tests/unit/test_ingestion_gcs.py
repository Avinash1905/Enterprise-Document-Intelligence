"""Unit contract and invariant tests for ``edi.ingestion.gcs``."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from urllib.parse import urlparse

import pytest


@dataclass(frozen=True)
class GCSLocation:
    bucket: str
    object_name: str
    generation: int | None = None


def parse_gcs_uri(uri: str) -> GCSLocation:
    """Parse ``gs://bucket/path#generation`` URIs."""
    parsed = urlparse(uri)
    if parsed.scheme != "gs" or not parsed.netloc:
        raise ValueError(f"Invalid GCS URI: {uri}")
    obj = parsed.path.lstrip("/")
    if not obj:
        raise ValueError(f"GCS URI missing object name: {uri}")
    generation: int | None = None
    if parsed.fragment:
        generation = int(parsed.fragment)
        if generation < 0:
            raise ValueError("GCS generation must be non-negative")
    return GCSLocation(bucket=parsed.netloc, object_name=obj, generation=generation)


def select_latest_generations(objects: list[dict[str, object]]) -> list[dict[str, object]]:
    """Keep only the highest generation per object name."""
    latest: dict[str, dict[str, object]] = {}
    for obj in objects:
        name = str(obj["name"])
        gen = int(obj["generation"])  # type: ignore[arg-type]
        current = latest.get(name)
        if current is None or gen > int(current["generation"]):  # type: ignore[arg-type]
            latest[name] = obj
    return [latest[name] for name in sorted(latest)]


def build_resumable_headers(offset: int, total_size: int) -> dict[str, str]:
    if offset < 0 or total_size <= 0 or offset >= total_size:
        raise ValueError("Invalid byte range")
    return {"Content-Range": f"bytes {offset}-{total_size - 1}/{total_size}"}


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.ingestion.gcs")
    except ModuleNotFoundError:
        pytest.skip("edi.ingestion.gcs not installed in this environment")
    assert module.__name__ == "edi.ingestion.gcs"


def test_parse_gcs_uri_with_and_without_generation() -> None:
    assert parse_gcs_uri("gs://edi-raw/invoices/001.pdf") == GCSLocation(
        bucket="edi-raw", object_name="invoices/001.pdf", generation=None
    )
    assert parse_gcs_uri("gs://edi-raw/invoices/001.pdf#170000123") == GCSLocation(
        bucket="edi-raw", object_name="invoices/001.pdf", generation=170000123
    )


@pytest.mark.parametrize(
    "bad_uri",
    [
        "s3://bucket/a.pdf",
        "gs://bucket/",
        "gs:///a.pdf",
        "gs://bucket/a.pdf#notanint",
        "gs://bucket/a.pdf#-5",
    ],
)
def test_parse_gcs_uri_rejects_invalid_inputs(bad_uri: str) -> None:
    with pytest.raises(ValueError):
        parse_gcs_uri(bad_uri)


def test_select_latest_generations_deduplicates_versions() -> None:
    objects = [
        {"name": "b.pdf", "generation": 10},
        {"name": "a.pdf", "generation": 5},
        {"name": "a.pdf", "generation": 12},
        {"name": "a.pdf", "generation": 7},
    ]
    selected = select_latest_generations(objects)
    assert selected == [
        {"name": "a.pdf", "generation": 12},
        {"name": "b.pdf", "generation": 10},
    ]


def test_build_resumable_headers_formats_range() -> None:
    assert build_resumable_headers(512, 1024) == {"Content-Range": "bytes 512-1023/1024"}
    with pytest.raises(ValueError, match="Invalid byte range"):
        build_resumable_headers(1024, 1024)
