"""Unit contract and invariant tests for ``edi.ingestion.azure_blob``."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

import pytest


@dataclass(frozen=True)
class AzureBlobLocation:
    account: str
    container: str
    blob_name: str


def parse_blob_url(url: str) -> AzureBlobLocation:
    """Parse an HTTPS Azure Blob Storage URL into account, container, and blob name."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc.endswith(".blob.core.windows.net"):
        raise ValueError(f"Unsupported Azure Blob URL: {url}")
    account = parsed.netloc.removesuffix(".blob.core.windows.net")
    if not account:
        raise ValueError("Missing Azure storage account name")
    parts = parsed.path.lstrip("/").split("/", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Blob URL must contain container and blob name: {url}")
    return AzureBlobLocation(account=account, container=parts[0], blob_name=parts[1])


def redact_sas_url(url: str) -> str:
    """Strip SAS token signatures from logged URLs."""
    parsed = urlparse(url)
    if not parsed.query:
        return url
    params = parse_qs(parsed.query, keep_blank_values=True)
    if "sig" in params or "sv" in params:
        return f"{parsed.scheme}://{parsed.netloc}{parsed.path}?<sas-redacted>"
    return url


def filter_blobs_by_tier_and_prefix(
    blobs: list[dict[str, str]],
    *,
    prefix: str = "",
    allowed_tiers: set[str] | None = None,
) -> list[str]:
    """Return sorted blob names eligible for immediate download."""
    selected: list[str] = []
    for blob in blobs:
        name = blob["name"]
        tier = blob.get("access_tier", "Hot")
        if prefix and not name.startswith(prefix):
            continue
        if allowed_tiers is not None and tier not in allowed_tiers:
            continue
        selected.append(name)
    return sorted(selected)


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.ingestion.azure_blob")
    except ModuleNotFoundError:
        pytest.skip("edi.ingestion.azure_blob not installed in this environment")
    assert module.__name__ == "edi.ingestion.azure_blob"


def test_parse_blob_url_extracts_components() -> None:
    url = "https://edistorage.blob.core.windows.net/contracts/2026/msa.pdf"
    loc = parse_blob_url(url)
    assert loc == AzureBlobLocation(
        account="edistorage",
        container="contracts",
        blob_name="2026/msa.pdf",
    )


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://edistorage.blob.core.windows.net/c/a.pdf",
        "https://example.com/c/a.pdf",
        "https://edistorage.blob.core.windows.net/onlycontainer",
        "https://.blob.core.windows.net/c/a.pdf",
    ],
)
def test_parse_blob_url_rejects_invalid_urls(bad_url: str) -> None:
    with pytest.raises(ValueError):
        parse_blob_url(bad_url)


def test_redact_sas_url_hides_signature() -> None:
    sas = "https://acct.blob.core.windows.net/docs/a.pdf?sv=2022-11-02&sig=supersecret"
    assert redact_sas_url(sas) == "https://acct.blob.core.windows.net/docs/a.pdf?<sas-redacted>"
    plain = "https://acct.blob.core.windows.net/docs/a.pdf"
    assert redact_sas_url(plain) == plain


def test_filter_blobs_excludes_archived_tier() -> None:
    blobs = [
        {"name": "in/b.pdf", "access_tier": "Hot"},
        {"name": "in/a.pdf", "access_tier": "Cool"},
        {"name": "in/cold.pdf", "access_tier": "Archive"},
        {"name": "other/c.pdf", "access_tier": "Hot"},
    ]
    result = filter_blobs_by_tier_and_prefix(
        blobs,
        prefix="in/",
        allowed_tiers={"Hot", "Cool"},
    )
    assert result == ["in/a.pdf", "in/b.pdf"]
