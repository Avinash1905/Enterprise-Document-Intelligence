"""Top-level smoke and metadata tests for Enterprise Document Intelligence."""

from __future__ import annotations

import importlib
import re

import pytest

import edi


def test_package_metadata_constants() -> None:
    """Verify package identity constants are populated and well-formed."""
    assert edi.__app_name__ == "Enterprise Document Intelligence"
    assert edi.__package_name__ == "enterprise-document-intelligence"
    assert re.match(r"^\d+\.\d+\.\d+", edi.__version__)


def test_version_tuple_parsing() -> None:
    """Ensure get_version_tuple parses default and explicit semver strings."""
    default_tuple = edi.get_version_tuple()
    assert len(default_tuple) >= 3
    assert all(isinstance(part, int) for part in default_tuple)
    assert edi.get_version_tuple("1.4.2")[:3] == (1, 4, 2)


def test_get_package_info_serializes_cleanly() -> None:
    """PackageInfo exposes expected keys in to_dict()."""
    info = edi.get_package_info()
    assert isinstance(info, edi.PackageInfo)
    payload = info.to_dict()
    assert payload["app_name"] == edi.__app_name__
    assert payload["package_name"] == edi.__package_name__
    assert payload["version"] == edi.__version__
    assert "python_version" in payload
    assert "platform" in payload


@pytest.mark.parametrize(
    "module_name",
    [
        "edi.core",
        "edi.ingestion",
        "edi.ocr",
        "edi.parsing",
        "edi.nlp",
        "edi.indexing",
        "edi.rag",
        "edi.security",
        "edi.workflows",
        "edi.eval",
    ],
)
def test_subpackage_imports(module_name: str) -> None:
    """Core EDI subpackages should import cleanly without optional cloud SDKs."""
    mod = importlib.import_module(module_name)
    assert mod is not None
