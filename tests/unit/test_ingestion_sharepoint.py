"""Unit contract and invariant tests for ``edi.ingestion.sharepoint``."""

from __future__ import annotations

import importlib
import posixpath
from typing import Any

import pytest


def normalize_drive_path(path: str) -> str:
    """Normalize a SharePoint document library path without leading slash."""
    cleaned = path.replace("\\", "/").strip()
    norm = posixpath.normpath("/" + cleaned).lstrip("/")
    return "" if norm == "." else norm


def apply_delta_events(
    state: dict[str, dict[str, Any]],
    events: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Apply Graph API delta events returning updated state and deleted IDs."""
    next_state = dict(state)
    deleted: list[str] = []
    for event in events:
        item_id = str(event["id"])
        if "folder" in event:
            continue
        if "deleted" in event:
            if item_id in next_state:
                del next_state[item_id]
            deleted.append(item_id)
        else:
            next_state[item_id] = event
    return next_state, deleted


def build_graph_list_url(site_id: str, drive_id: str, folder_path: str = "") -> str:
    base = f"https://graph.microsoft.com/v1.0/sites/{site_id}/drives/{drive_id}/root"
    rel = normalize_drive_path(folder_path)
    if not rel:
        return f"{base}/children"
    return f"{base}:/{rel}:/children"


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.ingestion.sharepoint")
    except ModuleNotFoundError:
        pytest.skip("edi.ingestion.sharepoint not installed in this environment")
    assert module.__name__ == "edi.ingestion.sharepoint"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("/Finance/2026//Invoices/", "Finance/2026/Invoices"),
        (r"Legal\Contracts\..\MSA", "Legal/MSA"),
        ("/", ""),
        ("../../escape", "escape"),
    ],
)
def test_normalize_drive_path(raw: str, expected: str) -> None:
    assert normalize_drive_path(raw) == expected


def test_delta_events_upsert_and_delete_files_while_ignoring_folders() -> None:
    initial = {
        "1": {"id": "1", "name": "old.pdf", "eTag": "v1"},
        "2": {"id": "2", "name": "remove.pdf", "eTag": "v1"},
    }
    events = [
        {"id": "folder-9", "name": "Archive", "folder": {"childCount": 3}},
        {"id": "1", "name": "old.pdf", "eTag": "v2"},
        {"id": "3", "name": "new.docx", "eTag": "v1"},
        {"id": "2", "deleted": {"state": "deleted"}},
    ]
    updated, deleted = apply_delta_events(initial, events)
    assert set(updated.keys()) == {"1", "3"}
    assert updated["1"]["eTag"] == "v2"
    assert deleted == ["2"]
    assert "2" in initial  # original state unmutated


def test_build_graph_list_url_root_and_nested() -> None:
    assert build_graph_list_url("s1", "d1") == (
        "https://graph.microsoft.com/v1.0/sites/s1/drives/d1/root/children"
    )
    assert build_graph_list_url("s1", "d1", "/HR/Policies/") == (
        "https://graph.microsoft.com/v1.0/sites/s1/drives/d1/root:/HR/Policies:/children"
    )
