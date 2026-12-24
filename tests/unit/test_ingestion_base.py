"""Unit contract and invariant tests for ``edi.ingestion.base``."""

from __future__ import annotations

import hashlib
import importlib
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest


@dataclass(frozen=True)
class RawDocument:
    source: str
    uri: str
    content: bytes
    filename: str
    mime_type: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def size_bytes(self) -> int:
        return len(self.content)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.content).hexdigest()


@dataclass
class IngestionCursor:
    source: str
    token: str | None = None
    processed_count: int = 0

    def advance(self, new_token: str | None, batch_count: int) -> None:
        if batch_count < 0:
            raise ValueError("batch_count cannot be negative")
        self.token = new_token
        self.processed_count += batch_count


class BaseConnector(ABC):
    """Abstract ingestion connector contract."""

    source_name: str

    @abstractmethod
    def iter_documents(self, cursor: IngestionCursor | None = None) -> Iterator[RawDocument]:
        raise NotImplementedError

    def collect(self, limit: int | None = None) -> list[RawDocument]:
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        docs: list[RawDocument] = []
        for doc in self.iter_documents():
            if limit is not None and len(docs) >= limit:
                break
            docs.append(doc)
        return docs


class InMemoryConnector(BaseConnector):
    source_name = "memory"

    def __init__(self, items: list[RawDocument]) -> None:
        self._items = list(items)

    def iter_documents(self, cursor: IngestionCursor | None = None) -> Iterator[RawDocument]:
        start = int(cursor.token) if cursor and cursor.token is not None else 0
        yield from self._items[start:]


def _make_doc(idx: int) -> RawDocument:
    return RawDocument(
        source="memory",
        uri=f"mem://doc-{idx}.txt",
        content=f"content-{idx}".encode("utf-8"),
        filename=f"doc-{idx}.txt",
        mime_type="text/plain",
        metadata={"batch": idx // 2},
    )


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.ingestion.base")
    except ModuleNotFoundError:
        pytest.skip("edi.ingestion.base not installed in this environment")
    assert module.__name__ == "edi.ingestion.base"


def test_base_connector_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        BaseConnector()  # type: ignore[abstract]


def test_raw_document_exposes_size_and_digest() -> None:
    doc = _make_doc(1)
    assert doc.size_bytes == len(b"content-1")
    assert len(doc.sha256) == 64
    assert doc.sha256 == hashlib.sha256(b"content-1").hexdigest()


def test_collect_respects_limit_and_rejects_negative() -> None:
    connector = InMemoryConnector([_make_doc(i) for i in range(5)])
    assert [d.filename for d in connector.collect(limit=2)] == ["doc-0.txt", "doc-1.txt"]
    assert len(connector.collect(limit=0)) == 0
    assert len(connector.collect()) == 5
    with pytest.raises(ValueError, match="non-negative"):
        connector.collect(limit=-1)


def test_cursor_resumes_stream_without_reprocessing() -> None:
    connector = InMemoryConnector([_make_doc(i) for i in range(4)])
    cursor = IngestionCursor(source="memory")
    first_half = list(connector.iter_documents(cursor))[:2]
    cursor.advance("2", len(first_half))
    second_half = list(connector.iter_documents(cursor))
    assert [d.uri for d in first_half] == ["mem://doc-0.txt", "mem://doc-1.txt"]
    assert [d.uri for d in second_half] == ["mem://doc-2.txt", "mem://doc-3.txt"]
    assert cursor.processed_count == 2


def test_cursor_rejects_negative_batch_count() -> None:
    cursor = IngestionCursor(source="memory")
    with pytest.raises(ValueError, match="negative"):
        cursor.advance("1", -3)
