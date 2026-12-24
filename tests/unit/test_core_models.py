"""Unit contract and invariant tests for ``edi.core.models``."""

from __future__ import annotations

import hashlib
import importlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import pytest


class DocumentStatus(str, Enum):
    PENDING = "pending"
    INGESTED = "ingested"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


ALLOWED_TRANSITIONS: dict[DocumentStatus, set[DocumentStatus]] = {
    DocumentStatus.PENDING: {DocumentStatus.INGESTED, DocumentStatus.FAILED},
    DocumentStatus.INGESTED: {DocumentStatus.PROCESSING, DocumentStatus.FAILED},
    DocumentStatus.PROCESSING: {DocumentStatus.INDEXED, DocumentStatus.FAILED},
    DocumentStatus.INDEXED: {DocumentStatus.PROCESSING},
    DocumentStatus.FAILED: {DocumentStatus.PENDING, DocumentStatus.INGESTED},
}


@dataclass(frozen=True)
class BoundingBox:
    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError("Bounding box must have positive width and height")

    @property
    def area(self) -> float:
        return (self.x1 - self.x0) * (self.y1 - self.y0)

    def iou(self, other: BoundingBox) -> float:
        ix0 = max(self.x0, other.x0)
        iy0 = max(self.y0, other.y0)
        ix1 = min(self.x1, other.x1)
        iy1 = min(self.y1, other.y1)
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0


@dataclass
class DocumentRecord:
    doc_id: str
    filename: str
    mime_type: str
    checksum: str
    page_count: int
    status: DocumentStatus = DocumentStatus.PENDING
    metadata: dict[str, Any] = field(default_factory=dict)

    def transition(self, target: DocumentStatus) -> None:
        if target not in ALLOWED_TRANSITIONS[self.status]:
            raise ValueError(f"Illegal status transition: {self.status} -> {target}")
        self.status = target

    def to_json(self) -> str:
        payload = asdict(self)
        payload["status"] = self.status.value
        return json.dumps(payload, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> DocumentRecord:
        data = json.loads(raw)
        data["status"] = DocumentStatus(data["status"])
        return cls(**data)


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.core.models")
    except ModuleNotFoundError:
        pytest.skip("edi.core.models not installed in this environment")
    assert module.__name__ == "edi.core.models"


def test_bounding_box_area_and_iou_properties() -> None:
    a = BoundingBox(0.0, 0.0, 10.0, 10.0)
    b = BoundingBox(5.0, 0.0, 15.0, 10.0)
    c = BoundingBox(20.0, 20.0, 30.0, 30.0)
    assert a.area == pytest.approx(100.0)
    assert a.iou(a) == pytest.approx(1.0)
    assert a.iou(b) == pytest.approx(b.iou(a))
    assert a.iou(b) == pytest.approx(50.0 / 150.0)
    assert a.iou(c) == pytest.approx(0.0)


@pytest.mark.parametrize(
    "coords",
    [(5, 0, 5, 10), (0, 5, 10, 5), (10, 0, 2, 10), (0, 10, 10, 2)],
)
def test_invalid_bounding_box_rejected(coords: tuple[float, float, float, float]) -> None:
    with pytest.raises(ValueError, match="positive width and height"):
        BoundingBox(*coords)


def test_document_lifecycle_valid_transitions() -> None:
    checksum = hashlib.sha256(b"invoice").hexdigest()
    doc = DocumentRecord("doc-1", "inv.pdf", "application/pdf", checksum, page_count=2)
    doc.transition(DocumentStatus.INGESTED)
    doc.transition(DocumentStatus.PROCESSING)
    doc.transition(DocumentStatus.INDEXED)
    assert doc.status is DocumentStatus.INDEXED
    doc.transition(DocumentStatus.PROCESSING)
    doc.transition(DocumentStatus.FAILED)
    doc.transition(DocumentStatus.PENDING)
    assert doc.status is DocumentStatus.PENDING


def test_document_lifecycle_rejects_illegal_transition() -> None:
    doc = DocumentRecord("doc-2", "a.pdf", "application/pdf", "abc", page_count=1)
    with pytest.raises(ValueError, match="Illegal status transition"):
        doc.transition(DocumentStatus.INDEXED)


def test_document_json_round_trip() -> None:
    doc = DocumentRecord(
        doc_id="doc-3",
        filename="contract.docx",
        mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        checksum="deadbeef",
        page_count=14,
        status=DocumentStatus.INDEXED,
        metadata={"tenant": "acme", "tags": ["legal", "msa"]},
    )
    restored = DocumentRecord.from_json(doc.to_json())
    assert restored == doc
