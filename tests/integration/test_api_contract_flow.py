"""Integration tests validating EDI REST API response contracts and error envelopes."""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FieldSpec:
    """Schema constraint for a JSON response field."""

    name: str
    expected_types: tuple[type[Any], ...]
    required: bool = True
    non_empty: bool = False


@dataclass(frozen=True)
class EndpointContract:
    """Minimal declarative contract for an API endpoint response."""

    method: str
    path: str
    status_code: int
    fields: tuple[FieldSpec, ...]


def validate_contract(payload: dict[str, Any], contract: EndpointContract) -> list[str]:
    """Validate a JSON object against an EndpointContract and return error messages."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return [f"{contract.method} {contract.path}: body must be a JSON object"]
    for spec in contract.fields:
        if spec.name not in payload:
            if spec.required:
                errors.append(f"missing required field '{spec.name}'")
            continue
        value = payload[spec.name]
        if not isinstance(value, spec.expected_types):
            allowed = "/".join(t.__name__ for t in spec.expected_types)
            errors.append(f"field '{spec.name}' expected {allowed}, got {type(value).__name__}")
            continue
        if spec.non_empty and isinstance(value, (str, list, dict)) and len(value) == 0:
            errors.append(f"field '{spec.name}' must not be empty")
    return errors


class MockEdiRouter:
    """Deterministic in-process router simulating EDI v1 API payloads."""

    def __init__(self) -> None:
        self._docs: dict[str, dict[str, Any]] = {}

    def handle(self, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        if method == "POST" and path == "/v1/documents":
            body = body or {}
            if not body.get("filename"):
                return 422, {
                    "error_code": "VALIDATION_ERROR",
                    "message": "filename is required",
                    "request_id": "req-err-1",
                }
            doc_id = f"doc-{len(self._docs) + 1:04d}"
            record = {
                "doc_id": doc_id,
                "filename": body["filename"],
                "status": "indexed",
                "page_count": int(body.get("page_count", 1)),
            }
            self._docs[doc_id] = record
            return 201, record

        if method == "GET" and path.startswith("/v1/documents/"):
            doc_id = path.rsplit("/", 1)[-1]
            if doc_id not in self._docs:
                return 404, {
                    "error_code": "NOT_FOUND",
                    "message": f"document {doc_id} not found",
                    "request_id": "req-err-2",
                }
            return 200, dict(self._docs[doc_id])

        if method == "POST" and path == "/v1/search":
            query = (body or {}).get("query", "")
            hits = [
                {"doc_id": doc["doc_id"], "score": 0.92, "snippet": doc["filename"]}
                for doc in self._docs.values()
                if query.lower() in doc["filename"].lower()
            ]
            return 200, {"query": query, "total_hits": len(hits), "results": hits}

        return 405, {
            "error_code": "METHOD_NOT_ALLOWED",
            "message": f"{method} {path} not supported",
            "request_id": "req-err-3",
        }


INGEST_CONTRACT = EndpointContract(
    method="POST",
    path="/v1/documents",
    status_code=201,
    fields=(
        FieldSpec("doc_id", (str,), non_empty=True),
        FieldSpec("filename", (str,), non_empty=True),
        FieldSpec("status", (str,), non_empty=True),
        FieldSpec("page_count", (int,)),
    ),
)

SEARCH_CONTRACT = EndpointContract(
    method="POST",
    path="/v1/search",
    status_code=200,
    fields=(
        FieldSpec("query", (str,)),
        FieldSpec("total_hits", (int,)),
        FieldSpec("results", (list,)),
    ),
)

ERROR_CONTRACT = EndpointContract(
    method="ANY",
    path="*",
    status_code=400,
    fields=(
        FieldSpec("error_code", (str,), non_empty=True),
        FieldSpec("message", (str,), non_empty=True),
        FieldSpec("request_id", (str,), non_empty=True),
    ),
)


class TestApiContractFlow(unittest.TestCase):
    """Verify happy-path and error payloads adhere to EDI v1 contracts."""

    def setUp(self) -> None:
        self.router = MockEdiRouter()

    def test_ingest_get_and_search_contracts(self) -> None:
        status, body = self.router.handle("POST", "/v1/documents", {"filename": "invoice_q1.pdf", "page_count": 3})
        self.assertEqual(status, 201)
        self.assertEqual(validate_contract(body, INGEST_CONTRACT), [])

        get_status, get_body = self.router.handle("GET", f"/v1/documents/{body['doc_id']}")
        self.assertEqual(get_status, 200)
        self.assertEqual(validate_contract(get_body, INGEST_CONTRACT), [])

        search_status, search_body = self.router.handle("POST", "/v1/search", {"query": "invoice"})
        self.assertEqual(search_status, 200)
        self.assertEqual(validate_contract(search_body, SEARCH_CONTRACT), [])
        self.assertEqual(search_body["total_hits"], 1)

    def test_error_envelopes_match_contract(self) -> None:
        status_422, err_422 = self.router.handle("POST", "/v1/documents", {})
        self.assertEqual(status_422, 422)
        self.assertEqual(validate_contract(err_422, ERROR_CONTRACT), [])

        status_404, err_404 = self.router.handle("GET", "/v1/documents/missing")
        self.assertEqual(status_404, 404)
        self.assertEqual(validate_contract(err_404, ERROR_CONTRACT), [])


if __name__ == "__main__":
    unittest.main()
