# API Guide

All API routes are prefixed with `/v1` and require `Authorization: Bearer <token>` and `X-Tenant-Id: <tenant-id>` headers unless otherwise noted.

## Endpoints

### Health

- `GET /healthz` — Liveness/readiness probe (unauthenticated). Returns `200 OK` with `{ "status": "ok" }`.

### Documents

- `GET /v1/documents?page=1&page_size=25&status=ready` — Paginated document inventory.
- `POST /v1/documents/upload` — `multipart/form-data` upload accepting `file`, `classification`, and optional JSON `tags`.
- `GET /v1/documents/{document_id}` — Detailed view including OCR blocks, bounding boxes, PII spans, and extracted fields.
- `DELETE /v1/documents/{document_id}` — Soft-delete document and purge vector/BM25 entries.

### Hybrid Search

`POST /v1/search`

```json
{
  "query": "invoice payment terms net 30",
  "topK": 10,
  "alpha": 0.5,
  "filters": {
    "kinds": ["invoice", "contract"],
    "classifications": ["internal", "confidential"]
  }
}
```

Returns ranked `hits` containing `lexicalScore`, `vectorScore`, `hybridScore`, `snippet`, and citation bounding boxes, plus facet buckets (`kinds`, `classifications`, `tags`).

### Grounded RAG Streaming (SSE)

`POST /v1/rag/stream` with `Accept: text/event-stream`

Request body:

```json
{
  "question": "What are the confidentiality retention obligations?",
  "document_ids": ["doc-msa-001"]
}
```

Streamed SSE JSON frame types:

- `token`: incremental generated text (`{ "type": "token", "token": "..." }`)
- `citation`: verified source reference (`{ "type": "citation", "citation": { ... } }`)
- `metadata`: trace ID and faithfulness score
- `error`: structured error message
- `done`: terminal frame followed by `[DONE]`

### Audit Log

- `GET /v1/audit?page=1&page_size=50&action=pii_unmask` — Paginated security audit entries (admin only).

## Error Format

```json
{
  "code": "INVALID_INPUT",
  "message": "File exceeds 50 MB upload limit.",
  "traceId": "tr-98c41a2b"
}
```
