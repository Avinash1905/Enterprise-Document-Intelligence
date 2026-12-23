# Architecture Overview

Enterprise Document Intelligence (`edi`) is a multi-tenant platform for ingesting, extracting, securing, indexing, and querying unstructured business documents with verifiable citations.

## Pipeline Flow

```mermaid
flowchart LR
    U[Clients / Connectors] --> API[API Gateway]
    API --> Q[Job Queue / DAG Engine]
    Q --> OCR[OCR & Layout]
    OCR --> P[Structured Parsers]
    P --> NLP[Chunking / NER / PII]
    NLP --> IDX[Hybrid Index: BM25 + Vector]
    IDX --> RAG[RAG Engine + Guardrails]
    RAG --> UI[React Console / SSE]
```

## Subsystems

| Layer | Package | Responsibility |
| --- | --- | --- |
| Core | `edi.core` | Settings, domain models, TTL cache, retries, circuit breakers |
| Ingestion | `edi.ingestion` | Connectors, MIME/size validation, SHA-256 & SimHash dedup |
| OCR | `edi.ocr` | Deskew/contrast preprocessing, layout sorting, quality scoring |
| Parsing | `edi.parsing` | Markdown/HTML, CSV/XLSX, invoice, and contract extraction |
| NLP | `edi.nlp` | Overlapping chunking, NER, PII detection/redaction, classification |
| Indexing | `edi.indexing` | BM25, dense vectors, metadata/tenant filters, RRF fusion |
| RAG & Security | `edi.rag`, `edi.security` | Grounded prompt assembly, citations, RBAC, prompt-injection defense |
| Workflows | `edi.workflows` | Topological DAG runner, priority retry queue, DLQ |
| Evaluation | `edi.eval` | MRR/NDCG/Recall/Precision, faithfulness, synthetic benchmark gate |
| Frontend | `frontend/` | Upload queue, bbox/PII document viewer, hybrid search, chat, audit log |

## Design Invariants

1. **Tenant Isolation First**: Every query, cache key, and index lookup requires a verified `tenant_id`.
2. **Citation Grounding**: RAG responses must emit inline chunk IDs verified against retrieved context.
3. **Immutable Auditability**: Document uploads, searches, RAG queries, deletes, and PII unmask events emit append-only audit records.
4. **Offline Testability**: Core algorithms and evaluation gates run deterministically without external LLM APIs.
