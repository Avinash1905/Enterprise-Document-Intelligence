# Enterprise Document Intelligence

A modular, production-oriented platform for ingesting, parsing, indexing, auditing, and querying complex enterprise documents (PDFs, Office files, scans, emails, invoices, contracts, and regulatory filings).

## Architecture Overview

```text
Ingestion -> Preprocessing -> OCR & Layout -> Parsing & NER -> Chunking & Indexing
    -> Hybrid Retrieval & Reranking -> RAG & Citations -> Security & Compliance
    -> API & Workers -> Web Console -> Evaluation & MLOps -> Infrastructure
```

## Module Layout

| Package / Directory | Responsibility |
| --- | --- |
| `src/edi/core/` | Config, domain models, exceptions, telemetry, registries, resilience, caching, utilities |
| `src/edi/ingestion/` | Local, S3, GCS, Azure Blob, SharePoint, email, webhook, dedup & quarantine connectors |
| `src/edi/ocr/` | Image preprocessing, Tesseract/cloud OCR, layout, table/form OCR, marks, ensemble |
| `src/edi/parsing/` | PDF, DOCX, XLSX/CSV, PPTX, HTML/XML/MD, email, invoice, contract & domain parsers |
| `src/edi/nlp/` | Chunking, NER, classification, PII detection, summarization, embeddings, topics, risk |
| `src/edi/indexing/` | Vector stores, BM25, hybrid RRF, metadata filters, rerankers, query expansion, graph RAG |
| `src/edi/rag/` | Prompt templates, LLM adapters, citation grounding, synthesis pipeline, guardrails |
| `src/edi/security/` | Auth, RBAC/ABAC, redaction, hash-chained audit logs, retention & GDPR compliance |
| `src/edi/workflows/` | DAG engine, async job queue, SLA scheduler, webhooks & notifications |
| `src/edi/api/` | FastAPI app factory, middleware, schemas, REST/SSE routes, SDK client & CLI |
| `src/edi/eval/` | Retrieval metrics (MRR/NDCG/Recall), RAG evaluators, benchmark harness |
| `frontend/src/` | TypeScript types, API client, React hooks, upload/viewer/search/chat/audit UI |
| `tests/` | Unit test suites across core, ingestion, OCR, parsing, NLP, indexing, RAG & workflows |
| `infra/` | Dockerfile, Compose, Kubernetes, Helm values & GitHub Actions CI |
| `docs/` | Architecture, API guide, security runbook, deployment guide & ADRs |

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## License

MIT
