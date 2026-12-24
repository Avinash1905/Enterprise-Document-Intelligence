-- Enterprise Document Intelligence (EDI) - Core PostgreSQL Schema
-- Migration: 001_schema.sql

BEGIN;

CREATE TABLE IF NOT EXISTS tenants (
    tenant_id       TEXT PRIMARY KEY,
    display_name    TEXT NOT NULL,
    data_region     TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'active'
                    CHECK (status IN ('active', 'suspended', 'offboarding')),
    retention_days  INTEGER NOT NULL DEFAULT 365 CHECK (retention_days > 0),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id          TEXT PRIMARY KEY,
    tenant_id       TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE RESTRICT,
    filename        TEXT NOT NULL,
    mime_type       TEXT NOT NULL,
    sha256          CHAR(64) NOT NULL,
    byte_size       BIGINT NOT NULL CHECK (byte_size >= 0),
    page_count      INTEGER NOT NULL CHECK (page_count >= 1),
    language        TEXT NOT NULL DEFAULT 'en',
    classification  TEXT NOT NULL DEFAULT 'INTERNAL'
                    CHECK (classification IN ('PUBLIC', 'INTERNAL', 'CONFIDENTIAL', 'RESTRICTED')),
    status          TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'processing', 'indexed', 'failed', 'erased')),
    legal_hold      BOOLEAN NOT NULL DEFAULT FALSE,
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (tenant_id, sha256)
);

CREATE INDEX IF NOT EXISTS idx_documents_tenant_status
    ON documents (tenant_id, status);
CREATE INDEX IF NOT EXISTS idx_documents_created_at
    ON documents (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_documents_metadata_gin
    ON documents USING GIN (metadata);

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id        TEXT PRIMARY KEY,
    doc_id          TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    tenant_id       TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE RESTRICT,
    chunk_index     INTEGER NOT NULL CHECK (chunk_index >= 0),
    page_number     INTEGER NOT NULL DEFAULT 1 CHECK (page_number >= 1),
    start_char      INTEGER NOT NULL CHECK (start_char >= 0),
    end_char        INTEGER NOT NULL CHECK (end_char > start_char),
    token_count     INTEGER NOT NULL CHECK (token_count >= 0),
    content         TEXT NOT NULL,
    content_hash    CHAR(64) NOT NULL,
    embedding_model TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (doc_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_tenant_doc
    ON document_chunks (tenant_id, doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_fts
    ON document_chunks USING GIN (to_tsvector('english', content));

CREATE TABLE IF NOT EXISTS extraction_jobs (
    job_id          TEXT PRIMARY KEY,
    tenant_id       TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE RESTRICT,
    doc_id          TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    pipeline_name   TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'queued'
                    CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
    attempts        INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    error_message   TEXT,
    started_at      TIMESTAMPTZ,
    finished_at     TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_jobs_tenant_status
    ON extraction_jobs (tenant_id, status, created_at);

CREATE TABLE IF NOT EXISTS audit_events (
    event_seq       BIGSERIAL PRIMARY KEY,
    tenant_id       TEXT NOT NULL,
    actor_id        TEXT NOT NULL,
    actor_role      TEXT NOT NULL,
    action          TEXT NOT NULL,
    resource_type   TEXT NOT NULL,
    resource_id     TEXT NOT NULL,
    outcome         TEXT NOT NULL CHECK (outcome IN ('allow', 'deny', 'error')),
    details         JSONB NOT NULL DEFAULT '{}'::jsonb,
    prev_hash       CHAR(64) NOT NULL,
    entry_hash      CHAR(64) NOT NULL UNIQUE,
    occurred_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_audit_tenant_time
    ON audit_events (tenant_id, occurred_at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_resource
    ON audit_events (resource_type, resource_id);

CREATE TABLE IF NOT EXISTS erasure_requests (
    request_id      TEXT PRIMARY KEY,
    tenant_id       TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE RESTRICT,
    subject_id      TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'completed', 'deferred_legal_hold')),
    erased_docs     INTEGER NOT NULL DEFAULT 0,
    deferred_docs   INTEGER NOT NULL DEFAULT 0,
    receipt_digest  CHAR(64),
    requested_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at    TIMESTAMPTZ
);

COMMIT;
