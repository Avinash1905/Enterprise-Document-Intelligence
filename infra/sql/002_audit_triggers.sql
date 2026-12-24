-- Enterprise Document Intelligence (EDI) - Integrity & Audit Triggers
-- Migration: 002_audit_triggers.sql

BEGIN;

-- Maintain updated_at timestamps automatically on mutable tables.
CREATE OR REPLACE FUNCTION edi_touch_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at := NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_tenants_touch_updated_at ON tenants;
CREATE TRIGGER trg_tenants_touch_updated_at
    BEFORE UPDATE ON tenants
    FOR EACH ROW
    EXECUTE FUNCTION edi_touch_updated_at();

DROP TRIGGER IF EXISTS trg_documents_touch_updated_at ON documents;
CREATE TRIGGER trg_documents_touch_updated_at
    BEFORE UPDATE ON documents
    FOR EACH ROW
    EXECUTE FUNCTION edi_touch_updated_at();

-- Prevent deletion or erasure of documents currently protected by legal hold.
CREATE OR REPLACE FUNCTION edi_protect_legal_hold()
RETURNS TRIGGER AS $$
BEGIN
    IF TG_OP = 'DELETE' AND OLD.legal_hold THEN
        RAISE EXCEPTION 'Cannot delete document % while legal_hold is active', OLD.doc_id
            USING ERRCODE = 'check_violation';
    END IF;
    IF TG_OP = 'UPDATE' AND OLD.legal_hold AND NEW.status = 'erased' THEN
        RAISE EXCEPTION 'Cannot erase document % while legal_hold is active', OLD.doc_id
            USING ERRCODE = 'check_violation';
    END IF;
    IF TG_OP = 'DELETE' THEN
        RETURN OLD;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_documents_legal_hold_guard ON documents;
CREATE TRIGGER trg_documents_legal_hold_guard
    BEFORE UPDATE OR DELETE ON documents
    FOR EACH ROW
    EXECUTE FUNCTION edi_protect_legal_hold();

-- Enforce tenant consistency between documents and child chunks.
CREATE OR REPLACE FUNCTION edi_enforce_chunk_tenant()
RETURNS TRIGGER AS $$
DECLARE
    parent_tenant TEXT;
BEGIN
    SELECT tenant_id INTO parent_tenant FROM documents WHERE doc_id = NEW.doc_id;
    IF parent_tenant IS NULL THEN
        RAISE EXCEPTION 'Parent document % does not exist', NEW.doc_id
            USING ERRCODE = 'foreign_key_violation';
    END IF;
    IF NEW.tenant_id <> parent_tenant THEN
        RAISE EXCEPTION 'Chunk tenant % does not match parent document tenant %',
            NEW.tenant_id, parent_tenant
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_chunks_enforce_tenant ON document_chunks;
CREATE TRIGGER trg_chunks_enforce_tenant
    BEFORE INSERT OR UPDATE ON document_chunks
    FOR EACH ROW
    EXECUTE FUNCTION edi_enforce_chunk_tenant();

-- Guarantee audit_events is strictly append-only (no UPDATE or DELETE).
CREATE OR REPLACE FUNCTION edi_prevent_audit_mutation()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'audit_events is append-only; % operations are forbidden', TG_OP
        USING ERRCODE = 'insufficient_privilege';
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_audit_events_immutable ON audit_events;
CREATE TRIGGER trg_audit_events_immutable
    BEFORE UPDATE OR DELETE ON audit_events
    FOR EACH ROW
    EXECUTE FUNCTION edi_prevent_audit_mutation();

-- Record row-level change events whenever a document is created, modified, or deleted.
CREATE OR REPLACE FUNCTION edi_log_document_change()
RETURNS TRIGGER AS $$
DECLARE
    target_doc   TEXT;
    target_ten   TEXT;
    prev_digest  CHAR(64);
    payload_text TEXT;
    new_digest   CHAR(64);
BEGIN
    target_doc := COALESCE(NEW.doc_id, OLD.doc_id);
    target_ten := COALESCE(NEW.tenant_id, OLD.tenant_id);

    SELECT COALESCE(entry_hash, REPEAT('0', 64))
      INTO prev_digest
      FROM audit_events
     ORDER BY event_seq DESC
     LIMIT 1;
    prev_digest := COALESCE(prev_digest, REPEAT('0', 64));

    payload_text := target_ten || '|' || TG_OP || '|' || target_doc || '|' || NOW()::TEXT;
    new_digest := ENCODE(SHA256(CONVERT_TO(prev_digest || '|' || payload_text, 'UTF8')), 'hex');

    INSERT INTO audit_events (
        tenant_id, actor_id, actor_role, action, resource_type, resource_id,
        outcome, details, prev_hash, entry_hash
    ) VALUES (
        target_ten,
        COALESCE(current_setting('edi.actor_id', TRUE), 'system'),
        COALESCE(current_setting('edi.actor_role', TRUE), 'service'),
        LOWER(TG_OP) || ':document',
        'document',
        target_doc,
        'allow',
        jsonb_build_object('op', TG_OP),
        prev_digest,
        new_digest
    );
    RETURN COALESCE(NEW, OLD);
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_documents_audit_log ON documents;
CREATE TRIGGER trg_documents_audit_log
    AFTER INSERT OR UPDATE OR DELETE ON documents
    FOR EACH ROW
    EXECUTE FUNCTION edi_log_document_change();

COMMIT;
