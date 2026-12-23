# Security Controls & Incident Runbook

## Defense-in-Depth Controls

1. **Authentication & RBAC**
   - Short-lived bearer tokens validated on every API request.
   - Least-privilege roles: `viewer` (read/search/RAG), `analyst` (+ upload, PII unmask), `admin` (+ delete, audit log export).
   - Tenant isolation is enforced on both metadata filters and storage prefixes (`EDI_TENANT_ISOLATION=true` mandatory in `prod`).

2. **Upload & Ingestion Safety**
   - Extension allow-list, MIME sniffing, 50 MB file cap, and filename sanitization blocking path traversal.
   - Exact SHA-256 deduplication scoped per tenant to prevent cross-tenant existence leaks.

3. **PII Detection & Redaction**
   - Automated detection for `EMAIL`, `PHONE`, `SSN`, `CREDIT_CARD`, `ADDRESS`, and `ACCOUNT_ID`.
   - Values are masked by default in the viewer; unmasking requires `analyst`/`admin` role and writes an immutable `pii_unmask` audit entry.

4. **Prompt-Injection & RAG Guardrails**
   - Retrieved chunks are HTML/XML-escaped inside `<source id="...">` blocks.
   - Injection heuristics flag override attempts before generation.
   - Inline citation verifier rejects hallucinated source IDs not present in retrieved context.

## Incident Response Runbook

1. **Suspected Cross-Tenant Leak**: Immediately revoke affected API tokens, inspect `/v1/audit` for mismatched `tenant_id` traces, and enable maintenance mode on ingress.
2. **Unexpected PII Exposure**: Capture affected `document_id` and `traceId`, rotate masking/encryption keys if compromised, and trigger full re-indexing of affected tenant buckets.
3. **High Prompt-Injection Spike**: Tighten guardrail threshold in deployment config, capture anonymized trigger samples, and add regression cases to `tests/test_rag_security.py`.
