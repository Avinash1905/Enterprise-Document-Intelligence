# Deployment Guide

## Local Development (Docker Compose)

```bash
docker compose -f infra/docker-compose.yml up --build
```

Services started:
- `api`: `http://localhost:8000` (health check at `/healthz`)
- `worker`: background DAG ingestion worker
- `postgres`: PostgreSQL 16 with `pgvector` on port `5432`
- `redis`: Redis 7.4 queue/cache broker on port `6379`

## Frontend Console

```bash
cd frontend
npm install
npm run dev
```

Verify types and production bundle before release:

```bash
npm run typecheck && npm run build
```

## Kubernetes / Helm Production Rollout

1. Create namespace and secrets (`edi-secrets` containing `database-url` and `redis-url`).
2. Review and override `infra/helm/values.yaml` for environment-specific image tags, ingress hosts, and TLS issuers.
3. Deploy:

```bash
helm upgrade --install edi ./infra/helm -n edi --create-namespace -f infra/helm/values.yaml
```

4. Confirm rolling update health:

```bash
kubectl -n edi rollout status deployment/edi-api
kubectl -n edi get hpa,pdb
```

## Production Readiness Checklist

- `EDI_ENV=prod` and `EDI_TENANT_ISOLATION=true` confirmed.
- Container runs as non-root UID `10001` with `readOnlyRootFilesystem: true`.
- Synthetic benchmark gate (`edi.eval.benchmark.check_regression_gate`) passes in CI.
- Prometheus scraping enabled on `/metrics`.
