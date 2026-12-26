# AiDance Production Deployment & Security Guide

## 1. Required Environment Variables

In `AIDANCE_ENV=production`, `SecuritySettings.validate_production_secrets()` (`backend/app/core/config.py`) enforces strict startup validation:

| Variable | Requirement | Description |
| :--- | :--- | :--- |
| `AIDANCE_ENV` | `production` | Enables strict secret, cookie, and PostgreSQL validation. |
| `AIDANCE_JWT_SECRET` | ≥ 32 chars random | HS256 JWT signing secret (never commit to git). |
| `AIDANCE_SIGNING_SECRET` | ≥ 32 chars random | HMAC-SHA256 secret for local signed URLs. |
| `ACCESS_TOKEN_TTL_SEC` | `900` (15m) | Short-lived Bearer JWT TTL. |
| `REFRESH_TOKEN_TTL_SEC` | `1209600` (14d) | Rotating HttpOnly refresh cookie TTL. |
| `AIDANCE_COOKIE_SECURE` | `true` | Forces `Secure` flag on refresh cookies. |
| `DATABASE_URL` | `postgresql://...` | PostgreSQL 16 DSN via PgBouncer (`transaction` pooling). |
| `DB_POOL_MIN_SIZE` / `MAX_SIZE` | `4` / `16` | `psycopg_pool.ConnectionPool` bounds per API worker. |
| `REDIS_URL` | `redis://...` | Redis 7 broker for Celery, rate limiting, cancel flags & SSE Pub/Sub. |
| `STORAGE_BACKEND` | `s3` | Real `S3ObjectStorage` (`boto3`) for AWS S3 / Cloudflare R2 / MinIO. |
| `S3_BUCKET` | Bucket name | Private bucket with SSE-S3/KMS encryption. |
| `S3_ENDPOINT_URL` | Optional | Custom endpoint for R2 / MinIO. |
| `S3_KMS_KEY_ID` | Optional | Optional KMS key ARN (defaults to `AES256` SSE-S3). |
| `MAX_UPLOAD_BYTES` | `262144000` (250 MB) | Video upload cap. |
| `MAX_IMAGE_UPLOAD_BYTES` | `10485760` (10 MB) | Image upload cap + magic-byte validation. |
| `ENABLE_LEGACY_TWO_STAGE_ROUTES` | `false` | Legacy unauthenticated `/api/v1/two-stage/*` disabled by default. |
| `ENABLE_LEGACY_VISUAL_CORRECTOR` | `false` | Blocks caller-supplied `hf_token` on legacy endpoint. |
| `OPENROUTER_API_KEY` / `ENABLED` | Server-side secret | Single batched JSON coaching call per job (1 HTTP call vs 9). |

## 2. Database Migrations (Alembic)

```bash
cd backend
alembic -c alembic.ini upgrade head
```

Creates `users`, `refresh_tokens`, `reference_profiles`, and `analysis_jobs` with owner, email, token-hash, and idempotency indexes.

## 3. Running with Docker Compose (1,000-User Topology)

```bash
docker compose -f docker-compose.prod.yml up --build -d
```

Services: `postgres`, `pgbouncer`, `redis`, `minio` (S3), `api` (Gunicorn/Uvicorn), `worker-inference` (`gpu-inference` queue), `worker-render` (`cpu-render` queue), `worker-llm` (`llm-coach` queue), and `frontend` (Next.js 16 with CSP/HSTS headers). Kubernetes HPA + KEDA Redis-queue scaling manifests are in `k8s/aidance-scaling.yaml`.

## 4. Security Architecture Controls

1. **Auth & Multi-Tenant Isolation**: Argon2id password hashes, short-lived Bearer JWTs, rotating HttpOnly refresh cookies with reuse-triggered family revocation (`/api/v1/auth/*`), and strict `assert_resource_owner` IDOR guards on `/api/v1/secure/*`.
2. **Direct Media Ingress & Sandboxing**: Presigned S3/R2 PUT URLs (`POST /api/v1/secure/uploads/presign`) keep video bytes out of API RAM. Image endpoints enforce 10 MB streaming byte caps and magic-byte verification. `run_sandboxed_ffmpeg()` forbids `shell=True`, restricts `-protocol_whitelist file,pipe`, caps threads, and enforces timeouts.
3. **Atomic Concurrency & Crash-Safe Retries**: Idempotency keys are checked before storing bytes. Job cancellation, completion, progress, and retries use atomic SQL transitions with persisted `input_payload_json`.
4. **Data Privacy**: User-scoped storage keys (`users/<user_id>/...`), short-lived signed download URLs, `DELETE /api/v1/secure/users/me/data`, and automatic log/error redaction via `redact_sensitive()`.

## 5. Load Testing

```bash
BASE_URL=http://localhost:8000 AUTH_TOKEN=<jwt> k6 run loadtests/k6_1000vu.js
```

See `loadtests/RESULTS.md` for local concurrency benchmark results (50 workers: `p95=122.1ms`, `0` errors).
