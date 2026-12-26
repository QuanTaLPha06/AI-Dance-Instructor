# AiDance Load & Concurrency Test Results

## 1. Local In-Process Concurrency Benchmark (Executed)

Environment: Windows 11, Python 3.11.9 venv, FastAPI `TestClient`, WAL-mode SQLite (`MetadataStore`), local `LocalObjectStorage`.

Command: `venv\Scripts\python.exe backend\scripts\bench_concurrency.py`

| Metric | Measured Result | Target SLO | Status |
| :--- | :---: | :---: | :---: |
| Total Requests | 150 | — | — |
| Concurrent Workers | 50 | 50 (Gate 2) | PASS |
| Error Rate | 0 / 150 (0.00%) | < 0.5% | PASS |
| p50 Latency | 76.1 ms | — | — |
| **p95 Latency** | **122.1 ms** | **< 150 ms** | **PASS** |
| p99 Latency | 138.2 ms | < 400 ms | PASS |

Endpoints exercised: `GET /health`, `GET /api/v1/genres`, `GET /api/v1/secure/references` (Bearer JWT).

## 2. Full 1,000-VU Distributed Load Test (`k6`)

> [!IMPORTANT]
> **Not executed locally**: `docker`, `k6`, live PostgreSQL, Redis, and S3/MinIO are not installed on this workstation.

Ready-to-run artifacts provided:
- [k6_1000vu.js](file:///d:/aidance/loadtests/k6_1000vu.js) — 1,000 VU ramp (70% browse / 20% job status / 10% presigned upload negotiation) with SLO thresholds `p(95)<150ms`, `p(99)<400ms`, `rate<0.005`.
- [docker-compose.prod.yml](file:///d:/aidance/docker-compose.prod.yml) — Postgres 16, PgBouncer (`transaction` pooling), Redis 7, MinIO (S3), replicated FastAPI API, and 3 isolated Celery worker pools (`gpu-inference`, `cpu-render`, `llm-coach`).
- [aidance-scaling.yaml](file:///d:/aidance/k8s/aidance-scaling.yaml) — Kubernetes Deployment, HPA, and KEDA Redis-queue ScaledObjects.

### Execution Command (Staging / CI)
```bash
docker compose -f docker-compose.prod.yml up --build -d
BASE_URL=http://localhost:8000 AUTH_TOKEN=<jwt> k6 run loadtests/k6_1000vu.js
```
