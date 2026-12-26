# 🩰 AiDance — Alignment-First AI Dance Instructor & Biomechanical Comparison Platform

> **Enterprise Overhaul Verified Status (Waves 1–8)**: See `OVERNIGHT_FINAL_REPORT.md` for full evidence.
> - **Backend**: `104 passed, 0 failed` pytest; `alembic upgrade head` PASS (`0001_initial_schema`); Bandit `0 High / 0 Medium`; `0` UTF-8 mojibake hits; 50-worker local bench `p95=122.1ms`, `0` errors.
> - **Frontend**: `tsc --noEmit` `0` errors, `eslint` `0` errors, Next.js 16.3.3 Turbopack build PASS, unit tests `5 passed`.
> - **Security & Architecture**: Argon2id + rotating HttpOnly refresh cookies (`/api/v1/auth/*`), legacy `/api/v1/two-stage/*` disabled by default, real `S3ObjectStorage` (`boto3`), `psycopg_pool` + PgBouncer manifests, 3-queue Celery workers, Redis Pub/Sub SSE, 1-call batched OpenRouter coaching, DTW `aligned_video_timestamp_s` + chained `atempo` AV sync, and new 5-view Studio Editorial Precision UI with CSP/HSTS headers.

AiDance is a production-hardened, full-stack AI dance instruction platform specializing in **Kathak & Indian Classical** dance alongside **Western Freestyle / Pop**. By combining streaming FFmpeg preprocessing, YOLO + MediaPipe 33-landmark pose tracking, FastDTW temporal alignment, confidence-aware 5-level severity classification, deterministic biomechanical coaching (with optional OpenRouter LLM phrasing), and synchronized MP4 comparison rendering, AiDance bridges the gap between raw video recordings and actionable dance pedagogy.

---

## 🌟 Key Platform Pillars

### 1. 🧠 Dance Intelligence Engine (`backend/app/engines/dance_intelligence.py`)
- **Streaming Video Preprocessing & Sandboxing**: `video_preprocessor.py` and `media_sandbox.py` enforce magic-byte signatures, codec/dimension/duration limits, streaming upload caps (`413` on overshoot), and sandboxed FFmpeg execution (`-protocol_whitelist file,pipe`, `-nostdin`, thread caps, hard timeouts).
- **YOLO + MediaPipe Pose Tracking**: Combines YOLO primary-dancer selection with temporal IoU tracking and MediaPipe Vision Task Landmarkers (`pose_landmarker_lite.task`, `hand_landmarker.task`) to extract 33 3D/2D landmarks with confidence masks and short-gap occlusion interpolation.
- **Reusable Reference Dance Profiles**: `reference_analyzer.py`, `reference_profile_builder.py`, and `reference_validator.py` compile instructor performances into compressed `.json` metadata + `.npz` binary pose arrays (`REFERENCE_READY`).
- **Spatial & Temporal Alignment**: `procrustes_normalizer.py` and `dtw_aligner.py` align student performances to instructor choreography without naive raw-frame-index comparison, paired with Librosa beat tracking (`beat_tracker.py`).

### 2. 🎯 Dance Criticism & 5-Level Severity Engine (`backend/app/engines/dance_criticism.py`)
- **Confidence-Aware 5-Level Classification**: `severity_classifier.py` classifies joint angular deviations into **Excellent (`0–5°`)**, **Minor (`5–12°`)**, **Moderate (`12–20°`)**, **Severe (`20–30°`)**, and **Critical (`>30°`)** with genre/joint-specific thresholds, hysteresis, and occlusion gating (never misclassifying uncertain detections as critical errors).
- **Deterministic 3-Category Coaching**: `dance_feedback_engine.py` generates **Immediate Corrections**, **Movement-Specific Corrections**, and **Practice Recommendations** grounded strictly in measured biomechanics.
- **Optional OpenRouter LLM Phrasing**: `openrouter_client.py` optionally refines coaching into natural-language instructions (`openai/gpt-4o-mini` default with `DEFAULT_FALLBACK_MODELS`, per-job circuit breaker, numeric-fidelity checks, and clean deterministic fallback).

### 3. 🎬 Visual Correction & Synchronized MP4 Engine (`backend/app/engines/visual_correction.py`)
- **Multi-Profile MP4 Rendering**: `comparison_video_renderer.py` renders synchronized instructor vs. student comparison videos using FFmpeg, OpenCV, and Pillow across `detailed_analysis`, `overlay`, and `side_by_side` profiles.
- **Evidence-Based Overlays**: Displays 5-level color-coded skeletal indicators, joint angle readouts, movement timelines, and timestamped corrections with cooperative cancellation and automatic retention cleanup.

### 4. 🖥️ Two-Stage 6-Screen Studio & Classic Modes (`frontend/src/`)
- **6-Screen Two-Stage Workflow** (`TwoStageStudio.tsx`):
  1. **Instructor Upload**: 30s max Reel/video upload with live progress.
  2. **Reference Analysis**: Real-time pose extraction, movement segmentation, and beat sync status.
  3. **Student Performance**: Upload or record student video for comparison.
  4. **Live Analysis Status**: Actual backend job stage polling with cancellation and retry.
  5. **Results Dashboard**: Overall, spatial, joint, rhythm, and temporal alignment scores with 5-level joint criticality.
  6. **Comparison Video**: Synchronized split-screen playback, timestamp navigation, and MP4 download.
- **Preserved Classic Modes** (`page.tsx`, `useMediaPipe.ts`): Live Camera Pose Guard, Single-Stance Photo Evaluation (`Qwen/Qwen-Image-Edit-2511`), and Classic Video Corrector.

### 5. 🔒 Production Security & Vault Infrastructure (`backend/app/infra/`)
- **Startup Secret Enforcement**: FastAPI `lifespan` in `main.py` runs `SecuritySettings.validate_production_secrets()` when `AIDANCE_ENV=production`.
- **Vault & Access Controls**: `/api/v1/secure/*` (`secure_routes.py`) enforces Bearer JWT auth, per-user IDOR ownership checks, HMAC-signed short-lived download URLs, rate limiting, idempotency keys, path-traversal/SSRF guards, audit redaction, and user data deletion.

---

## 📁 System Architecture

```text
d:\aidance\
├── backend/
│   ├── app/
│   │   ├── main.py                     # FastAPI entry point, lifespan, CORS, core & legacy routes
│   │   ├── core/                       # SecuritySettings (.env), JWT/SSRF/path guards, genre configs
│   │   ├── engines/                    # DanceIntelligence, DanceCriticism, VisualCorrection facades
│   │   ├── infra/                      # two_stage_routes, secure_routes, openrouter_client, DB/storage/pool
│   │   └── pipeline/                   # Pose, Procrustes, DTW, beats, comparison, feedback, MP4 renderer
│   ├── eval/                           # Annotated evaluation dataset & benchmark runner
│   ├── models/                         # yolo26n-pose.pt, pose_landmarker_lite.task, hand_landmarker.task
│   ├── scripts/                        # verify_openrouter.py, run_youtube_pair_eval.py
│   ├── tests/                          # 12 pytest modules (91 tests)
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── app/                        # Next.js 16 App Router (page.tsx, layout.tsx, globals.css)
│   │   ├── components/two-stage/       # 6-screen Two-Stage Studio UI components
│   │   ├── hooks/useMediaPipe.ts       # Client-side MediaPipe framing diagnostics
│   │   ├── lib/twoStageApi.ts          # Typed API client & progress/cancel/retry helpers
│   │   └── types/twoStage.ts           # TypeScript contracts matching backend schemas
│   ├── tests/twoStageApi.test.ts       # Frontend API client & contract tests
│   └── API_CONTRACTS.md
├── AUDIT_REPORT.md                     # End-to-end codebase audit & regression evidence
├── CODEBASE_ANALYSIS.md                # Architecture & math engine reference
├── OPENROUTER_VERIFICATION_REPORT.md   # Live OpenRouter API verification results
├── PRODUCTION_DEPLOYMENT.md            # Production env vars & security controls
├── PROJECT_ANALYSIS_REPORT.md          # Full project analysis & hardening summary
├── PROJECT_ROADMAP.md                  # Built vs. remaining work & future scope
└── YOUTUBE_COMPARISON_REPORT.md        # Baseline vs. improved YouTube Kathak pair benchmark
```

---

## 🛠️ Step-by-Step Deployment Guide

### Phase 1: Prerequisites & Dependencies
- **Python 3.11+**, **Node.js 18+**, and **FFmpeg / FFprobe** available on `PATH`.
- Backend Python environment:
  ```powershell
  cd d:\aidance
  .\venv\Scripts\Activate.ps1
  pip install -r backend\requirements.txt
  ```
- Frontend Node dependencies:
  ```powershell
  cd d:\aidance\frontend
  npm install
  ```

### Phase 2: Configure Environment Variables
Create `d:\aidance\.env` (never commit `.env` to git):
```env
# ─── RUNTIME ENVIRONMENT ───
AIDANCE_ENV=development
AIDANCE_CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000

# ─── PRODUCTION SECRETS (REQUIRED WHEN AIDANCE_ENV=production) ───
AIDANCE_JWT_SECRET=replace_with_32_plus_char_random_secret
AIDANCE_SIGNING_SECRET=replace_with_32_plus_char_random_secret
DATABASE_URL=postgresql://user:password@localhost:5432/aidance
REDIS_URL=redis://localhost:6379/0
STORAGE_BACKEND=local_private

# ─── OPTIONAL OPENROUTER COACHING ───
OPENROUTER_ENABLED=false
OPENROUTER_API_KEY=sk-or-v1-...
OPENROUTER_MODEL=openai/gpt-4o-mini

# ─── TUNABLE LIMITS ───
MAX_UPLOAD_BYTES=104857600
MAX_VIDEO_DURATION_SEC=30.0
FFMPEG_THREADS=2
JOB_TIMEOUT_SEC=180
```

### Phase 3: Local Verification & Benchmarks
Run the full backend, benchmark, and frontend verification suites before deploying:
```powershell
# 1. Backend unit, integration & security tests (91 tests)
cd d:\aidance\backend
..\venv\Scripts\python.exe -m pytest tests/ -v

# 2. Synthetic evaluation benchmark (6 dance pairs)
..\venv\Scripts\python.exe -m eval.run_evaluation

# 3. Frontend tests, TypeScript check & production build
cd d:\aidance\frontend
npm test
npx tsc --noEmit
npx next build --webpack
```

### Phase 4: Run Locally
```powershell
# Terminal 1 — Backend API (port 8000)
cd d:\aidance\backend
..\venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — Frontend Studio (port 3000)
cd d:\aidance\frontend
npm run dev
```
Open `http://localhost:3000`.

### Phase 5: Production Rollout Checklist
1. Set `AIDANCE_ENV=production`, strong `AIDANCE_JWT_SECRET` / `AIDANCE_SIGNING_SECRET` ($\ge 32$ chars), `DATABASE_URL` (`postgresql://...`), `REDIS_URL` (`redis://...`), and `AIDANCE_CORS_ORIGINS` to your production frontend origin.
2. Install `psycopg[binary]` (and `boto3` if `STORAGE_BACKEND=s3`) in the production image.
3. Set `NEXT_PUBLIC_API_URL` in the Next.js build environment to your deployed FastAPI URL.

---

## ⚡ Post-Deployment Verifications

- **Health & Startup Guard**: `GET /health` returns `200`, and starting with `AIDANCE_ENV=production` without valid secrets or PostgreSQL DSN fails fast.
- **Two-Stage Flow**: Upload a $\le 30\text{s}$ instructor video, confirm `REFERENCE_READY`, upload a student performance, and verify rendered MP4 playback + download.
- **Security & Auth**: Confirm `GET /api/v1/secure/jobs/job_1` returns `401` without a Bearer JWT and `/api/v1/two-stage/jobs/bad$id` returns `400`.

---

## 📚 Documentation

- [Codebase Analysis](CODEBASE_ANALYSIS.md)
- [Production Deployment & Security Guide](PRODUCTION_DEPLOYMENT.md)
- [Project Status & Roadmap](PROJECT_ROADMAP.md)
- [System Audit Report](AUDIT_REPORT.md)
- [Project Analysis Report](PROJECT_ANALYSIS_REPORT.md)
- [OpenRouter Verification Report](OPENROUTER_VERIFICATION_REPORT.md)
- [YouTube Comparison Report](YOUTUBE_COMPARISON_REPORT.md)
- [Frontend API Contracts](frontend/API_CONTRACTS.md)

Built for **explainable, alignment-first AI dance instruction**.
