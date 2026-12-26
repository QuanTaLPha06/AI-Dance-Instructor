# AiDance System Audit Report

> **Post-Overhaul Status Update (Waves 1–8)**: Remediated all 24 verified source-audit defects from `aidance_overhaul_and_swarm_directive.md`. Verified locally: `104/104` backend pytest, `5/5` frontend unit tests, `0` TS errors, `0` ESLint errors, Next.js build PASS, `alembic upgrade head` PASS, Bandit `0 High / 0 Medium`, `0` UTF-8 mojibake hits, and 50-worker bench `p95=122.1ms` (`0` errors). Dependency audits recorded: `pip-audit` (1 advisory: `pillow 13.0.0`, `CVE-2026-137940`, no fix released yet) and `npm audit` (14 advisories including `next 16.3.3` -> `16.5.3`). See `OVERNIGHT_FINAL_REPORT.md` for full breakdown and staging-infra checklist.

## 1. File Inventory (Audited Scope)

### Backend (`D:\aidance\backend`)
- **Application Entry & Config**:
  - `backend/app/main.py`
  - `backend/app/tasks.py`
  - `backend/app/core/config.py`
  - `backend/app/core/genre_configs.py`
  - `backend/app/core/security.py`
  - `backend/requirements.txt`
- **Core Engines (`backend/app/engines/`)**:
  - `backend/app/engines/__init__.py`
  - `backend/app/engines/dance_criticism.py`
  - `backend/app/engines/dance_intelligence.py`
  - `backend/app/engines/visual_correction.py`
- **Production Infrastructure & API Routes (`backend/app/infra/`)**:
  - `backend/app/infra/audit_logger.py`
  - `backend/app/infra/database.py`
  - `backend/app/infra/media_sandbox.py`
  - `backend/app/infra/secure_routes.py`
  - `backend/app/infra/storage.py`
  - `backend/app/infra/two_stage_routes.py`
  - `backend/app/infra/worker_pool.py`
- **CV, Biomechanics, Alignment, Feedback & Rendering Pipeline (`backend/app/pipeline/`)**:
  - `audio_analytics.py`, `audio_processor.py`, `beat_tracker.py`
  - `comparison_video_renderer.py`, `dance_comparison_engine.py`, `dance_feedback_engine.py`
  - `download_and_build_kathak_dataset.py`, `dtw_aligner.py`, `joint_analytics.py`
  - `kathak_ai_engine.py`, `kathak_multimodal_extractor.py`, `model_classes.json`
  - `movement_segmenter.py`, `pose_extractor.py`, `pose_sequence_extractor.py`
  - `procrustes_normalizer.py`, `profile_cache.py`, `quality_gate.py`, `qwen_pose_corrector.py`
  - `reference_analyzer.py`, `reference_profile_builder.py`, `reference_validator.py`
  - `scoring_engine.py`, `severity_classifier.py`, `train_kathak_model.py`
  - `video_preprocessor.py`, `wham_adapter.py`
- **Model Assets (`backend/models/`)**:
  - `backend/models/yolo26n-pose.pt` (7,878,574 bytes)
  - `backend/models/pose_landmarker_lite.task` (5,777,746 bytes)
  - `backend/models/hand_landmarker.task` (7,819,105 bytes)
- **Evaluation & Test Suites (`backend/eval/`, `backend/tests/`)**:
  - `backend/eval/annotated_eval_dataset.json`, `backend/eval/run_evaluation.py`
  - `backend/tests/test_accuracy_core.py`, `test_audit_regressions.py`, `test_comparison_video_renderer.py`, `test_dance_comparison_engine.py`, `test_dance_feedback_engine.py`, `test_evaluation_benchmark.py`, `test_kathak_ai.py`, `test_reference_ingestion.py`, `test_security_hardening.py`, `test_severity_classifier.py`

### Frontend (`D:\aidance\frontend`)
- **App Router & Hooks**:
  - `frontend/src/app/favicon.ico`, `globals.css`, `layout.tsx`, `page.tsx`
  - `frontend/src/hooks/useMediaPipe.ts`
  - `frontend/src/lib/twoStageApi.ts`
  - `frontend/src/types/twoStage.ts`
- **Two-Stage UI Components (`frontend/src/components/two-stage/`)**:
  - `Screen1InstructorUpload.tsx`, `Screen2ReferenceAnalysis.tsx`, `Screen3StudentPerformance.tsx`
  - `Screen4LiveStatus.tsx`, `Screen5ResultsDashboard.tsx`, `Screen6ComparisonVideo.tsx`
  - `StepperHeader.tsx`, `TwoStageStudio.tsx`
- **Tests (`frontend/tests/`)**:
  - `frontend/tests/twoStageApi.test.ts`

---

## 2. Frontend-to-Backend Dependency Map

| Frontend Call Site | Backend Endpoint | Purpose |
| :--- | :--- | :--- |
| `frontend/src/lib/twoStageApi.ts:89` (`uploadReferenceVideo`) | `POST {apiBase}/api/v1/two-stage/reference/ingest` | Stage 1 instructor video upload (max 30s) |
| `frontend/src/lib/twoStageApi.ts:96` (`getReferenceJobStatus`) | `GET {apiBase}/api/v1/two-stage/reference/jobs/{jobId}` | Poll reference ingestion & validation state |
| `frontend/src/lib/twoStageApi.ts:120` (`uploadStudentComparison`) | `POST {apiBase}/api/v1/two-stage/compare` | Submit student performance against `profile_id` |
| `frontend/src/lib/twoStageApi.ts:127` (`getComparisonJobStatus`) | `GET {apiBase}/api/v1/two-stage/jobs/{jobId}` | Poll alignment, scoring, feedback & render stages |
| `frontend/src/lib/twoStageApi.ts:139` (`cancelComparisonJob`) | `POST {apiBase}/api/v1/two-stage/jobs/{jobId}/cancel` | Cooperative comparison/render cancellation |
| `frontend/src/lib/twoStageApi.ts:152` (`retryComparisonJob`) | `POST {apiBase}/api/v1/two-stage/jobs/{jobId}/retry` | Retry failed job when student upload exists |
| `frontend/src/lib/twoStageApi.ts:161` (`resolveVideoUrl`) | `GET {apiBase}/api/v1/two-stage/jobs/{jobId}/video` | Download rendered MP4 (`video_url` resolution) |
| `frontend/src/app/page.tsx:436` | `POST {DEFAULT_API_BASE}/api/v1/pose/video-correction` | Legacy/classic video frame corrector |
| `frontend/src/app/page.tsx:504` | `POST {DEFAULT_API_BASE}/api/v1/pose/visual-correction` | Legacy/classic single-stance Qwen visual corrector |
| `frontend/src/app/page.tsx:64,364,377,912` | Static `/samples/*` assets | Classic demo preview images/WebP |

Additional backend routes mounted in `backend/app/main.py` and `backend/app/infra/secure_routes.py`:
- Core & Legacy Routes (`main.py`): `/health`, `/api/v1/genres`, `/api/v1/profiles`, `/api/v1/profiles/{profile_id}`, `/api/v1/reference/ingest`, `/api/v1/reference/{profile_id}`, `/api/v1/reference/{profile_id}/validate`, `/api/v1/attempts`, `/api/v1/attempts/{job_id}/status`, `/api/v1/analyze/videos`, `/api/v1/analyze/jobs/{job_id}`, `/api/v1/pose/frame-check`.
- Authenticated Production Vault Routes (`secure_routes.py`, prefix `/api/v1/secure`): `POST /reference/ingest`, `POST /compare`, `GET /jobs/{job_id}`, `POST /jobs/{job_id}/cancel`, `POST /jobs/{job_id}/retry`, `GET /download`, `DELETE /users/me/data`.

---

## 3. Traced Execution Paths

1. **Two-Stage Reference Ingestion**:
   - `Screen1InstructorUpload` -> `uploadReferenceVideo()` (`twoStageApi.ts`) -> `POST /api/v1/two-stage/reference/ingest` (`two_stage_routes.py`).
   - Streams upload with size limit (`stream_upload_with_limit`), validates magic bytes/codec/dimensions/duration via `VideoPreprocessor.probe_and_validate`, submits `_run_reference_job` to bounded `ThreadPoolExecutor(max_workers=2)`.
   - Worker computes sampling plan, extracts WAV audio + musical beats (`extract_musical_beats`), extracts 33-landmark sequences (`PoseSequenceExtractor`), segments choreography (`MovementSegmenter`), builds `.json` + `.npz` reference profile (`ReferenceProfileBuilder`), validates integrity (`ReferenceValidator`), and exposes `REFERENCE_READY` via polling.
2. **Two-Stage Comparison, Severity, Feedback & Rendering**:
   - `Screen3StudentPerformance` -> `uploadStudentComparison()` -> `POST /api/v1/two-stage/compare`.
   - Validates `profile_id` via `sanitize_identifier` + `safe_join`, streams student upload, runs `_run_compare_job`: preprocesses student video, extracts audio/beats and poses, loads reference profile arrays, computes FastDTW temporal alignment (`DTWAlignerEngine`), evaluates movement & joint deviations (`DanceComparisonEngine`), generates 3-category deterministic corrections (`DanceFeedbackEngine`), and renders synchronized MP4 via FFmpeg + OpenCV + Pillow (`ComparisonVideoRenderer`).
3. **Classic Video & Stance Correction (`page.tsx`)**:
   - Uses `DEFAULT_API_BASE` for `/api/v1/pose/video-correction` and `/api/v1/pose/visual-correction`; `/api/v1/pose/visual-correction` reuses cached `get_qwen_corrector()` unless a custom `hf_token` or `use_local_gpu` is requested.

---

## 4. Defects Identified & Fixes Applied

| Severity | Component | Defect | Fix Implemented |
| :--- | :--- | :--- | :--- |
| **Critical (Correctness)** | `backend/app/pipeline/pose_extractor.py` | Hardcoded non-existent `r"d:\aidance\pose_landmarker_lite.task"` path and unguarded `mp.solutions.pose` fallback (`mediapipe==1.0.1` has no `mp.solutions`). | Replaced with ordered candidate resolution (`backend/models/`, `frontend/public/models/`, repo root) and `elif hasattr(mp, "solutions"):` guard (`pose_extractor.py#L14-L41`). |
| **High (Security)** | `backend/app/infra/two_stage_routes.py` | Unbounded `shutil.copyfileobj` on `/reference/ingest` and `/compare` allowed upload DoS; `profile_id`, `job_id`, and upload filename suffixes lacked traversal/character validation; background exceptions exposed raw stack/paths. | Switched to `stream_upload_with_limit` (`max_upload_bytes`), sanitized upload suffixes via `_ALLOWED_SUFFIXES`, enforced `sanitize_identifier` + `safe_join` across all routes/video downloads, and applied `redact_sensitive` (`two_stage_routes.py#L62-L84`, `#L159`, `#L288-L289`, `#L292-L453`). |
| **High (Resource Leak)** | `backend/app/infra/two_stage_routes.py` & `backend/app/main.py` | `_run_compare_job` did not unlink student upload on `RenderingCancelledError` and `/retry` could re-queue jobs with deleted files; legacy `_run_async_attempt_analysis` in `main.py` did not delete its `tempfile.mkdtemp()` upload folder. | Added student file unlink on cancel (`two_stage_routes.py#L281-L287`) + `HTTP 410` guard in `retry_comparison_job`; added `finally:` cleanup of temporary attempt directory + `redact_sensitive` in `main.py#L365-L376`. |
| **Medium (Security)** | `backend/app/main.py` | `CORSMiddleware` used `allow_origins=["*"]` together with `allow_credentials=True`. | Driven from `AIDANCE_CORS_ORIGINS` env var defaulting to `http://localhost:3000,http://127.0.0.1:3000` (`main.py#L88-L97`). |
| **Medium (Security)** | `backend/app/main.py` | `SecuritySettings.validate_production_secrets()` existed in `config.py` and `PRODUCTION_DEPLOYMENT.md` but was not invoked automatically at FastAPI startup. | Wired `_lifespan` (`get_settings.cache_clear()` + `validate_production_secrets()`) into `FastAPI(..., lifespan=_lifespan)` (`main.py#L58-L70`). |
| **Medium (Config)** | `frontend/src/app/page.tsx` | Hardcoded `"http://localhost:8000/..."` in `fetch()` calls broke non-localhost deployments. | Replaced with `${DEFAULT_API_BASE}/...` from `frontend/src/lib/twoStageApi.ts` (`page.tsx#L29`, `#L436`, `#L504`). |

---

## 5. Optimizations Applied

- **Per-worker Pose Tracker Reuse (`backend/app/infra/two_stage_routes.py#L66-L72`)**: Replaced per-job `PoseSequenceExtractor()` instantiation with thread-local `_get_worker_tracker()`, preventing repeated model loading across jobs in the 2-worker pool while keeping MediaPipe state isolated per worker thread.
- **Shared Qwen Corrector Singleton (`backend/app/main.py#L535-L543`)**: Reuses `get_qwen_corrector()` on `/api/v1/pose/visual-correction` when default token/CPU settings apply instead of instantiating a fresh `QwenPoseCorrectorEngine` per HTTP request.

---

## 6. Verification & Regression Suite Results (Observed After Final Edits)

### New Regression Tests Added
- Added `backend/tests/test_audit_regressions.py` (6 tests) covering:
  1. `PoseExtractor()` initialization without `mp.solutions` (`Tasks API` fallback + `backend/models/pose_landmarker_lite.task`).
  2. Path traversal and invalid identifier blocking (`400`) across `/api/v1/two-stage/*` endpoints.
  3. Invalid video signature rejection (`400`) and streaming upload byte limit enforcement (`413`) on `/api/v1/two-stage/reference/ingest`.
  4. `410` response on `/api/v1/two-stage/jobs/{job_id}/retry` when cancelled upload was purged.
  5. Temporary upload directory cleanup and error redaction in `_run_async_attempt_analysis`.
  6. FastAPI `lifespan` startup enforcement of production secrets and PostgreSQL DSN when `AIDANCE_ENV=production`.

### Complete Test & Build Runs
1. **Backend Full Pytest Suite** (`venv\Scripts\python.exe -m pytest tests/ -v --durations=10`):
   - **63 passed, 0 failed, 0 skipped** in `112.47s` across all 10 test files (`test_accuracy_core.py`, `test_audit_regressions.py`, `test_comparison_video_renderer.py`, `test_dance_comparison_engine.py`, `test_dance_feedback_engine.py`, `test_evaluation_benchmark.py`, `test_kathak_ai.py`, `test_reference_ingestion.py`, `test_security_hardening.py`, `test_severity_classifier.py`).
2. **Backend Evaluation Benchmark** (`venv\Scripts\python.exe -m eval.run_evaluation`):
   - `pairs_evaluated`: `6`
   - `joint_angle_mae_deg`: `0.0`, `joint_angle_rmse_deg`: `0.0`
   - `temporal_alignment_mae_sec`: `0.0717`
   - `severity_precision`: `1.0`, `severity_recall`: `1.0`, `severity_macro_f1`: `1.0`
   - `feedback_correctness_rate`: `1.0`, `occlusion_false_positive_rate`: `0.0`
3. **Frontend Suite** (`npm test; npx tsc --noEmit; npx next build --webpack`):
   - `npm test`: **5 passed, 0 failed, 0 skipped** (`frontend/tests/twoStageApi.test.ts`).
   - `npx tsc --noEmit`: passed with 0 errors.
   - `npx next build --webpack`: compiled cleanly and prerendered `/` and `/_not-found` (1 non-blocking CSS warning regarding `@import` order in `frontend/src/app/globals.css`).

---

## 7. Production Deployment Configuration Verification & Remaining Gaps

Tested `SecuritySettings`, FastAPI `lifespan`, installed runtime dependencies, binaries, model files, local service sockets, and FastAPI `TestClient(app)` under `AIDANCE_ENV=production` & `AIDANCE_CORS_ORIGINS=https://app.aidance.example`:

- **Verified Working**:
  - FastAPI `lifespan` and `SecuritySettings.validate_production_secrets()` reject missing `AIDANCE_JWT_SECRET`, reject `sqlite://` `DATABASE_URL`, and start cleanly (`/health` returns `200`) when >=32-char secrets and a `postgresql://...` DSN are provided.
  - `ffmpeg.EXE` and `ffprobe.EXE` available on `PATH`; `backend/models/` contains `yolo26n-pose.pt`, `pose_landmarker_lite.task`, and `hand_landmarker.task`.
  - Under `TestClient(app)` with `AIDANCE_CORS_ORIGINS=https://app.aidance.example`: `/health` returned `200`, `OPTIONS /health` echoed `access-control-allow-origin: https://app.aidance.example` for the configured origin and omitted it (`null`) for `https://evil.example`, unauthenticated `GET /api/v1/secure/jobs/job_1` returned `401`, and malformed `GET /api/v1/two-stage/jobs/bad$id` returned `400`.
- **Remaining Operational / Architectural Gaps Before Multi-Node Production Rollout**:
  1. **Missing Drivers in `venv` & `backend/requirements.txt`**: `psycopg`, `psycopg2`, `boto3`, and `ultralytics` are not installed in `D:\aidance\venv` (and `librosa`, `psycopg[binary]`, `boto3`, `ultralytics`, `pillow`, `torch`, `huggingface-hub` are omitted from `backend/requirements.txt`). Consequently, PostgreSQL persistence (`database.py`), S3 storage (`storage.py`), and YOLO detection could not be exercised live against real backing services; backend persistence/queue tests used local SQLite and in-memory fallbacks.
  2. **Live Infrastructure Not Running Locally**: Local PostgreSQL (`127.0.0.1:5432`) and Redis (`127.0.0.1:6379`) sockets were unreachable during verification.
  3. **Authentication Split**: `/api/v1/secure/*` enforces Bearer JWT + per-user IDOR ownership checks, whereas `/api/v1/two-stage/*` and legacy routes in `main.py` remain unauthenticated for local studio compatibility and store job dictionaries in process memory (`_REF_JOBS`, `_COMP_JOBS`, `ANALYSIS_JOBS`), which requires sticky single-process state unless migrated to `MetadataStore` + `worker_pool.py` / Redis.
