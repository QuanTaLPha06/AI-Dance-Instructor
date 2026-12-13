# AiDance — Project Status & Roadmap

## 1. What Is Built

### Core Computer Vision, Biomechanics & Alignment Pipeline (`backend/app/pipeline/`)
- **Video Preprocessing & Sandboxing**: `video_preprocessor.py` and `media_sandbox.py` enforce magic-byte/codec/duration/dimension checks, streaming upload limits (`413` on overshoot), and sandboxed FFmpeg execution (`-protocol_whitelist file,pipe`, `-nostdin`, thread caps, timeouts).
- **Pose Extraction & Sequence Tracking**: `pose_extractor.py`, `pose_sequence_extractor.py`, and `qwen_pose_corrector.py` extract 33-landmark 3D/2D poses with confidence masks, short-gap occlusion interpolation, and MediaPipe Vision Task Landmarker support (`pose_landmarker_lite.task`, `hand_landmarker.task`).
- **Spatial & Temporal Alignment**: `procrustes_normalizer.py`, `joint_analytics.py`, `dtw_aligner.py`, `movement_segmenter.py`, and `beat_tracker.py` perform Procrustes normalization, joint angle calculation, FastDTW temporal alignment, movement segmentation, and Librosa musical beat extraction.
- **Reference Profiles & Comparison**: `reference_analyzer.py`, `reference_profile_builder.py`, `reference_validator.py`, and `dance_comparison_engine.py` build reusable `.json` + `.npz` instructor profiles and compare student performances without raw frame-index comparison.
- **5-Level Severity & Deterministic Feedback**: `severity_classifier.py` (Levels 0–4 with confidence gating, hysteresis, and genre/joint thresholds) and `dance_feedback_engine.py` generate structured immediate, movement-specific, and practice recommendations, with optional OpenRouter LLM coaching phrasing (`openrouter_client.py`).
- **Synchronized Video Rendering**: `comparison_video_renderer.py` renders side-by-side / overlay / detailed-analysis MP4 outputs using FFmpeg, OpenCV, and Pillow with cooperative cancellation and retention cleanup.

### Backend APIs & Production Infrastructure (`backend/app/main.py`, `backend/app/infra/`)
- **Two-Stage API (`/api/v1/two-stage/*`)**: Stateful async reference ingestion, student comparison, job polling, cancellation, retry, and rendered MP4 download (`two_stage_routes.py`).
- **Hardened Vault API (`/api/v1/secure/*`)**: JWT authentication, per-user IDOR ownership enforcement, HMAC-signed short-lived download URLs, rate limiting, idempotency protection, audit redaction, and user data deletion (`secure_routes.py`, `security.py`, `database.py`, `storage.py`, `worker_pool.py`, `audit_logger.py`).
- **Startup Secret Enforcement**: FastAPI `lifespan` in `main.py` runs `SecuritySettings.validate_production_secrets()` when `AIDANCE_ENV=production`.
- **Legacy / Classic Endpoints**: `/health`, `/api/v1/genres`, `/api/v1/profiles`, `/api/v1/attempts`, `/api/v1/analyze/videos`, `/api/v1/pose/visual-correction`, `/api/v1/pose/video-correction`, `/api/v1/pose/frame-check`.

### Frontend (`frontend/src/`)
- **Next.js 16 / React 19 6-Screen Two-Stage Studio**: `TwoStageStudio.tsx`, `StepperHeader.tsx`, `Screen1InstructorUpload.tsx` through `Screen6ComparisonVideo.tsx`, backed by `twoStageApi.ts` and `twoStage.ts`.
- **Preserved Classic Modes**: `page.tsx` and `useMediaPipe.ts` preserve live camera pose guard, single-stance photo evaluation, and classic video correction.

### Verification, Benchmarks & Reports
- **Test Suites**: Backend `pytest` suites (`tests/test_accuracy_core.py`, `test_audit_regressions.py`, `test_comparison_video_renderer.py`, `test_cv_pipeline_upgrades.py`, `test_dance_comparison_engine.py`, `test_dance_feedback_engine.py`, `test_evaluation_benchmark.py`, `test_kathak_ai.py`, `test_openrouter_integration.py`, `test_reference_ingestion.py`, `test_security_hardening.py`, `test_severity_classifier.py`) and frontend `tests/twoStageApi.test.ts`.
- **Evaluation & Reports**: `backend/eval/run_evaluation.py`, `backend/scripts/verify_openrouter.py`, `backend/scripts/run_youtube_pair_eval.py`, `AUDIT_REPORT.md`, `PROJECT_ANALYSIS_REPORT.md`, `OPENROUTER_VERIFICATION_REPORT.md`, `YOUTUBE_COMPARISON_REPORT.md`, and `PRODUCTION_DEPLOYMENT.md`.

---

## 2. What We Are Aiming For

- A **production-grade, explainable AI Dance Instructor** specializing in Kathak, Indian Classical, and general dance styles.
- **Accurate, alignment-first evaluation**: Comparing student performances against reusable instructor Reference Dance Profiles using temporal alignment (DTW), confidence-aware 5-level severity classification, and deterministic biomechanical measurements (never fabricated results).
- **Rich, synchronized visual coaching**: Annotated MP4 comparison videos with color-coded skeletons, joint angle readouts, movement timelines, and timestamped corrections.
- **Reliable multi-user production deployment**: Authenticated, horizontally scalable backend backed by PostgreSQL, Redis/Celery workers, and private object storage (S3/private vault), paired with a responsive Next.js frontend.

---

## 3. What Is Left To Be Done (Before Full Production Rollout)

1. **Provision & Connect Live Backing Services**:
   - Stand up live **PostgreSQL** (`DATABASE_URL=postgresql://...`) and **Redis** (`REDIS_URL=redis://...`) instances and run end-to-end integration tests against them (currently verified only against SQLite/in-memory fallbacks locally).
   - Configure private **S3** (or isolated persistent volume) storage with `boto3` installed when `STORAGE_BACKEND=s3`.
2. **Unify Auth & Persistence Across `/api/v1/two-stage/*`**:
   - `/api/v1/secure/*` enforces JWT + `MetadataStore` + `worker_pool.py`, whereas `/api/v1/two-stage/*` and legacy routes in `main.py` still use unauthenticated endpoints and in-process job dictionaries (`_REF_JOBS`, `_COMP_JOBS`, `ANALYSIS_JOBS`) for local studio compatibility.
   - Migrate the frontend Two-Stage Studio to authenticate and use persistent DB/Redis-backed job state for multi-worker/multi-node deployments.
3. **Environment & Dependency Alignment**:
   - Install optional/runtime packages (`ultralytics` for YOLO pose bounding-box tracking, `psycopg[binary]`, `boto3`) in production images and ensure `OPENROUTER_API_KEY` and `OPENROUTER_MODEL` (e.g., `openai/gpt-4o-mini` or another verified live model) are set in deployment secrets.
4. **Frontend Polish**:
   - Resolve the minor CSS `@import` ordering warning in `frontend/src/app/globals.css`.

---

## 4. Future Scope & Planned Updates

- **Multi-Genre & Custom Choreography Expansion**: Expand genre-specific severity thresholds, mudra/hastak hand-landmark scoring (`hand_landmarker.task`), and footwork (Tatkar) rhythm precision across Bharatanatyam, Odissi, Hip-Hop, and Contemporary styles.
- **3D & Multi-Person Tracking**: Full multi-dancer tracking and improved 3D world-landmark pose lifting (`wham_adapter.py`) for complex camera angles and group choreography.
- **OpenRouter / Multi-Model Coaching**: A/B evaluate free and paid OpenRouter models (e.g., Nemotron, GPT-4o-mini, Gemini) for natural-language coaching tone, multilingual feedback (Hindi/English), and latency optimization, keeping deterministic biomechanics as the source of truth.
- **User Accounts, Progress Tracking & Practice Loops**: Historical session dashboards, per-movement mastery trends, slow-motion loop playback on critical timestamps, and mobile/PWA camera recording optimizations.
- **CI/CD & Observability**: Automated GitHub Actions pipelines for backend `pytest` + frontend `tsc`/`next build`, Docker/Compose deployment manifests, and structured Prometheus/Grafana metrics for inference and rendering latency.
