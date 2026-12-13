# AiDance AI Dance Instructor — Full Project Analysis & Production-Readiness Report

**Date:** 2026-12-07  
**Repository:** `d:\aidance`  
**Backend Runtime:** Python `3.11.9` (`d:\aidance\venv\Scripts\python.exe`)  
**Frontend Runtime:** Next.js `16.3.3` / React `19.2.8` / TypeScript `5` (`d:\aidance\frontend`)

---

## 1. Existing System Architecture

### 1.1 Computer Vision & Pose Estimation (YOLO + MediaPipe)
- **Dual-Model Pose Tracker (`backend/app/pipeline/qwen_pose_corrector.py` — `YoloMediaPipePoseTracker`):**
  - **YOLO Pose (`backend/models/yolo26n-pose.pt`):** Detects person bounding boxes and 17 COCO 2D keypoints via `ultralytics.YOLO`.
  - **MediaPipe Pose Landmarker (`backend/models/pose_landmarker_lite.task`):** Extracts 33 normalized 2D image landmarks, 33 hip-centered meter-scale 3D world landmarks (`pose_world_landmarks`), and per-landmark visibility scores in `RunningMode.IMAGE` (stateless per-frame mode for thread-safe reuse across videos).
  - **Standalone Video Extractor (`backend/app/pipeline/pose_extractor.py` — `PoseExtractor`):** Used by legacy endpoints; runs `PoseLandmarker` in `RunningMode.VIDEO` with `detect_for_video(mp_image, timestamp_ms)` across OpenCV video frames.
  - **Streaming Sequence Extractor (`backend/app/pipeline/pose_sequence_extractor.py` — `PoseSequenceExtractor`):** Consumes `SampledFrame` generators from `VideoPreprocessor.stream_normalized_frames()` in O(1) RAM, runs `YoloMediaPipePoseTracker`, applies temporal smoothing and short-gap interpolation, computes 7 canonical 3D joint angles via `JointAnalyticsEngine`, and computes 50D hip-width-normalized biomechanical features via `KathakDataProcessor`.
  - **Visual Pose Correction (`QwenImageToImageEngine` & `QwenPoseCorrectorEngine` in `qwen_pose_corrector.py`):** Computes frame-level 3D joint deviations via `KinematicDeviationAnalyzer` and synthesizes correction overlays locally via Pillow or via Hugging Face `InferenceClient` (`HF_TOKEN`).
  - **Model Assets:** `yolo26n-pose.pt`, `pose_landmarker_lite.task`, `hand_landmarker.task` (in `backend/models/` and `frontend/public/models/`), plus Kathak LSTM/PyTorch checkpoints (`kathak_model_best.pt`, `kathak_model_ema.pt`).

### 1.2 Core Biomechanical & Video Rendering Pipeline (`backend/app/pipeline/`)
- **Media Validation & Streaming (`video_preprocessor.py`):** Magic-byte signature checks, `ffprobe` codec/rotation/dimension/duration enforcement (`<= max_video_duration_sec`), deterministic sampling plan (`target_fps=15.0`), audio WAV extraction, and FFmpeg `rawvideo` (`bgr24`) stdout streaming.
- **Temporal & Spatial Alignment (`dtw_aligner.py`, `procrustes_normalizer.py`, `movement_segmenter.py`, `beat_tracker.py`):**
  - `DTWAlignerEngine` aligns 57D calibrated pose + joint-angle trajectories using `fastdtw`.
  - `ProcrustesNormalizer` performs rigid 3D orthogonal Procrustes alignment (`scipy.spatial.procrustes`) for scale-, translation-, and rotation-invariant posture matching.
  - `MovementSegmenter` partitions choreography into temporal phrases using kinematic velocity envelopes and musical beats.
  - `beat_tracker.py` extracts musical onset beats (`librosa.beat.beat_track`) and 3D wrist/ankle kinematic velocity peaks, computing Beat Alignment Score (BAS).
- **Scoring, Classification & Feedback (`dance_comparison_engine.py`, `scoring_engine.py`, `severity_classifier.py`, `dance_feedback_engine.py`, `quality_gate.py`):**
  - `DanceComparisonEngine` evaluates Procrustes disparity, camera-relative hip trajectory, un-normalized torso yaw/lean orientation, 7-joint angular deviations (confidence-gated per joint triplet), DTW phase lag, rhythm/beat alignment, and per-segment scores.
  - `SeverityClassifier` maps angular error into a 5-level palette (`EXCELLENT 0–5°`, `MINOR 5–12°`, `MODERATE 12–20°`, `SEVERE 20–30°`, `CRITICAL >30°`, plus `UNCERTAIN` when confidence is low).
  - `DanceFeedbackEngine` converts `ComparisonReport` into prioritized `immediate_corrections`, `movement_specific_corrections`, `practice_recommendations`, and optional OpenRouter-phrased natural-language cues + `coach_summary`.
- **Video Composition (`comparison_video_renderer.py`):** Renders synchronized split-screen (`960x528`, `15 fps`, H.264/AAC MP4) comparison videos with dual skeleton overlays, 5-level severity coloring, real-time angle HUDs, and retention cleanup.

### 1.3 Three Decoupled Engine Facades (`backend/app/engines/`)
1. `DanceIntelligenceEngine` (`dance_intelligence.py`): Stage 1 reference ingestion, student stream extraction, FastDTW & Procrustes primitives.
2. `DanceCriticismEngine` (`dance_criticism.py`): Stage 2 biomechanical comparison, 5-level severity classification, and deterministic/OpenRouter feedback generation.
3. `VisualCorrectionEngine` (`visual_correction.py`): Split-screen comparison MP4 rendering and output retention cleanup.

### 1.4 Backend APIs, Infrastructure & Security (`backend/app/`)
- **FastAPI Entrypoint (`main.py`):** Exposes `/health`, `/api/v1/genres`, legacy endpoints (`/api/v1/profiles`, `/api/v1/reference/*`, `/api/v1/attempts`, `/api/v1/analyze/videos`, `/api/v1/pose/*`), global structured exception handler with `redact_sensitive`, and CORS middleware.
- **Two-Stage Stateful API (`infra/two_stage_routes.py`):** Asynchronous thread-pool job orchestration (`/api/v1/two-stage/reference/ingest`, `/compare`, `/jobs/{job_id}`, `/cancel`, `/retry`, `/video`) powering the Next.js 6-screen studio.
- **Hardened Vault API (`infra/secure_routes.py`, `infra/worker_pool.py`, `infra/database.py`, `infra/storage.py`, `infra/media_sandbox.py`, `core/security.py`, `infra/audit_logger.py`):** HS256 Bearer JWT auth, per-user IDOR ownership checks (`assert_resource_owner`), Redis/in-memory rate limiting, `Idempotency-Key` deduplication, `MetadataStore` (SQLite/PostgreSQL), `PrivateObjectStorage` + HMAC-signed download URLs, separate inference/render thread pools with timeouts/cancellation, and sandboxed FFmpeg execution (`shell=False`, `-protocol_whitelist file,pipe`).
- **OpenRouter Integration (`infra/openrouter_client.py`):** `OpenRouterCoachClient` (`requests.Session`) with numeric fidelity validation and per-job circuit breaking.

### 1.5 Frontend (`frontend/src/`)
- **Next.js App Router Studio (`app/page.tsx`, `components/two-stage/TwoStageStudio.tsx`):** Implements a 6-screen workflow (`Screen1InstructorUpload` → `Screen2ReferenceAnalysis` → `Screen3StudentPerformance` → `Screen4LiveStatus` → `Screen5ResultsDashboard` → `Screen6ComparisonVideo`) backed by `lib/twoStageApi.ts` (XHR upload progress + `AbortSignal`), `types/twoStage.ts`, and `hooks/useMediaPipe.ts` (`@mediapipe/tasks-vision`).

---

## 2. Defects & Production-Readiness Gaps Identified + Fixes Applied (Milestones 1–4)

### 2.1 Environment, Configuration & Dependencies (Milestone 1)
| Defect / Gap Found | Impact | Exact Fix Implemented |
| --- | --- | --- |
| `ultralytics` missing from `venv` and `backend/requirements.txt`; `requirements.txt` omitted `librosa`, `pillow`, `python-dotenv`, `requests`, `yt-dlp`, `huggingface_hub`, `torch`, `torchvision`, `scikit-learn`. | `YoloMediaPipePoseTracker._init_yolo()` silently failed `ImportError`, leaving `yolo_model=None` and `yolo_confidence=0.0` everywhere. | Installed `ultralytics` in `venv`; updated `backend/requirements.txt` to reflect all runtime packages (using `requests`, not absent `httpx`). |
| `d:\aidance\.env` never loaded by backend (`config.py` / `main.py`). | `OPENROUTER_API_KEY` and `GEMINI_API_KEY` invisible to `SecuritySettings` unless manually exported. | Added `_load_project_dotenv()` calling `dotenv.load_dotenv(..., override=False)` at module load and in `get_settings()` in `backend/app/core/config.py`. |
| Secret redaction regexes missed `sk-or-v1-...` and `AIza...` keys. | Risk of leaking OpenRouter or Gemini keys in logs/500 errors. | Added `sk-or-v1-[A-Za-z0-9\-_]+` and `AIza[A-Za-z0-9\-_]+` patterns to `_REDACT_PATTERNS` in `config.py`. |
| `max_video_duration_sec` hardcoded to `30.0` in `reference_analyzer.py`, `dance_intelligence.py`, and `two_stage_routes.py`. | Ignored `MAX_VIDEO_DURATION_SEC` configuration. | Wired all three modules to `get_settings().max_video_duration_sec`. |

### 2.2 FFmpeg Subprocess Pipe Deadlocks & API Hardening (Milestone 1)
| Defect / Gap Found | Impact | Exact Fix Implemented |
| --- | --- | --- |
| `_SequentialVideoDecoder` (`comparison_video_renderer.py`) opened `stderr=subprocess.PIPE` and never read it; `enc_proc` and `VideoPreprocessor.stream_normalized_frames` (`video_preprocessor.py`) drained `stderr` only in `finally`. | Hung `pytest` indefinitely (`>70s`) on Windows pipe buffers during `test_render_profiles_produce_validated_mp4` and risked zombie `ffmpeg` processes on early abort. | Set decoder `stderr=subprocess.DEVNULL`; added daemon `_drain_stderr_bounded` threads for `enc_proc` and `stream_normalized_frames` with `terminate()`/`kill()` cleanup on exit/abort. |
| Legacy `main.py` upload endpoints (`/api/v1/profiles`, `/reference/ingest`, `/attempts`, `/analyze/videos`, `/pose/video-correction`) used unbounded `shutil.copyfileobj`, raw filenames (`/analyze/videos` used `f"ref_{reference_video.filename}"`), and raw `detail=str(e)` 500s. | Upload DoS (disk/RAM exhaustion), path traversal via `../` in `filename`, and internal path/secret leakage. | Replaced with `stream_upload_with_limit(..., max_bytes=get_settings().max_upload_bytes)`, `_safe_video_suffix()`, `redact_sensitive(...)`, and global exception handler; updated `media_sandbox.py` from deprecated `HTTP_413_REQUEST_ENTITY_TOO_LARGE` to `HTTP_413_CONTENT_TOO_LARGE`. |

### 2.3 Audio & Live Comparison Crash Fixes (Milestone 1)
| Defect / Gap Found | Impact | Exact Fix Implemented |
| --- | --- | --- |
| **[CRITICAL]** `compute_beat_alignment_score()` (`beat_tracker.py`) omitted `mean_beat_offset_sec`, yet `dance_comparison_engine.py` unconditionally indexed `bas["mean_beat_offset_sec"]` whenever `stu_probe.has_audio` was true. | Immediate `KeyError: 'mean_beat_offset_sec'` crash on any real YouTube video with audio. | Computed and returned `mean_beat_offset_sec` across all return branches in `beat_tracker.py` and added defensive `bas.get("mean_beat_offset_sec", 0.0)` in `dance_comparison_engine.py`. |
| `extract_musical_beats()` silently fabricated a fake 120 BPM grid (`np.arange(0.5, 10.0, 0.5)`) on decode failure. | Corrupted beat alignment scores on silent/broken audio streams. | Updated `extract_musical_beats()` to log a warning and return an empty `np.ndarray([], dtype=np.float64)`. |

### 2.4 OpenRouter Investigation & Bounded Coaching Integration (Milestone 2)
| Defect / Gap Found | Impact | Exact Fix Implemented |
| --- | --- | --- |
| `OPENROUTER_API_KEY` was unused across the entire repo: `.env` wasn't loaded, no OpenRouter HTTP client existed, and `DanceFeedbackEngine(llm_phrasing_fn=None)` was never passed a callback by any caller. | No LLM coaching phrasing or holistic summary; `OPENROUTER_API_KEY` sat dead in `.env`. | Implemented `OpenRouterCoachClient` (`backend/app/infra/openrouter_client.py`) using `requests.Session`, verified live via `scripts/verify_openrouter.py` (`GET /auth/key` HTTP 200; discovered default `google/gemini-2.0-flash-001` returned HTTP 404 and `openai/gpt-4o-mini` succeeded HTTP 200). |
| Unbounded per-event LLM calls would execute 50–140+ sequential network calls per video and risk numeric hallucination. | Unacceptable latency, cost, and hallucinated angles/timestamps. | Added top-K (`<= 8`) `immediate_corrections` phrasing with `(joint_name, direction, severity)` cache, per-job circuit breaker (trips on first 401/402/429/404/5xx/timeout), `validate_phrasing_numeric_fidelity` / `validate_summary_numeric_fidelity` guards, and `coach_summary` + `llm_model_used` + `llm_fallback_reason` fields on `DanceFeedbackReport`. Wired into `DanceCriticismEngine`, `two_stage_routes.py`, and `worker_pool.py` gated by `openrouter_enabled and not PYTEST_CURRENT_TEST`. |

### 2.5 Computer Vision, Alignment & Scoring Upgrades (Milestone 4)
| Defect / Gap Found | Impact | Exact Fix Implemented |
| --- | --- | --- |
| `process_image()` blindly picked `boxes_data[0]` / `kpts_data[0]` and ran MediaPipe on full uncropped frames. | Identity swaps in multi-dancer movie scenes and high landmark jitter on distant subjects. | Added `_select_primary_dancer()` scoring `conf * norm_area * center_proximity * temporal_IoU_bonus`, `reset_temporal_state()`, and YOLO `+15%` ROI cropping for MediaPipe (`RunningMode.IMAGE`) with full-frame fallback (`qwen_pose_corrector.py`), preserving `yolo_weights_path="nonexistent_yolo.pt"` test seam. |
| YOLO fallback wrote `[0, 1]` image ratios into meter-scale `mp_lms_3d`. | Corrupted 3D Procrustes disparity and joint angles whenever MediaPipe missed a frame. | Added `_yolo_2d_to_pseudo_3d()` converting YOLO 2D keypoints to hip-centered, torso-normalized (`0.5m`) pseudo-3D coordinates. |
| `PoseExtractor` and `YoloMediaPipePoseTracker` lacked `close()`/`__del__` cleanup; `PoseExtractor` discarded landmark visibility. | Native MediaPipe resource leaks; unmasked zero landmarks. | Added `close()`/`__del__` to both classes and recorded `last_landmark_visibility` & `last_valid_frame_mask` in `PoseExtractor`. |
| Unsmoothed MediaPipe trajectories produced 20°–36° frame-to-frame angle jitter on movie footage. | Noisy joint angles and unstable segmentation. | Added zero-phase Savitzky-Golay smoothing (`window_length=5, polyorder=2`) strictly across contiguous valid runs & non-zero landmark sub-runs (`_smooth_contiguous_valid_runs` in `pose_sequence_extractor.py`). |
| `ProcrustesNormalizer.align_poses_3d` crashed with `ValueError` on all-zero/constant poses. | Runtime exceptions on degenerate/occluded frames. | Guarded zero/near-zero norms and caught `ValueError` in `procrustes_normalizer.py` and `scoring_engine.py`. |
| `spine_torso` omitted in `KinematicDeviationAnalyzer` and asymmetrically gated on `(11, 23, 27)` in `DanceComparisonEngine`. | Missing spine metric in frame analyzer; `175°` false-positive spikes when right side or ankles were occluded. | Added `_resolve_spine_torso_points()` to `KinematicDeviationAnalyzer`, `_pair_midpoint()` to `JointAnalyticsEngine`, and 6-landmark gating `(11,12,23,24,27,28)` in `DanceComparisonEngine`. |
| Unscaled 57D DTW features caused huge `dtw_distance` (`8629.6`) and collapsed `dtw_tempo_score`; velocity peaks compared raw unwarped timestamps; no mirror check. | Penalized rhythm scores and misaligned kinematic peaks. | Calibrated `_build_alignment_features` (`bio_scaled` + `angles_scaled`), normalized `dtw_tempo_score` by `len(warp_path) * sqrt(feature_dim)`, implemented `_warp_student_timestamps_to_ref()`, and added diagnostic-only `mirror_detected` flag (`ComparisonReport`). |

---

## 3. Explicitly Deferred Scope & Residual Operational Notes

1. **Deferred Out-of-Scope (`hand_landmarker.task`):**
   - `backend/models/hand_landmarker.task` and `frontend/public/models/hand_landmarker.task` remain staged on disk and `YoloMediaPipePoseTracker.mp_hand_task_path` is preserved for attribute compatibility, but MediaPipe HandLandmarker finger/mudra classification wiring is explicitly deferred out of scope.
2. **Default `openrouter_model` in `config.py`:**
   - `SecuritySettings.openrouter_model` now defaults to `"openai/gpt-4o-mini"` (promoted from the retired `"google/gemini-2.0-flash-001"`), and `get_enabled_openrouter_client()` in `openrouter_client.py` always attaches `OpenRouterCoachClient.DEFAULT_FALLBACK_MODELS` for HTTP `404` resilience. Consequently, `OPENROUTER_ENABLED=true` works out-of-the-box without requiring `OPENROUTER_MODEL` in `.env`.
3. **Cache Substitution Precision & Numeric Fidelity Hardening (`DanceFeedbackEngine` & `OpenRouterCoachClient`):**
   - `DanceFeedbackEngine._adapt_cached_phrasing` (`dance_feedback_engine.py:335-348`) now uses the hardened decimal-boundary guard `(?<![\d.])...(?!(?:\.\d|\d))` so integer substitution declines safely (`None`) and falls back to deterministic phrasing (`3/8` items in the YouTube test) rather than corrupting fractional degrees (e.g., `82.4°` or `177.6°`).
   - `_NUMBER_TOKEN_RE` in `openrouter_client.py:39-42` now captures optional leading minus signs (`(-?\d+(?:\.\d+)?)`), and both `validate_phrasing_numeric_fidelity` and `validate_summary_numeric_fidelity` (`openrouter_client.py:331-333`) reject ungrounded negative values (`val < 0.0` outside grounded metrics).
4. **Legacy & Frontend Surface Notes:**
   - Legacy `main.py` endpoints retain an in-memory `ANALYSIS_JOBS` dict (acceptable for legacy compatibility, while production callers should use `/api/v1/secure/*` backed by `MetadataStore` and `HardenedPipelineCoordinator`).
   - `frontend/src/types/twoStage.ts` and `Screen5ResultsDashboard.tsx` do not yet render the new optional `coach_summary`, `llm_model_used`, or `mirror_detected` fields returned by the backend JSON payload.
