# AiDance (AI Dance Instructor) — Codebase Analysis & Technical Architecture

> **Full-Stack Multimodal Dance Assessment, Kinematic Alignment & Visual Pose Correction System**

This document provides a detailed technical breakdown of the **AiDance** codebase, explaining its folder architecture, core features, key modules and functions, how the AI/ML models operate, and how the frontend and backend frameworks work together.

---

## 1. High-Level Architecture

AiDance is split into two primary tiers:

1. **Frontend (`frontend/`)**: A **Next.js 16** (React 19, TypeScript, Tailwind CSS v4) web application featuring:
   - Real-time webcam capture and recording via `navigator.mediaDevices.getUserMedia` and `MediaRecorder`.
   - Client-side **MediaPipe Tasks Vision** (`PoseLandmarker` & `HandLandmarker`) for live framing and boundary checks.
   - A Kathak-inspired glassmorphic UI supporting **Video Routine (with Instagram Reel / YouTube Short Comparison)** and **Single-Stance Photo** evaluation modes.
   - Synchronized **Before vs. After** comparison views (clean, color-coded MediaPipe dots, and 4-panel quad view).

2. **Backend (`backend/`)**: A **FastAPI** Python server providing:
   - **Pose Extraction & Tracking**: Combines **YOLO Pose** (`yolo26n-pose.pt`) and **MediaPipe Pose Landmarker** (`pose_landmarker_lite.task`) to extract 2D bounding boxes and 33 3D world landmarks.
   - **Kinematic & Temporal Scoring Core**: Procrustes 3D spatial normalization, 3D joint angle calculation, FastDTW temporal alignment, and Librosa Beat Alignment Scoring (BAS).
   - **Multimodal Visual Pose Correction**: **Qwen Image-to-Image (`Qwen/Qwen-Image-Edit-2511`)** via local PyTorch `DiffusionPipeline` or HuggingFace `InferenceClient`, with an automatic **Augmented Kinetic Pose Synthesizer** fallback.
   - **Kathak Deep Learning Engine**: 3-Layer Deep Residual **BiLSTM + 4-Head Multi-Head Self-Attention** classifier trained on 50D biomechanical pose sequences.

---

## 2. Repository & Folder Structure

```text
d:\aidance\
├── backend/
│   ├── app/
│   │   ├── main.py                         # FastAPI server & all REST API endpoints
│   │   ├── tasks.py                        # Celery async task worker (Redis broker)
│   │   ├── core/
│   │   │   └── genre_configs.py            # GenreProfile weights & tolerances (Western, Indian Classical, Kathak)
│   │   └── pipeline/
│   │       ├── qwen_pose_corrector.py      # YOLO + MediaPipe tracker, kinematic deviation analyzer, Qwen engine & overlays
│   │       ├── pose_extractor.py           # Video frame-by-frame 3D landmark extractor (T, 33, 3)
│   │       ├── procrustes_normalizer.py    # 3D Orthogonal Procrustes alignment (scale/rotation/translation invariance)
│   │       ├── joint_analytics.py          # 3D vector triplet angle calculator (knees, elbows, hips, spine)
│   │       ├── dtw_aligner.py              # FastDTW temporal alignment & phase-lag calculation
│   │       ├── beat_tracker.py             # Librosa musical beat extraction & Beat Alignment Score (BAS)
│   │       ├── scoring_engine.py           # Unified multi-genre scoring orchestrator
│   │       ├── quality_gate.py             # Confidence & valid-frame ratio gating (min 70% valid frames)
│   │       ├── profile_cache.py            # Disk-backed (.npz) reference dancer profile & beat cache
│   │       ├── kathak_ai_engine.py         # 50D biomechanical feature extractor & LSTM architecture
│   │       ├── train_kathak_model.py       # PyTorch AMP training pipeline (BiLSTM + Multi-Head Attention + EMA)
│   │       └── wham_adapter.py             # Adapter for WHAM world-grounded 3D motion trajectories
│   ├── models/                             # Local model weights (yolo26n-pose.pt, pose_landmarker_lite.task, hand_landmarker.task)
│   ├── samples/                            # Sample dancer images for testing
│   ├── data/cached_profiles/               # Cached reference .npz sequences & profiles_index.json
│   ├── tests/                              # Pytest suite (test_accuracy_core.py, test_kathak_ai.py)
│   └── requirements.txt                    # Python dependencies
├── frontend/
│   ├── src/
│   │   ├── app/
│   │   │   ├── page.tsx                    # Main interactive studio UI, camera guard, reel upload & comparison views
│   │   │   ├── layout.tsx                  # Root layout & metadata
│   │   │   └── globals.css                 # Tailwind v4 & custom Kathak glassmorphism / strobe animations
│   │   └── hooks/
│   │       └── useMediaPipe.ts             # Client-side MediaPipe PoseLandmarker & HandLandmarker hook
│   └── public/
│       ├── models/                         # Client-side .task bundles for WASM/GPU execution
│       └── samples/                        # Fallback pre-rendered WebP/MP4/PNG demo assets
├── output/                                 # Saved CLI comparison/corrected PNG outputs
├── correct_dance_pose.py                   # CLI tool for single-frame or video-frame pose correction
├── run_pose_correction_demo.py             # Demo runner script
└── kathak_dataset/                         # Training dataset metadata & class mappings (model_classes.json)
```

---

## 3. Core Features & How They Work

### A. Instagram Reel / YouTube Short Choreography Comparison
- **Frontend (`frontend/src/app/page.tsx`)**: In Video mode, users can enable **Reel Replication**, upload a reference video (e.g., an Instagram Reel or YouTube Short), and upload or record their own attempt. Both files are submitted as `multipart/form-data` (`video_file` + optional `reference_video`) to `/api/v1/pose/video-correction`.
- **Backend (`backend/app/main.py`)**: If `reference_video` is provided, OpenCV decodes both the student video and reference video in parallel. For each sampled frame, `YoloMediaPipePoseTracker.process_image()` extracts 3D landmarks from both frames, and `KinematicDeviationAnalyzer.analyze_pose()` benchmarks the student's joint angles directly against the instructor's 3D landmarks (`target_lms_3d`) instead of static presets.

### B. Live Camera Mode & Framing Pose Guard
- **Client-Side (`frontend/src/hooks/useMediaPipe.ts` & `page.tsx`)**:
  - `useMediaPipe` initializes `PoseLandmarker` and `HandLandmarker` via `@mediapipe/tasks-vision` WASM/GPU.
  - `processVideoFrame()` checks visibility of shoulders (`11, 12`), hips (`23, 24`), and ankles (`27, 28`) plus normalized boundary margins (`0.04` left/right, `0.03` top, `0.97` bottom) to emit `READY`, `STEP_BACK`, `CENTER_DANCER`, `OUT_OF_FRAME`, or `NO_PERSON`.
  - Additionally, `page.tsx` runs a lightweight offscreen canvas luminosity/boundary monitor every `450ms` with an optional Web Audio synthesizer warning beep (`playFlashWarningBeep`) and strobe border animation.
- **Server-Side (`POST /api/v1/pose/frame-check`)**:
  - Runs YOLO + MediaPipe on an uploaded frame, checks bounding box height (`> 0.94` too close, `< 0.35` too far), edge margins (`4%` horizontal, `3%` top, `4%` bottom), and ankle y-coordinates (`> 0.97`) to return structured `framing_status`, `flash_warning`, and `yolo_bbox` coordinates.

### C. Color-Coded MediaPipe Kinematics
Implemented in `QwenPoseCorrectorEngine.create_annotated_overlay()` (`backend/app/pipeline/qwen_pose_corrector.py`) and mirrored in the frontend diagnostics UI:
- **Green (`diff <= 12°`)**: `PERFECT` — Joint angle aligns within classical tolerance.
- **Yellow (`12° < diff <= 25°`)**: `MINOR` — Minor angular deviation; tagged with `current° -> target° (MINOR)`.
- **Red (`diff > 25°`)**: `CRITICAL` — Major postural error; tagged with `current° -> target° (CRITICAL)`.
- Each annotated frame includes a top HUD legend (`Perfect (<12deg)`, `Minor (12-25deg)`, `Critical (>25deg)`) and skeletal bone lines.

### D. Frame-by-Frame Video Decomposition, Correction & Restitching
In `POST /api/v1/pose/video-correction` (`backend/app/main.py`):
1. **Frame Splitting**: Decodes the uploaded video with `cv2.VideoCapture` inside a scoped `tempfile.TemporaryDirectory()`, sampling up to `max_frames` (default `40`) at `fps_sample` (default `14` fps) and resizing to `480px` width.
2. **Analysis & Visual Correction**: For each frame, computes deviations, generates `BEFORE (STUDENT)` annotated overlays, runs `QwenImageToImageEngine.generate_corrected_image()` to produce the corrected frame (showing explicit `FIX <JOINT>: X° -> Y°` badges and `"WHAT CHANGED IN THIS POSE"` cues in the synthesizer mode), and runs a second tracker pass for `PERFECT TARGET` overlays.
3. **Restitching & Cleanup**: Encodes the four frame lists (`before_clean`, `before_dots`, `after_clean`, `after_dots`) into animated WebP data URLs via `Pillow` (`save_all=True`). `TemporaryDirectory()` and `try...finally` `cap.release()` ensure all temporary video files are deleted immediately after the request completes.

### E. Cached Reference Profiles & Async Job Evaluation
- **Profile Caching (`backend/app/pipeline/profile_cache.py`)**: `POST /api/v1/profiles` extracts a master dancer's 3D pose sequence and Librosa musical beats once and compresses them into `backend/data/cached_profiles/<id>_pose.npz` with metadata in `profiles_index.json`.
- **Async Evaluation (`POST /api/v1/attempts`)**: Queues `_run_async_attempt_analysis` via FastAPI `BackgroundTasks`, updating `ANALYSIS_JOBS[job_id]` across 5 staged percentages (`10%` reference load → `35%` pose extraction → `55%` quality gate → `75%` scoring engine → `90%` optional Qwen correction on the worst keyframe → `100%` completed).

---

## 4. How the AI Models & Math Engines Work

| Component | Model / Algorithm | Purpose & Mechanics |
| :--- | :--- | :--- |
| **Person & Keypoint Detection** | **YOLO Pose** (`yolo26n-pose.pt`) + **MediaPipe** (`pose_landmarker_lite.task`) | Extracts 2D bounding box + confidence (YOLO) and 33 3D world landmarks (MediaPipe). If MediaPipe misses a frame, `YoloMediaPipePoseTracker` maps YOLO's 17 COCO keypoints onto the corresponding MediaPipe indices as a fallback. |
| **Spatial Normalization** | **3D Orthogonal Procrustes** (`ProcrustesNormalizer`) | Uses `scipy.spatial.procrustes` (SVD-based optimal rotation, translation, and Frobenius-norm scaling) so dancers are compared fairly regardless of height, camera distance, or angle. |
| **Joint Kinematics** | **3D Vector Triplets** (`JointAnalyticsEngine` & `KinematicDeviationAnalyzer`) | Computes $\theta = \arccos\left(\frac{\mathbf{ba} \cdot \mathbf{bc}}{\|\mathbf{ba}\|\|\mathbf{bc}\|}\right)$ in degrees for elbows, shoulders, knees, hips, and spine inclination. |
| **Temporal Alignment** | **FastDTW** (`DTWAlignerEngine`) | Aligns variable-speed attempt trajectories to reference trajectories (`fastdtw` with Euclidean distance) and computes per-frame phase lag in seconds (`(att_idx - ref_idx) / fps`). |
| **Rhythm Scoring** | **Librosa + Kinematic Velocity Peaks** (`beat_tracker.py`) | Extracts musical beat timestamps via `librosa.beat.beat_track` and compares them against wrist/ankle velocity peaks (`extract_kinematic_beats`) within a `0.15s` tolerance window to compute the Beat Alignment Score (BAS). |
| **Quality Gating** | **Valid Frame Ratio** (`quality_gate.py`) | Verifies that at least `70%` (`min_valid_frame_ratio=0.70`) of frames contain non-zero detected landmarks before trusting scores. |
| **Visual Pose Correction** | **Qwen/Qwen-Image-Edit-2511** (`QwenImageToImageEngine`) | Synthesizes surgical image-to-image prompts preserving face, costume, and background while fixing deviated joints. Runs via: (1) Local GPU `DiffusionPipeline` (BF16/FP16), (2) HuggingFace `InferenceClient` API (when `HF_TOKEN` is set), or (3) **Augmented Kinetic Pose Synthesizer** fallback (zero-GPU/offline). |
| **Kathak Sequence Classifier** | **3-Layer Deep Residual BiLSTM + 4-Head Self-Attention** (`train_kathak_model.py` / `kathak_ai_engine.py`) | Processes `(N, 30, 50)` sequences: 25 hip-normalized 2D landmark pair vectors (`50D`) resampled to `30` frames, projected to `128D`, passed through 3-layer BiLSTM (`256` hidden units / `512` bidirectional) and 4-head attention pooling, trained with AMP fp16 and EMA (`0.999`). |

---

## 5. How the Framework Works End-to-End

### Genre-Weighted Scoring (`backend/app/core/genre_configs.py`)
`DanceScoringEngine.evaluate_performance()` dynamically adjusts weights and tolerances based on `GenreProfile`:
- **`western_freestyle`**: `25%` spatial, `35%` joint angles, `40%` rhythm (`22.5°` tolerance, `1.0x` strictness).
- **`indian_classical`**: `35%` spatial, `45%` joint angles, `20%` rhythm (`10.0°` tolerance, `2.0x` strictness, mudra detection enabled).
- **`kathak`**: `30%` spatial, `40%` joint angles, `30%` rhythm (`8.0°` tolerance, `2.5x` strictness, mudra detection enabled).

### API Surface (`backend/app/main.py`)
- `GET /health` — Service health, Qwen engine availability, cached profiles count, active jobs.
- `GET /api/v1/genres` — Lists configured `GenreProfile` definitions.
- `POST /api/v1/profiles`, `GET /api/v1/profiles`, `GET /api/v1/profiles/{profile_id}` — Reference dancer profile caching.
- `POST /api/v1/attempts`, `GET /api/v1/attempts/{job_id}/status` — Async attempt evaluation & polling.
- `POST /api/v1/analyze/videos` — Synchronous dual-video Procrustes + Soft-DTW + BAS analysis.
- `POST /api/v1/pose/visual-correction` — Single-frame YOLO + MediaPipe + Qwen image-to-image correction.
- `POST /api/v1/pose/video-correction` — Multi-frame video splitting, optional Reel comparison, color-coded overlays, and stitched WebP outputs.
- `POST /api/v1/pose/frame-check` — Real-time camera boundary & framing guard.

### Frontend Resilience & Offline Fallbacks
If the FastAPI backend (`http://localhost:8000`) is unreachable during a video or photo submission, `frontend/src/app/page.tsx` catches the fetch error and gracefully renders pre-rendered Kathak demonstration assets from `frontend/public/samples/` (`sample_kathak_before_clean.webp`, `sample_kathak_before_dots.webp`, `sample_kathak_after_clean.webp`, `sample_kathak_after_dots.webp`) along with sample diagnostics so the UI remains demonstrable.
