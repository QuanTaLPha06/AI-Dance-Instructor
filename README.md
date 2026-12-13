# 🩰 AiDance — AI Dance Instructor & Biomechanical Comparison Platform

> **Explainable, Alignment-First Dance Assessment, 5-Level Severity Classification, Deterministic + LLM Coaching, and Synchronized MP4 Comparison Rendering**

AiDance is a full-stack AI dance instruction platform built with **FastAPI**, **Next.js 16 / React 19**, **YOLO Pose**, **MediaPipe Vision**, **FastDTW**, **Librosa**, **FFmpeg**, and optional **OpenRouter** LLM coaching. It specializes in **Kathak & Indian Classical** dance alongside **Western Freestyle / Pop**.

---

## 🏗️ Three-Engine Architecture

1. **Dance Intelligence Engine** (`backend/app/engines/dance_intelligence.py`):
   - Streaming FFmpeg video preprocessing & validation (`video_preprocessor.py`)
   - YOLO primary-dancer selection + temporal IoU tracking & MediaPipe 33-landmark 3D/2D pose extraction (`pose_sequence_extractor.py`, `pose_extractor.py`, `qwen_pose_corrector.py`)
   - Reusable compressed Reference Dance Profiles (`.json` metadata + `.npz` arrays via `reference_analyzer.py`, `reference_profile_builder.py`, `reference_validator.py`)
   - FastDTW temporal alignment (`dtw_aligner.py`), Procrustes geometry normalization (`procrustes_normalizer.py`), and Librosa beat synchronization (`beat_tracker.py`)
2. **Dance Criticism Engine** (`backend/app/engines/dance_criticism.py`):
   - Movement-phase & joint-angle deviation analysis (`dance_comparison_engine.py`, `joint_analytics.py`)
   - Confidence-aware **5-Level Severity Classification** (`severity_classifier.py`: Excellent `0–5°`, Minor `5–12°`, Moderate `12–20°`, Severe `20–30°`, Critical `>30°`) with hysteresis and occlusion gating
   - Deterministic 3-category coaching (`dance_feedback_engine.py`: Immediate, Movement-Specific, Practice Recommendations) with optional OpenRouter phrasing (`openrouter_client.py`)
3. **Visual Correction Engine** (`backend/app/engines/visual_correction.py`):
   - Synchronized MP4 comparison rendering (`comparison_video_renderer.py`) using FFmpeg, OpenCV, and Pillow across `detailed_analysis`, `overlay`, and `side_by_side` profiles with cooperative cancellation and retention cleanup

---

## ✨ Key Features

- **Two-Stage 6-Screen Studio** (`frontend/src/components/two-stage/`):
  1. Instructor Video Upload (30s max, live upload progress)
  2. Reference Analysis (pose extraction, movement segmentation, beat sync, `REFERENCE_READY`)
  3. Student Performance Upload / Recording
  4. Live Backend Job Status (cancellation & retry)
  5. Results Dashboard (overall, spatial, joint, rhythm, temporal scores + 5-level joint criticality)
  6. Synchronized Comparison Video Playback & MP4 Download
- **Preserved Classic Modes** (`frontend/src/app/page.tsx`, `useMediaPipe.ts`): Live Camera Pose Guard, Single-Stance Photo Evaluation (`Qwen/Qwen-Image-Edit-2511`), and Classic Video Corrector.
- **Production Security & Sandboxing** (`backend/app/infra/`):
  - FastAPI `lifespan` startup secret & PostgreSQL DSN enforcement (`AIDANCE_ENV=production`)
  - JWT auth, per-user IDOR ownership checks, HMAC-signed download URLs, rate limiting, idempotency, path-traversal/SSRF guards, and FFmpeg sandboxing (`-protocol_whitelist file,pipe`, `-nostdin`, thread caps, timeouts)

---

## 📁 Repository Structure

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

## 🚀 Quick Start

### Prerequisites
- **Python 3.11+**
- **Node.js 18+** & **npm**
- **FFmpeg & FFprobe** on `PATH`

### 1. Backend Setup
```powershell
cd d:\aidance
.\venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt

cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Frontend Setup
```powershell
cd d:\aidance\frontend
npm install
npm run dev
```
Open `http://localhost:3000`.

### 3. Optional OpenRouter Coaching Configuration
Set in `d:\aidance\.env` (never commit `.env`):
```env
OPENROUTER_ENABLED=true
OPENROUTER_API_KEY=your_openrouter_key
OPENROUTER_MODEL=openai/gpt-4o-mini
```
When `OPENROUTER_ENABLED=false` (default) or an external call fails, `DanceFeedbackEngine` falls back cleanly to deterministic biomechanical coaching.

---

## 🧪 Verification & Benchmarks

- **Backend Test Suite**:
  ```powershell
  cd d:\aidance\backend
  ..\venv\Scripts\python.exe -m pytest tests/ -v
  ```
  *Verified: **91 passed, 0 failed** across 12 test modules.*
- **Synthetic Evaluation Benchmark**:
  ```powershell
  cd d:\aidance\backend
  ..\venv\Scripts\python.exe -m eval.run_evaluation
  ```
  *Verified: **6/6 pairs**, `severity_macro_f1 = 1.0`, `feedback_correctness_rate = 1.0`, `occlusion_false_positive_rate = 0.0`.*
- **Frontend Verification**:
  ```powershell
  cd d:\aidance\frontend
  npm test
  npx tsc --noEmit
  npx next build --webpack
  ```
  *Verified: **5/5 tests passed**, 0 TypeScript errors, clean production build.*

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
