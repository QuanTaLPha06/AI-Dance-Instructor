# AiDance Two-Stage Frontend API Contracts

All TypeScript interfaces are defined in [`src/types/twoStage.ts`](src/types/twoStage.ts) and consumed by [`src/lib/twoStageApi.ts`](src/lib/twoStageApi.ts).

## 1. Stage 1 — Reference Video Ingestion
- **`POST /api/v1/two-stage/reference/ingest`** (`multipart/form-data`)
  - Fields: `video` (File, max 30.0s), `dancer_name`, `genre` (`kathak` | `indian_classical` | `western_freestyle`), `notes`.
  - Response: `{ job_id: string, status: "queued", stage: "uploading" }`.
- **`GET /api/v1/two-stage/reference/jobs/{job_id}`**
  - Response (`ReferenceJobStatusResponse`):
    - `stage`: `"uploading" | "preprocessing" | "audio_beat_analysis" | "pose_extraction" | "movement_segmentation" | "validating" | "completed" | "failed"`
    - `completed_stages`: `ReferenceStage[]`
    - `reference_status`: `"REFERENCE_READY"` (when `status === "completed"`)
    - `metadata`: `ReferenceProfileMetadata`

## 2. Stage 2 — Student Comparison, Feedback & Rendering
- **`POST /api/v1/two-stage/compare`** (`multipart/form-data`)
  - Fields: `profile_id`, `video` (File, max 30.0s), `render_profile` (`detailed_analysis` | `overlay` | `side_by_side`), `audio_mode` (`auto` | `student` | `instructor` | `none`).
  - Response: `{ job_id: string, status: "queued", stage: "uploading" }`.
- **`GET /api/v1/two-stage/jobs/{job_id}`**
  - Response (`ComparisonJobStatusResponse`):
    - `stage`: `"uploading" | "preprocessing" | "pose_extraction" | "temporal_alignment" | "comparison" | "feedback_generation" | "video_rendering" | "completed" | "failed" | "cancelled"`
    - `completed_stages`: `ComparisonStage[]`
    - `comparison_report`: `ComparisonReport`
    - `feedback_report`: `DanceFeedbackReport`
    - `render_result`: `RenderResult`
    - `video_url`: `"/api/v1/two-stage/jobs/{job_id}/video"`
- **`POST /api/v1/two-stage/jobs/{job_id}/cancel`** — Cancels active comparison/render job.
- **`POST /api/v1/two-stage/jobs/{job_id}/retry`** — Retries a failed/cancelled job.
- **`GET /api/v1/two-stage/jobs/{job_id}/video`** — Streams the final validated H.264 MP4 comparison video.
