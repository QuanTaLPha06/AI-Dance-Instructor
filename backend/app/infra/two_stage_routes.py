"""
Stateful Two-Stage API Routes for the Next.js 6-Screen Frontend.

Exposes:
- POST /api/v1/two-stage/reference/ingest
- GET  /api/v1/two-stage/reference/jobs/{job_id}
- POST /api/v1/two-stage/compare
- GET  /api/v1/two-stage/jobs/{job_id}
- POST /api/v1/two-stage/jobs/{job_id}/cancel
- POST /api/v1/two-stage/jobs/{job_id}/retry
- GET  /api/v1/two-stage/jobs/{job_id}/video
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.core.config import get_settings, redact_sensitive
from app.core.security import safe_join, sanitize_identifier
from app.infra.media_sandbox import stream_upload_with_limit
from app.infra.openrouter_client import OpenRouterCoachClient, get_enabled_openrouter_client
from app.pipeline.beat_tracker import extract_musical_beats
from app.pipeline.comparison_video_renderer import (
    AudioMode,
    ComparisonVideoRenderer,
    RenderConfig,
    RenderProfile,
    RenderingCancelledError,
)
from app.pipeline.dance_comparison_engine import DanceComparisonEngine
from app.pipeline.dance_feedback_engine import DanceFeedbackEngine
from app.pipeline.dtw_aligner import DTWAlignerEngine
from app.pipeline.movement_segmenter import MovementSegmenter
from app.pipeline.pose_sequence_extractor import PoseSequenceExtractor
from app.pipeline.qwen_pose_corrector import YoloMediaPipePoseTracker
from app.pipeline.reference_profile_builder import ReferenceProfileBuilder, ReferenceProfileMetadata
from app.pipeline.reference_validator import ReferenceValidator
from app.pipeline.video_preprocessor import VideoPreprocessor, VideoValidationError

router = APIRouter(prefix="/api/v1/two-stage", tags=["Two-Stage Workflow"])

_WORK_DIR = Path(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "two_stage_runs")))
_WORK_DIR.mkdir(parents=True, exist_ok=True)

_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="two-stage")
_REF_JOBS: Dict[str, Dict[str, Any]] = {}
_COMP_JOBS: Dict[str, Dict[str, Any]] = {}
_CANCEL_EVENTS: Dict[str, threading.Event] = {}
_JOB_INPUTS: Dict[str, Dict[str, Any]] = {}
_LOCK = threading.Lock()
_THREAD_LOCAL = threading.local()
_ALLOWED_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}


def _get_worker_tracker() -> YoloMediaPipePoseTracker:
    """Reuses one YOLO + MediaPipe tracker per worker thread to avoid reloading weights."""
    tracker = getattr(_THREAD_LOCAL, "tracker", None)
    if tracker is None:
        tracker = YoloMediaPipePoseTracker()
        _THREAD_LOCAL.tracker = tracker
    return tracker


def _safe_video_suffix(filename: Optional[str]) -> str:
    raw_suffix = Path(filename or "video.mp4").suffix.lower()
    return raw_suffix if raw_suffix in _ALLOWED_SUFFIXES else ".mp4"


def _safe_dir(base_dir: Path, *parts: str) -> Path:
    try:
        return safe_join(base_dir, *parts)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _update_job(store: Dict[str, Dict[str, Any]], job_id: str, **kwargs: Any) -> None:
    with _LOCK:
        if job_id in store:
            store[job_id].update(kwargs)
            if "stage" in kwargs:
                hist = store[job_id].setdefault("completed_stages", [])
                if kwargs["stage"] not in hist:
                    hist.append(kwargs["stage"])


def _run_reference_job(job_id: str, video_path: Path, dancer_name: str, genre: str, notes: str) -> None:
    try:
        pre = VideoPreprocessor(max_duration_sec=get_settings().max_video_duration_sec)
        _update_job(_REF_JOBS, job_id, status="processing", stage="preprocessing")
        probe_meta = pre.probe_and_validate(video_path)
        plan = pre.compute_sampling_plan(probe_meta)

        pid = f"ref_{uuid.uuid4().hex[:10]}"
        ref_dir = _WORK_DIR / "references" / pid
        ref_dir.mkdir(parents=True, exist_ok=True)
        persisted_video = ref_dir / f"instructor{video_path.suffix or '.mp4'}"
        shutil.copy2(str(video_path), str(persisted_video))

        with tempfile.TemporaryDirectory() as tmpdir:
            _update_job(_REF_JOBS, job_id, stage="audio_beat_analysis")
            wav_path = Path(tmpdir) / "audio.wav"
            extracted_wav = pre.extract_audio_wav(persisted_video, probe_meta, wav_path)
            musical_beats = extract_musical_beats(extracted_wav) if extracted_wav else np.array([], dtype=np.float32)

            _update_job(_REF_JOBS, job_id, stage="pose_extraction")
            extractor = PoseSequenceExtractor(tracker=_get_worker_tracker())
            pose_seq = extractor.extract_from_stream(pre.stream_normalized_frames(persisted_video, probe_meta, plan))

        _update_job(_REF_JOBS, job_id, stage="movement_segmentation")
        segmentation = MovementSegmenter().segment(
            landmarks_3d=pose_seq.landmarks_3d,
            timestamps_sec=pose_seq.timestamps_sec,
            joint_angles=pose_seq.joint_angles,
            joint_angle_names=pose_seq.joint_angle_names,
            fps=plan.target_fps,
            musical_beats=musical_beats,
        )

        _update_job(_REF_JOBS, job_id, stage="validating")
        builder = ReferenceProfileBuilder(storage_dir=ref_dir)
        meta_path, npz_path, metadata = builder.build_and_save(
            profile_id=pid,
            dancer_name=dancer_name,
            genre=genre,
            notes=notes,
            probe_meta=probe_meta,
            sampling_plan=plan,
            pose_seq=pose_seq,
            segmentation=segmentation,
            musical_beats=musical_beats,
        )
        validation = ReferenceValidator().validate_profile_files(meta_path, npz_path)
        if not validation.is_valid:
            raise ValueError(f"Reference validation failed: {validation.errors}")

        _update_job(
            _REF_JOBS,
            job_id,
            status="completed",
            stage="completed",
            profile_id=pid,
            reference_status="REFERENCE_READY",
            metadata=metadata.model_dump(),
            instructor_video_path=str(persisted_video),
            ref_dir=str(ref_dir),
        )
    except Exception as exc:
        _update_job(_REF_JOBS, job_id, status="failed", stage="failed", error=redact_sensitive(str(exc)))
    finally:
        if video_path.exists():
            try:
                video_path.unlink()
            except OSError:
                pass


def _run_compare_job(job_id: str, inputs: Dict[str, Any], cancel_evt: threading.Event) -> None:
    stu_video = Path(inputs["student_video_path"])
    try:
        ref_dir = Path(inputs["ref_dir"])
        pid = inputs["profile_id"]
        inst_video = Path(inputs["instructor_video_path"])
        render_profile = RenderProfile(inputs["render_profile"])
        audio_mode = AudioMode(inputs["audio_mode"])

        if cancel_evt.is_set():
            raise RenderingCancelledError("Cancelled before preprocessing.")

        _update_job(_COMP_JOBS, job_id, status="processing", stage="preprocessing")
        pre = VideoPreprocessor(max_duration_sec=get_settings().max_video_duration_sec)
        stu_probe = pre.probe_and_validate(stu_video)
        stu_plan = pre.compute_sampling_plan(stu_probe)

        if cancel_evt.is_set():
            raise RenderingCancelledError("Cancelled during preprocessing.")

        _update_job(_COMP_JOBS, job_id, stage="pose_extraction")
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "stu_audio.wav"
            extracted_wav = pre.extract_audio_wav(stu_video, stu_probe, wav_path)
            stu_beats = extract_musical_beats(extracted_wav) if extracted_wav else np.array([], dtype=np.float32)
            stu_seq = PoseSequenceExtractor(tracker=_get_worker_tracker()).extract_from_stream(
                pre.stream_normalized_frames(stu_video, stu_probe, stu_plan)
            )

        ref_meta, ref_arrays = ReferenceProfileBuilder(storage_dir=ref_dir).load_profile(pid)

        if cancel_evt.is_set():
            raise RenderingCancelledError("Cancelled during pose extraction.")

        _update_job(_COMP_JOBS, job_id, stage="temporal_alignment")
        comp_engine = DanceComparisonEngine(profile_storage_dir=ref_dir)
        ref_feats = comp_engine._build_alignment_features(
            ref_arrays["landmarks_3d"].astype(np.float32),
            ref_arrays["biomechanical_features"].astype(np.float32),
            ref_arrays["joint_angles"].astype(np.float32),
            ref_arrays["valid_frame_mask"].astype(bool),
        )
        stu_feats = comp_engine._build_alignment_features(
            stu_seq.landmarks_3d,
            stu_seq.biomechanical_features,
            stu_seq.joint_angles,
            stu_seq.valid_frame_mask,
        )
        dtw_dist, warp_path, _ = DTWAlignerEngine.align_joint_trajectories(ref_feats, stu_feats)

        if cancel_evt.is_set():
            raise RenderingCancelledError("Cancelled during temporal alignment.")

        _update_job(_COMP_JOBS, job_id, stage="comparison")
        comp_report = comp_engine.compare_extracted_sequence(
            ref_metadata=ref_meta,
            ref_arrays=ref_arrays,
            stu_probe=stu_probe,
            stu_plan=stu_plan,
            stu_seq=stu_seq,
            stu_musical_beats=stu_beats,
            precomputed_warp_path=warp_path,
            precomputed_dtw_distance=dtw_dist,
        )

        if cancel_evt.is_set():
            raise RenderingCancelledError("Cancelled during comparison.")

        _update_job(_COMP_JOBS, job_id, stage="feedback_generation")
        settings = get_settings()
        coach_client: Optional[OpenRouterCoachClient] = None
        if settings.openrouter_enabled and not os.getenv("PYTEST_CURRENT_TEST"):
            coach_client = get_enabled_openrouter_client(settings)
        fb_report = DanceFeedbackEngine(
            llm_phrasing_fn=coach_client.build_phrasing_fn() if coach_client else None,
            llm_summary_fn=coach_client.generate_session_summary if coach_client else None,
            llm_model_name=coach_client.model if coach_client else None,
        ).generate_feedback(comp_report)

        if cancel_evt.is_set():
            raise RenderingCancelledError("Cancelled during feedback generation.")

        _update_job(_COMP_JOBS, job_id, stage="video_rendering")
        out_mp4 = _WORK_DIR / "renders" / f"{job_id}_comparison.mp4"
        render_res = ComparisonVideoRenderer().render(
            instructor_video_path=inst_video,
            student_video_path=stu_video,
            output_path=out_mp4,
            warp_path=warp_path,
            ref_arrays=ref_arrays,
            stu_landmarks_2d=stu_seq.landmarks_2d,
            stu_timestamps_sec=stu_seq.timestamps_sec,
            stu_joint_angles=stu_seq.joint_angles,
            stu_valid_mask=stu_seq.valid_frame_mask,
            stu_landmark_confidence=stu_seq.landmark_confidence,
            stu_scaled_size=(stu_plan.scaled_width, stu_plan.scaled_height),
            ref_scaled_size=(ref_meta.sampling_plan.scaled_width, ref_meta.sampling_plan.scaled_height),
            comparison_report=comp_report,
            feedback_report=fb_report,
            config=RenderConfig(profile=render_profile, audio_mode=audio_mode),
            cancel_event=cancel_evt,
        )

        _update_job(
            _COMP_JOBS,
            job_id,
            status="completed",
            stage="completed",
            comparison_report=comp_report.model_dump(),
            feedback_report=fb_report.model_dump(),
            render_result=render_res.model_dump(),
            video_path=str(out_mp4),
            video_url=f"/api/v1/two-stage/jobs/{job_id}/video",
        )
        # Clean up student upload after successful completion & enforce render retention policy
        try:
            if stu_video.exists():
                stu_video.unlink()
            ComparisonVideoRenderer.cleanup_expired_outputs(_WORK_DIR / "renders", max_age_hours=24.0, max_files=50)
        except OSError:
            pass
    except RenderingCancelledError:
        _update_job(_COMP_JOBS, job_id, status="cancelled", stage="cancelled", error="Job cancelled by user.")
        try:
            if stu_video.exists():
                stu_video.unlink()
        except OSError:
            pass
    except Exception as exc:
        _update_job(_COMP_JOBS, job_id, status="failed", stage="failed", error=redact_sensitive(str(exc)))


@router.post("/reference/ingest")
async def start_reference_ingest(
    video: UploadFile = File(...),
    dancer_name: str = Form("Instructor"),
    genre: str = Form("kathak"),
    notes: str = Form(""),
):
    settings = get_settings()
    job_id = f"refjob_{uuid.uuid4().hex[:10]}"
    suffix = _safe_video_suffix(video.filename)
    tmp_dir = _WORK_DIR / "uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = _safe_dir(tmp_dir, f"{job_id}{suffix}")

    await stream_upload_with_limit(video, tmp_path, max_bytes=settings.max_upload_bytes)

    try:
        VideoPreprocessor(max_duration_sec=settings.max_video_duration_sec).probe_and_validate(tmp_path)
    except VideoValidationError as exc:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with _LOCK:
        _REF_JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "stage": "uploading",
            "completed_stages": ["uploading"],
            "error": None,
        }

    _EXECUTOR.submit(_run_reference_job, job_id, tmp_path, dancer_name, genre, notes)
    return {"job_id": job_id, "status": "queued", "stage": "uploading"}


@router.get("/reference/jobs/{job_id}")
def get_reference_job_status(job_id: str):
    sanitize_identifier(job_id, "job_id")
    with _LOCK:
        job = _REF_JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Reference job not found.")
        return {k: v for k, v in job.items() if k not in {"instructor_video_path", "ref_dir"}}


@router.post("/compare")
async def start_comparison_job(
    profile_id: str = Form(...),
    video: UploadFile = File(...),
    render_profile: str = Form("detailed_analysis"),
    audio_mode: str = Form("auto"),
):
    settings = get_settings()
    sanitize_identifier(profile_id, "profile_id")
    # Locate reference job or directory safely
    ref_dir = _safe_dir(_WORK_DIR, "references", profile_id)
    meta_file = _safe_dir(ref_dir, f"{profile_id}_metadata.json")
    if not meta_file.exists():
        raise HTTPException(status_code=404, detail=f"Reference profile '{profile_id}' not found.")

    inst_videos = list(ref_dir.glob("instructor.*"))
    if not inst_videos:
        raise HTTPException(status_code=404, detail="Original instructor video not found for rendering.")

    job_id = f"cmpjob_{uuid.uuid4().hex[:10]}"
    tmp_dir = _WORK_DIR / "uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    stu_path = _safe_dir(tmp_dir, f"{job_id}_student{_safe_video_suffix(video.filename)}")

    await stream_upload_with_limit(video, stu_path, max_bytes=settings.max_upload_bytes)

    try:
        VideoPreprocessor(max_duration_sec=settings.max_video_duration_sec).probe_and_validate(stu_path)
    except VideoValidationError as exc:
        stu_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    inputs = {
        "profile_id": profile_id,
        "ref_dir": str(ref_dir),
        "instructor_video_path": str(inst_videos[0]),
        "student_video_path": str(stu_path),
        "render_profile": render_profile,
        "audio_mode": audio_mode,
    }
    cancel_evt = threading.Event()
    with _LOCK:
        _CANCEL_EVENTS[job_id] = cancel_evt
        _JOB_INPUTS[job_id] = inputs
        _COMP_JOBS[job_id] = {
            "job_id": job_id,
            "profile_id": profile_id,
            "status": "queued",
            "stage": "uploading",
            "completed_stages": ["uploading"],
            "error": None,
        }

    _EXECUTOR.submit(_run_compare_job, job_id, inputs, cancel_evt)
    return {"job_id": job_id, "status": "queued", "stage": "uploading"}


@router.get("/jobs/{job_id}")
def get_comparison_job_status(job_id: str):
    sanitize_identifier(job_id, "job_id")
    with _LOCK:
        job = _COMP_JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Comparison job not found.")
        return {k: v for k, v in job.items() if k != "video_path"}


@router.post("/jobs/{job_id}/cancel")
def cancel_comparison_job(job_id: str):
    sanitize_identifier(job_id, "job_id")
    with _LOCK:
        if job_id not in _COMP_JOBS:
            raise HTTPException(status_code=404, detail="Comparison job not found.")
        evt = _CANCEL_EVENTS.get(job_id)
        if evt:
            evt.set()
        _COMP_JOBS[job_id]["status"] = "cancelled"
        _COMP_JOBS[job_id]["stage"] = "cancelled"
        return {"job_id": job_id, "status": "cancelled"}


@router.post("/jobs/{job_id}/retry")
def retry_comparison_job(job_id: str):
    sanitize_identifier(job_id, "job_id")
    with _LOCK:
        if job_id not in _COMP_JOBS or job_id not in _JOB_INPUTS:
            raise HTTPException(status_code=404, detail="Comparison job not found for retry.")
        inputs = _JOB_INPUTS[job_id]
        if not Path(inputs["student_video_path"]).exists():
            raise HTTPException(
                status_code=410,
                detail="Original student upload was removed after completion or cancellation; please upload again.",
            )
        cancel_evt = threading.Event()
        _CANCEL_EVENTS[job_id] = cancel_evt
        _COMP_JOBS[job_id].update({
            "status": "queued",
            "stage": "uploading",
            "completed_stages": ["uploading"],
            "error": None,
        })
    _EXECUTOR.submit(_run_compare_job, job_id, inputs, cancel_evt)
    return {"job_id": job_id, "status": "queued", "stage": "uploading"}


@router.get("/jobs/{job_id}/video")
def download_comparison_video(job_id: str):
    sanitize_identifier(job_id, "job_id")
    with _LOCK:
        job = _COMP_JOBS.get(job_id)
        if not job or not job.get("video_path"):
            raise HTTPException(status_code=404, detail="Rendered comparison video not found.")
        v_path = Path(job["video_path"])
    safe_v_path = _safe_dir(_WORK_DIR, "renders", v_path.name)
    if not safe_v_path.exists():
        raise HTTPException(status_code=404, detail="Video file no longer exists.")
    return FileResponse(path=str(safe_v_path), media_type="video/mp4", filename=f"aidance_comparison_{job_id}.mp4")
