"""
Distributed Celery Task Workers for AiDance (Wave 3).

Split into 3 isolated queues so CPU/GPU inference, FFmpeg video rendering, and LLM coaching
autoscale independently without starving one another:
- `gpu-inference`: Reference ingest & Stage 2 pose/DTW/biomechanical comparison.
- `cpu-render`:    FFmpeg/OpenCV synchronized comparison MP4 rendering.
- `llm-coach`:     Single-call batched OpenRouter coaching phrasing & summary.

All tasks operate exclusively on Object Storage keys (S3/R2/MinIO in prod, local vault in dev)
and persist progress + atomic state transitions in PostgreSQL/SQLite.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional

from celery import Celery
from celery.exceptions import SoftTimeLimitExceeded

from app.core.config import get_settings, redact_sensitive
from app.infra.database import MetadataStore
from app.infra.openrouter_client import get_enabled_openrouter_client
from app.infra.storage import build_object_storage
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
from app.pipeline.pose_sequence_extractor import PoseSequenceExtractor
from app.pipeline.reference_analyzer import ReferenceAnalyzer
from app.pipeline.reference_profile_builder import ReferenceProfileMetadata
from app.pipeline.video_preprocessor import VideoPreprocessor

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery(
    "aidance_tasks",
    broker=REDIS_URL,
    backend=REDIS_URL,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_track_started=True,
    task_routes={
        "aidance.ingest_reference": {"queue": "gpu-inference"},
        "aidance.analyze_and_render": {"queue": "gpu-inference"},
        "aidance.render_comparison_video": {"queue": "cpu-render"},
        "aidance.generate_coaching_feedback": {"queue": "llm-coach"},
    },
)


def _is_job_cancelled(db: MetadataStore, job_id: str) -> bool:
    row = db.get_job(job_id)
    return bool(row and int(row.get("cancel_requested", 0)) == 1)


@celery_app.task(
    name="aidance.ingest_reference",
    queue="gpu-inference",
    soft_time_limit=120,
    time_limit=150,
    autoretry_for=(ConnectionError, TimeoutError),
    retry_backoff=True,
    max_retries=2,
)
def ingest_reference_task(
    job_id: str,
    owner_id: str,
    profile_id: str,
    video_storage_key: str,
    dancer_name: str = "Instructor",
    genre: str = "western_freestyle",
    notes: str = "",
    filename_suffix: str = ".mp4",
) -> Dict[str, Any]:
    """Extracts 3D reference pose sequence & segments choreography from object storage."""
    db = MetadataStore()
    storage = build_object_storage()
    try:
        if _is_job_cancelled(db, job_id):
            db.atomic_cancel_job(job_id)
            return {"job_id": job_id, "status": "cancelled"}

        db.atomic_update_progress(job_id, stage="pose_extraction", pct=25)
        local_vid = storage.get_local_path(video_storage_key, expected_owner_id=owner_id)

        with tempfile.TemporaryDirectory() as tmpdir:
            analyzer = ReferenceAnalyzer(storage_dir=Path(tmpdir) / "ref_out")
            result = analyzer.analyze_and_build(
                video_path=local_vid,
                dancer_name=dancer_name,
                genre=genre,
                notes=notes,
                profile_id=profile_id,
            )
            inst_vid_key = storage.put_file(
                local_vid, owner_id, "reference_videos", f"{result.profile_id}{filename_suffix}"
            )
            npz_key = storage.put_file(
                result.binary_pose_path, owner_id, "reference_profiles", f"{result.profile_id}_pose.npz"
            )
            meta_dict = result.metadata.model_dump()
            meta_dict["source_video"]["file_path"] = inst_vid_key
            meta_dict["binary_pose_path"] = npz_key
            meta_key = storage.put_bytes(
                result.metadata.model_copy(update={"binary_pose_path": npz_key}).model_dump_json(indent=2).encode("utf-8"),
                owner_id,
                "reference_profiles",
                f"{result.profile_id}_metadata.json",
            )
            db.save_reference_profile(
                profile_id=result.profile_id,
                owner_id=owner_id,
                dancer_name=dancer_name,
                genre=genre,
                status=result.status,
                schema_version=result.metadata.schema_version,
                npz_storage_key=npz_key,
                meta_storage_key=meta_key,
                metadata_dict=meta_dict,
            )
            db.atomic_complete_job(job_id, result_storage_key=meta_key)
            return {"job_id": job_id, "profile_id": result.profile_id, "status": "completed"}
    except SoftTimeLimitExceeded:
        db.update_job(
            job_id,
            status="failed",
            stage="timeout",
            error_message="Reference ingestion exceeded worker time limit.",
        )
        raise
    except Exception as exc:
        safe_err = redact_sensitive(str(exc))
        db.update_job(job_id, status="failed", stage="error", error_message=safe_err)
        raise


@celery_app.task(
    name="aidance.generate_coaching_feedback",
    queue="llm-coach",
    soft_time_limit=30,
    time_limit=45,
)
def generate_coaching_feedback_task(
    comparison_report_dict: Dict[str, Any],
    song_name: Optional[str] = None,
    song_start_s: Optional[float] = None,
    song_end_s: Optional[float] = None,
    routine_key: Optional[str] = None,
    take_number: int = 1,
    previous_job_id: Optional[str] = None,
    previous_take_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Isolated LLM coaching task: makes 1 batched JSON OpenRouter call with deterministic fallback."""
    from app.pipeline.dance_comparison_engine import ComparisonReport

    settings = get_settings()
    comp_report = ComparisonReport.model_validate(comparison_report_dict)
    coach_client = get_enabled_openrouter_client(settings) if settings.openrouter_enabled else None
    fb_report = DanceFeedbackEngine(
        llm_batch_fn=coach_client.generate_batched_coaching if coach_client else None,
        llm_model_name=coach_client.model if coach_client else None,
    ).generate_feedback(
        comp_report,
        song_name=song_name,
        routine_key=routine_key,
        take_number=take_number,
        previous_job_id=previous_job_id,
        previous_take_summary=previous_take_summary,
    )
    return fb_report.model_dump()


@celery_app.task(
    name="aidance.render_comparison_video",
    queue="cpu-render",
    soft_time_limit=180,
    time_limit=210,
)
def render_comparison_video_task(
    job_id: str,
    owner_id: str,
    instructor_video_key: str,
    instructor_owner_id: str,
    student_video_key: str,
    ref_npz_key: str,
    report_key: str,
    render_profile: str = RenderProfile.DETAILED_ANALYSIS.value,
    audio_mode: str = AudioMode.AUTO.value,
) -> Dict[str, Any]:
    """Isolated CPU video rendering task fetching inputs from object storage and uploading MP4."""
    import numpy as np
    from app.pipeline.dance_comparison_engine import ComparisonReport
    from app.pipeline.dance_feedback_engine import DanceFeedbackReport

    db = MetadataStore()
    storage = build_object_storage()
    settings = get_settings()

    try:
        if _is_job_cancelled(db, job_id):
            db.atomic_cancel_job(job_id)
            return {"job_id": job_id, "status": "cancelled"}

        db.atomic_update_progress(job_id, stage="rendering", pct=85)
        inst_local = storage.get_local_path(instructor_video_key, expected_owner_id=instructor_owner_id)
        stu_local = storage.get_local_path(student_video_key, expected_owner_id=owner_id)
        ref_npz = storage.get_local_path(ref_npz_key, expected_owner_id=instructor_owner_id)
        payload = json.loads(storage.get_bytes(report_key, expected_owner_id=owner_id).decode("utf-8"))
        comp_report = ComparisonReport.model_validate(payload["comparison"])
        fb_report = DanceFeedbackReport.model_validate(payload["feedback"])

        ref_arrays: Dict[str, np.ndarray] = {}
        with np.load(str(ref_npz), allow_pickle=False) as data:
            for k in data.files:
                ref_arrays[k] = data[k]

        pre = VideoPreprocessor(max_duration_sec=settings.max_video_duration_sec)
        stu_probe = pre.probe_and_validate(stu_local)
        stu_plan = pre.compute_sampling_plan(stu_probe)
        stu_seq = PoseSequenceExtractor().extract_from_stream(
            pre.stream_normalized_frames(stu_local, stu_probe, stu_plan)
        )
        comp_engine = DanceComparisonEngine()
        ref_feats = comp_engine._build_alignment_features(
            ref_arrays["landmarks_3d"].astype(np.float32),
            ref_arrays["biomechanical_features"].astype(np.float32),
            ref_arrays["joint_angles"].astype(np.float32),
            ref_arrays["valid_frame_mask"].astype(bool),
        )
        stu_feats = comp_engine._build_alignment_features(
            stu_seq.landmarks_3d, stu_seq.biomechanical_features, stu_seq.joint_angles, stu_seq.valid_frame_mask
        )
        _, warp_path, _ = DTWAlignerEngine.align_joint_trajectories(ref_feats, stu_feats)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_mp4 = Path(tmpdir) / f"{job_id}_comparison.mp4"
            render_res = ComparisonVideoRenderer().render(
                instructor_video_path=inst_local,
                student_video_path=stu_local,
                output_path=out_mp4,
                warp_path=warp_path,
                ref_arrays=ref_arrays,
                stu_landmarks_2d=stu_seq.landmarks_2d,
                stu_timestamps_sec=stu_seq.timestamps_sec,
                stu_joint_angles=stu_seq.joint_angles,
                stu_valid_mask=stu_seq.valid_frame_mask,
                stu_landmark_confidence=stu_seq.landmark_confidence,
                stu_scaled_size=(stu_plan.scaled_width, stu_plan.scaled_height),
                ref_scaled_size=(stu_plan.scaled_width, stu_plan.scaled_height),
                comparison_report=comp_report,
                feedback_report=fb_report,
                config=RenderConfig(profile=RenderProfile(render_profile), audio_mode=AudioMode(audio_mode)),
            )
            video_key = storage.put_file(out_mp4, owner_id=owner_id, category="renders", filename=f"{job_id}_comparison.mp4")

        payload["render_result"] = render_res.model_dump()
        storage.put_bytes(json.dumps(payload).encode("utf-8"), owner_id=owner_id, category="reports", filename=f"{job_id}_report.json")
        db.atomic_complete_job(job_id, video_storage_key=video_key)
        return {"job_id": job_id, "status": "completed", "video_storage_key": video_key}
    except RenderingCancelledError:
        db.atomic_cancel_job(job_id)
        return {"job_id": job_id, "status": "cancelled"}
    except SoftTimeLimitExceeded:
        db.update_job(
            job_id,
            status="failed",
            stage="timeout",
            error_message="Video rendering exceeded worker time limit.",
        )
        raise
    except Exception as exc:
        safe_err = redact_sensitive(str(exc))
        db.update_job(job_id, status="failed", stage="error", error_message=safe_err)
        raise


@celery_app.task(
    name="aidance.analyze_and_render",
    queue="gpu-inference",
    soft_time_limit=180,
    time_limit=210,
    autoretry_for=(ConnectionError, TimeoutError),
    retry_backoff=True,
    max_retries=2,
)
def analyze_and_render_task(
    job_id: str,
    owner_id: str,
    profile_id: str,
    student_video_storage_key: str,
    render_video: bool = True,
    render_profile: str = RenderProfile.DETAILED_ANALYSIS.value,
    audio_mode: str = AudioMode.AUTO.value,
    song_name: Optional[str] = None,
    song_start_s: Optional[float] = None,
    song_end_s: Optional[float] = None,
    routine_key: Optional[str] = None,
    take_number: int = 1,
    previous_job_id: Optional[str] = None,
    render_mode: str = "side_by_side",
) -> Dict[str, Any]:
    """Full Stage 2 + batched LLM coaching + Stage 3 video rendering Celery task."""
    import numpy as np

    db = MetadataStore()
    storage = build_object_storage()
    settings = get_settings()

    try:
        if _is_job_cancelled(db, job_id):
            db.atomic_cancel_job(job_id)
            return {"job_id": job_id, "status": "cancelled"}

        db.atomic_update_progress(job_id, stage="loading_reference", pct=15)
        ref_row = db.get_reference_profile(profile_id)
        if not ref_row:
            raise ValueError("Reference profile not found.")
        ref_meta = ReferenceProfileMetadata.model_validate_json(ref_row["metadata_json"])
        ref_npz_path = storage.get_local_path(ref_row["npz_storage_key"], expected_owner_id=ref_row["owner_id"])
        stu_local_path = storage.get_local_path(student_video_storage_key, expected_owner_id=owner_id)

        ref_arrays: Dict[str, np.ndarray] = {}
        with np.load(str(ref_npz_path), allow_pickle=False) as data:
            for k in data.files:
                ref_arrays[k] = data[k]

        db.atomic_update_progress(job_id, stage="pose_extraction", pct=35)
        pre = VideoPreprocessor(max_duration_sec=settings.max_video_duration_sec)
        stu_probe = pre.probe_and_validate(stu_local_path)
        stu_plan = pre.compute_sampling_plan(stu_probe)
        with tempfile.TemporaryDirectory() as tmpdir_audio:
            from app.pipeline.beat_tracker import (
                build_synthetic_beat_grid,
                extract_beats_with_confidence,
            )

            wav_p = Path(tmpdir_audio) / "stu_audio.wav"
            extracted_wav = pre.extract_audio_wav(stu_local_path, stu_probe, wav_p)
            beat_info = extract_beats_with_confidence(str(extracted_wav) if extracted_wav else None)
            if (
                beat_info["needs_song_timestamp"]
                and song_start_s is not None
                and song_end_s is not None
                and float(song_end_s) > float(song_start_s)
            ):
                stu_beats = build_synthetic_beat_grid(float(song_start_s), float(song_end_s))
            else:
                stu_beats = beat_info["beats"]
            stu_seq = PoseSequenceExtractor().extract_from_stream(
                pre.stream_normalized_frames(stu_local_path, stu_probe, stu_plan)
            )

        db.atomic_update_progress(job_id, stage="dtw_alignment", pct=52)
        comp_engine = DanceComparisonEngine()
        ref_feats = comp_engine._build_alignment_features(
            ref_arrays["landmarks_3d"].astype(np.float32),
            ref_arrays["biomechanical_features"].astype(np.float32),
            ref_arrays["joint_angles"].astype(np.float32),
            ref_arrays["valid_frame_mask"].astype(bool),
        )
        stu_feats = comp_engine._build_alignment_features(
            stu_seq.landmarks_3d, stu_seq.biomechanical_features, stu_seq.joint_angles, stu_seq.valid_frame_mask
        )
        dtw_dist, warp_path, _ = DTWAlignerEngine.align_joint_trajectories(ref_feats, stu_feats)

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

        db.atomic_update_progress(job_id, stage="coaching", pct=68)
        prev_summary: Optional[Dict[str, Any]] = None
        if previous_job_id:
            prev_row = db.get_job(previous_job_id)
            if prev_row and prev_row.get("owner_id") == owner_id and prev_row.get("result_storage_key"):
                try:
                    raw_prev = storage.get_bytes(prev_row["result_storage_key"], expected_owner_id=owner_id)
                    prev_fb = (json.loads(raw_prev.decode("utf-8")) or {}).get("feedback") or {}
                    prev_summary = {
                        "job_id": previous_job_id,
                        "take_number": int(prev_row.get("take_number") or 1),
                        "overall_score": prev_fb.get("overall_score"),
                        "top_corrections": (prev_fb.get("immediate_corrections") or [])[:4],
                    }
                except Exception:
                    prev_summary = None

        coach_client = get_enabled_openrouter_client(settings) if settings.openrouter_enabled else None
        fb_report = DanceFeedbackEngine(
            llm_batch_fn=coach_client.generate_batched_coaching if coach_client else None,
            llm_model_name=coach_client.model if coach_client else None,
        ).generate_feedback(
            comp_report,
            song_name=song_name,
            routine_key=routine_key,
            take_number=take_number,
            previous_job_id=previous_job_id,
            previous_take_summary=prev_summary,
        )

        # Honest Qwen keyframe previews on top 4-6 Red/Orange frames (defaults to FREE ZeroGPU HF Spaces)
        qwen_mode = (os.getenv("QWEN_PROVIDER_MODE") or "free_spaces").strip().lower()
        qwen_enabled = not os.getenv("PYTEST_CURRENT_TEST") and (
            qwen_mode == "free_spaces" or bool(os.getenv("HF_TOKEN"))
        )
        if qwen_enabled:
            from app.pipeline.qwen_pose_corrector import generate_honest_keyframe_fix
            import cv2

            worst = [c for c in fb_report.immediate_corrections if c.angular_deviation >= 15.0][:3]
            extracted_qwen: list[tuple[int, Any, Any]] = []
            if worst:
                cap = cv2.VideoCapture(str(stu_local_path))
                try:
                    for idx_q, item in enumerate(worst):
                        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(item.timestamp) * 1000.0))
                        ok_f, frame_bgr = cap.read()
                        if not ok_f or frame_bgr is None:
                            item.qwen_preview_status = "unavailable"
                            continue
                        extracted_qwen.append((idx_q, item, frame_bgr.copy()))
                finally:
                    cap.release()

            if extracted_qwen:
                q_deadline = time.monotonic() + 25.0
                with ThreadPoolExecutor(max_workers=3, thread_name_prefix="celery-qwen") as q_pool:
                    futs = [
                        (
                            idx_q,
                            item,
                            q_pool.submit(
                                generate_honest_keyframe_fix,
                                student_frame_bgr=frame_bgr,
                                joint_name=item.joint_name,
                                student_angle=item.student_angle,
                                target_angle=item.reference_angle,
                                deviation_deg=item.angular_deviation,
                            ),
                        )
                        for idx_q, item, frame_bgr in extracted_qwen
                    ]
                    for idx_q, item, fut in futs:
                        rem = max(0.5, q_deadline - time.monotonic())
                        try:
                            q_res = fut.result(timeout=rem)
                        except Exception:
                            item.qwen_preview_status = "unavailable"
                            continue
                        item.qwen_preview_status = q_res["qwen_preview_status"]
                        item.qwen_verified_delta_deg = q_res.get("verified_delta_deg")
                        if q_res.get("original_png_bytes"):
                            item.qwen_original_url = storage.put_bytes(
                                q_res["original_png_bytes"],
                                owner_id=owner_id,
                                category="reports",
                                filename=f"{job_id}_qwen_{idx_q}_orig.png",
                            )
                        if q_res.get("corrected_png_bytes"):
                            item.qwen_preview_url = storage.put_bytes(
                                q_res["corrected_png_bytes"],
                                owner_id=owner_id,
                                category="reports",
                                filename=f"{job_id}_qwen_{idx_q}_fixed.png",
                            )
        else:
            for item in fb_report.immediate_corrections:
                if item.angular_deviation >= 15.0:
                    item.qwen_preview_status = "unavailable"

        db.update_job(
            job_id,
            resolved_from_last_take_json=json.dumps(fb_report.resolved_from_last_take),
            persistent_focus_areas_json=json.dumps(fb_report.persistent_focus_areas),
        )

        result_payload: Dict[str, Any] = {
            "comparison": comp_report.model_dump(),
            "feedback": fb_report.model_dump(),
        }
        res_key = storage.put_bytes(
            json.dumps(result_payload).encode("utf-8"),
            owner_id=owner_id,
            category="reports",
            filename=f"{job_id}_report.json",
        )
        db.atomic_update_progress(job_id, stage="report_saved", pct=75, result_storage_key=res_key)

        if _is_job_cancelled(db, job_id):
            db.atomic_cancel_job(job_id)
            return {"job_id": job_id, "status": "cancelled"}

        video_key: Optional[str] = None
        overlap_video_key: Optional[str] = None
        if render_video and ref_meta.source_video.file_path.startswith(f"users/{ref_row['owner_id']}/"):
            db.atomic_update_progress(job_id, stage="rendering", pct=85)
            inst_local = storage.get_local_path(
                ref_meta.source_video.file_path, expected_owner_id=ref_row["owner_id"]
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                def _run_render(profile: RenderProfile, out_name: str):
                    renderer = ComparisonVideoRenderer()
                    out_p = Path(tmpdir) / out_name
                    res = renderer.render(
                        instructor_video_path=inst_local,
                        student_video_path=stu_local_path,
                        output_path=out_p,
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
                        config=RenderConfig(
                            profile=profile,
                            audio_mode=AudioMode(audio_mode),
                            render_mode=render_mode,
                            song_name=song_name,
                        ),
                    )
                    return out_p, res

                want_sbs = render_mode in ("side_by_side", "both")
                want_ov = render_mode in ("overlap", "both")
                with ThreadPoolExecutor(max_workers=2, thread_name_prefix="celery-render") as r_pool:
                    fut_sbs = (
                        r_pool.submit(_run_render, RenderProfile(render_profile), f"{job_id}_comparison.mp4")
                        if want_sbs
                        else None
                    )
                    fut_ov = (
                        r_pool.submit(_run_render, RenderProfile.OVERLAP, f"{job_id}_overlap.mp4")
                        if want_ov
                        else None
                    )
                    if fut_sbs is not None:
                        tmp_mp4, render_res = fut_sbs.result()
                        video_key = storage.put_file(
                            tmp_mp4, owner_id=owner_id, category="renders", filename=f"{job_id}_comparison.mp4"
                        )
                        result_payload["render_result"] = render_res.model_dump()
                    if fut_ov is not None:
                        tmp_ov, ov_res = fut_ov.result()
                        overlap_video_key = storage.put_file(
                            tmp_ov, owner_id=owner_id, category="renders", filename=f"{job_id}_overlap.mp4"
                        )
                        if video_key is None:
                            video_key = overlap_video_key
                        result_payload["overlap_render_result"] = ov_res.model_dump()

                storage.put_bytes(
                    json.dumps(result_payload).encode("utf-8"),
                    owner_id=owner_id,
                    category="reports",
                    filename=f"{job_id}_report.json",
                )

        db.atomic_complete_job(
            job_id,
            video_storage_key=video_key,
            overlap_video_storage_key=overlap_video_key,
            result_storage_key=res_key,
        )
        return {
            "job_id": job_id,
            "status": "completed",
            "report_storage_key": res_key,
            "video_storage_key": video_key,
            "overlap_video_storage_key": overlap_video_key,
        }
    except RenderingCancelledError:
        db.atomic_cancel_job(job_id)
        return {"job_id": job_id, "status": "cancelled"}
    except SoftTimeLimitExceeded:
        db.update_job(
            job_id,
            status="failed",
            stage="timeout",
            error_message="Analysis and rendering exceeded worker time limit.",
        )
        raise
    except Exception as exc:
        safe_err = redact_sensitive(str(exc))
        db.update_job(job_id, status="failed", stage="error", error_message=safe_err)
        raise
