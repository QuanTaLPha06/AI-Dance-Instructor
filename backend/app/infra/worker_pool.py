"""
Bounded Worker Pool, Redis Rate Limiter, Idempotency & Job Lifecycle Manager.

Separates AI Inference workers from Video Rendering workers with bounded concurrency,
job timeouts, cooperative cancellation, retry support, and guaranteed temp cleanup.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import HTTPException, status

from app.core.config import get_settings, redact_sensitive
from app.infra.audit_logger import log_audit_event, track_resource_usage
from app.infra.database import MetadataStore
from app.infra.openrouter_client import OpenRouterCoachClient, get_enabled_openrouter_client
from app.infra.storage import PrivateObjectStorage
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
from app.pipeline.reference_profile_builder import ReferenceProfileMetadata
from app.pipeline.video_preprocessor import VideoPreprocessor


class RateLimiter:
    """
    Sliding-window rate limiter backed by Redis (when REDIS_URL is configured)
    with a thread-safe in-memory fallback for local dev/testing.
    """

    def __init__(self, redis_url: Optional[str] = None):
        self._redis = None
        if redis_url:
            try:
                import redis
                client = redis.from_url(redis_url, decode_responses=True, socket_timeout=1.5)
                client.ping()
                self._redis = client
            except Exception:
                self._redis = None
        self._lock = threading.Lock()
        self._buckets: Dict[str, list[float]] = {}

    def check_limit(self, key: str, limit: int, window_sec: int = 60) -> None:
        now = time.time()
        if self._redis is not None:
            r_key = f"aidance:rl:{key}:{int(now // window_sec)}"
            count = self._redis.incr(r_key)
            if count == 1:
                self._redis.expire(r_key, window_sec + 5)
            if count > limit:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Please retry later.",
                )
            return

        with self._lock:
            entries = [t for t in self._buckets.get(key, []) if (now - t) < window_sec]
            if len(entries) >= limit:
                self._buckets[key] = entries
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Please retry later.",
                )
            entries.append(now)
            self._buckets[key] = entries


class HardenedPipelineCoordinator:
    """
    Coordinates Stage 1/2/3 execution across bounded Inference and Rendering worker pools.
    """

    def __init__(
        self,
        db: Optional[MetadataStore] = None,
        storage: Optional[PrivateObjectStorage] = None,
        rate_limiter: Optional[RateLimiter] = None,
    ):
        settings = get_settings()
        self.settings = settings
        self.db = db or MetadataStore()
        self.storage = storage or PrivateObjectStorage()
        self.rate_limiter = rate_limiter or RateLimiter(settings.redis_url)

        self.inference_pool = ThreadPoolExecutor(
            max_workers=settings.max_inference_workers,
            thread_name_prefix="aidance-infer",
        )
        self.render_pool = ThreadPoolExecutor(
            max_workers=settings.max_render_workers,
            thread_name_prefix="aidance-render",
        )
        self._cancel_events: Dict[str, threading.Event] = {}
        self._job_payloads: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def submit_comparison_job(
        self,
        owner_id: str,
        profile_id: str,
        student_video_storage_key: str,
        render_video: bool = True,
        render_profile: RenderProfile = RenderProfile.DETAILED_ANALYSIS,
        audio_mode: AudioMode = AudioMode.AUTO,
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        if idempotency_key:
            existing = self.db.find_job_by_idempotency_key(owner_id, idempotency_key)
            if existing:
                return existing

        job_id = f"job_{uuid.uuid4().hex[:12]}"
        job_row = self.db.create_job(
            job_id=job_id,
            owner_id=owner_id,
            profile_id=profile_id,
            job_type="compare_and_render" if render_video else "compare_only",
            idempotency_key=idempotency_key,
        )

        cancel_evt = threading.Event()
        payload = {
            "owner_id": owner_id,
            "profile_id": profile_id,
            "student_video_storage_key": student_video_storage_key,
            "render_video": render_video,
            "render_profile": render_profile,
            "audio_mode": audio_mode,
        }
        with self._lock:
            self._cancel_events[job_id] = cancel_evt
            self._job_payloads[job_id] = payload

        self.inference_pool.submit(self._execute_with_timeout, job_id, payload, cancel_evt)
        log_audit_event("job_submitted", owner_id, "analysis_job", job_id, "queued", {"profile_id": profile_id})
        return job_row

    def cancel_job(self, job_id: str, owner_id: str) -> Dict[str, Any]:
        with self._lock:
            evt = self._cancel_events.get(job_id)
            if evt is not None:
                evt.set()
        self.db.update_job(job_id, cancel_requested=1, status="cancelled", stage="cancelled")
        log_audit_event("job_cancelled", owner_id, "analysis_job", job_id, "cancelled")
        return self.db.get_job(job_id) or {}

    def retry_job(self, job_id: str, owner_id: str) -> Dict[str, Any]:
        job = self.db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        if int(job["retry_count"]) >= int(job["max_retries"]):
            raise HTTPException(status_code=409, detail="Maximum retry attempts exceeded.")

        with self._lock:
            payload = self._job_payloads.get(job_id)
            if not payload:
                raise HTTPException(status_code=409, detail="Job payload no longer available for retry.")
            cancel_evt = threading.Event()
            self._cancel_events[job_id] = cancel_evt

        self.db.update_job(
            job_id,
            status="queued",
            stage="retrying",
            pct=0,
            cancel_requested=0,
            error_message=None,
            retry_count=int(job["retry_count"]) + 1,
        )
        self.inference_pool.submit(self._execute_with_timeout, job_id, payload, cancel_evt)
        log_audit_event("job_retried", owner_id, "analysis_job", job_id, "queued")
        return self.db.get_job(job_id) or {}

    def _execute_with_timeout(
        self,
        job_id: str,
        payload: Dict[str, Any],
        cancel_evt: threading.Event,
    ) -> None:
        owner_id = payload["owner_id"]
        try:
            with track_resource_usage() as metrics:
                self._run_inference_and_render(job_id, payload, cancel_evt)
            self.db.update_job(job_id, metrics_json=json.dumps(metrics))
        except RenderingCancelledError:
            self.db.update_job(job_id, status="cancelled", stage="cancelled")
        except FuturesTimeoutError:
            cancel_evt.set()
            self.db.update_job(job_id, status="failed", stage="timeout", error_message="Job exceeded timeout limit.")
            log_audit_event("job_timeout", owner_id, "analysis_job", job_id, "failed")
        except Exception as exc:
            safe_err = redact_sensitive(str(exc))
            self.db.update_job(job_id, status="failed", stage="error", error_message=safe_err)
            log_audit_event("job_failed", owner_id, "analysis_job", job_id, "failed", {"error": safe_err})

    def _run_inference_and_render(
        self,
        job_id: str,
        payload: Dict[str, Any],
        cancel_evt: threading.Event,
    ) -> None:
        owner_id = payload["owner_id"]
        profile_id = payload["profile_id"]
        stu_key = payload["student_video_storage_key"]

        if cancel_evt.is_set():
            raise RenderingCancelledError()

        self.db.update_job(job_id, status="processing", stage="loading_reference", pct=15)
        ref_row = self.db.get_reference_profile(profile_id)
        if not ref_row:
            raise ValueError("Reference profile not found.")

        ref_meta = ReferenceProfileMetadata.model_validate_json(ref_row["metadata_json"])
        ref_npz_path = self.storage.get_local_path(ref_row["npz_storage_key"], expected_owner_id=ref_row["owner_id"])
        stu_local_path = self.storage.get_local_path(stu_key, expected_owner_id=owner_id)

        import numpy as np
        ref_arrays: Dict[str, np.ndarray] = {}
        with np.load(str(ref_npz_path), allow_pickle=False) as data:
            for k in data.files:
                ref_arrays[k] = data[k]

        if cancel_evt.is_set():
            raise RenderingCancelledError()

        # Stage 2: Single-pass Student Pose Extraction + Comparison + Feedback (avoids duplicate decoding)
        self.db.update_job(job_id, stage="ai_pose_comparison", pct=45)
        pre = VideoPreprocessor(max_duration_sec=self.settings.max_video_duration_sec)
        stu_probe = pre.probe_and_validate(stu_local_path)
        stu_plan = pre.compute_sampling_plan(stu_probe)
        with tempfile.TemporaryDirectory() as tmpdir_audio:
            from app.pipeline.beat_tracker import extract_musical_beats
            wav_p = Path(tmpdir_audio) / "stu_audio.wav"
            extracted_wav = pre.extract_audio_wav(stu_local_path, stu_probe, wav_p)
            stu_beats = extract_musical_beats(extracted_wav) if extracted_wav else np.array([], dtype=np.float32)
            stu_seq = PoseSequenceExtractor().extract_from_stream(
                pre.stream_normalized_frames(stu_local_path, stu_probe, stu_plan)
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
        coach_client: Optional[OpenRouterCoachClient] = None
        if self.settings.openrouter_enabled and not os.getenv("PYTEST_CURRENT_TEST"):
            coach_client = get_enabled_openrouter_client(self.settings)
        fb_report = DanceFeedbackEngine(
            llm_phrasing_fn=coach_client.build_phrasing_fn() if coach_client else None,
            llm_summary_fn=coach_client.generate_session_summary if coach_client else None,
            llm_model_name=coach_client.model if coach_client else None,
        ).generate_feedback(comp_report)

        result_payload = {
            "comparison": comp_report.model_dump(),
            "feedback": fb_report.model_dump(),
        }
        res_key = self.storage.put_bytes(
            json.dumps(result_payload).encode("utf-8"),
            owner_id=owner_id,
            category="reports",
            filename=f"{job_id}_report.json",
        )
        self.db.update_job(job_id, result_storage_key=res_key, pct=70)

        if cancel_evt.is_set():
            raise RenderingCancelledError()

        # Stage 3: Separated Video Rendering Worker (reuses already-extracted stu_seq and warp_path)
        video_key: Optional[str] = None
        if payload.get("render_video") and ref_row.get("meta_storage_key"):
            inst_video_key = ref_meta.source_video.file_path
            if inst_video_key.startswith(f"users/{ref_row['owner_id']}/"):
                inst_local = self.storage.get_local_path(inst_video_key, expected_owner_id=ref_row["owner_id"])
                self.db.update_job(job_id, stage="video_rendering", pct=85)

                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_mp4 = Path(tmpdir) / f"{job_id}_comparison.mp4"
                    renderer = ComparisonVideoRenderer()
                    fut = self.render_pool.submit(
                        renderer.render,
                        instructor_video_path=inst_local,
                        student_video_path=stu_local_path,
                        output_path=tmp_mp4,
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
                            profile=payload["render_profile"],
                            audio_mode=payload["audio_mode"],
                        ),
                        cancel_event=cancel_evt,
                    )
                    fut.result(timeout=self.settings.job_timeout_sec)
                    video_key = self.storage.put_file(
                        tmp_mp4, owner_id=owner_id, category="renders", filename=f"{job_id}_comparison.mp4"
                    )

        self.db.update_job(
            job_id,
            status="completed",
            stage="finalized",
            pct=100,
            video_storage_key=video_key,
        )
        log_audit_event("job_completed", owner_id, "analysis_job", job_id, "completed")
