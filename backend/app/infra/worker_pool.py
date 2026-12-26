"""
Bounded Worker Pool, Redis Rate Limiter, Atomic Job Lifecycle & Crash-Safe Retry Manager.

Key improvements:
- Zero in-memory `_job_payloads` dict: input payloads persisted in PostgreSQL/SQLite so retries
  survive API restarts and work across multiple stateless replicas.
- Atomic SQL state machine transitions prevent cancel-vs-complete race conditions.
- Redis cancellation flags + Pub/Sub progress events backing SSE streams.
- Explicit timeouts enforced on BOTH Stage 2 inference and Stage 3 video rendering.
- Supports both LocalObjectStorage and S3ObjectStorage transparently.
"""

from __future__ import annotations

import json
import os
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
from app.infra.storage import LocalObjectStorage, S3ObjectStorage, build_object_storage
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


class RateLimiter:
    """
    Sliding-window rate limiter backed by Redis (when REDIS_URL is configured)
    with a bounded thread-safe in-memory fallback for local dev/testing.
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
        self._last_gc = time.time()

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
            if (now - self._last_gc) > 300:
                stale_keys = [
                    k for k, vals in self._buckets.items() if not vals or (now - vals[-1]) > window_sec * 2
                ]
                for k in stale_keys:
                    self._buckets.pop(k, None)
                self._last_gc = now

            entries = [t for t in self._buckets.get(key, []) if (now - t) < window_sec]
            if len(entries) >= limit:
                self._buckets[key] = entries
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Please retry later.",
                )
            entries.append(now)
            self._buckets[key] = entries


class JobEventBus:
    """Publishes job progress updates to Redis Pub/Sub when available (backs SSE)."""

    def __init__(self, redis_url: Optional[str] = None):
        self.redis_url = redis_url
        self._redis = None
        if redis_url:
            try:
                import redis

                client = redis.from_url(redis_url, decode_responses=True, socket_timeout=1.5)
                client.ping()
                self._redis = client
            except Exception:
                self._redis = None

    @property
    def has_redis(self) -> bool:
        return self._redis is not None

    def channel(self, job_id: str) -> str:
        return f"aidance:job_events:{job_id}"

    def publish(self, job_id: str, event: Dict[str, Any]) -> None:
        if self._redis is not None:
            try:
                self._redis.publish(self.channel(job_id), json.dumps(event))
            except Exception:
                pass

    def set_cancel_flag(self, job_id: str, ttl_sec: int = 3600) -> None:
        if self._redis is not None:
            try:
                self._redis.setex(f"aidance:cancel:{job_id}", ttl_sec, "1")
            except Exception:
                pass

    def clear_cancel_flag(self, job_id: str) -> None:
        if self._redis is not None:
            try:
                self._redis.delete(f"aidance:cancel:{job_id}")
            except Exception:
                pass

    def is_cancelled(self, job_id: str) -> bool:
        if self._redis is not None:
            try:
                return bool(self._redis.get(f"aidance:cancel:{job_id}"))
            except Exception:
                pass
        return False


class _DbCancelEvent:
    """Cooperative cancellation event checking local signal, Redis flag, and DB row."""

    def __init__(self, job_id: str, db: MetadataStore, event_bus: JobEventBus, local_evt: threading.Event):
        self.job_id = job_id
        self.db = db
        self.event_bus = event_bus
        self.local_evt = local_evt
        self._last_check = 0.0
        self._cached = False

    def set(self) -> None:
        self.local_evt.set()
        self.event_bus.set_cancel_flag(self.job_id)

    def is_set(self) -> bool:
        if self.local_evt.is_set() or self._cached:
            return True
        now = time.monotonic()
        if (now - self._last_check) < 0.5:
            return False
        self._last_check = now
        if self.event_bus.is_cancelled(self.job_id):
            self._cached = True
            return True
        row = self.db.get_job(self.job_id)
        if row and int(row.get("cancel_requested", 0)) == 1:
            self._cached = True
            return True
        return False


class HardenedPipelineCoordinator:
    """
    Coordinates Stage 1/2/3 execution across bounded Inference and Rendering worker pools
    with persisted job payloads and atomic SQL state transitions.
    """

    def __init__(
        self,
        db: Optional[MetadataStore] = None,
        storage: Optional[LocalObjectStorage | S3ObjectStorage] = None,
        rate_limiter: Optional[RateLimiter] = None,
    ):
        settings = get_settings()
        self.settings = settings
        self.db = db or MetadataStore()
        self.storage = storage or build_object_storage()
        self.rate_limiter = rate_limiter or RateLimiter(settings.redis_url)
        self.event_bus = JobEventBus(settings.redis_url)

        self.inference_pool = ThreadPoolExecutor(
            max_workers=settings.max_inference_workers,
            thread_name_prefix="aidance-infer",
        )
        self.stage2_pool = ThreadPoolExecutor(
            max_workers=settings.max_inference_workers,
            thread_name_prefix="aidance-stage2",
        )
        self.render_pool = ThreadPoolExecutor(
            max_workers=settings.max_render_workers,
            thread_name_prefix="aidance-render",
        )
        self._cancel_signals: Dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def _emit_progress(
        self,
        job_id: str,
        stage: str,
        pct: int,
        status_str: str = "processing",
        result_storage_key: Optional[str] = None,
    ) -> bool:
        ok = self.db.atomic_update_progress(
            job_id,
            stage=stage,
            pct=pct,
            status=status_str,
            result_storage_key=result_storage_key,
        )
        if ok:
            self.event_bus.publish(
                job_id,
                {"job_id": job_id, "status": status_str, "stage": stage, "pct": pct},
            )
        return ok

    def submit_reference_job(
        self,
        owner_id: str,
        video_storage_key: str,
        dancer_name: str = "Instructor",
        genre: str = "kathak",
        notes: str = "",
        filename_suffix: str = ".mp4",
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        if idempotency_key:
            existing = self.db.find_job_by_idempotency_key(owner_id, idempotency_key)
            if existing:
                return existing

        job_id = f"refjob_{uuid.uuid4().hex[:12]}"
        profile_id = f"ref_{uuid.uuid4().hex[:10]}"
        payload = {
            "owner_id": owner_id,
            "profile_id": profile_id,
            "video_storage_key": video_storage_key,
            "dancer_name": dancer_name,
            "genre": genre,
            "notes": notes,
            "filename_suffix": filename_suffix,
        }
        job_row = self.db.create_job(
            job_id=job_id,
            owner_id=owner_id,
            profile_id=profile_id,
            job_type="reference_ingest",
            idempotency_key=idempotency_key,
            input_payload=payload,
        )
        self.event_bus.publish(job_id, {"job_id": job_id, "status": "queued", "stage": "queued", "pct": 0})
        local_evt = threading.Event()
        with self._lock:
            self._cancel_signals[job_id] = local_evt
        self.inference_pool.submit(self._execute_reference_with_timeout, job_id, payload, local_evt)
        log_audit_event("reference_job_submitted", owner_id, "reference_job", job_id, "queued")
        return job_row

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
        rp_val = render_profile.value if isinstance(render_profile, RenderProfile) else str(render_profile)
        am_val = audio_mode.value if isinstance(audio_mode, AudioMode) else str(audio_mode)
        payload = {
            "owner_id": owner_id,
            "profile_id": profile_id,
            "student_video_storage_key": student_video_storage_key,
            "render_video": bool(render_video),
            "render_profile": rp_val,
            "audio_mode": am_val,
        }
        job_row = self.db.create_job(
            job_id=job_id,
            owner_id=owner_id,
            profile_id=profile_id,
            job_type="compare_and_render" if render_video else "compare_only",
            idempotency_key=idempotency_key,
            input_payload=payload,
        )
        self.event_bus.publish(job_id, {"job_id": job_id, "status": "queued", "stage": "queued", "pct": 0})
        local_evt = threading.Event()
        with self._lock:
            self._cancel_signals[job_id] = local_evt

        self.inference_pool.submit(self._execute_with_timeout, job_id, payload, local_evt)
        log_audit_event("job_submitted", owner_id, "analysis_job", job_id, "queued", {"profile_id": profile_id})
        return job_row

    def cancel_job(self, job_id: str, owner_id: str) -> Dict[str, Any]:
        self.event_bus.set_cancel_flag(job_id)
        with self._lock:
            evt = self._cancel_signals.get(job_id)
            if evt is not None:
                evt.set()
        updated = self.db.atomic_cancel_job(job_id) or {}
        if updated.get("status") == "cancelled":
            self.event_bus.publish(job_id, {"job_id": job_id, "status": "cancelled", "stage": "cancelled", "pct": updated.get("pct", 0)})
            log_audit_event("job_cancelled", owner_id, "analysis_job", job_id, "cancelled")
        return updated

    def retry_job(self, job_id: str, owner_id: str) -> Dict[str, Any]:
        job = self.db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        if int(job["retry_count"]) >= int(job["max_retries"]):
            raise HTTPException(status_code=409, detail="Maximum retry attempts exceeded.")

        raw_payload = job.get("input_payload_json")
        if not raw_payload:
            raise HTTPException(status_code=409, detail="Job payload no longer available for retry.")
        payload = json.loads(raw_payload)

        updated = self.db.atomic_retry_job(job_id)
        if not updated:
            raise HTTPException(
                status_code=409,
                detail="Job cannot be retried in its current state or retry limit reached.",
            )

        self.event_bus.clear_cancel_flag(job_id)
        local_evt = threading.Event()
        with self._lock:
            self._cancel_signals[job_id] = local_evt

        if job.get("job_type") == "reference_ingest":
            self.inference_pool.submit(self._execute_reference_with_timeout, job_id, payload, local_evt)
        else:
            self.inference_pool.submit(self._execute_with_timeout, job_id, payload, local_evt)
        log_audit_event("job_retried", owner_id, "analysis_job", job_id, "queued")
        return updated

    def _cleanup_signal(self, job_id: str) -> None:
        with self._lock:
            self._cancel_signals.pop(job_id, None)

    def _execute_reference_with_timeout(
        self, job_id: str, payload: Dict[str, Any], local_evt: threading.Event
    ) -> None:
        owner_id = payload["owner_id"]
        cancel_evt = _DbCancelEvent(job_id, self.db, self.event_bus, local_evt)
        try:
            with track_resource_usage() as metrics:
                fut = self.stage2_pool.submit(self._run_reference_ingest, job_id, payload, cancel_evt)
                fut.result(timeout=self.settings.job_timeout_sec)
            self.db.atomic_complete_job(job_id, metrics_json=json.dumps(metrics))
            self.event_bus.publish(job_id, {"job_id": job_id, "status": "completed", "stage": "finalized", "pct": 100})
        except RenderingCancelledError:
            self.db.atomic_cancel_job(job_id)
            self.event_bus.publish(job_id, {"job_id": job_id, "status": "cancelled", "stage": "cancelled", "pct": 0})
        except FuturesTimeoutError:
            cancel_evt.set()
            self.db.update_job(job_id, status="failed", stage="timeout", error_message="Reference ingest exceeded timeout limit.")
            self.event_bus.publish(job_id, {"job_id": job_id, "status": "failed", "stage": "timeout", "pct": 0})
            log_audit_event("reference_job_timeout", owner_id, "reference_job", job_id, "failed")
        except Exception as exc:
            safe_err = redact_sensitive(str(exc))
            self.db.update_job(job_id, status="failed", stage="error", error_message=safe_err)
            self.event_bus.publish(job_id, {"job_id": job_id, "status": "failed", "stage": "error", "pct": 0, "error": safe_err})
            log_audit_event("reference_job_failed", owner_id, "reference_job", job_id, "failed", {"error": safe_err})
        finally:
            self._cleanup_signal(job_id)

    def _run_reference_ingest(self, job_id: str, payload: Dict[str, Any], cancel_evt: _DbCancelEvent) -> None:
        owner_id = payload["owner_id"]
        profile_id = payload["profile_id"]
        video_key = payload["video_storage_key"]
        dancer_name = payload.get("dancer_name", "Instructor")
        genre = payload.get("genre", "kathak")
        notes = payload.get("notes", "")
        suffix = payload.get("filename_suffix", ".mp4")

        if cancel_evt.is_set():
            raise RenderingCancelledError()
        self._emit_progress(job_id, "pose_extraction", 25)
        local_vid = self.storage.get_local_path(video_key, expected_owner_id=owner_id)

        with tempfile.TemporaryDirectory() as tmpdir:
            analyzer = ReferenceAnalyzer(storage_dir=Path(tmpdir) / "ref_out")
            result = analyzer.analyze_and_build(
                video_path=local_vid,
                dancer_name=dancer_name,
                genre=genre,
                notes=notes,
                profile_id=profile_id,
            )
            if cancel_evt.is_set():
                raise RenderingCancelledError()
            self._emit_progress(job_id, "persisting_profile", 80)
            inst_vid_key = self.storage.put_file(
                local_vid, owner_id, "reference_videos", f"{result.profile_id}{suffix}"
            )
            npz_key = self.storage.put_file(
                result.binary_pose_path, owner_id, "reference_profiles", f"{result.profile_id}_pose.npz"
            )
            meta_dict = result.metadata.model_dump()
            meta_dict["source_video"]["file_path"] = inst_vid_key
            meta_dict["binary_pose_path"] = npz_key
            meta_key = self.storage.put_bytes(
                result.metadata.model_copy(update={"binary_pose_path": npz_key}).model_dump_json(indent=2).encode("utf-8"),
                owner_id,
                "reference_profiles",
                f"{result.profile_id}_metadata.json",
            )
            self.db.save_reference_profile(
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
            self.db.update_job(job_id, result_storage_key=meta_key)

    def _execute_with_timeout(
        self,
        job_id: str,
        payload: Dict[str, Any],
        local_evt: threading.Event,
    ) -> None:
        owner_id = payload["owner_id"]
        cancel_evt = _DbCancelEvent(job_id, self.db, self.event_bus, local_evt)
        try:
            with track_resource_usage() as metrics:
                # Enforce hard timeout on Stage 2 inference as well as Stage 3 rendering (fixes P1-11)
                fut = self.stage2_pool.submit(self._run_inference_and_render, job_id, payload, cancel_evt)
                video_key = fut.result(timeout=self.settings.job_timeout_sec * 2)
            completed = self.db.atomic_complete_job(
                job_id,
                video_storage_key=video_key,
                metrics_json=json.dumps(metrics),
            )
            if completed:
                self.event_bus.publish(job_id, {"job_id": job_id, "status": "completed", "stage": "finalized", "pct": 100})
                log_audit_event("job_completed", owner_id, "analysis_job", job_id, "completed")
            else:
                self.event_bus.publish(job_id, {"job_id": job_id, "status": "cancelled", "stage": "cancelled", "pct": 0})
        except RenderingCancelledError:
            self.db.atomic_cancel_job(job_id)
            self.event_bus.publish(job_id, {"job_id": job_id, "status": "cancelled", "stage": "cancelled", "pct": 0})
        except FuturesTimeoutError:
            cancel_evt.set()
            self.db.update_job(job_id, status="failed", stage="timeout", error_message="Job exceeded timeout limit.")
            self.event_bus.publish(job_id, {"job_id": job_id, "status": "failed", "stage": "timeout", "pct": 0})
            log_audit_event("job_timeout", owner_id, "analysis_job", job_id, "failed")
        except Exception as exc:
            safe_err = redact_sensitive(str(exc))
            self.db.update_job(job_id, status="failed", stage="error", error_message=safe_err)
            self.event_bus.publish(job_id, {"job_id": job_id, "status": "failed", "stage": "error", "pct": 0, "error": safe_err})
            log_audit_event("job_failed", owner_id, "analysis_job", job_id, "failed", {"error": safe_err})
        finally:
            self._cleanup_signal(job_id)

    def _run_inference_and_render(
        self,
        job_id: str,
        payload: Dict[str, Any],
        cancel_evt: _DbCancelEvent,
    ) -> Optional[str]:
        owner_id = payload["owner_id"]
        profile_id = payload["profile_id"]
        stu_key = payload["student_video_storage_key"]
        render_profile = RenderProfile(payload.get("render_profile", RenderProfile.DETAILED_ANALYSIS.value))
        audio_mode = AudioMode(payload.get("audio_mode", AudioMode.AUTO.value))

        if cancel_evt.is_set():
            raise RenderingCancelledError()

        self._emit_progress(job_id, "loading_reference", 15)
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

        # Stage 2: Single-pass Student Pose Extraction + DTW + Comparison + Feedback
        self._emit_progress(job_id, "pose_extraction", 35)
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

        if cancel_evt.is_set():
            raise RenderingCancelledError()

        self._emit_progress(job_id, "dtw_alignment", 52)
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

        self._emit_progress(job_id, "biomechanics", 62)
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

        self._emit_progress(job_id, "coaching", 68)
        coach_client: Optional[OpenRouterCoachClient] = None
        if self.settings.openrouter_enabled and not os.getenv("PYTEST_CURRENT_TEST"):
            coach_client = get_enabled_openrouter_client(self.settings)
        fb_report = DanceFeedbackEngine(
            llm_phrasing_fn=coach_client.build_phrasing_fn() if coach_client else None,
            llm_summary_fn=coach_client.generate_session_summary if coach_client else None,
            llm_batch_fn=coach_client.generate_batched_coaching if coach_client else None,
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
        self._emit_progress(job_id, "report_saved", 74, result_storage_key=res_key)

        if cancel_evt.is_set():
            raise RenderingCancelledError()

        # Stage 3: Separated Video Rendering Worker (emits aligned_video_timestamp_s)
        video_key: Optional[str] = None
        if payload.get("render_video") and ref_row.get("meta_storage_key"):
            inst_video_key = ref_meta.source_video.file_path
            if inst_video_key.startswith(f"users/{ref_row['owner_id']}/"):
                inst_local = self.storage.get_local_path(inst_video_key, expected_owner_id=ref_row["owner_id"])
                self._emit_progress(job_id, "rendering", 85)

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
                            profile=render_profile,
                            audio_mode=audio_mode,
                        ),
                        cancel_event=cancel_evt,
                    )
                    render_res = fut.result(timeout=self.settings.job_timeout_sec)
                    video_key = self.storage.put_file(
                        tmp_mp4, owner_id=owner_id, category="renders", filename=f"{job_id}_comparison.mp4"
                    )
                    # Attach timeline sync map (student_timestamp_s -> aligned_video_timestamp_s) to report
                    if getattr(render_res, "aligned_events", None):
                        result_payload["render_result"] = render_res.model_dump()
                        self.storage.put_bytes(
                            json.dumps(result_payload).encode("utf-8"),
                            owner_id=owner_id,
                            category="reports",
                            filename=f"{job_id}_report.json",
                        )

        return video_key
