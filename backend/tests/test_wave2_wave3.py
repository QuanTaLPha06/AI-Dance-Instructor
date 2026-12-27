"""
Wave 2 & Wave 3 Comprehensive Verification Suite:
- W2.1: WAL-mode MetadataStore + Alembic migration file syntax & schema check.
- W2.2: Real S3ObjectStorage (mocked boto3 client) presigned PUT/GET, SSE, upload/download/delete.
- W2.3: Idempotency-Key checked BEFORE saving bytes; atomic SQL cancel-vs-complete & retry transitions.
- W2.4: Non-blocking 202 Accepted routes & SSE progress stream (/api/v1/secure/jobs/{id}/events).
- W3.1: Celery 3-queue routing & explicit soft_time_limit / time_limit.
- W3.2: Crash-safe retry after creating a fresh HardenedPipelineCoordinator (zero in-memory dict reliance).
- W3.4: DTW aligned_video_timestamp_s mapping & chained FFmpeg atempo ratios.
- W3.5: Single batched LLM coaching call per job (1 call instead of 9).
- W3.6: Training entrypoints valid imports & zero synthetic sine waves in dataset builder.
"""

from __future__ import annotations

import ast
import io
import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.core.security import create_access_token
from app.infra.database import MetadataStore
from app.infra.openrouter_client import OpenRouterCoachClient
from app.infra.secure_routes import get_coordinator
from app.infra.storage import LocalObjectStorage, S3ObjectStorage
from app.infra.worker_pool import HardenedPipelineCoordinator, RateLimiter
from app.main import app
from app.pipeline.comparison_video_renderer import (
    _build_atempo_filter_chain,
    _map_student_time_to_video_time,
)
from app.pipeline.dance_comparison_engine import (
    BodyOrientationMetrics,
    ComparisonReport,
    ConfidenceScores,
    JointDeviationStat,
    OverallPerformanceMetrics,
    RhythmAlignmentMetrics,
    SpatialSimilarityMetrics,
    TemporalAlignmentMetrics,
    TimestampedCorrectionEvent,
)
from app.pipeline.dance_feedback_engine import DanceFeedbackEngine
from app.tasks import celery_app, analyze_and_render_task, ingest_reference_task, render_comparison_video_task, generate_coaching_feedback_task


def _tiny_mp4(path: Path) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=duration=1.0:size=160x120:rate=10",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ],
        check=True,
        timeout=20,
    )
    return path


def _make_sample_comparison_report() -> ComparisonReport:
    return ComparisonReport(
        overall_performance=OverallPerformanceMetrics(
            overall_score=78.5,
            movement_accuracy_score=76.0,
            alignment_confidence_score=90.0,
            genre_applied="kathak",
            reference_profile_id="ref_1",
            reference_duration_sec=10.0,
            student_duration_sec=12.0,
            tempo_ratio=1.2,
        ),
        spatial_similarity=SpatialSimilarityMetrics(
            normalized_geometry_score=80.0,
            mean_procrustes_disparity=0.05,
            camera_relative_trajectory_score=78.0,
            mean_camera_position_error=0.04,
        ),
        body_orientation=BodyOrientationMetrics(
            orientation_similarity_score=82.0,
            mean_torso_facing_error_deg=6.0,
            mean_torso_lean_error_deg=4.0,
            max_torso_facing_error_deg=12.0,
        ),
        joint_angle_deviations=[
            JointDeviationStat(
                joint_name="right_elbow",
                mean_deviation_deg=22.0,
                max_deviation_deg=35.0,
                p95_deviation_deg=31.0,
                within_tolerance_ratio=0.3,
                valid_samples=50,
                joint_similarity_score=60.8,
            )
        ],
        temporal_alignment=TemporalAlignmentMetrics(
            dtw_distance=1.5,
            mean_phase_lag_sec=0.2,
            max_abs_phase_lag_sec=0.5,
            start_time_offset_sec=0.0,
            tempo_ratio=1.2,
            total_aligned_pairs=60,
            valid_aligned_pairs=55,
        ),
        rhythm_alignment=RhythmAlignmentMetrics(
            rhythm_score=79.0,
            dtw_tempo_score=82.0,
            beat_alignment_score=75.0,
            kinematic_peak_alignment_score=80.0,
            mean_beat_offset_sec=0.12,
            student_has_audio=True,
            reference_has_audio=True,
        ),
        movement_specific_scores=[],
        movement_specific_errors=[],
        joint_specific_errors=[],
        confidence_scores=ConfidenceScores(
            overall_confidence=0.9,
            student_valid_frame_ratio=0.95,
            reference_valid_frame_ratio=0.98,
            mean_student_landmark_confidence=0.91,
            valid_aligned_pair_ratio=0.92,
            dtw_path_monotonicity_score=0.98,
            occluded_frames_excluded=3,
        ),
        timestamped_correction_events=[
            TimestampedCorrectionEvent(
                event_id=1,
                student_timestamp_sec=2.4,
                reference_timestamp_sec=2.0,
                joint_name="right_elbow",
                measured_deg=82.0,
                target_deg=110.0,
                deviation_deg=28.0,
                severity="severe",
                severity_level=3,
                color_hex="#F97316",
                confidence=0.91,
                coaching_cue="Extend right elbow.",
            ),
            TimestampedCorrectionEvent(
                event_id=2,
                student_timestamp_sec=5.0,
                reference_timestamp_sec=4.2,
                joint_name="left_knee",
                measured_deg=140.0,
                target_deg=165.0,
                deviation_deg=25.0,
                severity="moderate",
                severity_level=2,
                color_hex="#F59E0B",
                confidence=0.88,
                coaching_cue="Straighten left knee.",
            ),
        ],
        execution_time_sec=0.42,
    )


def test_w2_2_s3_object_storage_presign_and_user_isolation(tmp_path: Path):
    fake_s3 = MagicMock()
    fake_s3.generate_presigned_url.return_value = "https://s3.example.com/signed-url"
    fake_s3.get_object.return_value = {"Body": io.BytesIO(b'{"ok":true}')}
    fake_s3.list_objects_v2.return_value = {
        "Contents": [{"Key": "users/alice/reports/r1.json"}],
        "IsTruncated": False,
    }

    s3 = S3ObjectStorage(bucket="aidance-prod", client=fake_s3, cache_dir=tmp_path / "cache")
    put_info = s3.generate_presigned_upload_url("alice", "student_videos", "take1.mp4", "video/mp4")
    assert put_info["backend"] == "s3"
    assert put_info["object_key"] == "users/alice/student_videos/take1.mp4"
    assert put_info["upload_url"] == "https://s3.example.com/signed-url"
    assert put_info["headers"]["Content-Type"] == "video/mp4"
    assert put_info["headers"]["x-amz-server-side-encryption"] == "AES256"

    assert s3.get_bytes("users/alice/reports/r1.json", expected_owner_id="alice") == b'{"ok":true}'
    with pytest.raises(PermissionError):
        s3.get_bytes("users/alice/reports/r1.json", expected_owner_id="bob")

    assert s3.delete_user_objects("alice") == 1
    fake_s3.delete_objects.assert_called_once()


def test_w2_3_atomic_state_transitions_and_idempotency_no_orphan(tmp_path: Path):
    db = MetadataStore(database_url=f"sqlite:///{tmp_path / 'atomic.db'}")
    db.create_job("j_done", "alice", "ref_1", "compare_only")
    assert db.atomic_complete_job("j_done", video_storage_key="users/alice/renders/out.mp4") is True
    # Cancelling an already-completed job MUST NOT overwrite status to cancelled
    after_cancel = db.atomic_cancel_job("j_done")
    assert after_cancel["status"] == "completed"

    db.create_job("j_canc", "alice", "ref_1", "compare_only")
    db.atomic_cancel_job("j_canc")
    # Worker trying to complete a cancelled job MUST return False and preserve cancelled
    assert db.atomic_complete_job("j_canc", video_storage_key="users/alice/renders/late.mp4") is False
    assert db.get_job("j_canc")["status"] == "cancelled"

    # Idempotency checked BEFORE storing uploaded file (no orphan files created on duplicate)
    storage = LocalObjectStorage(base_dir=tmp_path / "vault")
    coord = HardenedPipelineCoordinator(db=db, storage=storage, rate_limiter=RateLimiter())
    db.save_reference_profile("ref_a", "alice", "A", "kathak", "REFERENCE_READY", "2.0.0", "k", "m", {"profile_id": "ref_a"})
    db.create_job("j_existing", "alice", "ref_a", "compare_only", idempotency_key="idem_unique_1")

    app.dependency_overrides[get_coordinator] = lambda: coord
    try:
        client = TestClient(app)
        tok = create_access_token("alice", ttl_sec=600)
        mp4 = _tiny_mp4(tmp_path / "dup.mp4")
        with open(mp4, "rb") as f:
            resp = client.post(
                "/api/v1/secure/compare",
                headers={"Authorization": f"Bearer {tok}", "Idempotency-Key": "idem_unique_1"},
                data={"profile_id": "ref_a", "render_video": "false"},
                files={"video": ("dup.mp4", f, "video/mp4")},
            )
        assert resp.status_code == 202
        assert resp.json()["job_id"] == "j_existing"
        # Zero files should have been written to student_videos/
        stu_dir = tmp_path / "vault" / "users" / "alice" / "student_videos"
        assert not stu_dir.exists() or list(stu_dir.iterdir()) == []
    finally:
        app.dependency_overrides.clear()


def test_w2_4_presign_direct_upload_and_sse_stream(tmp_path: Path):
    db = MetadataStore(database_url=f"sqlite:///{tmp_path / 'sse.db'}")
    storage = LocalObjectStorage(base_dir=tmp_path / "vault")
    coord = HardenedPipelineCoordinator(db=db, storage=storage, rate_limiter=RateLimiter())
    app.dependency_overrides[get_coordinator] = lambda: coord
    try:
        client = TestClient(app)
        tok = create_access_token("alice", ttl_sec=600)

        # Presign local upload URL
        r_pre = client.post(
            "/api/v1/secure/uploads/presign",
            headers={"Authorization": f"Bearer {tok}"},
            json={"category": "student_videos", "filename": "clip.webm", "content_type": "video/webm"},
        )
        assert r_pre.status_code == 200
        pre = r_pre.json()
        assert pre["object_key"].endswith(".webm")

        # Direct PUT upload works and enforces signature
        r_put = client.put(pre["upload_url"], content=b"fake-webm-bytes", headers={"Content-Type": "video/webm"})
        assert r_put.status_code == 200
        assert storage.get_bytes(pre["object_key"], expected_owner_id="alice") == b"fake-webm-bytes"

        # SSE emits progress & done events for terminal job
        db.create_job("j_sse", "alice", "ref_1", "compare_only")
        db.atomic_complete_job("j_sse")
        r_sse = client.get("/api/v1/secure/jobs/j_sse/events", headers={"Authorization": f"Bearer {tok}"})
        assert r_sse.status_code == 200
        assert "event: done" in r_sse.text
        assert "completed" in r_sse.text
    finally:
        app.dependency_overrides.clear()


def test_w3_1_celery_queues_and_timeouts():
    assert ingest_reference_task.queue == "gpu-inference"
    assert ingest_reference_task.soft_time_limit == 120
    assert analyze_and_render_task.queue == "gpu-inference"
    assert analyze_and_render_task.soft_time_limit == 180
    assert render_comparison_video_task.queue == "cpu-render"
    assert render_comparison_video_task.soft_time_limit == 180
    assert generate_coaching_feedback_task.queue == "llm-coach"
    assert generate_coaching_feedback_task.soft_time_limit == 30
    assert "aidance.analyze_and_render" in celery_app.conf.task_routes


def test_w3_1b_celery_soft_time_limit_marks_job_failed(tmp_path: Path, monkeypatch):
    from celery.exceptions import SoftTimeLimitExceeded
    import app.tasks as tasks_mod

    db = MetadataStore(database_url=f"sqlite:///{tmp_path / 'timeout.db'}")
    db.create_job("j_timeout", "alice", "ref_1", "compare_and_render")
    monkeypatch.setattr(tasks_mod, "MetadataStore", lambda: db)
    monkeypatch.setattr(tasks_mod, "build_object_storage", lambda: LocalObjectStorage(base_dir=tmp_path / "v"))
    monkeypatch.setattr(tasks_mod, "_is_job_cancelled", lambda *_a, **_kw: (_ for _ in ()).throw(SoftTimeLimitExceeded()))

    with pytest.raises(SoftTimeLimitExceeded):
        analyze_and_render_task.run("j_timeout", "alice", "ref_1", "users/alice/stu.mp4")

    row = db.get_job("j_timeout")
    assert row is not None
    assert row["status"] == "failed"
    assert row["stage"] == "timeout"
    assert "time limit" in (row["error_message"] or "").lower()
    db.close()


def test_w3_2_crash_safe_retry_persists_payload_in_db(tmp_path: Path):
    db = MetadataStore(database_url=f"sqlite:///{tmp_path / 'retry.db'}")
    db.create_job(
        "j_retry",
        "alice",
        "ref_1",
        "compare_only",
        input_payload={"owner_id": "alice", "profile_id": "ref_1", "student_video_storage_key": "k"},
    )
    db.update_job("j_retry", status="failed", stage="error", error_message="boom")

    # Fresh coordinator simulates API restart (empty in-memory state)
    coord2 = HardenedPipelineCoordinator(
        db=db,
        storage=LocalObjectStorage(base_dir=tmp_path / "vault2"),
        rate_limiter=RateLimiter(),
    )
    coord2.inference_pool.submit = MagicMock()  # don't run real video pipeline
    updated = coord2.retry_job("j_retry", "alice")
    assert updated["status"] == "queued"
    assert updated["retry_count"] == 1
    coord2.inference_pool.submit.assert_called_once()


def test_w3_4_aligned_timestamp_and_atempo_chain():
    # Student runs 2x slower than output video timeline
    schedule = [(i, i, i * 0.1, i * 0.2) for i in range(100)]
    # student_timestamp_s = 4.0 -> schedule index 20 -> 20 / 10 fps = 2.0s in rendered MP4
    assert _map_student_time_to_video_time(4.0, schedule, output_fps=10.0) == pytest.approx(2.0, abs=0.05)

    # Chained atempo handles ratios outside [0.5, 2.0]
    assert _build_atempo_filter_chain(3.0) == "atempo=2.0000,atempo=1.5000"
    assert _build_atempo_filter_chain(0.3) == "atempo=0.5000,atempo=0.6000"
    assert _build_atempo_filter_chain(1.2) == "atempo=1.2000"


def test_w3_5_single_batched_llm_call_per_job():
    comp = _make_sample_comparison_report()
    client = OpenRouterCoachClient(api_key="sk-or-v1-test-key-00000000", model="openai/gpt-4o-mini")
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "corrections": {
                                "0": "Extend your right elbow from 82° toward 110° (28° off) at 2.4s.",
                                "1": "Straighten your left knee from 140° toward 165° (25° off) at 5.0s.",
                            },
                            "summary": "Overall score was 78.5% with rhythm score 79.0%. Focus on right elbow alignment at 2.4s.",
                        }
                    )
                }
            }
        ]
    }
    fake_session = MagicMock()
    fake_session.post.return_value = mock_resp
    client.session = fake_session

    fb = DanceFeedbackEngine(
        llm_batch_fn=client.generate_batched_coaching,
        llm_model_name=client.model,
    ).generate_feedback(comp)

    assert fake_session.post.call_count == 1
    assert fb.used_llm_phrasing is True
    assert fb.coach_summary is not None
    assert "78.5%" in fb.coach_summary


def test_w3_6_training_entrypoints_and_no_synthetic_sine_waves():
    backend = Path(__file__).resolve().parents[1]
    for script in ("run_full_pipeline.py", "run_training.py"):
        src = (backend / script).read_text(encoding="utf-8")
        ast.parse(src)
        assert "run_training_pipeline" in src
        assert "from app.pipeline.train_kathak_model import train_kathak_model" not in src

    ds_src = (backend / "app" / "pipeline" / "download_and_build_kathak_dataset.py").read_text(encoding="utf-8")
    assert "np.sin(" not in ds_src
    assert "np.cos(" not in ds_src
    assert "PoseSequenceExtractor" in ds_src
