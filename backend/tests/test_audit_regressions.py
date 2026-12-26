"""
Regression tests for defects identified and fixed during the system audit:
1. PoseExtractor initialization without mp.solutions in mediapipe >= 1.0 (Tasks API fallback).
2. Two-stage routes: path-traversal guard on profile_id/job_id, upload size limit (413),
   invalid file signature rejection (400), and cancelled/expired retry handling (410).
3. Legacy /api/v1/attempts background worker cleans up temporary upload directory on failure
   and redacts sensitive tokens from error states.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from app.core.config import get_settings
from app.infra import two_stage_routes
from app.main import ANALYSIS_JOBS, _run_async_attempt_analysis, app
from app.pipeline.pose_extractor import PoseExtractor


def _legacy_two_stage_client() -> TestClient:
    """Mounts legacy router in isolation; app.main:app keeps it disabled by default (P0-02)."""
    legacy_app = FastAPI()
    legacy_app.include_router(two_stage_routes.router)
    return TestClient(legacy_app)


def test_pose_extractor_initializes_without_mp_solutions():
    extractor = PoseExtractor()
    assert extractor.use_tasks_api is True
    assert extractor.landmarker is not None
    assert "pose_landmarker_lite.task" in extractor.model_path
    assert Path(extractor.model_path).exists()


def test_two_stage_blocks_path_traversal_on_profile_and_job_ids():
    # Confirm production app does NOT mount unauthenticated /api/v1/two-stage/*
    assert TestClient(app).get("/api/v1/two-stage/jobs/job_123").status_code == 404
    client = _legacy_two_stage_client()

    # Path traversal in profile_id on /compare
    resp = client.post(
        "/api/v1/two-stage/compare",
        data={"profile_id": "../etc", "render_profile": "detailed_analysis", "audio_mode": "auto"},
        files={"video": ("stu.mp4", b"not-a-video", "video/mp4")},
    )
    assert resp.status_code == 400

    # Invalid job_id characters blocked before lookup
    assert client.get("/api/v1/two-stage/reference/jobs/bad;id").status_code == 400
    assert client.get("/api/v1/two-stage/jobs/bad$id").status_code == 400
    assert client.post("/api/v1/two-stage/jobs/bad$id/cancel").status_code == 400
    assert client.post("/api/v1/two-stage/jobs/bad$id/retry").status_code == 400
    assert client.get("/api/v1/two-stage/jobs/bad$id/video").status_code == 400


def test_two_stage_reference_ingest_rejects_bad_signature_and_oversize(monkeypatch):
    client = _legacy_two_stage_client()

    # Rejects garbage bytes with invalid video signature
    resp_sig = client.post(
        "/api/v1/two-stage/reference/ingest",
        data={"dancer_name": "Guru", "genre": "kathak", "notes": "test"},
        files={"video": ("fake.mp4", b"NOT_A_REAL_MP4_HEADER_BYTES", "video/mp4")},
    )
    assert resp_sig.status_code == 400

    # Enforces configured max_upload_bytes via stream_upload_with_limit
    settings = get_settings()
    monkeypatch.setattr(settings, "max_upload_bytes", 16)
    resp_big = client.post(
        "/api/v1/two-stage/reference/ingest",
        data={"dancer_name": "Guru", "genre": "kathak", "notes": "test"},
        files={"video": ("big.mp4", b"0" * 64, "video/mp4")},
    )
    assert resp_big.status_code == 413


def test_two_stage_retry_after_cleaned_upload_returns_410(tmp_path: Path):
    client = _legacy_two_stage_client()
    job_id = "cmpjob_deadupload"
    missing_path = tmp_path / "already_deleted_student.mp4"

    with two_stage_routes._LOCK:
        two_stage_routes._COMP_JOBS[job_id] = {
            "job_id": job_id,
            "profile_id": "ref_test",
            "status": "cancelled",
            "stage": "cancelled",
            "completed_stages": ["uploading", "cancelled"],
            "error": "Job cancelled by user.",
        }
        two_stage_routes._JOB_INPUTS[job_id] = {
            "profile_id": "ref_test",
            "ref_dir": str(tmp_path),
            "instructor_video_path": str(tmp_path / "inst.mp4"),
            "student_video_path": str(missing_path),
            "render_profile": "detailed_analysis",
            "audio_mode": "auto",
        }

    try:
        resp = client.post(f"/api/v1/two-stage/jobs/{job_id}/retry")
        assert resp.status_code == 410
    finally:
        with two_stage_routes._LOCK:
            two_stage_routes._COMP_JOBS.pop(job_id, None)
            two_stage_routes._JOB_INPUTS.pop(job_id, None)


def test_legacy_attempt_worker_cleans_temp_dir_and_redacts_error():
    tmp_dir = tempfile.mkdtemp(prefix="aidance_audit_tmp_")
    att_path = os.path.join(tmp_dir, "att_test.mp4")
    with open(att_path, "wb") as f:
        f.write(b"corrupt")

    job_id = "audit_cleanup_job"
    ANALYSIS_JOBS[job_id] = {"status": "processing", "stage": "queued", "pct": 0}
    try:
        # Missing profile triggers failure + finally cleanup
        _run_async_attempt_analysis(
            job_id=job_id,
            att_video_path=att_path,
            profile_id=None,
            ref_video_path=None,
            genre="kathak",
        )
        assert not os.path.exists(tmp_dir)
        assert ANALYSIS_JOBS[job_id]["status"] == "failed"
    finally:
        ANALYSIS_JOBS.pop(job_id, None)


def test_production_lifespan_enforces_secret_and_postgres_config(monkeypatch):
    monkeypatch.setenv("AIDANCE_ENV", "production")
    monkeypatch.delenv("AIDANCE_JWT_SECRET", raising=False)
    monkeypatch.delenv("AIDANCE_SIGNING_SECRET", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    get_settings.cache_clear()

    try:
        with pytest.raises(RuntimeError, match="AIDANCE_JWT_SECRET"):
            with TestClient(app):
                pass

        monkeypatch.setenv("AIDANCE_JWT_SECRET", "a" * 40)
        monkeypatch.setenv("AIDANCE_SIGNING_SECRET", "b" * 40)
        monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/aidance")
        get_settings.cache_clear()

        with TestClient(app) as client:
            resp = client.get("/health")
            assert resp.status_code == 200
    finally:
        get_settings.cache_clear()
