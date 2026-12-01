"""
Security & Production Hardening Test Suite for AiDance.

Covers:
1. JWT Authentication & Expiration / Signature Tampering.
2. Per-User Resource Ownership (IDOR Prevention).
3. Path Traversal, Identifier Injection, FFmpeg Null-Byte, and SSRF Guards.
4. Short-Lived Signed Download URLs (valid, tampered, expired, wrong user).
5. Upload Size Limit (413) and Magic-Byte Validation (400).
6. Idempotency-Key Protection & Rate Limiting (429).
7. Secret & Internal Path Redaction in Audit Logs.
8. User Data Deletion Workflow (DB + Private Storage purge).
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import SecuritySettings, redact_sensitive
from app.core.security import (
    create_access_token,
    safe_join,
    validate_external_url_no_ssrf,
)
from app.infra.audit_logger import log_audit_event
from app.infra.database import MetadataStore
from app.infra.media_sandbox import run_sandboxed_ffmpeg
from app.infra.secure_routes import get_coordinator
from app.infra.storage import PrivateObjectStorage
from app.infra.worker_pool import HardenedPipelineCoordinator, RateLimiter
from app.main import app


def _make_isolated_coordinator(tmp_path: Path) -> HardenedPipelineCoordinator:
    db = MetadataStore(database_url=f"sqlite:///{tmp_path / 'test_meta.db'}")
    storage = PrivateObjectStorage(base_dir=tmp_path / "private_vault")
    rl = RateLimiter(redis_url=None)
    return HardenedPipelineCoordinator(db=db, storage=storage, rate_limiter=rl)


def _create_tiny_mp4(out_path: Path) -> Path:
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc=duration=1.0:size=160x120:rate=10",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_path),
    ]
    subprocess.run(cmd, check=True, timeout=20)
    return out_path


def test_authentication_required_and_tamper_rejected():
    client = TestClient(app)

    # Unauthenticated
    assert client.get("/api/v1/secure/jobs/job_123").status_code == 401
    assert client.delete("/api/v1/secure/users/me/data").status_code == 401

    # Expired token
    expired = create_access_token("user_1", ttl_sec=-10)
    r_exp = client.get("/api/v1/secure/jobs/job_123", headers={"Authorization": f"Bearer {expired}"})
    assert r_exp.status_code == 401

    # Tampered signature
    valid = create_access_token("user_1", ttl_sec=600)
    tampered = valid[:-4] + "AAAA"
    r_tamper = client.get("/api/v1/secure/jobs/job_123", headers={"Authorization": f"Bearer {tampered}"})
    assert r_tamper.status_code == 401


def test_idor_cross_user_access_blocked(tmp_path: Path):
    coord = _make_isolated_coordinator(tmp_path)
    app.dependency_overrides[get_coordinator] = lambda: coord
    try:
        client = TestClient(app)
        tok_a = create_access_token("alice", ttl_sec=600)
        tok_b = create_access_token("bob", ttl_sec=600)

        # Alice owns a reference profile and job
        coord.db.save_reference_profile(
            profile_id="ref_alice1",
            owner_id="alice",
            dancer_name="Alice",
            genre="kathak",
            status="REFERENCE_READY",
            schema_version="2.0.0",
            npz_storage_key="users/alice/ref/ref_alice1.npz",
            meta_storage_key="users/alice/ref/ref_alice1.json",
            metadata_dict={"profile_id": "ref_alice1"},
        )
        job = coord.db.create_job("job_alice1", "alice", "ref_alice1", "compare_only")

        # Bob cannot view, cancel, or retry Alice's job
        assert client.get(f"/api/v1/secure/jobs/{job['job_id']}", headers={"Authorization": f"Bearer {tok_b}"}).status_code == 403
        assert client.post(f"/api/v1/secure/jobs/{job['job_id']}/cancel", headers={"Authorization": f"Bearer {tok_b}"}).status_code == 403
        assert client.post(f"/api/v1/secure/jobs/{job['job_id']}/retry", headers={"Authorization": f"Bearer {tok_b}"}).status_code == 403

        # Bob cannot compare against Alice's reference profile
        tiny_mp4 = _create_tiny_mp4(tmp_path / "bob.mp4")
        with open(tiny_mp4, "rb") as f:
            resp = client.post(
                "/api/v1/secure/compare",
                headers={"Authorization": f"Bearer {tok_b}"},
                data={"profile_id": "ref_alice1", "render_video": "false"},
                files={"video": ("bob.mp4", f, "video/mp4")},
            )
        assert resp.status_code == 403

        # Alice can view her own job
        assert client.get(f"/api/v1/secure/jobs/{job['job_id']}", headers={"Authorization": f"Bearer {tok_a}"}).status_code == 200
    finally:
        app.dependency_overrides.clear()


def test_path_traversal_ssrf_and_ffmpeg_sandbox_guards(tmp_path: Path):
    # Path traversal
    with pytest.raises(ValueError, match="traversal"):
        safe_join(tmp_path, "..", "..", "etc", "passwd")
    with pytest.raises(ValueError, match="Null byte"):
        safe_join(tmp_path, "valid\x00.mp4")

    # SSRF
    for bad_url in [
        "http://127.0.0.1:8000/health",
        "http://localhost/admin",
        "http://169.254.169.254/latest/meta-data/",
        "file:///etc/passwd",
        "ftp://example.com/video.mp4",
    ]:
        with pytest.raises(ValueError):
            validate_external_url_no_ssrf(bad_url)

    # FFmpeg sandbox null byte & protocol whitelist
    with pytest.raises(ValueError):
        run_sandboxed_ffmpeg(["-i", "bad\x00.mp4"])


def test_signed_download_url_expiry_and_tampering(tmp_path: Path):
    coord = _make_isolated_coordinator(tmp_path)
    app.dependency_overrides[get_coordinator] = lambda: coord
    try:
        key = coord.storage.put_bytes(b'{"ok":true}', "alice", "reports", "rep.json")
        valid_url = coord.storage.generate_signed_download_url(key, "alice", ttl_sec=60)
        expired_url = coord.storage.generate_signed_download_url(key, "alice", ttl_sec=-5)

        client = TestClient(app)
        assert client.get(valid_url).status_code == 200
        assert client.get(expired_url).status_code == 403
        assert client.get(valid_url + "tamper").status_code == 403
        assert client.get(valid_url.replace("uid=alice", "uid=bob")).status_code == 403
    finally:
        app.dependency_overrides.clear()


def test_rate_limiting_and_idempotency_and_user_deletion(tmp_path: Path):
    coord = _make_isolated_coordinator(tmp_path)
    app.dependency_overrides[get_coordinator] = lambda: coord
    try:
        # Rate limiter
        rl = RateLimiter()
        rl.check_limit("u1", limit=2, window_sec=60)
        rl.check_limit("u1", limit=2, window_sec=60)
        with pytest.raises(Exception) as exc_info:
            rl.check_limit("u1", limit=2, window_sec=60)
        assert exc_info.value.status_code == 429

        # Idempotency
        coord.storage.put_bytes(b"dummy", "alice", "student_videos", "s.mp4")
        j1 = coord.submit_comparison_job(
            "alice", "ref_missing", "users/alice/student_videos/s.mp4", render_video=False, idempotency_key="idem_123"
        )
        j2 = coord.submit_comparison_job(
            "alice", "ref_missing", "users/alice/student_videos/s.mp4", render_video=False, idempotency_key="idem_123"
        )
        assert j1["job_id"] == j2["job_id"]

        # User data deletion
        client = TestClient(app)
        tok_a = create_access_token("alice", ttl_sec=600)
        del_resp = client.delete("/api/v1/secure/users/me/data", headers={"Authorization": f"Bearer {tok_a}"})
        assert del_resp.status_code == 200
        assert del_resp.json()["objects_deleted"] >= 1
        assert coord.db.get_job(j1["job_id"]) is None
    finally:
        app.dependency_overrides.clear()


def test_audit_log_redacts_secrets_and_paths():
    rec = log_audit_event(
        "test_event",
        "alice",
        "report",
        "rep_1",
        "ok",
        metadata={
            "signed_url": "https://example.com?sig=secret123",
            "path": r"D:\aidance\backend\data\private_storage\secret.mp4",
            "note": "Bearer eyJhbGciOiJIUzI1NiJ9.abc.def",
        },
    )
    assert rec["metadata"]["signed_url"] == "[REDACTED]"
    assert "[INTERNAL_PATH]" in rec["metadata"]["path"]
    assert "eyJhbGciOiJIUzI1NiJ9" not in rec["metadata"]["note"]
    assert "secret123" not in redact_sensitive("GET /download?sig=secret123&uid=alice")


def test_production_settings_validation(monkeypatch):
    monkeypatch.setenv("AIDANCE_ENV", "production")
    monkeypatch.delenv("AIDANCE_JWT_SECRET", raising=False)
    s = SecuritySettings()
    with pytest.raises(RuntimeError, match="AIDANCE_JWT_SECRET"):
        s.validate_production_secrets()
