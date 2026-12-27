"""Tests for Google Identity Services Auth & Free ZeroGPU Qwen Space helper."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.infra.database import MetadataStore
from app.infra.secure_routes import get_coordinator
from app.infra.storage import LocalObjectStorage
from app.infra.worker_pool import HardenedPipelineCoordinator
from app.main import app
from app.pipeline.qwen_pose_corrector import (
    _extract_gradio_image_pil,
    generate_honest_keyframe_fix,
)


def _setup_test_app(tmp_path: Path):
    db = MetadataStore(database_url=f"sqlite:///{tmp_path / 'auth.db'}")
    storage = LocalObjectStorage(base_dir=tmp_path / "vault")
    coord = HardenedPipelineCoordinator(db=db, storage=storage)
    app.dependency_overrides[get_coordinator] = lambda: coord
    return TestClient(app), db


def test_auth_config_and_google_503_when_unset(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    monkeypatch.delenv("NEXT_PUBLIC_GOOGLE_CLIENT_ID", raising=False)
    get_settings.cache_clear()
    client, db = _setup_test_app(tmp_path)
    try:
        r_cfg = client.get("/api/v1/auth/config")
        assert r_cfg.status_code == 200
        assert r_cfg.json()["google_enabled"] is False

        r_g = client.post("/api/v1/auth/google", json={"credential": "x" * 30})
        assert r_g.status_code == 503
    finally:
        app.dependency_overrides.pop(get_coordinator, None)
        db.close()
        get_settings.cache_clear()


def test_google_login_verifies_token_and_creates_user(tmp_path: Path, monkeypatch):
    cid = "12345-test.apps.googleusercontent.com"
    monkeypatch.setenv("GOOGLE_CLIENT_ID", cid)
    get_settings.cache_clear()
    client, db = _setup_test_app(tmp_path)
    try:
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.content = b"{}"
        fake_resp.json.return_value = {
            "aud": cid,
            "email": "google.dancer@example.com",
            "email_verified": "true",
            "name": "Google Dancer",
        }
        with patch("app.infra.auth_routes.requests.get", return_value=fake_resp):
            r_ok = client.post("/api/v1/auth/google", json={"credential": "valid-google-token-abc123456"})
        assert r_ok.status_code == 200
        data = r_ok.json()
        assert data["access_token"]
        assert data["user"]["email"] == "google.dancer@example.com"
        assert "aidance_refresh" in r_ok.cookies

        # Reject mismatched audience
        fake_resp.json.return_value = {
            "aud": "evil-app.apps.googleusercontent.com",
            "email": "evil@example.com",
            "email_verified": "true",
        }
        with patch("app.infra.auth_routes.requests.get", return_value=fake_resp):
            r_bad = client.post("/api/v1/auth/google", json={"credential": "bad-aud-token-abc123456"})
        assert r_bad.status_code == 401
    finally:
        app.dependency_overrides.pop(get_coordinator, None)
        db.close()
        get_settings.cache_clear()


def test_free_qwen_space_mode_requires_no_hf_token_in_fal_path(monkeypatch):
    import numpy as np

    monkeypatch.setenv("QWEN_PROVIDER_MODE", "fal-ai")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    res = generate_honest_keyframe_fix(
        student_frame_bgr=np.zeros((64, 64, 3), dtype=np.uint8),
        joint_name="right_elbow",
        student_angle=120.0,
        target_angle=90.0,
        deviation_deg=30.0,
    )
    assert res["qwen_preview_status"] == "unavailable"
    assert res["verified"] is False


def test_extract_gradio_image_pil_handles_dict_path(tmp_path: Path):
    from PIL import Image

    img_path = tmp_path / "sample.png"
    Image.new("RGB", (32, 32), (20, 40, 60)).save(img_path)
    out = _extract_gradio_image_pil(({"image": {"path": str(img_path)}}, 42))
    assert out is not None and out.size == (32, 32)
