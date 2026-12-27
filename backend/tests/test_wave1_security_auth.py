"""
Wave 1 Verification Suite:
- W1.1: UTF-8 mojibake validator passes with 0 hits.
- W1.2: get_qwen_corrector never leaks user-supplied HF_TOKEN across callers.
- W1.3: Bounded image uploads (413 on >max_bytes) & magic-byte validation (400 on fake image).
- W1.4: /api/v1/auth/{register,login,refresh,logout,me} with Argon2id, rotation & reuse revocation.
- W1.5: No fabricated 98.4 / 98.5% scores in qwen_pose_corrector / main.py.
"""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.core.security import hash_password, verify_password
from app.infra.auth_routes import REFRESH_COOKIE_NAME
from app.infra.database import MetadataStore
from app.infra.secure_routes import get_coordinator
from app.infra.storage import PrivateObjectStorage
from app.infra.worker_pool import HardenedPipelineCoordinator, RateLimiter
import app.main as main_mod


def _make_coord(tmp_path: Path) -> HardenedPipelineCoordinator:
    db = MetadataStore(database_url=f"sqlite:///{tmp_path / 'wave1.db'}")
    storage = PrivateObjectStorage(base_dir=tmp_path / "vault")
    return HardenedPipelineCoordinator(db=db, storage=storage, rate_limiter=RateLimiter(redis_url=None))


def test_w1_1_no_utf8_mojibake():
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_utf8_mojibake.py"
    res = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Mojibake detected:\n{res.stdout}\n{res.stderr}"


def test_w1_2_qwen_corrector_no_cross_user_token_leak(monkeypatch):
    created = []

    class FakeCorrector:
        def __init__(self, hf_token="", use_local_diffusers=False):
            self.hf_token = hf_token
            self.use_local_diffusers = use_local_diffusers
            created.append((hf_token, use_local_diffusers))

    monkeypatch.setattr(main_mod, "HAS_QWEN_ENGINE", True)
    monkeypatch.setattr(main_mod, "QwenPoseCorrectorEngine", FakeCorrector)
    monkeypatch.setattr(main_mod, "_qwen_corrector_instance", None)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    # User A passes secret token -> must NOT pollute global singleton
    c_alice = main_mod.get_qwen_corrector(hf_token="hf_ALICE_SECRET_TOKEN")
    assert c_alice.hf_token == "hf_ALICE_SECRET_TOKEN"

    # User B passes no token -> must NOT inherit Alice's token
    c_bob = main_mod.get_qwen_corrector()
    assert c_bob.hf_token == ""
    assert c_bob is not c_alice

    # Third call without token reuses server-managed singleton (empty token)
    c_charlie = main_mod.get_qwen_corrector()
    assert c_charlie is c_bob
    assert c_charlie.hf_token == ""


def test_w1_3_image_upload_byte_cap_and_magic_bytes(monkeypatch):
    monkeypatch.setattr(main_mod, "HAS_QWEN_ENGINE", True)
    monkeypatch.setattr(main_mod, "QwenPoseCorrectorEngine", object)
    client = TestClient(main_mod.app)

    # Non-image magic bytes rejected with 400
    r_bad = client.post(
        "/api/v1/pose/frame-check",
        files={"frame_image": ("evil.jpg", io.BytesIO(b"NOT_A_REAL_JPEG_DATA"), "image/jpeg")},
    )
    assert r_bad.status_code == 400

    # Oversized upload rejected with 413
    fake_settings = SimpleNamespace(
        max_image_upload_bytes=128,
        enable_legacy_visual_corrector=False,
    )
    monkeypatch.setattr(main_mod, "get_settings", lambda: fake_settings)
    oversized = b"\xff\xd8\xff\xe0" + (b"\x00" * 512)
    r_big = client.post(
        "/api/v1/pose/frame-check",
        files={"frame_image": ("big.jpg", io.BytesIO(oversized), "image/jpeg")},
    )
    assert r_big.status_code == 413

    # User-supplied hf_token rejected when legacy visual corrector disabled
    r_tok = client.post(
        "/api/v1/pose/visual-correction",
        data={"hf_token": "hf_secret_123"},
        files={"frame_image": ("ok.jpg", io.BytesIO(b"\xff\xd8\xff\xe0abc"), "image/jpeg")},
    )
    assert r_tok.status_code == 403


def test_w1_4_auth_lifecycle_argon2_rotation_and_reuse_detection(tmp_path: Path):
    pw_hash = hash_password("StrongPass!2026")
    assert pw_hash.startswith("$argon2id$")
    assert verify_password("StrongPass!2026", pw_hash) is True
    assert verify_password("WrongPass!", pw_hash) is False

    coord = _make_coord(tmp_path)
    main_mod.app.dependency_overrides[get_coordinator] = lambda: coord
    try:
        client = TestClient(main_mod.app)

        # Register
        r_reg = client.post(
            "/api/v1/auth/register",
            json={"email": "Dancer@Example.com", "password": "StrongPass!2026", "full_name": "Aarav"},
        )
        assert r_reg.status_code == 201
        data = r_reg.json()
        access_1 = data["access_token"]
        assert data["user"]["email"] == "dancer@example.com"
        refresh_1 = r_reg.cookies.get(REFRESH_COOKIE_NAME)
        assert refresh_1

        # Duplicate register -> 409
        r_dup = client.post(
            "/api/v1/auth/register",
            json={"email": "dancer@example.com", "password": "StrongPass!2026"},
        )
        assert r_dup.status_code == 409

        # /me works with Bearer JWT
        r_me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {access_1}"})
        assert r_me.status_code == 200
        assert r_me.json()["user_id"] == data["user"]["user_id"]

        # Wrong password -> 401
        r_bad = client.post(
            "/api/v1/auth/login",
            json={"email": "dancer@example.com", "password": "badpassword"},
        )
        assert r_bad.status_code == 401

        # Correct login -> 200
        r_login = client.post(
            "/api/v1/auth/login",
            json={"email": "dancer@example.com", "password": "StrongPass!2026"},
        )
        assert r_login.status_code == 200
        refresh_2 = r_login.cookies.get(REFRESH_COOKIE_NAME)
        assert refresh_2 and refresh_2 != refresh_1

        # Refresh rotates token
        r_ref = client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_2})
        assert r_ref.status_code == 200
        refresh_3 = r_ref.cookies.get(REFRESH_COOKIE_NAME)
        assert refresh_3 and refresh_3 != refresh_2

        # Reusing revoked refresh_2 fails with 401 and revokes refresh_3 too
        client.cookies.clear()
        client.cookies.set(REFRESH_COOKIE_NAME, refresh_2, path="/api/v1/auth")
        r_reuse = client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_2})
        assert r_reuse.status_code == 401

        client.cookies.clear()
        client.cookies.set(REFRESH_COOKIE_NAME, refresh_3, path="/api/v1/auth")
        r_after_revoke = client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_3})
        assert r_after_revoke.status_code == 401

        # Logout succeeds
        r_out = client.post("/api/v1/auth/logout")
        assert r_out.status_code == 200
    finally:
        main_mod.app.dependency_overrides.clear()


def test_w1_5_no_fabricated_98_scores_in_source():
    root = Path(__file__).resolve().parents[1] / "app"
    for rel in ("main.py", "pipeline/qwen_pose_corrector.py"):
        src = (root / rel).read_text(encoding="utf-8")
        assert '"accuracy_score": 98.4' not in src, f"Fabricated 98.4 score still present in {rel}"
        assert "Target Alignment: 98.5%" not in src, f"Fabricated 98.5% still present in {rel}"
