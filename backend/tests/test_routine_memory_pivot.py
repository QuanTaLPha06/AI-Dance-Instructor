"""Tests for the Universal 30s Choreography Coach pivot:
- Routine key normalization & take_number incrementing across multiple takes.
- GET /api/v1/secure/routines/{routine_key}/history endpoint scoping.
- Deterministic take-over-take memory diffing (resolved vs persistent).
- Strict 4-color checkpoint threshold mapping (Green/Yellow/Orange/Red).
- Honest Qwen keyframe unavailable fallback (zero fabricated 98.4 scores).
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.core.security import create_access_token, hash_password
from app.infra.database import MetadataStore, slugify_routine_key
from app.pipeline.comparison_video_renderer import classify_checkpoint_4
from app.pipeline.dance_feedback_engine import (
    FeedbackCorrectionItem,
    classify_checkpoint_tier_4,
    compute_take_memory_diff,
    estimate_beat_number,
)
from app.pipeline.qwen_pose_corrector import generate_honest_keyframe_fix


def test_slugify_routine_key_normalization():
    assert (
        slugify_routine_key("Midnight Pulse — 30s Hip-Hop!", "ref_abc123")
        == "midnight-pulse-30s-hip-hop:ref_abc123"
    )
    assert slugify_routine_key("   ", "ref_xyz") == "routine:ref_xyz"
    assert (
        slugify_routine_key("Levitating (Chorus)", "ref_1")
        == slugify_routine_key("levitating chorus", "ref_1")
    )


def test_four_color_checkpoint_thresholds():
    cases = [
        (0.0, "green", "#22C55E"),
        (7.9, "green", "#22C55E"),
        (8.0, "yellow", "#EAB308"),
        (14.9, "yellow", "#EAB308"),
        (15.0, "orange", "#F97316"),
        (24.9, "orange", "#F97316"),
        (25.0, "red", "#EF4444"),
        (42.5, "red", "#EF4444"),
    ]
    for deg, expected_tier, expected_hex in cases:
        t1, h1 = classify_checkpoint_tier_4(deg)
        assert (t1, h1) == (expected_tier, expected_hex)
        t2, h2, _bgr = classify_checkpoint_4(deg)
        assert (t2, h2) == (expected_tier, expected_hex)


def test_estimate_beat_number_bounds():
    assert estimate_beat_number(0.0, 30.0, total_beats=32) == 1
    assert estimate_beat_number(15.0, 30.0, total_beats=32) == 17
    assert estimate_beat_number(30.0, 30.0, total_beats=32) == 32


def test_take_number_increments_and_links_previous_job(tmp_path: Path):
    db = MetadataStore(database_url=f"sqlite:///{tmp_path / 'mem.db'}")
    try:
        rk = slugify_routine_key("Midnight Pulse", "ref_01")
        info1 = db.get_next_take_info("user_a", rk)
        assert info1["take_number"] == 1
        assert info1["previous_job_id"] is None

        j1 = db.create_job(
            job_id="job_t1",
            owner_id="user_a",
            profile_id="ref_01",
            job_type="compare_and_render",
            song_name="Midnight Pulse",
            routine_key=rk,
            take_number=info1["take_number"],
            previous_job_id=info1["previous_job_id"],
        )
        db.atomic_complete_job("job_t1")
        assert j1["take_number"] == 1

        info2 = db.get_next_take_info("user_a", rk)
        assert info2["take_number"] == 2
        assert info2["previous_job_id"] == "job_t1"

        db.create_job(
            job_id="job_t2",
            owner_id="user_a",
            profile_id="ref_01",
            job_type="compare_and_render",
            song_name="Midnight Pulse",
            routine_key=rk,
            take_number=info2["take_number"],
            previous_job_id=info2["previous_job_id"],
        )
        db.update_job(
            "job_t2",
            resolved_from_last_take_json=json.dumps(["Left shoulder locked into Green."]),
            persistent_focus_areas_json=json.dumps(["Right elbow still drops at Beat 14."]),
        )
        db.atomic_complete_job("job_t2")

        hist = db.get_routine_history("user_a", rk)
        assert [h["job_id"] for h in hist] == ["job_t1", "job_t2"]
        assert [h["take_number"] for h in hist] == [1, 2]
        assert hist[1]["previous_job_id"] == "job_t1"
        assert db.get_routine_history("other_user", rk) == []
    finally:
        db.close()


def test_memory_diff_distinguishes_resolved_vs_persistent():
    prev_summary = {
        "take_number": 2,
        "overall_score": 68.0,
        "top_corrections": [
            {"joint_name": "right_elbow", "angular_deviation": 24.6, "beat_number": 14},
            {"joint_name": "left_knee", "angular_deviation": 18.4, "beat_number": 22},
        ],
    }
    cur_item_knee = FeedbackCorrectionItem(
        movement_name="Slide Drop",
        joint_name="left_knee",
        reference_angle=138.0,
        student_angle=155.8,
        angular_deviation=17.8,
        severity="moderate",
        severity_level=2,
        color_hex="#F97316",
        checkpoint_tier="orange",
        checkpoint_color_hex="#F97316",
        beat_number=22,
        confidence=0.92,
        timestamp=19.8,
        reference_timestamp=19.9,
        correction_target="138.0°",
        suggested_correction="Drop deeper.",
        practice_recommendation="Mirror drill.",
    )
    resolved, persistent = compute_take_memory_diff(
        current_joint_deviations={"right_elbow": 5.2, "left_knee": 17.8},
        current_corrections=[cur_item_knee],
        previous_take_summary=prev_summary,
    )
    assert any("Right Elbow" in r and "Beat 14" in r and "5.2°" in r for r in resolved)
    assert any("Left Knee" in p and "Beat 22" in p for p in persistent)


def test_honest_qwen_fallback_never_fabricates_score(monkeypatch):
    monkeypatch.setenv("QWEN_PROVIDER_MODE", "fal-ai")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    blank = np.zeros((120, 160, 3), dtype=np.uint8)
    res = generate_honest_keyframe_fix(
        student_frame_bgr=blank,
        joint_name="right_elbow",
        student_angle=118.0,
        target_angle=90.0,
        deviation_deg=28.0,
    )
    assert res["qwen_preview_status"] == "unavailable"
    assert res["verified_delta_deg"] is None
    assert res["corrected_png_bytes"] is None


def test_routine_history_endpoint_owner_scoping(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'api.db'}")
    from app.core.config import get_settings

    get_settings.cache_clear()
    from app.infra.secure_routes import get_coordinator
    from app.infra.storage import LocalObjectStorage
    from app.infra.worker_pool import HardenedPipelineCoordinator
    from app.main import app

    db = MetadataStore(database_url=f"sqlite:///{tmp_path / 'api.db'}")
    storage = LocalObjectStorage(base_dir=tmp_path / "vault")
    coord = HardenedPipelineCoordinator(db=db, storage=storage)
    app.dependency_overrides[get_coordinator] = lambda: coord
    try:
        uid = f"usr_{uuid.uuid4().hex[:8]}"
        other_uid = f"usr_{uuid.uuid4().hex[:8]}"
        db.create_user(uid, "dancer@example.com", hash_password("StrongPass123!"), "Dancer")
        db.create_user(other_uid, "other@example.com", hash_password("StrongPass123!"), "Other")
        token = create_access_token(uid, role="user")
        other_token = create_access_token(other_uid, role="user")

        rk = slugify_routine_key("Midnight Pulse", "ref_p1")
        db.create_job(
            job_id="job_api_1",
            owner_id=uid,
            profile_id="ref_p1",
            job_type="compare_and_render",
            song_name="Midnight Pulse",
            routine_key=rk,
            take_number=1,
        )
        db.atomic_complete_job("job_api_1")

        client = TestClient(app)
        r_ok = client.get(
            f"/api/v1/secure/routines/{rk}/history",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["take_count"] == 1
        assert body["song_name"] == "Midnight Pulse"
        assert body["takes"][0]["job_id"] == "job_api_1"

        r_other = client.get(
            f"/api/v1/secure/routines/{rk}/history",
            headers={"Authorization": f"Bearer {other_token}"},
        )
        assert r_other.status_code == 200
        assert r_other.json()["take_count"] == 0
    finally:
        app.dependency_overrides.pop(get_coordinator, None)
        db.close()
        get_settings.cache_clear()
