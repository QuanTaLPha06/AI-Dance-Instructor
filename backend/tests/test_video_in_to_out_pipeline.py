"""Tests for the 6-stage Video-In -> Verified Corrected Video-Out pipeline:
- Librosa beat confidence & Song Name + Timestamp fallback grid.
- Closed-loop Qwen acceptance gate (>= 40% error reduction OR <= 10 deg error).
- Correction Freeze-and-Morph crossfade frame generator.
- Song timestamp persistence in MetadataStore (0003_song_timestamps).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.infra.database import MetadataStore, slugify_routine_key
from app.pipeline.beat_tracker import (
    build_synthetic_beat_grid,
    extract_beats_with_confidence,
)
from app.pipeline.comparison_video_renderer import ComparisonVideoRenderer
from app.pipeline.qwen_pose_corrector import evaluate_closed_loop_acceptance


def test_beat_confidence_flags_missing_audio():
    res = extract_beats_with_confidence(None)
    assert res["needs_song_timestamp"] is True
    assert res["confidence"] == 0.0
    assert len(res["beats"]) == 0


def test_synthetic_beat_grid_matches_song_window():
    grid = build_synthetic_beat_grid(song_start_s=42.0, song_end_s=72.0, default_bpm=120.0)
    # 30 seconds at 120 BPM = 2 beats/sec -> 60 beats
    assert len(grid) == 60
    assert grid[0] == 0.0
    assert grid[-1] < 30.0


def test_closed_loop_qwen_acceptance_gate():
    # None -> rejected
    ok, delta = evaluate_closed_loop_acceptance(148.0, None, 132.0)
    assert ok is False and delta is None

    # Moved from 148 -> 134 (target 132): error dropped 16 -> 2 (<= 10 deg & >40%)
    ok, delta = evaluate_closed_loop_acceptance(148.0, 134.0, 132.0)
    assert ok is True and delta == 14.0

    # Large initial error 150 -> 115 (target 90): error dropped 60 -> 25 (~58% >= 40%)
    ok, delta = evaluate_closed_loop_acceptance(150.0, 115.0, 90.0)
    assert ok is True and delta == 35.0

    # Weak change 150 -> 140 (target 90): error dropped 60 -> 50 (16.7% < 40%, >10 deg) -> reject!
    ok, delta = evaluate_closed_loop_acceptance(150.0, 140.0, 90.0)
    assert ok is False and delta == 10.0


def test_correction_morph_frames_shape_and_progression():
    orig = np.full((180, 320, 3), 30, dtype=np.uint8)
    corr = np.full((180, 320, 3), 210, dtype=np.uint8)
    frames = ComparisonVideoRenderer.build_correction_morph_frames(
        original_bgr=orig,
        corrected_bgr=corr,
        target_size=(400, 240),
        timestamp_s=14.2,
        joint_name="right_elbow",
        original_angle_deg=148.0,
        target_angle_deg=132.0,
        verified_angle_deg=134.0,
        brief="Lift right elbow cleanly to 132 deg.",
        num_frames=12,
    )
    assert len(frames) == 12
    assert frames[0].shape == (240, 400, 3)
    # Center brightness must smoothly increase from original (dark) -> corrected (bright)
    assert float(frames[-1][120, 200].mean()) > float(frames[0][120, 200].mean()) + 100.0


def test_song_timestamps_persist_in_db(tmp_path: Path):
    db = MetadataStore(database_url=f"sqlite:///{tmp_path / 'ts.db'}")
    try:
        rk = slugify_routine_key("Levitating Chorus", "ref_01")
        row = db.create_job(
            job_id="job_ts_1",
            owner_id="u1",
            profile_id="ref_01",
            job_type="compare_and_render",
            song_name="Levitating Chorus",
            song_start_s=42.0,
            song_end_s=72.0,
            routine_key=rk,
            take_number=1,
        )
        assert row["song_start_s"] == 42.0
        assert row["song_end_s"] == 72.0
    finally:
        db.close()
