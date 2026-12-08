"""
Deterministic Offline Tests for Milestone 4 & 1 CV, Alignment, Beat & Hardening Upgrades.

Covers:
1. YoloMediaPipePoseTracker(yolo_weights_path="nonexistent_yolo.pt") test seam.
2. Primary dancer selection & temporal IoU tracking (`_select_primary_dancer` + `reset_temporal_state`).
3. Pseudo-3D fallback coordinate scale (`_yolo_2d_to_pseudo_3d` hip-centered meter-scale).
4. PoseSequenceExtractor Savitzky-Golay smoothing on contiguous valid runs without bleeding across occluded gaps.
5. ProcrustesNormalizer.align_poses_3d & DanceScoringEngine handling all-zero / constant degenerate poses.
6. beat_tracker.extract_musical_beats returning empty array on missing/invalid audio & compute_beat_alignment_score
   always including `mean_beat_offset_sec`.
7. DanceComparisonEngine: `spine_torso` confidence gating, diagnostic `mirror_detected` (unmirrored warp_path),
   `_warp_student_timestamps_to_ref`, and consistent `dtw_tempo_score` normalization.
8. main.py legacy endpoint hardening: `_safe_video_suffix`, upload size limit (413), and redacted 500 errors.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import ProfileCacheManager, app, _safe_video_suffix
from app.pipeline.beat_tracker import compute_beat_alignment_score, extract_musical_beats
from app.pipeline.dance_comparison_engine import DanceComparisonEngine
from app.pipeline.dtw_aligner import DTWAlignerEngine
from app.pipeline.kathak_ai_engine import KathakDataProcessor
from app.pipeline.pose_sequence_extractor import CANONICAL_JOINT_ANGLES, PoseSequenceExtractor, PoseSequenceResult
from app.pipeline.procrustes_normalizer import ProcrustesNormalizer
from app.pipeline.qwen_pose_corrector import YoloMediaPipePoseTracker
from app.pipeline.reference_profile_builder import (
    AudioRhythmSummary,
    QualityMetrics,
    ReferenceProfileMetadata,
)
from app.pipeline.movement_segmenter import MovementSegment
from app.pipeline.scoring_engine import DanceScoringEngine
from app.pipeline.video_preprocessor import SampledFrame, SamplingPlan, VideoProbeMetadata


# ─────────────────────────────────────────────────────────────────────────────
# 1. YoloMediaPipePoseTracker Test Seam, Primary Dancer Selection & Pseudo-3D
# ─────────────────────────────────────────────────────────────────────────────

def test_yolo_nonexistent_weights_test_seam():
    tracker = YoloMediaPipePoseTracker(yolo_weights_path="nonexistent_yolo.pt")
    try:
        assert tracker.yolo_available is False
        assert tracker.yolo_model is None
    finally:
        tracker.close()


def test_primary_dancer_selection_temporal_iou_and_reset():
    tracker = YoloMediaPipePoseTracker(yolo_weights_path="nonexistent_yolo.pt")
    try:
        # Frame 1: centered lead dancer vs small edge bystander
        boxes_f1 = np.array(
            [
                [10.0, 10.0, 80.0, 140.0, 0.95],     # small edge bystander
                [220.0, 80.0, 420.0, 420.0, 0.90],   # centered large lead dancer
            ],
            dtype=np.float32,
        )
        kpts_f1 = np.zeros((2, 17, 3), dtype=np.float32)
        kpts_f1[1, :, 0] = 300.0
        box1, conf1, kpt1 = tracker._select_primary_dancer(boxes_f1, kpts_f1, frame_w=640, frame_h=480)
        assert box1 == [220.0, 80.0, 420.0, 420.0]
        assert abs(conf1 - 0.90) < 1e-5
        assert float(kpt1[0, 0]) == 300.0
        assert tracker._prev_bbox == box1

        # Frame 2: lead dancer moves slightly with lower conf; non-overlapping intruder appears
        boxes_f2 = np.array(
            [
                [40.0, 80.0, 210.0, 400.0, 0.88],    # non-overlapping intruder
                [225.0, 85.0, 425.0, 425.0, 0.72],   # tracked lead dancer (high IoU)
            ],
            dtype=np.float32,
        )
        box2, conf2, _ = tracker._select_primary_dancer(boxes_f2, None, frame_w=640, frame_h=480)
        assert box2 == [225.0, 85.0, 425.0, 425.0]
        assert abs(conf2 - 0.72) < 1e-5

        # reset_temporal_state clears _prev_bbox
        tracker.reset_temporal_state()
        assert tracker._prev_bbox is None
    finally:
        tracker.close()


def test_yolo_2d_to_pseudo_3d_meter_scale_and_hip_centered():
    lms_2d = np.zeros((33, 2), dtype=np.float32)
    # 640x480 image pixels: shoulders at y=140, hips at y=260 -> torso_px = 120
    lms_2d[11] = [280.0, 140.0]
    lms_2d[12] = [360.0, 140.0]
    lms_2d[23] = [290.0, 260.0]
    lms_2d[24] = [350.0, 260.0]
    lms_2d[27] = [290.0, 440.0]
    lms_2d[28] = [350.0, 440.0]

    pseudo_3d = YoloMediaPipePoseTracker._yolo_2d_to_pseudo_3d(
        lms_2d, yolo_bbox=[240.0, 80.0, 400.0, 460.0], frame_w=640, frame_h=480
    )
    hip_mid = 0.5 * (pseudo_3d[23] + pseudo_3d[24])
    sh_mid = 0.5 * (pseudo_3d[11] + pseudo_3d[12])

    # Hip-centered at origin
    np.testing.assert_allclose(hip_mid, [0.0, 0.0, 0.0], atol=1e-5)
    # Torso height normalized to ~0.5m (not [0,1] pixel ratios)
    assert abs(float(sh_mid[1]) - (-0.5)) < 1e-4
    # Ankles are below hips (+Y ~ +0.75m) and z=0
    assert float(pseudo_3d[27, 1]) > 0.5
    assert np.all(pseudo_3d[:, 2] == 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# 2. PoseSequenceExtractor Savitzky-Golay Smoothing & Occlusion Gap Isolation
# ─────────────────────────────────────────────────────────────────────────────

def test_pose_sequence_extractor_savgol_reduces_jitter_without_gap_bleed():
    rng = np.random.default_rng(42)
    T = 22
    # Frames 0..9 valid (noisy), frames 10..14 occluded (zeros, > max_interpolation_gap=2), frames 15..21 valid
    occluded = set(range(10, 15))
    base_pose = np.zeros((33, 3), dtype=np.float32)
    base_pose[0] = [0.0, -0.7, 0.0]
    base_pose[11] = [-0.2, -0.4, 0.0]
    base_pose[12] = [0.2, -0.4, 0.0]
    base_pose[13] = [-0.35, -0.2, 0.05]
    base_pose[14] = [0.35, -0.2, 0.05]
    base_pose[15] = [-0.45, 0.0, 0.05]
    base_pose[16] = [0.45, 0.0, 0.05]
    base_pose[23] = [-0.15, 0.0, 0.0]
    base_pose[24] = [0.15, 0.0, 0.0]
    base_pose[25] = [-0.18, 0.4, 0.0]
    base_pose[26] = [0.18, 0.4, 0.0]
    base_pose[27] = [-0.18, 0.8, 0.0]
    base_pose[28] = [0.18, 0.8, 0.0]

    raw_wrist_x = []
    frames: List[SampledFrame] = []
    for t in range(T):
        frames.append(SampledFrame(sample_index=t, timestamp_sec=t * 0.1, bgr_frame=np.zeros((64, 64, 3), dtype=np.uint8)))

    class _JitterTracker:
        def __init__(self):
            self.reset_called = False
            self.idx = 0

        def reset_temporal_state(self):
            self.reset_called = True

        def process_image(self, bgr_img: np.ndarray) -> Dict[str, Any]:
            t = self.idx
            self.idx += 1
            if t in occluded:
                return {
                    "mp_landmarks_3d": np.zeros((33, 3), dtype=np.float32),
                    "mp_landmarks_2d": np.zeros((33, 2), dtype=np.float32),
                    "mp_visibility": np.zeros((33,), dtype=np.float32),
                    "landmarks_detected": False,
                    "yolo_confidence": 0.0,
                }
            lms = base_pose.copy()
            # High-frequency alternating jitter on left wrist (15)
            jitter = (0.04 if t % 2 == 0 else -0.04) + float(rng.normal(0.0, 0.005))
            lms[15, 0] += jitter
            raw_wrist_x.append(float(lms[15, 0]))
            return {
                "mp_landmarks_3d": lms,
                "mp_landmarks_2d": np.ones((33, 2), dtype=np.float32) * 32.0,
                "mp_visibility": np.full((33,), 0.9, dtype=np.float32),
                "landmarks_detected": True,
                "yolo_confidence": 0.9,
            }

    tracker = _JitterTracker()
    extractor = PoseSequenceExtractor(tracker=tracker, max_interpolation_gap=2, enable_temporal_smoothing=True)
    res = extractor.extract_from_stream(iter(frames))

    assert tracker.reset_called is True
    # Occluded gap frames 10..14 remain strictly zeros (no bleeding from Savitzky-Golay)
    assert np.all(res.landmarks_3d[10:15] == 0.0)
    assert not np.any(res.valid_frame_mask[10:15])
    # High-frequency jitter on contiguous valid frames 0..9 is reduced
    raw_first_run_diff = float(np.std(np.diff(raw_wrist_x[:10])))
    smoothed_first_run_diff = float(np.std(np.diff(res.landmarks_3d[:10, 15, 0])))
    assert smoothed_first_run_diff < raw_first_run_diff


# ─────────────────────────────────────────────────────────────────────────────
# 3. ProcrustesNormalizer & DanceScoringEngine Degenerate Pose Guards
# ─────────────────────────────────────────────────────────────────────────────

def test_procrustes_and_scoring_engine_handle_degenerate_poses():
    zeros = np.zeros((33, 3), dtype=np.float64)
    const = np.ones((33, 3), dtype=np.float64) * 2.5
    nan_pose = np.full((33, 3), np.nan, dtype=np.float64)

    disp_zz, m1, m2 = ProcrustesNormalizer.align_poses_3d(zeros, zeros)
    assert disp_zz == 0.0
    assert np.all(m1 == 0.0) and np.all(m2 == 0.0)

    disp_cc, _, _ = ProcrustesNormalizer.align_poses_3d(const, const)
    assert disp_cc == 0.0

    valid_pose = np.zeros((33, 3), dtype=np.float64)
    valid_pose[11] = [-0.2, -0.4, 0.0]
    valid_pose[12] = [0.2, -0.4, 0.0]
    valid_pose[23] = [-0.15, 0.0, 0.0]
    valid_pose[24] = [0.15, 0.0, 0.0]

    disp_zv, _, _ = ProcrustesNormalizer.align_poses_3d(zeros, valid_pose)
    assert disp_zv == 1.0

    disp_nan, _, _ = ProcrustesNormalizer.align_poses_3d(nan_pose, valid_pose)
    assert disp_nan == 1.0

    # DanceScoringEngine with all-zero / constant degenerate sequences must not raise ValueError
    ref_deg = np.zeros((10, 33, 3), dtype=np.float32)
    att_deg = np.ones((10, 33, 3), dtype=np.float32) * 0.5
    res = DanceScoringEngine.evaluate_performance(ref_deg, att_deg, genre_key="kathak", fps=30.0)
    assert np.isfinite(res.overall_score)
    assert np.isfinite(res.spatial_score)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Beat Tracker Missing Audio & `mean_beat_offset_sec` Contract
# ─────────────────────────────────────────────────────────────────────────────

def test_beat_tracker_empty_on_invalid_audio_and_always_returns_mean_offset(tmp_path: Path):
    missing_path = tmp_path / "does_not_exist.wav"
    beats_missing = extract_musical_beats(str(missing_path))
    assert isinstance(beats_missing, np.ndarray)
    assert beats_missing.size == 0

    bad_wav = tmp_path / "corrupt.wav"
    bad_wav.write_bytes(b"NOT_A_VALID_WAV_HEADER")
    beats_corrupt = extract_musical_beats(str(bad_wav))
    assert isinstance(beats_corrupt, np.ndarray)
    assert beats_corrupt.size == 0

    # Branch 1: empty musical beats
    b_empty_m = compute_beat_alignment_score(np.array([]), np.array([0.5, 1.0]))
    assert "mean_beat_offset_sec" in b_empty_m
    assert b_empty_m["mean_beat_offset_sec"] == 0.0

    # Branch 2: empty kinematic beats
    b_empty_k = compute_beat_alignment_score(np.array([0.5, 1.0]), np.array([]))
    assert "mean_beat_offset_sec" in b_empty_k
    assert b_empty_k["mean_beat_offset_sec"] == 0.0

    # Branch 3: matched beats
    b_match = compute_beat_alignment_score(
        np.array([0.5, 1.0, 1.5]),
        np.array([0.55, 1.1, 1.5]),
        tolerance_seconds=0.15,
    )
    assert "mean_beat_offset_sec" in b_match
    assert b_match["matched_beats"] == 3
    assert abs(b_match["mean_beat_offset_sec"] - 0.05) < 1e-4


# ─────────────────────────────────────────────────────────────────────────────
# 5. DanceComparisonEngine Upgrades
# ─────────────────────────────────────────────────────────────────────────────

def _build_asymmetric_sequence(T: int = 20, mirror: bool = False) -> PoseSequenceResult:
    lms_3d = np.zeros((T, 33, 3), dtype=np.float32)
    for t in range(T):
        phase = t * 0.25
        lms_3d[t, 0] = [0.0, -0.7, 0.0]
        lms_3d[t, 11] = [-0.2, -0.4, 0.0]
        lms_3d[t, 12] = [0.2, -0.4, 0.0]
        # Asymmetric limbs: left arm & left knee straight, right arm & right knee sharply bent
        lms_3d[t, 13] = [-0.24, -0.22, 0.02]
        lms_3d[t, 14] = [0.45, -0.40 + 0.06 * np.sin(phase), 0.05]
        lms_3d[t, 15] = [-0.26, -0.04, 0.03]
        lms_3d[t, 16] = [0.38, -0.65 + 0.10 * np.sin(phase), 0.12]
        lms_3d[t, 23] = [-0.15, 0.0, 0.0]
        lms_3d[t, 24] = [0.15, 0.0, 0.0]
        lms_3d[t, 25] = [-0.18, 0.4, 0.0]
        lms_3d[t, 26] = [0.20, 0.35, -0.18]
        lms_3d[t, 27] = [-0.18, 0.8, 0.0]
        lms_3d[t, 28] = [0.20, 0.72, 0.08]

    if mirror:
        lms_3d[:, :, 0] *= -1.0
        for l_idx, r_idx in (
            (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
            (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
        ):
            tmp = lms_3d[:, l_idx].copy()
            lms_3d[:, l_idx] = lms_3d[:, r_idx]
            lms_3d[:, r_idx] = tmp

    from app.pipeline.joint_analytics import JointAnalyticsEngine
    from app.pipeline.pose_sequence_extractor import CANONICAL_JOINT_ANGLES

    joint_angles = np.zeros((T, len(CANONICAL_JOINT_ANGLES)), dtype=np.float32)
    for t in range(T):
        ad = JointAnalyticsEngine.extract_frame_joint_angles(lms_3d[t])
        for j_idx, j_name in enumerate(CANONICAL_JOINT_ANGLES):
            joint_angles[t, j_idx] = float(ad.get(j_name, 0.0))

    bio = KathakDataProcessor.extract_50d_features(lms_3d).astype(np.float32)
    lms_2d = (lms_3d[:, :, :2] + 1.0) * 160.0
    return PoseSequenceResult(
        landmarks_3d=lms_3d,
        landmarks_2d=lms_2d.astype(np.float32),
        landmark_confidence=np.full((T, 33), 0.95, dtype=np.float32),
        timestamps_sec=(np.arange(T, dtype=np.float32) * 0.1),
        valid_frame_mask=np.ones((T,), dtype=bool),
        yolo_confidences=np.full((T,), 0.95, dtype=np.float32),
        joint_angles=joint_angles,
        joint_angle_names=list(CANONICAL_JOINT_ANGLES),
        biomechanical_features=bio,
        valid_frame_ratio=1.0,
        mean_confidence=0.95,
        interpolated_frames=0,
        occluded_frame_indices=[],
    )


def test_spine_torso_confidence_gating_and_warped_peak_mapping():
    # spine_torso gates across (11,12,23,24,27,28): needs >=1 shoulder, >=1 hip, >=1 ankle
    conf_right_only = np.zeros((33,), dtype=np.float32)
    conf_right_only[[12, 24, 28]] = 0.9
    ok_r, mean_r = DanceComparisonEngine._joint_confidence(conf_right_only, "spine_torso", 0.25)
    assert ok_r is True
    assert abs(mean_r - 0.9) < 1e-5

    conf_no_ankles = np.full((33,), 0.9, dtype=np.float32)
    conf_no_ankles[[27, 28]] = 0.05
    ok_na, _ = DanceComparisonEngine._joint_confidence(conf_no_ankles, "spine_torso", 0.25)
    assert ok_na is False

    # _warp_student_timestamps_to_ref maps half-speed student peak onto ref timeline
    ref_ts = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    stu_ts = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float32)
    warp_path = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]
    warped = DanceComparisonEngine._warp_student_timestamps_to_ref(
        np.array([1.5]), stu_ts, ref_ts, warp_path
    )
    assert len(warped) == 1
    assert abs(float(warped[0]) - 0.75) < 1e-5


def test_mirror_detected_diagnostic_and_consistent_dtw_tempo_score(tmp_path: Path):
    ref_seq = _build_asymmetric_sequence(T=20, mirror=False)
    stu_mirrored = _build_asymmetric_sequence(T=20, mirror=True)

    ref_meta = ReferenceProfileMetadata(
        profile_id="ref_mirror_test",
        dancer_name="Guru",
        genre="kathak",
        created_at="2026-12-07T00:00:00Z",
        source_video=VideoProbeMetadata(
            file_path="ref.mp4",
            file_size_bytes=1024,
            container_format="mp4",
            video_codec="h264",
            width=320,
            height=240,
            display_width=320,
            display_height=240,
            duration_sec=2.0,
            native_fps=10.0,
            frame_count=20,
            has_audio=False,
        ),
        sampling_plan=SamplingPlan(
            target_fps=10.0,
            expected_sampled_frames=20,
            scaled_width=320,
            scaled_height=240,
            max_duration_sec=30.0,
        ),
        quality_metrics=QualityMetrics(
            total_frames=20,
            valid_frames=20,
            valid_frame_ratio=1.0,
            mean_confidence=0.95,
            interpolated_frames=0,
            occluded_frames_count=0,
        ),
        audio_rhythm=AudioRhythmSummary(
            has_audio=False,
            musical_beats_count=0,
            musical_beats_sec=[],
            velocity_peaks_count=2,
        ),
        joint_angle_names=list(CANONICAL_JOINT_ANGLES),
        segments=[
            MovementSegment(
                segment_id=0,
                start_frame=0,
                end_frame=19,
                start_time_sec=0.0,
                end_time_sec=1.9,
                duration_sec=1.9,
                mean_velocity=0.5,
                peak_velocity=0.9,
                energy_level="medium",
                dominant_joints=["right_elbow"],
            )
        ],
        binary_pose_path="ref_mirror_test_pose.npz",
        binary_sha256="0" * 64,
        binary_size_bytes=1024,
    )
    ref_arrays = {
        "landmarks_3d": ref_seq.landmarks_3d,
        "landmarks_2d": ref_seq.landmarks_2d,
        "landmark_confidence": ref_seq.landmark_confidence,
        "timestamps_sec": ref_seq.timestamps_sec,
        "valid_frame_mask": ref_seq.valid_frame_mask,
        "joint_angles": ref_seq.joint_angles,
        "biomechanical_features": ref_seq.biomechanical_features,
        "musical_beats": np.array([], dtype=np.float32),
        "velocity_peaks_sec": np.array([0.5, 1.2], dtype=np.float32),
    }
    stu_probe = SimpleNamespace(duration_sec=2.0, has_audio=False)
    stu_plan = SimpleNamespace(target_fps=10.0, scaled_width=320, scaled_height=240)

    engine = DanceComparisonEngine(
        pose_extractor=SimpleNamespace(),
        profile_storage_dir=tmp_path,
    )

    # Direct path (computes DTW internally)
    rep_direct = engine.compare_extracted_sequence(
        ref_metadata=ref_meta,
        ref_arrays=ref_arrays,
        stu_probe=stu_probe,
        stu_plan=stu_plan,
        stu_seq=stu_mirrored,
    )
    assert rep_direct.mirror_detected is True
    assert rep_direct.rhythm_alignment.dtw_tempo_score > 0.0

    # Precomputed path (same contract used by two_stage_routes & worker_pool)
    ref_feats = engine._build_alignment_features(
        ref_arrays["landmarks_3d"],
        ref_arrays["biomechanical_features"],
        ref_arrays["joint_angles"],
        ref_arrays["valid_frame_mask"],
    )
    stu_feats = engine._build_alignment_features(
        stu_mirrored.landmarks_3d,
        stu_mirrored.biomechanical_features,
        stu_mirrored.joint_angles,
        stu_mirrored.valid_frame_mask,
    )
    dtw_dist, warp_path, _ = DTWAlignerEngine.align_joint_trajectories(ref_feats, stu_feats)
    rep_pre = engine.compare_extracted_sequence(
        ref_metadata=ref_meta,
        ref_arrays=ref_arrays,
        stu_probe=stu_probe,
        stu_plan=stu_plan,
        stu_seq=stu_mirrored,
        precomputed_warp_path=warp_path,
        precomputed_dtw_distance=dtw_dist,
    )
    assert rep_pre.rhythm_alignment.dtw_tempo_score == rep_direct.rhythm_alignment.dtw_tempo_score
    assert rep_pre.mirror_detected == rep_direct.mirror_detected
    # Unmirrored warp_path preserves genuine L/R joint differences rather than swapping student joints
    assert any(j.mean_deviation_deg > 10.0 for j in rep_direct.joint_angle_deviations)

    # Unmirrored identical student -> mirror_detected is False
    rep_same = engine.compare_extracted_sequence(
        ref_metadata=ref_meta,
        ref_arrays=ref_arrays,
        stu_probe=stu_probe,
        stu_plan=stu_plan,
        stu_seq=ref_seq,
    )
    assert rep_same.mirror_detected is False


# ─────────────────────────────────────────────────────────────────────────────
# 6. main.py Legacy Endpoint Hardening
# ─────────────────────────────────────────────────────────────────────────────

def test_safe_video_suffix_blocks_traversal_and_invalid_extensions():
    assert _safe_video_suffix("../../etc/passwd") == ".mp4"
    assert _safe_video_suffix("..\\..\\evil\\payload.exe") == ".mp4"
    assert _safe_video_suffix("..\\..\\dance\\clip.mov") == ".mov"
    assert _safe_video_suffix("routine.WEBM") == ".webm"
    assert _safe_video_suffix(None) == ".mp4"


def test_legacy_endpoints_enforce_upload_limit_and_redact_500_errors(monkeypatch):
    client = TestClient(app)
    settings = get_settings()

    # 1. Oversize upload rejected with 413 across legacy upload endpoints
    monkeypatch.setattr(settings, "max_upload_bytes", 16)
    oversize_payload = b"X" * 64

    r_prof = client.post(
        "/api/v1/profiles",
        data={"dancer_name": "Guru", "genre": "kathak", "notes": ""},
        files={"video": ("../../evil.mp4", oversize_payload, "video/mp4")},
    )
    assert r_prof.status_code == 413

    r_ing = client.post(
        "/api/v1/reference/ingest",
        data={"dancer_name": "Guru", "genre": "kathak", "notes": ""},
        files={"video": ("../big.mp4", oversize_payload, "video/mp4")},
    )
    assert r_ing.status_code == 413

    r_att = client.post(
        "/api/v1/attempts",
        data={"genre": "kathak"},
        files={"video": ("../big.mp4", oversize_payload, "video/mp4")},
    )
    assert r_att.status_code == 413

    r_an = client.post(
        "/api/v1/analyze/videos",
        data={"genre": "kathak"},
        files={
            "reference_video": ("../ref.mp4", oversize_payload, "video/mp4"),
            "attempt_video": ("../att.mp4", oversize_payload, "video/mp4"),
        },
    )
    assert r_an.status_code == 413

    # 2. Internal 500 error redacts secrets and internal paths
    monkeypatch.setattr(settings, "max_upload_bytes", 1024 * 1024)

    def _boom(*args, **kwargs):
        raise RuntimeError(
            "Crash with sk-or-v1-leakedtoken12345 and AIzaSyLeakedGemini12345 at D:\\aidance\\secret\\video.mp4"
        )

    monkeypatch.setattr(ProfileCacheManager, "create_or_update_profile", _boom)
    r_err = client.post(
        "/api/v1/profiles",
        data={"dancer_name": "Guru", "genre": "kathak", "notes": ""},
        files={"video": ("ok.mp4", b"0" * 32, "video/mp4")},
    )
    assert r_err.status_code == 500
    detail = r_err.json()["detail"]
    assert "sk-or-v1-" not in detail
    assert "AIza" not in detail
    assert "D:\\aidance" not in detail
    assert "[REDACTED]" in detail
    assert "[INTERNAL_PATH]" in detail
