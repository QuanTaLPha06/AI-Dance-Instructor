"""
Comprehensive Unit & Integration Tests for Stage 2 Dance Comparison Engine.

Tests:
1. API independence (no FastAPI dependency in dance_comparison_engine).
2. Exact vs deviated student performance (spatial, joint, orientation, timestamped events).
3. Different start times & recording durations (FastDTW temporal alignment, tempo_ratio, phase lag).
4. Body orientation preservation (Procrustes geometry vs un-normalized torso facing error).
5. Occlusion & missing landmark handling (excluded from accuracy, reflected in confidence).
6. Silent video (missing audio) handling.
7. Real sample MP4 video integration test (when sample MP4s exist in frontend/public/samples).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from app.pipeline.dance_comparison_engine import ComparisonReport, DanceComparisonEngine
from app.pipeline.pose_sequence_extractor import PoseSequenceExtractor
from app.pipeline.reference_analyzer import ReferenceAnalyzer


def _create_synthetic_mp4(
    out_path: Path,
    duration_sec: float = 3.0,
    width: int = 320,
    height: int = 240,
    fps: int = 15,
    with_audio: bool = True,
) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-f", "lavfi",
        "-i", f"testsrc=duration={duration_sec}:size={width}x{height}:rate={fps}",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_sec}"])
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
    if with_audio:
        cmd.extend(["-c:a", "aac", "-shortest"])
    cmd.append(str(out_path))
    subprocess.run(cmd, check=True, timeout=30)
    return out_path


class ConfigurableMockTracker:
    """
    Deterministic pose tracker for testing temporal offsets, speed scaling,
    joint deviations, torso yaw rotation, and occlusion.
    """

    def __init__(
        self,
        speed_scale: float = 1.0,
        start_delay_frames: int = 0,
        elbow_offset: float = 0.0,
        yaw_rotate_deg: float = 0.0,
        occlude_frames: set[int] | None = None,
    ):
        self.speed_scale = speed_scale
        self.start_delay_frames = start_delay_frames
        self.elbow_offset = elbow_offset
        self.yaw_rotate_rad = np.radians(yaw_rotate_deg)
        self.occlude_frames = occlude_frames or set()
        self.call_idx = 0

    def process_image(self, bgr_img: np.ndarray) -> Dict[str, Any]:
        idx = self.call_idx
        self.call_idx += 1
        h, w = bgr_img.shape[:2]

        if idx in self.occlude_frames:
            return {
                "yolo_kpts": np.zeros((17, 3), dtype=np.float32),
                "yolo_bbox": [0, 0, w, h],
                "yolo_confidence": 0.0,
                "mp_landmarks_3d": np.zeros((33, 3), dtype=np.float32),
                "mp_landmarks_2d": np.zeros((33, 2), dtype=np.float32),
                "mp_visibility": np.zeros((33,), dtype=np.float32),
                "landmarks_detected": False,
                "frame_size": (w, h),
            }

        eff_idx = max(0, idx - self.start_delay_frames)
        t = eff_idx * 0.25 / max(self.speed_scale, 0.1)

        lms_3d = np.zeros((33, 3), dtype=np.float32)
        lms_3d[0] = [0.0, -0.7, 0.0]
        lms_3d[11] = [-0.2, -0.4, 0.0]
        lms_3d[12] = [0.2, -0.4, 0.0]
        lms_3d[13] = [-0.35, -0.2 + 0.15 * np.sin(t), 0.05]
        lms_3d[14] = [0.35, -0.2 + 0.15 * np.cos(t), 0.05]
        lms_3d[15] = [-0.5 + self.elbow_offset, -0.05 + 0.22 * np.sin(t) - self.elbow_offset, 0.1]
        lms_3d[16] = [0.5, -0.05 + 0.22 * np.cos(t), 0.1]
        lms_3d[23] = [-0.15, 0.0, 0.0]
        lms_3d[24] = [0.15, 0.0, 0.0]
        lms_3d[25] = [-0.18, 0.4, 0.0]
        lms_3d[26] = [0.18, 0.4, 0.0]
        lms_3d[27] = [-0.18, 0.8 + 0.08 * np.sin(t * 2), 0.0]
        lms_3d[28] = [0.18, 0.8 + 0.08 * np.cos(t * 2), 0.0]

        # Apply Y-axis rotation if testing body orientation
        if abs(self.yaw_rotate_rad) > 1e-6:
            c, s = np.cos(self.yaw_rotate_rad), np.sin(self.yaw_rotate_rad)
            rot_y = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
            lms_3d = lms_3d @ rot_y.T

        lms_2d = (lms_3d[:, :2] + 1.0) * np.array([w * 0.5, h * 0.5], dtype=np.float32)
        vis = np.full((33,), 0.94, dtype=np.float32)

        return {
            "yolo_kpts": np.zeros((17, 3), dtype=np.float32),
            "yolo_bbox": [w * 0.2, h * 0.1, w * 0.8, h * 0.9],
            "yolo_confidence": 0.95,
            "mp_landmarks_3d": lms_3d,
            "mp_landmarks_2d": lms_2d.astype(np.float32),
            "mp_visibility": vis,
            "landmarks_detected": True,
            "frame_size": (w, h),
        }


def test_comparison_engine_independent_from_api():
    import app.pipeline.dance_comparison_engine as mod
    source = Path(mod.__file__).read_text(encoding="utf-8").lower()
    assert "import fastapi" not in source
    assert "from fastapi" not in source


def test_identical_vs_deviated_student_performance(tmp_path: Path):
    ref_vid = _create_synthetic_mp4(tmp_path / "ref.mp4", duration_sec=2.5, with_audio=False)
    stu_good_vid = _create_synthetic_mp4(tmp_path / "stu_good.mp4", duration_sec=2.5, with_audio=False)
    stu_bad_vid = _create_synthetic_mp4(tmp_path / "stu_bad.mp4", duration_sec=2.5, with_audio=False)

    storage = tmp_path / "profiles"
    ref_analyzer = ReferenceAnalyzer(
        storage_dir=storage,
        pose_extractor=PoseSequenceExtractor(tracker=ConfigurableMockTracker()),
    )
    ref_res = ref_analyzer.analyze_and_build(ref_vid, dancer_name="Guru", genre="kathak")

    # Good student
    eng_good = DanceComparisonEngine(
        pose_extractor=PoseSequenceExtractor(tracker=ConfigurableMockTracker()),
        profile_storage_dir=storage,
    )
    rep_good = eng_good.compare_by_profile_id(ref_res.profile_id, stu_good_vid)
    assert isinstance(rep_good, ComparisonReport)
    assert rep_good.overall_performance.movement_accuracy_score >= 90.0
    assert rep_good.spatial_similarity.normalized_geometry_score >= 95.0
    assert len(rep_good.timestamped_correction_events) == 0

    # Deviated student (left elbow drooped)
    eng_bad = DanceComparisonEngine(
        pose_extractor=PoseSequenceExtractor(tracker=ConfigurableMockTracker(elbow_offset=0.35)),
        profile_storage_dir=storage,
    )
    rep_bad = eng_bad.compare_by_profile_id(ref_res.profile_id, stu_bad_vid)
    assert rep_bad.overall_performance.movement_accuracy_score < rep_good.overall_performance.movement_accuracy_score
    assert len(rep_bad.joint_specific_errors) > 0
    assert any(e.joint_name == "left_elbow" for e in rep_bad.joint_specific_errors)
    assert len(rep_bad.timestamped_correction_events) > 0


def test_temporal_alignment_different_start_and_duration(tmp_path: Path):
    ref_vid = _create_synthetic_mp4(tmp_path / "ref_short.mp4", duration_sec=2.0, with_audio=False)
    stu_vid = _create_synthetic_mp4(tmp_path / "stu_long.mp4", duration_sec=3.0, with_audio=False)

    storage = tmp_path / "profiles"
    ref_res = ReferenceAnalyzer(
        storage_dir=storage,
        pose_extractor=PoseSequenceExtractor(tracker=ConfigurableMockTracker(speed_scale=1.0)),
    ).analyze_and_build(ref_vid, dancer_name="Guru", genre="western_freestyle")

    eng = DanceComparisonEngine(
        pose_extractor=PoseSequenceExtractor(tracker=ConfigurableMockTracker(speed_scale=1.3, start_delay_frames=5)),
        profile_storage_dir=storage,
    )
    report = eng.compare_by_profile_id(ref_res.profile_id, stu_vid)

    assert report.temporal_alignment.tempo_ratio > 1.2
    assert report.temporal_alignment.total_aligned_pairs >= 30
    assert report.spatial_similarity.normalized_geometry_score >= 70.0


def test_orientation_error_preserved_despite_procrustes(tmp_path: Path):
    ref_vid = _create_synthetic_mp4(tmp_path / "ref_ori.mp4", duration_sec=2.0, with_audio=False)
    stu_vid = _create_synthetic_mp4(tmp_path / "stu_ori.mp4", duration_sec=2.0, with_audio=False)

    storage = tmp_path / "profiles"
    ref_res = ReferenceAnalyzer(
        storage_dir=storage,
        pose_extractor=PoseSequenceExtractor(tracker=ConfigurableMockTracker(yaw_rotate_deg=0.0)),
    ).analyze_and_build(ref_vid, dancer_name="Guru", genre="kathak")

    # Student rotated 90 degrees relative to camera, identical limb geometry
    eng = DanceComparisonEngine(
        pose_extractor=PoseSequenceExtractor(tracker=ConfigurableMockTracker(yaw_rotate_deg=90.0)),
        profile_storage_dir=storage,
    )
    report = eng.compare_by_profile_id(ref_res.profile_id, stu_vid)

    # Procrustes geometry remains high, but body orientation error is clearly detected
    assert report.spatial_similarity.normalized_geometry_score >= 90.0
    assert report.body_orientation.mean_torso_facing_error_deg >= 75.0
    assert report.body_orientation.orientation_similarity_score < 50.0


def test_occlusion_not_scored_as_zero_error(tmp_path: Path):
    ref_vid = _create_synthetic_mp4(tmp_path / "ref_occ.mp4", duration_sec=2.0, with_audio=False)
    stu_vid = _create_synthetic_mp4(tmp_path / "stu_occ.mp4", duration_sec=2.0, with_audio=False)

    storage = tmp_path / "profiles"
    ref_res = ReferenceAnalyzer(
        storage_dir=storage,
        pose_extractor=PoseSequenceExtractor(tracker=ConfigurableMockTracker()),
    ).analyze_and_build(ref_vid, dancer_name="Guru", genre="kathak")

    # Occlude frames 5..20 (a large block beyond max_interpolation_gap=3)
    occluded = set(range(5, 21))
    eng = DanceComparisonEngine(
        pose_extractor=PoseSequenceExtractor(tracker=ConfigurableMockTracker(occlude_frames=occluded)),
        profile_storage_dir=storage,
    )
    report = eng.compare_by_profile_id(ref_res.profile_id, stu_vid)

    assert report.confidence_scores.occluded_frames_excluded > 0
    assert report.confidence_scores.student_valid_frame_ratio < 0.75
    assert report.confidence_scores.overall_confidence < 85.0
    assert report.rhythm_alignment.student_has_audio is False
    assert report.rhythm_alignment.beat_alignment_score is None


def test_real_sample_videos_if_present(tmp_path: Path):
    samples_dir = Path(__file__).resolve().parents[2] / "frontend" / "public" / "samples"
    ref_sample = samples_dir / "sample_kathak_after_clean.mp4"
    stu_sample = samples_dir / "sample_kathak_before_clean.mp4"
    if not (ref_sample.exists() and stu_sample.exists()):
        pytest.skip("Sample MP4 files not present.")

    storage = tmp_path / "sample_profiles"
    # Use MediaPipe-only YoloMediaPipePoseTracker (with non-existent yolo path to avoid loading torch/YOLO in unit test)
    from app.pipeline.qwen_pose_corrector import YoloMediaPipePoseTracker

    mp_tracker_ref = YoloMediaPipePoseTracker(yolo_weights_path="nonexistent_yolo.pt")
    mp_tracker_stu = YoloMediaPipePoseTracker(yolo_weights_path="nonexistent_yolo.pt")

    ref_res = ReferenceAnalyzer(
        storage_dir=storage,
        pose_extractor=PoseSequenceExtractor(tracker=mp_tracker_ref),
    ).analyze_and_build(ref_sample, dancer_name="Sample Master", genre="kathak")

    eng = DanceComparisonEngine(
        pose_extractor=PoseSequenceExtractor(tracker=mp_tracker_stu),
        profile_storage_dir=storage,
    )
    report = eng.compare_by_profile_id(ref_res.profile_id, stu_sample)

    assert report.status == "COMPARISON_COMPLETE"
    assert report.overall_performance.reference_duration_sec > 0
    assert report.overall_performance.student_duration_sec > 0
    assert 0.0 <= report.overall_performance.movement_accuracy_score <= 100.0
    assert 0.0 <= report.confidence_scores.overall_confidence <= 100.0
