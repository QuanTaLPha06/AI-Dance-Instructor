"""
Integration Tests for the Final Comparison Video Rendering Engine.

Covers:
1. All 3 rendering profiles: DETAILED_ANALYSIS, OVERLAY, SIDE_BY_SIDE.
2. Synchronized MP4 output validation (magic bytes, H.264 codec, dimensions, duration, audio muxing).
3. Cooperative cancellation via threading.Event (raises RenderingCancelledError, no partial output).
4. Output retention and cleanup policy (max_files and max_age_hours).
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from app.pipeline.comparison_video_renderer import (
    AudioMode,
    ComparisonVideoRenderer,
    RenderConfig,
    RenderingCancelledError,
    RenderProfile,
)
from app.pipeline.dance_comparison_engine import DanceComparisonEngine
from app.pipeline.dance_feedback_engine import DanceFeedbackEngine
from app.pipeline.dtw_aligner import DTWAlignerEngine
from app.pipeline.pose_sequence_extractor import PoseSequenceExtractor
from app.pipeline.reference_analyzer import ReferenceAnalyzer
from app.pipeline.video_preprocessor import VideoPreprocessor


def _create_synthetic_mp4(
    out_path: Path,
    duration_sec: float = 2.0,
    width: int = 320,
    height: int = 240,
    fps: int = 12,
    with_audio: bool = True,
) -> Path:
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc=duration={duration_sec}:size={width}x{height}:rate={fps}",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_sec}"])
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
    if with_audio:
        cmd.extend(["-c:a", "aac", "-shortest"])
    cmd.append(str(out_path))
    subprocess.run(cmd, check=True, timeout=30)
    return out_path


class _MockTracker:
    def __init__(self, elbow_offset: float = 0.0):
        self.elbow_offset = elbow_offset
        self.idx = 0

    def process_image(self, bgr_img: np.ndarray) -> Dict[str, Any]:
        t = self.idx * 0.25
        self.idx += 1
        h, w = bgr_img.shape[:2]

        lms_3d = np.zeros((33, 3), dtype=np.float32)
        lms_3d[0] = [0.0, -0.7, 0.0]
        lms_3d[11] = [-0.2, -0.4, 0.0]
        lms_3d[12] = [0.2, -0.4, 0.0]
        lms_3d[13] = [-0.35, -0.2 + 0.1 * np.sin(t), 0.05]
        lms_3d[14] = [0.35, -0.2 + 0.1 * np.cos(t), 0.05]
        lms_3d[15] = [-0.5 + self.elbow_offset, -0.05 - self.elbow_offset, 0.1]
        lms_3d[16] = [0.5, -0.05, 0.1]
        lms_3d[23] = [-0.15, 0.0, 0.0]
        lms_3d[24] = [0.15, 0.0, 0.0]
        lms_3d[25] = [-0.18, 0.4, 0.0]
        lms_3d[26] = [0.18, 0.4, 0.0]
        lms_3d[27] = [-0.18, 0.8, 0.0]
        lms_3d[28] = [0.18, 0.8, 0.0]

        lms_2d = (lms_3d[:, :2] + 1.0) * np.array([w * 0.5, h * 0.5], dtype=np.float32)
        return {
            "yolo_kpts": np.zeros((17, 3), dtype=np.float32),
            "yolo_bbox": [w * 0.2, h * 0.1, w * 0.8, h * 0.9],
            "yolo_confidence": 0.95,
            "mp_landmarks_3d": lms_3d,
            "mp_landmarks_2d": lms_2d.astype(np.float32),
            "mp_visibility": np.full((33,), 0.92, dtype=np.float32),
            "landmarks_detected": True,
            "frame_size": (w, h),
        }


def _prepare_pipeline_inputs(tmp_path: Path):
    inst_vid = _create_synthetic_mp4(tmp_path / "inst.mp4", duration_sec=2.0, with_audio=True)
    stu_vid = _create_synthetic_mp4(tmp_path / "stu.mp4", duration_sec=2.2, with_audio=True)
    storage = tmp_path / "profiles"

    ref_res = ReferenceAnalyzer(
        storage_dir=storage,
        pose_extractor=PoseSequenceExtractor(tracker=_MockTracker(elbow_offset=0.0)),
    ).analyze_and_build(inst_vid, dancer_name="Guru", genre="kathak")

    from app.pipeline.reference_profile_builder import ReferenceProfileBuilder
    ref_meta, ref_arrays = ReferenceProfileBuilder(storage).load_profile(ref_res.profile_id)

    pre = VideoPreprocessor(max_duration_sec=30.0)
    stu_probe = pre.probe_and_validate(stu_vid)
    stu_plan = pre.compute_sampling_plan(stu_probe)
    stu_seq = PoseSequenceExtractor(tracker=_MockTracker(elbow_offset=0.35)).extract_from_stream(
        pre.stream_normalized_frames(stu_vid, stu_probe, stu_plan)
    )

    comp = DanceComparisonEngine(
        pose_extractor=PoseSequenceExtractor(tracker=_MockTracker(elbow_offset=0.35)),
        profile_storage_dir=storage,
    ).compare_against_profile(ref_meta, ref_arrays, stu_vid)

    fb = DanceFeedbackEngine().generate_feedback(comp)
    _, warp_path, _ = DTWAlignerEngine.align_joint_trajectories(
        ref_arrays["biomechanical_features"], stu_seq.biomechanical_features
    )

    return inst_vid, stu_vid, ref_meta, ref_arrays, stu_seq, stu_plan, comp, fb, warp_path


@pytest.mark.parametrize(
    "profile, audio_mode, expected_audio",
    [
        (RenderProfile.DETAILED_ANALYSIS, AudioMode.AUTO, "instructor"),
        (RenderProfile.OVERLAY, AudioMode.NONE, "none"),
        (RenderProfile.SIDE_BY_SIDE, AudioMode.INSTRUCTOR, "instructor"),
    ],
)
def test_render_profiles_produce_validated_mp4(tmp_path: Path, profile, audio_mode, expected_audio):
    inst_vid, stu_vid, ref_meta, ref_arrays, stu_seq, stu_plan, comp, fb, warp_path = _prepare_pipeline_inputs(tmp_path)

    renderer = ComparisonVideoRenderer()
    out_mp4 = tmp_path / "published" / f"out_{profile.value}.mp4"

    res = renderer.render(
        instructor_video_path=inst_vid,
        student_video_path=stu_vid,
        output_path=out_mp4,
        warp_path=warp_path,
        ref_arrays=ref_arrays,
        stu_landmarks_2d=stu_seq.landmarks_2d,
        stu_timestamps_sec=stu_seq.timestamps_sec,
        stu_joint_angles=stu_seq.joint_angles,
        stu_valid_mask=stu_seq.valid_frame_mask,
        stu_landmark_confidence=stu_seq.landmark_confidence,
        stu_scaled_size=(stu_plan.scaled_width, stu_plan.scaled_height),
        ref_scaled_size=(ref_meta.sampling_plan.scaled_width, ref_meta.sampling_plan.scaled_height),
        comparison_report=comp,
        feedback_report=fb,
        config=RenderConfig(profile=profile, audio_mode=audio_mode, panel_width=320, panel_height=240, output_fps=12.0),
    )

    assert res.status == "RENDER_COMPLETE"
    assert res.profile == profile
    assert res.audio_source_used == expected_audio
    assert out_mp4.exists()
    assert res.file_size_bytes > 1000

    # Independently validate final MP4 via VideoPreprocessor
    probe = VideoPreprocessor().probe_and_validate(out_mp4)
    assert probe.video_codec == "h264"
    assert probe.display_width == 640
    assert probe.has_audio is (expected_audio != "none")


def test_rendering_cancellation_prevents_partial_output(tmp_path: Path):
    inst_vid, stu_vid, ref_meta, ref_arrays, stu_seq, stu_plan, comp, fb, warp_path = _prepare_pipeline_inputs(tmp_path)

    cancel_evt = threading.Event()
    cancel_evt.set()  # Cancel immediately

    renderer = ComparisonVideoRenderer()
    out_mp4 = tmp_path / "published" / "cancelled.mp4"

    with pytest.raises(RenderingCancelledError):
        renderer.render(
            instructor_video_path=inst_vid,
            student_video_path=stu_vid,
            output_path=out_mp4,
            warp_path=warp_path,
            ref_arrays=ref_arrays,
            stu_landmarks_2d=stu_seq.landmarks_2d,
            stu_timestamps_sec=stu_seq.timestamps_sec,
            stu_joint_angles=stu_seq.joint_angles,
            stu_valid_mask=stu_seq.valid_frame_mask,
            stu_landmark_confidence=stu_seq.landmark_confidence,
            stu_scaled_size=(stu_plan.scaled_width, stu_plan.scaled_height),
            ref_scaled_size=(ref_meta.sampling_plan.scaled_width, ref_meta.sampling_plan.scaled_height),
            comparison_report=comp,
            feedback_report=fb,
            config=RenderConfig(panel_width=320, panel_height=240),
            cancel_event=cancel_evt,
        )

    assert not out_mp4.exists()


def test_output_retention_and_cleanup_policy(tmp_path: Path):
    out_dir = tmp_path / "retention"
    out_dir.mkdir()

    f1 = out_dir / "old.mp4"
    f2 = out_dir / "mid.mp4"
    f3 = out_dir / "new.mp4"
    for f in (f1, f2, f3):
        f.write_bytes(b"dummy")

    old_time = time.time() - (48 * 3600)
    os.utime(f1, (old_time, old_time))
    os.utime(f2, (time.time() - 60, time.time() - 60))
    os.utime(f3, (time.time(), time.time()))

    removed = ComparisonVideoRenderer.cleanup_expired_outputs(out_dir, max_age_hours=24.0, max_files=1)
    assert removed == 2
    assert not f1.exists()
    assert not f2.exists()
    assert f3.exists()
