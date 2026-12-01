"""
Unit & Integration Test Suite for Stage 1 Reference Dance Ingestion Pipeline.

Tests:
1. VideoPreprocessor: magic-byte signature validation, ffprobe codec/duration/dimension checks,
   adaptive sampling, streaming FFmpeg frame decoding, and missing-audio handling.
2. PoseSequenceExtractor: occlusion gap interpolation, confidence preservation, 3D joint angles,
   and 50D biomechanical feature extraction.
3. MovementSegmenter: deterministic velocity-based choreography segmentation & peak extraction.
4. ReferenceProfileBuilder & ReferenceValidator: separate metadata/binary storage, SHA-256 checksum,
   schema versioning, and corruption/tampering detection.
5. End-to-End ReferenceAnalyzer & FastAPI `/api/v1/reference/ingest` integration tests.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.pipeline.movement_segmenter import MovementSegmenter
from app.pipeline.pose_sequence_extractor import PoseSequenceExtractor
from app.pipeline.reference_analyzer import ReferenceAnalyzer
from app.pipeline.reference_profile_builder import ReferenceProfileBuilder
from app.pipeline.reference_validator import CURRENT_SCHEMA_VERSION, ReferenceValidator
from app.pipeline.video_preprocessor import (
    SampledFrame,
    VideoPreprocessor,
    VideoValidationError,
)


def _create_synthetic_mp4(
    out_path: Path,
    duration_sec: float = 3.0,
    width: int = 320,
    height: int = 240,
    fps: int = 15,
    with_audio: bool = True,
) -> Path:
    """Generates a real H.264 MP4 test video using FFmpeg."""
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


class DeterministicMockTracker:
    """
    Deterministic pose tracker simulating realistic 33-landmark dance motion
    with configurable occlusion frames.
    """

    def __init__(self, occlude_frames: set[int] | None = None):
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

        # Build a coherent humanoid skeleton in 3D with sinusoidal arm/leg motion
        t = idx * 0.25
        lms_3d = np.zeros((33, 3), dtype=np.float32)
        lms_3d[0] = [0.0, -0.7, 0.0]     # Nose
        lms_3d[11] = [-0.2, -0.4, 0.0]   # L shoulder
        lms_3d[12] = [0.2, -0.4, 0.0]    # R shoulder
        lms_3d[13] = [-0.35, -0.2 + 0.12 * np.sin(t), 0.05]  # L elbow
        lms_3d[14] = [0.35, -0.2 + 0.12 * np.cos(t), 0.05]   # R elbow
        lms_3d[15] = [-0.5, -0.1 + 0.20 * np.sin(t), 0.1]    # L wrist
        lms_3d[16] = [0.5, -0.1 + 0.20 * np.cos(t), 0.1]     # R wrist
        lms_3d[23] = [-0.15, 0.0, 0.0]   # L hip
        lms_3d[24] = [0.15, 0.0, 0.0]    # R hip
        lms_3d[25] = [-0.18, 0.4, 0.0]   # L knee
        lms_3d[26] = [0.18, 0.4, 0.0]    # R knee
        lms_3d[27] = [-0.18, 0.8 + 0.08 * np.sin(t * 2), 0.0]  # L ankle
        lms_3d[28] = [0.18, 0.8 + 0.08 * np.cos(t * 2), 0.0]   # R ankle

        lms_2d = (lms_3d[:, :2] + 1.0) * np.array([w * 0.5, h * 0.5], dtype=np.float32)
        vis = np.full((33,), 0.92, dtype=np.float32)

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


def test_reject_spoofed_and_invalid_video_files(tmp_path: Path):
    pre = VideoPreprocessor()

    # 1. Spoofed .mp4 containing plain text
    fake_mp4 = tmp_path / "spoofed.mp4"
    fake_mp4.write_text("not a real video file at all", encoding="utf-8")
    with pytest.raises(VideoValidationError, match="signature"):
        pre.probe_and_validate(fake_mp4)

    # 2. Empty / tiny file
    tiny = tmp_path / "tiny.mp4"
    tiny.write_bytes(b"\x00\x00\x00")
    with pytest.raises(VideoValidationError, match="too small"):
        pre.probe_and_validate(tiny)

    # 3. Missing file
    with pytest.raises(VideoValidationError, match="does not exist"):
        pre.probe_and_validate(tmp_path / "missing.mp4")


def test_reject_overlength_video(tmp_path: Path):
    pre = VideoPreprocessor(max_duration_sec=2.0)
    long_vid = _create_synthetic_mp4(tmp_path / "too_long.mp4", duration_sec=3.0, with_audio=False)
    with pytest.raises(VideoValidationError, match="exceeds maximum"):
        pre.probe_and_validate(long_vid)


def test_streaming_preprocessing_and_missing_audio(tmp_path: Path):
    pre = VideoPreprocessor(max_duration_sec=30.0, max_scaled_width=320)
    silent_vid = _create_synthetic_mp4(tmp_path / "silent.mp4", duration_sec=2.0, width=400, height=300, fps=15, with_audio=False)

    meta = pre.probe_and_validate(silent_vid)
    assert meta.video_codec == "h264"
    assert meta.has_audio is False
    assert meta.display_width == 400
    assert meta.display_height == 300

    plan = pre.compute_sampling_plan(meta)
    assert plan.scaled_width <= 320
    assert plan.scaled_width % 2 == 0
    assert plan.scaled_height % 2 == 0

    # Audio extraction returns None cleanly
    wav_out = pre.extract_audio_wav(silent_vid, meta, tmp_path / "audio.wav")
    assert wav_out is None

    # Streaming frame generator yields exact BGR24 frames
    frames = list(pre.stream_normalized_frames(silent_vid, meta, plan))
    assert len(frames) >= 20
    assert frames[0].bgr_frame.shape == (plan.scaled_height, plan.scaled_width, 3)
    assert frames[1].timestamp_sec > frames[0].timestamp_sec


def test_pose_sequence_extractor_occlusion_and_features():
    tracker = DeterministicMockTracker(occlude_frames={3, 4})  # 2-frame occlusion gap
    extractor = PoseSequenceExtractor(tracker=tracker, max_interpolation_gap=3)

    dummy_frames = [
        SampledFrame(sample_index=i, timestamp_sec=round(i / 15.0, 4), bgr_frame=np.zeros((120, 160, 3), dtype=np.uint8))
        for i in range(15)
    ]
    res = extractor.extract_from_stream(iter(dummy_frames))

    assert res.landmarks_3d.shape == (15, 33, 3)
    assert res.landmarks_2d.shape == (15, 33, 2)
    assert res.landmark_confidence.shape == (15, 33)
    assert res.joint_angles.shape == (15, 7)
    assert res.biomechanical_features.shape == (15, 50)
    assert res.interpolated_frames == 2
    assert res.occluded_frame_indices == [3, 4]
    # Interpolated frames should now have non-zero 3D landmarks
    assert np.any(res.landmarks_3d[3] != 0)
    assert np.all(np.isfinite(res.biomechanical_features))


def test_movement_segmenter_deterministic():
    tracker = DeterministicMockTracker()
    extractor = PoseSequenceExtractor(tracker=tracker)
    dummy_frames = [
        SampledFrame(sample_index=i, timestamp_sec=round(i / 15.0, 4), bgr_frame=np.zeros((120, 160, 3), dtype=np.uint8))
        for i in range(60)  # 4 seconds
    ]
    pose_res = extractor.extract_from_stream(iter(dummy_frames))

    segmenter = MovementSegmenter(min_segment_sec=1.0, max_segment_sec=3.0)
    summary = segmenter.segment(
        landmarks_3d=pose_res.landmarks_3d,
        timestamps_sec=pose_res.timestamps_sec,
        joint_angles=pose_res.joint_angles,
        joint_angle_names=pose_res.joint_angle_names,
        fps=15.0,
        musical_beats=np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5], dtype=np.float32),
    )

    assert len(summary.segments) >= 1
    assert summary.segments[0].start_frame == 0
    assert summary.segments[-1].end_frame == 59
    for seg in summary.segments:
        assert seg.energy_level in {"low", "medium", "high"}
        assert len(seg.dominant_joints) == 2


def test_end_to_end_reference_analyzer_and_validator(tmp_path: Path):
    vid_path = _create_synthetic_mp4(tmp_path / "instructor_reel.mp4", duration_sec=3.0, with_audio=True)
    storage_dir = tmp_path / "ref_profiles"

    analyzer = ReferenceAnalyzer(
        storage_dir=storage_dir,
        pose_extractor=PoseSequenceExtractor(tracker=DeterministicMockTracker()),
    )
    result = analyzer.analyze_and_build(
        video_path=vid_path,
        dancer_name="Guru Test",
        genre="kathak",
        notes="Stage 1 test",
    )

    assert result.status == "REFERENCE_READY"
    assert result.validation.is_valid is True
    assert result.metadata.schema_version == CURRENT_SCHEMA_VERSION
    assert result.metadata.audio_rhythm.has_audio is True
    assert Path(result.metadata_path).exists()
    assert Path(result.binary_pose_path).exists()

    # Deterministic ID check: re-running same video produces identical profile_id
    analyzer2 = ReferenceAnalyzer(
        storage_dir=storage_dir,
        pose_extractor=PoseSequenceExtractor(tracker=DeterministicMockTracker()),
    )
    result2 = analyzer2.analyze_and_build(video_path=vid_path, dancer_name="Guru Test", genre="kathak")
    assert result2.profile_id == result.profile_id

    # Tampering check: corrupting metadata checksum must fail validation
    meta_json = json.loads(Path(result.metadata_path).read_text(encoding="utf-8"))
    meta_json["binary_sha256"] = "0" * 64
    Path(result.metadata_path).write_text(json.dumps(meta_json), encoding="utf-8")

    val = ReferenceValidator().validate_profile_files(result.metadata_path)
    assert val.is_valid is False
    assert val.status == "INVALID"
    assert any("checksum" in e.lower() for e in val.errors)


def test_fastapi_reference_ingest_endpoint_validation_error():
    client = TestClient(app)
    resp = client.post(
        "/api/v1/reference/ingest",
        files={"video": ("fake.mp4", b"this is not a video", "video/mp4")},
        data={"dancer_name": "Test", "genre": "kathak"},
    )
    assert resp.status_code == 400
    assert "signature" in resp.json()["detail"].lower()
