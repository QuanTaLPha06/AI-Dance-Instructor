"""
Reference Profile Builder & Persistence Manager.

Separates human-readable/queryable JSON metadata from compressed binary NumPy (.npz)
pose tensors, computes integrity checksums, and maintains a versioned profile index.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

from app.pipeline.movement_segmenter import MovementSegment, SegmentationSummary
from app.pipeline.pose_sequence_extractor import PoseSequenceResult
from app.pipeline.reference_validator import CURRENT_SCHEMA_VERSION, ReferenceValidator
from app.pipeline.video_preprocessor import SamplingPlan, VideoProbeMetadata

logger = logging.getLogger("aidance.reference_profile_builder")

DEFAULT_REFERENCE_DIR = Path(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "reference_profiles"))
)


class QualityMetrics(BaseModel):
    total_frames: int
    valid_frames: int
    valid_frame_ratio: float
    mean_confidence: float
    interpolated_frames: int
    occluded_frames_count: int


class AudioRhythmSummary(BaseModel):
    has_audio: bool
    musical_beats_count: int
    musical_beats_sec: List[float] = Field(default_factory=list)
    velocity_peaks_count: int
    estimated_tempo_bpm: Optional[float] = None


class ReferenceProfileMetadata(BaseModel):
    schema_version: str = CURRENT_SCHEMA_VERSION
    status: str = "REFERENCE_READY"
    profile_id: str
    dancer_name: str
    genre: str
    notes: str = ""
    created_at: str
    source_video: VideoProbeMetadata
    sampling_plan: SamplingPlan
    quality_metrics: QualityMetrics
    audio_rhythm: AudioRhythmSummary
    joint_angle_names: List[str]
    segments: List[MovementSegment]
    binary_pose_path: str
    binary_sha256: str
    binary_size_bytes: int


class ReferenceProfileBuilder:
    """
    Builds and persists compressed .npz binary pose archives alongside separate JSON metadata.
    """

    def __init__(self, storage_dir: Optional[str | Path] = None):
        self.storage_dir = Path(storage_dir) if storage_dir else DEFAULT_REFERENCE_DIR
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.storage_dir / "reference_profiles_index.json"

    @staticmethod
    def _estimate_tempo_bpm(beats_sec: np.ndarray) -> Optional[float]:
        if len(beats_sec) < 2:
            return None
        intervals = np.diff(beats_sec)
        valid_intervals = intervals[(intervals > 0.2) & (intervals < 2.5)]
        if len(valid_intervals) == 0:
            return None
        median_ibi = float(np.median(valid_intervals))
        return round(60.0 / median_ibi, 2) if median_ibi > 0 else None

    def _read_index(self) -> Dict[str, Any]:
        if not self.index_path.exists():
            return {}
        try:
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _write_index(self, index_data: Dict[str, Any]) -> None:
        self.index_path.write_text(json.dumps(index_data, indent=2), encoding="utf-8")

    def build_and_save(
        self,
        profile_id: str,
        dancer_name: str,
        genre: str,
        notes: str,
        probe_meta: VideoProbeMetadata,
        sampling_plan: SamplingPlan,
        pose_seq: PoseSequenceResult,
        segmentation: SegmentationSummary,
        musical_beats: np.ndarray,
    ) -> Tuple[Path, Path, ReferenceProfileMetadata]:
        """
        Writes binary pose arrays to `<profile_id>_pose.npz` and metadata to `<profile_id>_metadata.json`.
        """
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        npz_path = self.storage_dir / f"{profile_id}_pose.npz"
        meta_path = self.storage_dir / f"{profile_id}_metadata.json"

        beats_arr = np.asarray(musical_beats, dtype=np.float32)
        peaks_arr = np.asarray(segmentation.velocity_peaks_sec, dtype=np.float32)

        np.savez_compressed(
            str(npz_path),
            landmarks_3d=pose_seq.landmarks_3d.astype(np.float32),
            landmarks_2d=pose_seq.landmarks_2d.astype(np.float32),
            landmark_confidence=pose_seq.landmark_confidence.astype(np.float32),
            timestamps_sec=pose_seq.timestamps_sec.astype(np.float32),
            valid_frame_mask=pose_seq.valid_frame_mask.astype(bool),
            yolo_confidences=pose_seq.yolo_confidences.astype(np.float32),
            joint_angles=pose_seq.joint_angles.astype(np.float32),
            biomechanical_features=pose_seq.biomechanical_features.astype(np.float32),
            musical_beats=beats_arr,
            velocity_peaks_sec=peaks_arr,
            fps=np.array([sampling_plan.target_fps], dtype=np.float32),
            duration_sec=np.array([probe_meta.duration_sec], dtype=np.float32),
        )

        binary_sha256 = ReferenceValidator.compute_sha256(npz_path)
        binary_size = npz_path.stat().st_size

        total_frames = int(len(pose_seq.landmarks_3d))
        valid_frames = int(np.sum(pose_seq.valid_frame_mask))

        metadata = ReferenceProfileMetadata(
            schema_version=CURRENT_SCHEMA_VERSION,
            status="REFERENCE_READY",
            profile_id=profile_id,
            dancer_name=dancer_name,
            genre=genre,
            notes=notes,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            source_video=probe_meta,
            sampling_plan=sampling_plan,
            quality_metrics=QualityMetrics(
                total_frames=total_frames,
                valid_frames=valid_frames,
                valid_frame_ratio=pose_seq.valid_frame_ratio,
                mean_confidence=pose_seq.mean_confidence,
                interpolated_frames=pose_seq.interpolated_frames,
                occluded_frames_count=len(pose_seq.occluded_frame_indices),
            ),
            audio_rhythm=AudioRhythmSummary(
                has_audio=probe_meta.has_audio,
                musical_beats_count=int(len(beats_arr)),
                musical_beats_sec=[round(float(b), 4) for b in beats_arr],
                velocity_peaks_count=int(len(peaks_arr)),
                estimated_tempo_bpm=self._estimate_tempo_bpm(beats_arr),
            ),
            joint_angle_names=pose_seq.joint_angle_names,
            segments=segmentation.segments,
            binary_pose_path=str(npz_path),
            binary_sha256=binary_sha256,
            binary_size_bytes=binary_size,
        )

        meta_path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")

        # Update index
        index = self._read_index()
        index[profile_id] = {
            "profile_id": profile_id,
            "schema_version": CURRENT_SCHEMA_VERSION,
            "status": metadata.status,
            "dancer_name": dancer_name,
            "genre": genre,
            "duration_sec": probe_meta.duration_sec,
            "total_frames": total_frames,
            "segment_count": len(segmentation.segments),
            "metadata_path": str(meta_path),
            "binary_pose_path": str(npz_path),
            "created_at": metadata.created_at,
        }
        self._write_index(index)

        logger.info(
            "reference_profile_built",
            extra={
                "profile_id": profile_id,
                "frames": total_frames,
                "segments": len(segmentation.segments),
                "binary_bytes": binary_size,
            },
        )
        return meta_path, npz_path, metadata

    def load_profile(self, profile_id: str) -> Tuple[ReferenceProfileMetadata, Dict[str, np.ndarray]]:
        meta_path = self.storage_dir / f"{profile_id}_metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Reference profile metadata not found for '{profile_id}'.")

        metadata = ReferenceProfileMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
        npz_path = Path(metadata.binary_pose_path)
        if not npz_path.exists():
            npz_path = self.storage_dir / f"{profile_id}_pose.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Reference binary archive not found for '{profile_id}'.")

        arrays: Dict[str, np.ndarray] = {}
        with np.load(str(npz_path), allow_pickle=False) as data:
            for key in data.files:
                arrays[key] = data[key]

        return metadata, arrays
