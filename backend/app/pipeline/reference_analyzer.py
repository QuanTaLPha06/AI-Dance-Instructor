"""
Reference Video Ingestion & Analysis Orchestrator (Stage 1 of Two-Stage Dance Comparison).

Ingests an instructor dance video or Reel (<= 30 seconds), validates it,
streams normalized frames through YOLO + MediaPipe, extracts 33 landmarks + confidence +
joint angles + 50D biomechanical features, extracts musical beats & velocity peaks,
segments the choreography, persists a compressed reference profile, and validates it
to guarantee a REFERENCE_READY output.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np
from pydantic import BaseModel

from app.core.config import get_settings
from app.pipeline.beat_tracker import extract_musical_beats
from app.pipeline.movement_segmenter import MovementSegmenter
from app.pipeline.pose_sequence_extractor import PoseSequenceExtractor
from app.pipeline.reference_profile_builder import ReferenceProfileBuilder, ReferenceProfileMetadata
from app.pipeline.reference_validator import ReferenceValidator, ValidationResult
from app.pipeline.video_preprocessor import VideoPreprocessor

logger = logging.getLogger("aidance.reference_analyzer")


class ReferenceIngestionResult(BaseModel):
    status: str
    profile_id: str
    metadata_path: str
    binary_pose_path: str
    metadata: ReferenceProfileMetadata
    validation: ValidationResult
    execution_time_sec: float


class ReferenceAnalyzer:
    """
    End-to-end Stage 1 Reference Dance Profile ingestion pipeline.
    """

    def __init__(
        self,
        storage_dir: Optional[str | Path] = None,
        preprocessor: Optional[VideoPreprocessor] = None,
        pose_extractor: Optional[PoseSequenceExtractor] = None,
        segmenter: Optional[MovementSegmenter] = None,
        validator: Optional[ReferenceValidator] = None,
    ):
        self.preprocessor = preprocessor or VideoPreprocessor(
            max_duration_sec=get_settings().max_video_duration_sec
        )
        self.pose_extractor = pose_extractor or PoseSequenceExtractor()
        self.segmenter = segmenter or MovementSegmenter()
        self.builder = ReferenceProfileBuilder(storage_dir=storage_dir)
        self.validator = validator or ReferenceValidator()

    @staticmethod
    def _deterministic_profile_id(video_path: str | Path, dancer_name: str, genre: str) -> str:
        """
        Generates a deterministic profile ID from video content SHA-256 + dancer + genre.
        """
        hasher = hashlib.sha256()
        with open(video_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        hasher.update(f"|{dancer_name.strip().lower()}|{genre.strip().lower()}".encode("utf-8"))
        return f"ref_{hasher.hexdigest()[:12]}"

    def analyze_and_build(
        self,
        video_path: str | Path,
        dancer_name: str = "Instructor",
        genre: str = "kathak",
        notes: str = "",
        profile_id: Optional[str] = None,
    ) -> ReferenceIngestionResult:
        t0 = time.perf_counter()
        v_path = Path(video_path)

        # 1. Validate file signature, codecs, dimensions, duration (<= 30s), and frame count
        probe_meta = self.preprocessor.probe_and_validate(v_path)
        sampling_plan = self.preprocessor.compute_sampling_plan(probe_meta)
        pid = profile_id or self._deterministic_profile_id(v_path, dancer_name, genre)

        # 2. Extract audio (if present) in scoped temp dir + stream frames in O(1) memory
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = os.path.join(tmpdir, f"{pid}_audio.wav")
            extracted_wav = self.preprocessor.extract_audio_wav(v_path, probe_meta, wav_path)

            if extracted_wav is not None:
                musical_beats = extract_musical_beats(extracted_wav)
            else:
                musical_beats = np.array([], dtype=np.float32)

            frame_stream = self.preprocessor.stream_normalized_frames(v_path, probe_meta, sampling_plan)
            pose_seq = self.pose_extractor.extract_from_stream(frame_stream)

        # 3. Segment choreography into movement phrases & extract velocity peaks
        segmentation = self.segmenter.segment(
            landmarks_3d=pose_seq.landmarks_3d,
            timestamps_sec=pose_seq.timestamps_sec,
            joint_angles=pose_seq.joint_angles,
            joint_angle_names=pose_seq.joint_angle_names,
            fps=sampling_plan.target_fps,
            musical_beats=musical_beats,
        )

        # 4. Persist metadata JSON & compressed binary .npz separately
        meta_path, npz_path, metadata = self.builder.build_and_save(
            profile_id=pid,
            dancer_name=dancer_name,
            genre=genre,
            notes=notes,
            probe_meta=probe_meta,
            sampling_plan=sampling_plan,
            pose_seq=pose_seq,
            segmentation=segmentation,
            musical_beats=musical_beats,
        )

        # 5. Validate final reference profile
        validation = self.validator.validate_profile_files(meta_path, npz_path)
        if not validation.is_valid:
            metadata.status = "INVALID"
            meta_path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
            raise ValueError(f"Generated reference profile failed validation: {validation.errors}")

        elapsed = round(time.perf_counter() - t0, 3)
        logger.info(
            "reference_ingestion_complete",
            extra={"profile_id": pid, "status": validation.status, "elapsed_sec": elapsed},
        )

        return ReferenceIngestionResult(
            status=validation.status,
            profile_id=pid,
            metadata_path=str(meta_path),
            binary_pose_path=str(npz_path),
            metadata=metadata,
            validation=validation,
            execution_time_sec=elapsed,
        )
