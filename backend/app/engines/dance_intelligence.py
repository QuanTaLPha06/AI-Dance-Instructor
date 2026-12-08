"""
Engine 1: Dance Intelligence Engine.
Owns video validation/preprocessing, pose extraction, movement segmentation,
reference profiling, and FastDTW temporal alignment. Independent of criticism and rendering.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.core.config import get_settings
from app.pipeline.dtw_aligner import DTWAlignerEngine
from app.pipeline.movement_segmenter import MovementSegmenter, SegmentationSummary
from app.pipeline.pose_sequence_extractor import PoseSequenceExtractor, PoseSequenceResult
from app.pipeline.procrustes_normalizer import ProcrustesNormalizer
from app.pipeline.reference_analyzer import ReferenceAnalyzer, ReferenceIngestionResult
from app.pipeline.reference_profile_builder import ReferenceProfileBuilder, ReferenceProfileMetadata
from app.pipeline.video_preprocessor import SamplingPlan, VideoPreprocessor, VideoProbeMetadata


class DanceIntelligenceEngine:
    """Facade for Stage 1 & Temporal Alignment intelligence."""

    def __init__(
        self,
        storage_dir: Optional[str | Path] = None,
        preprocessor: Optional[VideoPreprocessor] = None,
        pose_extractor: Optional[PoseSequenceExtractor] = None,
        segmenter: Optional[MovementSegmenter] = None,
    ):
        self.preprocessor = preprocessor or VideoPreprocessor(
            max_duration_sec=get_settings().max_video_duration_sec
        )
        self.pose_extractor = pose_extractor or PoseSequenceExtractor()
        self.segmenter = segmenter or MovementSegmenter()
        self.profile_builder = ReferenceProfileBuilder(storage_dir=storage_dir)
        self.reference_analyzer = ReferenceAnalyzer(
            storage_dir=storage_dir,
            preprocessor=self.preprocessor,
            pose_extractor=self.pose_extractor,
            segmenter=self.segmenter,
        )

    def build_reference_profile(
        self,
        video_path: str | Path,
        dancer_name: str = "Instructor",
        genre: str = "kathak",
        notes: str = "",
        profile_id: Optional[str] = None,
    ) -> ReferenceIngestionResult:
        return self.reference_analyzer.analyze_and_build(
            video_path=video_path,
            dancer_name=dancer_name,
            genre=genre,
            notes=notes,
            profile_id=profile_id,
        )

    def load_reference_profile(
        self, profile_id: str
    ) -> Tuple[ReferenceProfileMetadata, Dict[str, np.ndarray]]:
        return self.profile_builder.load_profile(profile_id)

    def extract_student_sequence(
        self, video_path: str | Path
    ) -> Tuple[VideoProbeMetadata, SamplingPlan, PoseSequenceResult]:
        probe = self.preprocessor.probe_and_validate(video_path)
        plan = self.preprocessor.compute_sampling_plan(probe)
        seq = self.pose_extractor.extract_from_stream(
            self.preprocessor.stream_normalized_frames(video_path, probe, plan)
        )
        return probe, plan, seq

    @staticmethod
    def align_sequences(
        ref_features: np.ndarray,
        stu_features: np.ndarray,
    ) -> Tuple[float, List[Tuple[int, int]], np.ndarray]:
        return DTWAlignerEngine.align_joint_trajectories(ref_features, stu_features)

    @staticmethod
    def align_poses_3d(ref_lms: np.ndarray, stu_lms: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        return ProcrustesNormalizer.align_poses_3d(ref_lms, stu_lms)
