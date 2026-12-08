"""
Engine 2: Dance Criticism Engine.
Owns biomechanics comparison, 5-level severity classification, movement scoring,
confidence separation, and deterministic personalized feedback. Independent of rendering.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.core.config import get_settings
from app.infra.openrouter_client import OpenRouterCoachClient, get_enabled_openrouter_client
from app.pipeline.dance_comparison_engine import ComparisonReport, DanceComparisonEngine
from app.pipeline.dance_feedback_engine import (
    DanceFeedbackEngine,
    DanceFeedbackReport,
    LLMPhrasingFn,
    LLMSummaryFn,
)
from app.pipeline.pose_sequence_extractor import PoseSequenceResult
from app.pipeline.reference_profile_builder import ReferenceProfileMetadata
from app.pipeline.severity_classifier import JointSeverityAssessment, SeverityClassifier


class DanceCriticismEngine:
    """Facade for biomechanical comparison, 5-level severity, and deterministic feedback."""

    def __init__(
        self,
        profile_storage_dir: Optional[str | Path] = None,
        llm_phrasing_fn: Optional[LLMPhrasingFn] = None,
        llm_summary_fn: Optional[LLMSummaryFn] = None,
        llm_model_name: Optional[str] = None,
    ):
        self.comparison_engine = DanceComparisonEngine(profile_storage_dir=profile_storage_dir)
        if llm_phrasing_fn is None and llm_summary_fn is None:
            settings = get_settings()
            if settings.openrouter_enabled and not os.getenv("PYTEST_CURRENT_TEST"):
                coach_client = get_enabled_openrouter_client(settings)
                if coach_client is not None:
                    llm_phrasing_fn = coach_client.build_phrasing_fn()
                    llm_summary_fn = coach_client.generate_session_summary
                    llm_model_name = llm_model_name or coach_client.model
        self.feedback_engine = DanceFeedbackEngine(
            llm_phrasing_fn=llm_phrasing_fn,
            llm_summary_fn=llm_summary_fn,
            llm_model_name=llm_model_name,
        )

    def evaluate_extracted(
        self,
        ref_metadata: ReferenceProfileMetadata,
        ref_arrays: Dict[str, np.ndarray],
        stu_probe: Any,
        stu_plan: Any,
        stu_seq: PoseSequenceResult,
        stu_musical_beats: Optional[np.ndarray] = None,
        precomputed_warp_path: Optional[List[Tuple[int, int]]] = None,
        precomputed_dtw_distance: Optional[float] = None,
    ) -> Tuple[ComparisonReport, DanceFeedbackReport]:
        comparison = self.comparison_engine.compare_extracted_sequence(
            ref_metadata=ref_metadata,
            ref_arrays=ref_arrays,
            stu_probe=stu_probe,
            stu_plan=stu_plan,
            stu_seq=stu_seq,
            stu_musical_beats=stu_musical_beats,
            precomputed_warp_path=precomputed_warp_path,
            precomputed_dtw_distance=precomputed_dtw_distance,
        )
        feedback = self.feedback_engine.generate_feedback(comparison)
        return comparison, feedback

    @staticmethod
    def classify_joint_severity(
        genre: str,
        joint_name: str,
        angular_deviation_deg: Optional[float],
        detection_confidence: float = 1.0,
        is_missing: bool = False,
        use_temporal_smoothing: bool = False,
    ) -> JointSeverityAssessment:
        clf = SeverityClassifier(genre=genre)
        return clf.classify_joint(
            joint_name=joint_name,
            angular_deviation_deg=angular_deviation_deg,
            detection_confidence=detection_confidence,
            is_missing=is_missing,
            use_temporal_smoothing=use_temporal_smoothing,
        )
