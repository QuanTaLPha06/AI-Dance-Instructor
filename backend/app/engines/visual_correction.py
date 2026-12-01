"""
Engine 3: Visual Correction Engine.
Owns synchronized split-screen MP4 video composition, skeleton overlays,
severity annotations, and output retention management. Independent of ML scoring.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from app.pipeline.comparison_video_renderer import (
    ComparisonVideoRenderer,
    RenderConfig,
    RenderResult,
)
from app.pipeline.dance_comparison_engine import ComparisonReport
from app.pipeline.dance_feedback_engine import DanceFeedbackReport


class VisualCorrectionEngine:
    """Facade for synchronized comparison video rendering & retention cleanup."""

    def __init__(self):
        self.renderer = ComparisonVideoRenderer()

    def render_comparison_video(
        self,
        instructor_video_path: str | Path,
        student_video_path: str | Path,
        output_path: str | Path,
        warp_path: List[Tuple[int, int]],
        ref_arrays: Dict[str, np.ndarray],
        stu_landmarks_2d: np.ndarray,
        stu_timestamps_sec: np.ndarray,
        stu_joint_angles: np.ndarray,
        stu_valid_mask: np.ndarray,
        stu_landmark_confidence: np.ndarray,
        stu_scaled_size: Tuple[int, int],
        ref_scaled_size: Tuple[int, int],
        comparison_report: ComparisonReport,
        feedback_report: DanceFeedbackReport,
        config: Optional[RenderConfig] = None,
        cancel_event: Optional[threading.Event] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> RenderResult:
        return self.renderer.render(
            instructor_video_path=instructor_video_path,
            student_video_path=student_video_path,
            output_path=output_path,
            warp_path=warp_path,
            ref_arrays=ref_arrays,
            stu_landmarks_2d=stu_landmarks_2d,
            stu_timestamps_sec=stu_timestamps_sec,
            stu_joint_angles=stu_joint_angles,
            stu_valid_mask=stu_valid_mask,
            stu_landmark_confidence=stu_landmark_confidence,
            stu_scaled_size=stu_scaled_size,
            ref_scaled_size=ref_scaled_size,
            comparison_report=comparison_report,
            feedback_report=feedback_report,
            config=config,
            cancel_event=cancel_event,
            cancel_check=cancel_check,
        )

    @staticmethod
    def enforce_retention(output_dir: str | Path, max_age_hours: float = 24.0, max_files: int = 50) -> int:
        return ComparisonVideoRenderer.cleanup_expired_outputs(
            output_dir=output_dir,
            max_age_hours=max_age_hours,
            max_files=max_files,
        )
