"""
Three Independent Engines Architecture for AiDance:
1. DanceIntelligenceEngine — Pose extraction, reference profiling, movement segmentation, temporal alignment.
2. DanceCriticismEngine    — Biomechanics, 5-level severity classification, scoring, confidence, feedback.
3. VisualCorrectionEngine  — Synchronized video composition, skeleton overlays, annotations, MP4 rendering.
"""

from app.engines.dance_intelligence import DanceIntelligenceEngine
from app.engines.dance_criticism import DanceCriticismEngine
from app.engines.visual_correction import VisualCorrectionEngine

__all__ = [
    "DanceIntelligenceEngine",
    "DanceCriticismEngine",
    "VisualCorrectionEngine",
]
