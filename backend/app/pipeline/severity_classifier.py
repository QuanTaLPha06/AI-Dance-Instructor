"""
Explainable 5-Level Biomechanical Severity Classification System for AiDance.

Levels & Color Palette:
- LEVEL 0: EXCELLENT — Green (#10B981)        [0° – 5°]
- LEVEL 1: MINOR     — Light Green (#84CC16)  (> 5° – 12°]
- LEVEL 2: MODERATE  — Yellow/Orange (#F59E0B) (> 12° – 20°]
- LEVEL 3: SEVERE    — Orange-Red (#F97316)   (> 20° – 30°]
- LEVEL 4: CRITICAL  — Red (#EF4444)          (> 30°)

Features:
- Configurable thresholds per dance genre and per joint.
- Angular deviation normalization & optional landmark positional error assessment.
- Confidence-aware classification (uncertain detections are never classified as CRITICAL).
- Separate severity and detection confidence fields in JSON output.
- Temporal smoothing + hysteresis anti-flicker state machine across consecutive frames.
- Movement duration and persistence tracking.
- Missing landmark handling & structured correction recommendations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field


class SeverityLevel(IntEnum):
    MISSING = -1
    EXCELLENT = 0
    MINOR = 1
    MODERATE = 2
    SEVERE = 3
    CRITICAL = 4


SEVERITY_METADATA: Dict[int, Dict[str, Any]] = {
    SeverityLevel.MISSING: {
        "label": "MISSING",
        "color_name": "Gray",
        "color_hex": "#9CA3AF",
        "color_bgr": (175, 163, 156),
    },
    SeverityLevel.EXCELLENT: {
        "label": "EXCELLENT",
        "color_name": "Green",
        "color_hex": "#10B981",
        "color_bgr": (129, 185, 16),
    },
    SeverityLevel.MINOR: {
        "label": "MINOR",
        "color_name": "Light Green",
        "color_hex": "#84CC16",
        "color_bgr": (22, 204, 132),
    },
    SeverityLevel.MODERATE: {
        "label": "MODERATE",
        "color_name": "Yellow/Orange",
        "color_hex": "#F59E0B",
        "color_bgr": (11, 158, 245),
    },
    SeverityLevel.SEVERE: {
        "label": "SEVERE",
        "color_name": "Orange-Red",
        "color_hex": "#F97316",
        "color_bgr": (22, 115, 249),
    },
    SeverityLevel.CRITICAL: {
        "label": "CRITICAL",
        "color_name": "Red",
        "color_hex": "#EF4444",
        "color_bgr": (68, 68, 239),
    },
}


class JointThresholdConfig(BaseModel):
    """Upper-bound angular deviation thresholds (degrees) for levels 0..3; > severe_max is Critical."""
    excellent_max_deg: float = 5.0
    minor_max_deg: float = 12.0
    moderate_max_deg: float = 20.0
    severe_max_deg: float = 30.0
    hysteresis_deg: float = 1.5
    positional_error_weight_deg: float = 15.0  # Converts normalized positional error [0..1] to deg-equivalent

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (self.excellent_max_deg, self.minor_max_deg, self.moderate_max_deg, self.severe_max_deg)


# Genre-specific and joint-specific default threshold overrides
DEFAULT_THRESHOLDS = JointThresholdConfig()

GENRE_JOINT_THRESHOLDS: Dict[str, Dict[str, JointThresholdConfig]] = {
    "kathak": {
        "default": JointThresholdConfig(excellent_max_deg=5.0, minor_max_deg=12.0, moderate_max_deg=20.0, severe_max_deg=30.0),
        "spine_torso": JointThresholdConfig(excellent_max_deg=4.0, minor_max_deg=9.0, moderate_max_deg=15.0, severe_max_deg=24.0),
        "left_elbow": JointThresholdConfig(excellent_max_deg=5.0, minor_max_deg=11.0, moderate_max_deg=18.0, severe_max_deg=28.0),
        "right_elbow": JointThresholdConfig(excellent_max_deg=5.0, minor_max_deg=11.0, moderate_max_deg=18.0, severe_max_deg=28.0),
    },
    "indian_classical": {
        "default": JointThresholdConfig(excellent_max_deg=5.0, minor_max_deg=12.0, moderate_max_deg=20.0, severe_max_deg=30.0),
        "left_knee": JointThresholdConfig(excellent_max_deg=5.0, minor_max_deg=10.0, moderate_max_deg=17.0, severe_max_deg=26.0),
        "right_knee": JointThresholdConfig(excellent_max_deg=5.0, minor_max_deg=10.0, moderate_max_deg=17.0, severe_max_deg=26.0),
    },
    "western_freestyle": {
        "default": JointThresholdConfig(excellent_max_deg=7.0, minor_max_deg=15.0, moderate_max_deg=24.0, severe_max_deg=35.0),
    },
}


class JointSeverityAssessment(BaseModel):
    """Consistent JSON-serializable severity output for a single joint evaluation."""
    joint_name: str
    severity_level: int
    severity_label: str
    color_name: str
    color_hex: str
    color_bgr: Tuple[int, int, int]
    raw_angular_deviation_deg: float
    smoothed_angular_deviation_deg: float
    normalized_deviation: float
    positional_error: float = 0.0
    effective_deviation_deg: float
    measured_deg: Optional[float] = None
    target_deg: Optional[float] = None
    # Confidence kept strictly separate from severity
    detection_confidence: float
    is_uncertain: bool = False
    is_missing: bool = False
    # Persistence & duration
    persistence_frames: int = 1
    persistence_duration_sec: float = 0.0
    recommendation: Optional[str] = None


class CorrectionRecommendation(BaseModel):
    joint_name: str
    severity_level: int
    severity_label: str
    color_hex: str
    measured_deg: float
    target_deg: float
    deviation_deg: float
    detection_confidence: float
    persistence_duration_sec: float
    priority_score: float
    cue: str


@dataclass
class _JointTemporalState:
    smoothed_deg: Optional[float] = None
    current_level: int = SeverityLevel.EXCELLENT
    non_excellent_streak: int = 0
    non_excellent_duration_sec: float = 0.0


class SeverityClassifier:
    """
    Stateful, confidence-aware, hysteresis-stabilized 5-level severity classifier.
    """

    def __init__(
        self,
        genre: str = "kathak",
        ema_alpha: float = 0.45,
        min_confidence_threshold: float = 0.35,
        custom_thresholds: Optional[Dict[str, JointThresholdConfig]] = None,
    ):
        self.genre = genre.lower().strip()
        self.ema_alpha = float(np.clip(ema_alpha, 0.05, 1.0))
        self.min_confidence_threshold = min_confidence_threshold
        self.custom_thresholds = custom_thresholds or {}
        self._state: Dict[str, _JointTemporalState] = {}

    def reset_temporal_state(self) -> None:
        self._state.clear()

    def get_thresholds(self, joint_name: str) -> JointThresholdConfig:
        j_key = joint_name.lower().strip()
        if j_key in self.custom_thresholds:
            return self.custom_thresholds[j_key]
        if "default" in self.custom_thresholds:
            return self.custom_thresholds["default"]

        genre_map = GENRE_JOINT_THRESHOLDS.get(self.genre, {})
        if j_key in genre_map:
            return genre_map[j_key]
        if "default" in genre_map:
            return genre_map["default"]
        return DEFAULT_THRESHOLDS

    @staticmethod
    def _raw_level(effective_deg: float, cfg: JointThresholdConfig) -> SeverityLevel:
        if effective_deg <= cfg.excellent_max_deg:
            return SeverityLevel.EXCELLENT
        if effective_deg <= cfg.minor_max_deg:
            return SeverityLevel.MINOR
        if effective_deg <= cfg.moderate_max_deg:
            return SeverityLevel.MODERATE
        if effective_deg <= cfg.severe_max_deg:
            return SeverityLevel.SEVERE
        return SeverityLevel.CRITICAL

    @staticmethod
    def _apply_hysteresis(
        prev_level: int,
        effective_deg: float,
        cfg: JointThresholdConfig,
    ) -> SeverityLevel:
        """
        Prevents rapid color flickering when deviation oscillates around a threshold boundary.
        Requires exceeding `threshold + hysteresis` to step up or dropping below `threshold - hysteresis` to step down.
        """
        if prev_level < 0:
            return SeverityClassifier._raw_level(effective_deg, cfg)

        bounds = [cfg.excellent_max_deg, cfg.minor_max_deg, cfg.moderate_max_deg, cfg.severe_max_deg]
        h = cfg.hysteresis_deg

        level = prev_level
        # Step up if above upper bound + hysteresis
        while level < SeverityLevel.CRITICAL and effective_deg > (bounds[level] + h):
            level += 1

        # Step down if below lower bound - hysteresis
        while level > SeverityLevel.EXCELLENT and effective_deg <= (bounds[level - 1] - h):
            level -= 1

        return SeverityLevel(level)

    def classify_joint(
        self,
        joint_name: str,
        angular_deviation_deg: Optional[float],
        detection_confidence: float = 1.0,
        positional_error: float = 0.0,
        measured_deg: Optional[float] = None,
        target_deg: Optional[float] = None,
        dt_sec: float = 0.0,
        is_missing: bool = False,
        use_temporal_smoothing: bool = True,
    ) -> JointSeverityAssessment:
        """
        Classifies a single joint's error into one of 5 severity levels (or MISSING),
        keeping detection confidence strictly separate and capping uncertain detections.
        """
        cfg = self.get_thresholds(joint_name)
        conf = float(np.clip(detection_confidence, 0.0, 1.0))

        # 1. Missing landmark handling
        if (
            is_missing
            or angular_deviation_deg is None
            or not np.isfinite(angular_deviation_deg)
        ):
            meta = SEVERITY_METADATA[SeverityLevel.MISSING]
            return JointSeverityAssessment(
                joint_name=joint_name,
                severity_level=int(SeverityLevel.MISSING),
                severity_label=meta["label"],
                color_name=meta["color_name"],
                color_hex=meta["color_hex"],
                color_bgr=meta["color_bgr"],
                raw_angular_deviation_deg=0.0,
                smoothed_angular_deviation_deg=0.0,
                normalized_deviation=0.0,
                positional_error=0.0,
                effective_deviation_deg=0.0,
                measured_deg=measured_deg,
                target_deg=target_deg,
                detection_confidence=round(conf, 4),
                is_uncertain=True,
                is_missing=True,
                persistence_frames=0,
                persistence_duration_sec=0.0,
                recommendation=f"{joint_name.replace('_', ' ').title()} landmark not visible; ensure full body is in frame.",
            )

        raw_deg = abs(float(angular_deviation_deg))
        pos_err = max(0.0, float(positional_error)) if np.isfinite(positional_error) else 0.0
        state = self._state.setdefault(joint_name, _JointTemporalState())

        # 2. Temporal EMA smoothing across consecutive frames
        if use_temporal_smoothing:
            if state.smoothed_deg is None:
                smoothed_deg = raw_deg
            else:
                smoothed_deg = self.ema_alpha * raw_deg + (1.0 - self.ema_alpha) * state.smoothed_deg
            state.smoothed_deg = smoothed_deg
        else:
            smoothed_deg = raw_deg

        # Combine smoothed angular deviation with positional error assessment
        effective_deg = smoothed_deg + pos_err * cfg.positional_error_weight_deg
        normalized_dev = round(effective_deg / max(cfg.severe_max_deg, 1e-4), 4)

        # 3. Determine severity level (with hysteresis if smoothing is active)
        if use_temporal_smoothing and state.non_excellent_streak > 0:
            level = self._apply_hysteresis(state.current_level, effective_deg, cfg)
        else:
            level = self._raw_level(effective_deg, cfg)

        # 4. Confidence-aware capping: NEVER classify uncertain detections as CRITICAL
        is_uncertain = conf < self.min_confidence_threshold
        if is_uncertain and level > SeverityLevel.MINOR:
            level = SeverityLevel.MINOR

        # 5. Persistence & duration tracking
        if level >= SeverityLevel.MINOR and not is_uncertain:
            state.non_excellent_streak += 1
            state.non_excellent_duration_sec += max(0.0, float(dt_sec))
        else:
            state.non_excellent_streak = 0
            state.non_excellent_duration_sec = 0.0

        state.current_level = int(level)
        meta = SEVERITY_METADATA[level]

        # 6. Structured recommendation
        recommendation: Optional[str] = None
        if is_uncertain:
            recommendation = (
                f"Low detection confidence ({conf:.0%}) for {joint_name.replace('_', ' ')}; "
                "improve lighting or visibility before adjusting."
            )
        elif level >= SeverityLevel.MINOR:
            readable = joint_name.replace("_", " ").title()
            if measured_deg is not None and target_deg is not None:
                direction = "extend/open" if measured_deg < target_deg else "flex/bend"
                recommendation = (
                    f"[{meta['label']}] {direction.capitalize()} {readable} from "
                    f"{measured_deg:.0f}° to {target_deg:.0f}° (Δ {raw_deg:.1f}°)."
                )
            else:
                recommendation = f"[{meta['label']}] Adjust {readable} (deviation {raw_deg:.1f}°)."

        return JointSeverityAssessment(
            joint_name=joint_name,
            severity_level=int(level),
            severity_label=meta["label"],
            color_name=meta["color_name"],
            color_hex=meta["color_hex"],
            color_bgr=meta["color_bgr"],
            raw_angular_deviation_deg=round(raw_deg, 2),
            smoothed_angular_deviation_deg=round(smoothed_deg, 2),
            normalized_deviation=normalized_dev,
            positional_error=round(pos_err, 4),
            effective_deviation_deg=round(effective_deg, 2),
            measured_deg=round(measured_deg, 2) if measured_deg is not None else None,
            target_deg=round(target_deg, 2) if target_deg is not None else None,
            detection_confidence=round(conf, 4),
            is_uncertain=is_uncertain,
            is_missing=False,
            persistence_frames=state.non_excellent_streak,
            persistence_duration_sec=round(state.non_excellent_duration_sec, 3),
            recommendation=recommendation,
        )

    @staticmethod
    def build_recommendation(assessment: JointSeverityAssessment) -> Optional[CorrectionRecommendation]:
        if assessment.is_missing or assessment.severity_level < SeverityLevel.MINOR or assessment.is_uncertain:
            return None
        priority = (
            (assessment.severity_level * 25.0)
            + min(25.0, assessment.persistence_duration_sec * 10.0)
        ) * assessment.detection_confidence
        return CorrectionRecommendation(
            joint_name=assessment.joint_name,
            severity_level=assessment.severity_level,
            severity_label=assessment.severity_label,
            color_hex=assessment.color_hex,
            measured_deg=assessment.measured_deg or 0.0,
            target_deg=assessment.target_deg or 0.0,
            deviation_deg=assessment.raw_angular_deviation_deg,
            detection_confidence=assessment.detection_confidence,
            persistence_duration_sec=assessment.persistence_duration_sec,
            priority_score=round(priority, 2),
            cue=assessment.recommendation or "",
        )
