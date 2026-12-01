"""
Deterministic, Explainable Dance Feedback Engine for AiDance.

Converts a structured Stage 2 ComparisonReport into actionable, genre-aware
dance correction suggestions across three categories:
1. Immediate corrections (prioritized per-event joint & posture fixes).
2. Movement-specific corrections (grouped by choreography segment).
3. Practice recommendations (targeted drills for recurring errors & rhythm).

Engineering Guarantees:
- Deterministic biomechanical rules are the single source of truth.
- Never invents measurements or claims an undetected/occluded movement is incorrect.
- Optional LLM phrasing hook only converts validated structured measurements into
  natural-language coaching text without ever altering or fabricating numbers.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from app.core.genre_configs import get_genre_profile
from app.pipeline.dance_comparison_engine import (
    ComparisonReport,
    MovementSegmentScore,
    TimestampedCorrectionEvent,
)

logger = logging.getLogger("aidance.dance_feedback_engine")

# Optional LLM phrasing callback: receives a validated structured payload dict and returns a coaching string.
LLMPhrasingFn = Callable[[Dict[str, Any]], str]


# ─────────────────────────────────────────────────────────────────────────────
# Typed Response Schemas
# ─────────────────────────────────────────────────────────────────────────────

class FeedbackCorrectionItem(BaseModel):
    movement_name: str
    joint_name: str
    reference_angle: float
    student_angle: float
    angular_deviation: float
    severity: str
    severity_level: int
    color_hex: str
    confidence: float
    timestamp: float
    reference_timestamp: float
    correction_target: str
    suggested_correction: str
    practice_recommendation: str


class MovementSpecificFeedback(BaseModel):
    segment_id: int
    movement_name: str
    student_time_range: Tuple[float, float]
    reference_time_range: Tuple[float, float]
    segment_similarity_score: float
    assessment_status: str = Field(..., description="'ASSESSED' or 'UNDETECTED'")
    summary: str
    corrections: List[FeedbackCorrectionItem] = Field(default_factory=list)


class PracticeRecommendation(BaseModel):
    focus_area: str
    priority: str = Field(..., description="'high', 'medium', or 'low'")
    drill_title: str
    instructions: str
    based_on_metric: str


class DanceFeedbackReport(BaseModel):
    report_version: str = "2.0.0"
    genre: str
    reference_profile_id: str
    overall_score: float
    movement_accuracy_score: float
    alignment_confidence_score: float
    immediate_corrections: List[FeedbackCorrectionItem] = Field(default_factory=list)
    movement_specific_corrections: List[MovementSpecificFeedback] = Field(default_factory=list)
    practice_recommendations: List[PracticeRecommendation] = Field(default_factory=list)
    used_llm_phrasing: bool = False


# ─────────────────────────────────────────────────────────────────────────────
# Deterministic Genre-Aware Biomechanical Rules
# ─────────────────────────────────────────────────────────────────────────────

class _JointRule:
    def __init__(
        self,
        extend_cue: str,
        flex_cue: str,
        drill_title: str,
        drill_instructions: str,
    ):
        self.extend_cue = extend_cue
        self.flex_cue = flex_cue
        self.drill_title = drill_title
        self.drill_instructions = drill_instructions


KATHAK_JOINT_RULES: Dict[str, _JointRule] = {
    "left_elbow": _JointRule(
        extend_cue="Extend your left elbow outward to complete the Kathak Hastak arc ({measured:.0f}° → {target:.0f}°).",
        flex_cue="Soften and bend your left elbow slightly to shape the classical Hastak curve ({measured:.0f}° → {target:.0f}°).",
        drill_title="Kathak Hastak Arm-Arc Mirror Drill",
        drill_instructions="Practice slow Vilambit Laya arm extensions in front of a mirror, keeping both elbows lifted at chest height.",
    ),
    "right_elbow": _JointRule(
        extend_cue="Extend your right elbow cleanly to match the instructor's Hastak reach ({measured:.0f}° → {target:.0f}°).",
        flex_cue="Bend your right elbow inward to hold the rounded Kathak arm frame ({measured:.0f}° → {target:.0f}°).",
        drill_title="Right Hastak Alignment & Mudra Hold",
        drill_instructions="Hold Pataka Hastak at shoulder-to-chest height for 8 matras per side without dropping the elbow.",
    ),
    "left_knee": _JointRule(
        extend_cue="Straighten your left knee for crisp upright Tatkar stance ({measured:.0f}° → {target:.0f}°).",
        flex_cue="Increase your left knee bend to lower into the balanced half-sit stance ({measured:.0f}° → {target:.0f}°).",
        drill_title="Tatkar & Grounded Knee Control Drill",
        drill_instructions="Execute slow 8-beat Teental Tatkar footwork focusing on steady, shock-absorbing knee flexion.",
    ),
    "right_knee": _JointRule(
        extend_cue="Extend your right knee cleanly during weight transfer ({measured:.0f}° → {target:.0f}°).",
        flex_cue="Increase your right knee bend to match the instructor's grounded posture ({measured:.0f}° → {target:.0f}°).",
        drill_title="Symmetric Knee Flexion & Weight Transfer",
        drill_instructions="Alternate heel-toe Tatkar strikes slowly while keeping the torso level and knees symmetrically engaged.",
    ),
    "left_hip": _JointRule(
        extend_cue="Open your left hip angle to stand tall in royal Sausthava poise ({measured:.0f}° → {target:.0f}°).",
        flex_cue="Deepen your left hip hinge slightly to match the lower-body stance ({measured:.0f}° → {target:.0f}°).",
        drill_title="Sausthava Hip & Core Stability Drill",
        drill_instructions="Hold the base Kathak stance against a wall for 30 seconds to align hips directly beneath shoulders.",
    ),
    "right_hip": _JointRule(
        extend_cue="Open your right hip alignment to keep the pelvis centered ({measured:.0f}° → {target:.0f}°).",
        flex_cue="Flex your right hip slightly to match the instructor's weight distribution ({measured:.0f}° → {target:.0f}°).",
        drill_title="Centered Pelvis & Chakkars Balance Drill",
        drill_instructions="Practice quarter-turns keeping the hip line level and avoiding lateral hip sway.",
    ),
    "spine_torso": _JointRule(
        extend_cue="Lengthen your spine upright into classical Sausthava posture ({measured:.0f}° → {target:.0f}°).",
        flex_cue="Adjust torso inclination slightly to match the instructor's counterbalance ({measured:.0f}° → {target:.0f}°).",
        drill_title="Sausthava Spine & Shoulder Alignment Drill",
        drill_instructions="Perform slow arm flourishes while balancing a light book or maintaining an imaginary plumb line from crown to heels.",
    ),
}

INDIAN_CLASSICAL_JOINT_RULES: Dict[str, _JointRule] = {
    **KATHAK_JOINT_RULES,
    "left_knee": _JointRule(
        extend_cue="Open your left knee slightly from the deep sit ({measured:.0f}° → {target:.0f}°).",
        flex_cue="Increase knee bend into a deeper symmetrical Aramandi half-sit ({measured:.0f}° → {target:.0f}°).",
        drill_title="Aramandi Half-Sit Endurance Hold",
        drill_instructions="Hold Aramandi with knees pressed outward over toes for 4 sets of 20 seconds, keeping spine vertical.",
    ),
    "right_knee": _JointRule(
        extend_cue="Ease your right knee extension to align with the reference ({measured:.0f}° → {target:.0f}°).",
        flex_cue="Increase knee bend into a balanced Aramandi diamond posture ({measured:.0f}° → {target:.0f}°).",
        drill_title="Aramandi Diamond Alignment Drill",
        drill_instructions="Practice Adavus slowly in front of a mirror to ensure both knees bend equally without inward collapse.",
    ),
}

GENERIC_JOINT_RULES: Dict[str, _JointRule] = {
    "left_elbow": _JointRule(
        extend_cue="Extend your left elbow ({measured:.0f}° → {target:.0f}°).",
        flex_cue="Bend your left elbow ({measured:.0f}° → {target:.0f}°).",
        drill_title="Left Arm Line & Extension Drill",
        drill_instructions="Rehearse the arm phrase at 0.75x tempo focusing on crisp elbow angles.",
    ),
    "right_elbow": _JointRule(
        extend_cue="Extend your right elbow ({measured:.0f}° → {target:.0f}°).",
        flex_cue="Bend your right elbow ({measured:.0f}° → {target:.0f}°).",
        drill_title="Right Arm Line & Extension Drill",
        drill_instructions="Rehearse the arm phrase at 0.75x tempo focusing on matching the instructor's elbow angle.",
    ),
    "left_knee": _JointRule(
        extend_cue="Straighten your left knee ({measured:.0f}° → {target:.0f}°).",
        flex_cue="Increase knee bend on your left leg ({measured:.0f}° → {target:.0f}°).",
        drill_title="Lower-Body Level & Groove Drill",
        drill_instructions="Isolate footwork at half speed while maintaining consistent knee bend depth.",
    ),
    "right_knee": _JointRule(
        extend_cue="Straighten your right knee ({measured:.0f}° → {target:.0f}°).",
        flex_cue="Increase knee bend on your right leg ({measured:.0f}° → {target:.0f}°).",
        drill_title="Right Leg Level & Weight Shift Drill",
        drill_instructions="Practice weight transfers slowly to hit the target knee bend on each beat.",
    ),
    "left_hip": _JointRule(
        extend_cue="Open your left hip posture ({measured:.0f}° → {target:.0f}°).",
        flex_cue="Bend at your left hip ({measured:.0f}° → {target:.0f}°).",
        drill_title="Hip Isolation & Posture Drill",
        drill_instructions="Practice slow weight shifts keeping your torso and hips controlled.",
    ),
    "right_hip": _JointRule(
        extend_cue="Open your right hip posture ({measured:.0f}° → {target:.0f}°).",
        flex_cue="Bend at your right hip ({measured:.0f}° → {target:.0f}°).",
        drill_title="Hip Isolation & Balance Drill",
        drill_instructions="Practice slow weight shifts keeping your pelvis stable.",
    ),
    "spine_torso": _JointRule(
        extend_cue="Straighten your spine and maintain shoulder alignment ({measured:.0f}° → {target:.0f}°).",
        flex_cue="Match the instructor's torso lean ({measured:.0f}° → {target:.0f}°).",
        drill_title="Core & Torso Alignment Drill",
        drill_instructions="Engage your core and keep shoulders relaxed and level throughout transitions.",
    ),
}


class DanceFeedbackEngine:
    """
    Deterministic, explainable Dance Feedback Engine.
    """

    def __init__(self, llm_phrasing_fn: Optional[LLMPhrasingFn] = None):
        self.llm_phrasing_fn = llm_phrasing_fn

    @staticmethod
    def _select_rule_table(genre_name: str) -> Dict[str, _JointRule]:
        g = genre_name.lower()
        if "indian" in g or "bharatanatyam" in g:
            return INDIAN_CLASSICAL_JOINT_RULES
        if "kathak" in g:
            return KATHAK_JOINT_RULES
        return GENERIC_JOINT_RULES

    @staticmethod
    def _resolve_genre_profile(genre_name: str):
        g = genre_name.lower()
        if "indian" in g or "bharatanatyam" in g:
            return get_genre_profile("indian_classical")
        if "kathak" in g:
            return get_genre_profile("kathak")
        return get_genre_profile(genre_name)

    @staticmethod
    def _derive_movement_name(seg: Optional[MovementSegmentScore], genre_name: str) -> str:
        if seg is None:
            return f"{genre_name} Routine"
        g_lower = genre_name.lower()
        dom = " ".join(seg.dominant_joints).lower()

        if "indian" in g_lower or "bharatanatyam" in g_lower:
            if "knee" in dom or "hip" in dom:
                prefix = "Classical Aramandi / Adavu Phrase"
            else:
                prefix = "Classical Hasta Mudra Phrase"
        elif "kathak" in g_lower:
            if "elbow" in dom or "wrist" in dom:
                prefix = "Kathak Hastak Phrase"
            elif "knee" in dom or "hip" in dom:
                prefix = "Kathak Tatkar / Footwork Phrase"
            else:
                prefix = "Kathak Sausthava Sequence"
        else:
            prefix = "Choreography Phrase"

        return f"{prefix} #{seg.segment_id + 1}"

    def _build_correction_item(
        self,
        event: TimestampedCorrectionEvent,
        seg: Optional[MovementSegmentScore],
        genre_name: str,
        tolerance_deg: float,
        rule_table: Dict[str, _JointRule],
    ) -> Tuple[FeedbackCorrectionItem, bool]:
        movement_name = self._derive_movement_name(seg, genre_name)
        rule = rule_table.get(event.joint_name, GENERIC_JOINT_RULES["spine_torso"])

        is_extend = event.measured_deg < event.target_deg
        template = rule.extend_cue if is_extend else rule.flex_cue
        deterministic_cue = template.format(
            measured=event.measured_deg,
            target=event.target_deg,
        )

        used_llm = False
        suggested_correction = deterministic_cue
        if self.llm_phrasing_fn is not None:
            payload = {
                "movement_name": movement_name,
                "joint_name": event.joint_name,
                "reference_angle": event.target_deg,
                "student_angle": event.measured_deg,
                "angular_deviation": event.deviation_deg,
                "severity": event.severity,
                "confidence": event.confidence,
                "timestamp": event.student_timestamp_sec,
                "deterministic_cue": deterministic_cue,
            }
            try:
                phrased = self.llm_phrasing_fn(payload)
                if isinstance(phrased, str) and phrased.strip():
                    suggested_correction = phrased.strip()
                    used_llm = True
            except Exception as exc:
                logger.warning("llm_phrasing_fallback", extra={"error": str(exc)})

        item = FeedbackCorrectionItem(
            movement_name=movement_name,
            joint_name=event.joint_name,
            reference_angle=event.target_deg,
            student_angle=event.measured_deg,
            angular_deviation=event.deviation_deg,
            severity=event.severity_label,
            severity_level=event.severity_level,
            color_hex=event.color_hex,
            confidence=event.confidence,
            timestamp=event.student_timestamp_sec,
            reference_timestamp=event.reference_timestamp_sec,
            correction_target=f"{event.target_deg:.1f}° (±{tolerance_deg:.1f}°)",
            suggested_correction=suggested_correction,
            practice_recommendation=f"{rule.drill_title}: {rule.drill_instructions}",
        )
        return item, used_llm

    def generate_feedback(
        self,
        report: ComparisonReport,
        max_immediate_corrections: int = 8,
    ) -> DanceFeedbackReport:
        """
        Generates deterministic, explainable feedback from a Stage 2 ComparisonReport.
        """
        genre_name = report.overall_performance.genre_applied
        profile = self._resolve_genre_profile(genre_name)
        rule_table = self._select_rule_table(genre_name)

        seg_map: Dict[int, MovementSegmentScore] = {
            s.segment_id: s for s in report.movement_specific_scores
        }

        used_llm_any = False
        all_items: List[FeedbackCorrectionItem] = []

        # 1. Convert validated timestamped events into FeedbackCorrectionItems
        for ev in report.timestamped_correction_events:
            seg = seg_map.get(ev.segment_id) if ev.segment_id is not None else None
            # Guard: do not emit corrections for completely undetected segments
            if seg is not None and seg.valid_pair_ratio <= 0.0:
                continue
            item, used_llm = self._build_correction_item(
                event=ev,
                seg=seg,
                genre_name=genre_name,
                tolerance_deg=profile.joint_tolerance_degrees,
                rule_table=rule_table,
            )
            used_llm_any = used_llm_any or used_llm
            all_items.append(item)

        # 2. Immediate Corrections (prioritized by severity_level, angular_deviation, confidence)
        immediate = sorted(
            all_items,
            key=lambda x: (x.severity_level, x.angular_deviation, x.confidence),
            reverse=True,
        )[:max_immediate_corrections]

        # 3. Movement-Specific Corrections (per choreography segment)
        movement_feedbacks: List[MovementSpecificFeedback] = []
        for seg in report.movement_specific_scores:
            m_name = self._derive_movement_name(seg, genre_name)
            if seg.valid_pair_ratio <= 0.0:
                movement_feedbacks.append(
                    MovementSpecificFeedback(
                        segment_id=seg.segment_id,
                        movement_name=m_name,
                        student_time_range=(seg.student_start_time_sec, seg.student_end_time_sec),
                        reference_time_range=(seg.ref_start_time_sec, seg.ref_end_time_sec),
                        segment_similarity_score=0.0,
                        assessment_status="UNDETECTED",
                        summary="Movement could not be assessed due to occlusion or missing pose detections.",
                        corrections=[],
                    )
                )
                continue

            seg_items = [
                it for it, ev in zip(all_items, [e for e in report.timestamped_correction_events if (seg_map.get(e.segment_id).valid_pair_ratio > 0 if e.segment_id in seg_map else True)])
                if ev.segment_id == seg.segment_id
            ]
            if seg_items:
                summary = f"{len(seg_items)} correction(s) identified (similarity {seg.segment_similarity_score:.1f}%)."
            elif seg.primary_issue:
                summary = seg.primary_issue
            else:
                summary = f"Strong execution in this phrase (similarity {seg.segment_similarity_score:.1f}%)."

            movement_feedbacks.append(
                MovementSpecificFeedback(
                    segment_id=seg.segment_id,
                    movement_name=m_name,
                    student_time_range=(seg.student_start_time_sec, seg.student_end_time_sec),
                    reference_time_range=(seg.ref_start_time_sec, seg.ref_end_time_sec),
                    segment_similarity_score=seg.segment_similarity_score,
                    assessment_status="ASSESSED",
                    summary=summary,
                    corrections=seg_items,
                )
            )

        # 4. Practice Recommendations (from actual measured errors only)
        practice_recs: List[PracticeRecommendation] = []
        seen_joints = set()
        for j_err in sorted(
            report.joint_specific_errors,
            key=lambda e: (e.severity_level, e.mean_deviation_deg),
            reverse=True,
        ):
            if j_err.joint_name in seen_joints:
                continue
            seen_joints.add(j_err.joint_name)
            rule = rule_table.get(j_err.joint_name, GENERIC_JOINT_RULES["spine_torso"])
            prio = "high" if j_err.severity_level >= 3 else ("medium" if j_err.severity_level == 2 else "low")
            practice_recs.append(
                PracticeRecommendation(
                    focus_area=j_err.joint_name.replace("_", " ").title(),
                    priority=prio,
                    drill_title=rule.drill_title,
                    instructions=rule.drill_instructions,
                    based_on_metric=f"Mean deviation {j_err.mean_deviation_deg:.1f}° (max {j_err.max_deviation_deg:.1f}°)",
                )
            )

        # Body orientation / shoulder alignment recommendation if measured orientation error is significant
        if (
            report.temporal_alignment.valid_aligned_pairs > 0
            and (
                report.body_orientation.mean_torso_facing_error_deg > 15.0
                or report.body_orientation.mean_torso_lean_error_deg > 10.0
            )
        ):
            practice_recs.append(
                PracticeRecommendation(
                    focus_area="Body Orientation & Shoulder Alignment",
                    priority="high" if report.body_orientation.mean_torso_facing_error_deg > 30.0 else "medium",
                    drill_title="Maintain Shoulder & Torso Facing Alignment",
                    instructions=(
                        "Maintain shoulder alignment facing the camera/stage plane and keep your spine centered "
                        "during directional transitions."
                    ),
                    based_on_metric=(
                        f"Mean torso facing error {report.body_orientation.mean_torso_facing_error_deg:.1f}°, "
                        f"lean error {report.body_orientation.mean_torso_lean_error_deg:.1f}°"
                    ),
                )
            )

        # Rhythm / musical beat synchronization recommendation if measured rhythm score < 80%
        if report.temporal_alignment.valid_aligned_pairs > 0 and report.rhythm_alignment.rhythm_score < 80.0:
            practice_recs.append(
                PracticeRecommendation(
                    focus_area="Musical Beat & Laya Synchronization",
                    priority="medium",
                    drill_title="Beat-Synchronized Movement Drill",
                    instructions=(
                        "Synchronize the hand movement with the musical beat by counting the taal/tempo aloud "
                        "at 0.75x speed before returning to full tempo."
                    ),
                    based_on_metric=f"Rhythm alignment score {report.rhythm_alignment.rhythm_score:.1f}%",
                )
            )

        return DanceFeedbackReport(
            genre=genre_name,
            reference_profile_id=report.overall_performance.reference_profile_id,
            overall_score=report.overall_performance.overall_score,
            movement_accuracy_score=report.overall_performance.movement_accuracy_score,
            alignment_confidence_score=report.overall_performance.alignment_confidence_score,
            immediate_corrections=immediate,
            movement_specific_corrections=movement_feedbacks,
            practice_recommendations=practice_recs,
            used_llm_phrasing=used_llm_any,
        )
