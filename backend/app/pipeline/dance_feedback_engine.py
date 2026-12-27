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
import re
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
LLMSummaryFn = Callable[["DanceFeedbackReport", ComparisonReport], Optional[str]]
LLMBatchFn = Callable[..., Optional[Dict[str, Any]]]


# ─────────────────────────────────────────────────────────────────────────────
# 4-Color Universal Checkpoint Tier Classifier
# Green (<8°) · Yellow (8–15°) · Orange (15–25°) · Red (>25°)
# ─────────────────────────────────────────────────────────────────────────────

CHECKPOINT_TIERS_4 = (
    ("green", "#22C55E", (94, 197, 34), "Locked in"),
    ("yellow", "#EAB308", (8, 179, 234), "Minor drift"),
    ("orange", "#F97316", (22, 115, 249), "Moderate off-form"),
    ("red", "#EF4444", (68, 68, 239), "Major error"),
)


def classify_checkpoint_tier_4(deviation_deg: float) -> Tuple[str, str]:
    """Maps angular deviation in degrees to the canonical 4-color checkpoint tier and hex."""
    d = abs(float(deviation_deg))
    if d < 8.0:
        return "green", "#22C55E"
    if d < 15.0:
        return "yellow", "#EAB308"
    if d < 25.0:
        return "orange", "#F97316"
    return "red", "#EF4444"


def estimate_beat_number(timestamp_sec: float, duration_sec: float, total_beats: int = 32) -> int:
    """Estimates the 1-indexed musical beat number for a frame timestamp within a routine."""
    dur = max(float(duration_sec or 30.0), 0.1)
    ratio = max(0.0, min(0.9999, float(timestamp_sec) / dur))
    return int(ratio * max(1, int(total_beats))) + 1


def compute_take_memory_diff(
    current_joint_deviations: Dict[str, float],
    current_corrections: List["FeedbackCorrectionItem"],
    previous_take_summary: Optional[Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    """
    Deterministic take-over-take diffing between the current take and the most recent
    prior take of the same song/routine. Returns (resolved_from_last_take, persistent_focus_areas).
    """
    if not previous_take_summary:
        return [], []

    prior_items = previous_take_summary.get("top_corrections") or []
    prior_by_joint: Dict[str, Dict[str, Any]] = {}
    for p in prior_items:
        j = str(p.get("joint_name") or "").strip().lower()
        if not j:
            continue
        prev_dev = float(p.get("angular_deviation") or 0.0)
        if j not in prior_by_joint or prev_dev > float(prior_by_joint[j].get("angular_deviation") or 0.0):
            prior_by_joint[j] = p

    current_worst_by_joint: Dict[str, "FeedbackCorrectionItem"] = {}
    for c in current_corrections:
        j = c.joint_name.strip().lower()
        if j not in current_worst_by_joint or c.angular_deviation > current_worst_by_joint[j].angular_deviation:
            current_worst_by_joint[j] = c

    prev_take_num = int(previous_take_summary.get("take_number") or 1)
    resolved: List[str] = []
    persistent: List[str] = []

    for j, p_info in prior_by_joint.items():
        prior_dev = float(p_info.get("angular_deviation") or 0.0)
        if prior_dev < 15.0:
            # Only track prior Orange/Red issues across takes
            continue
        beat_lbl = f" at Beat {p_info['beat_number']}" if p_info.get("beat_number") else ""
        human_j = j.replace("_", " ").title()

        if j in current_worst_by_joint:
            cur_dev = float(current_worst_by_joint[j].angular_deviation)
            cur_tier, _ = classify_checkpoint_tier_4(cur_dev)
            if cur_dev < 15.0 or (prior_dev - cur_dev) >= 8.0:
                resolved.append(
                    f"{human_j}{beat_lbl} improved from {prior_dev:.1f}° to {cur_dev:.1f}° ({cur_tier.title()}) vs Take #{prev_take_num}."
                )
            else:
                persistent.append(
                    f"{human_j}{beat_lbl} still needs work ({prior_dev:.1f}° → {cur_dev:.1f}°, {cur_tier.title()}). Slow to 0.5x tempo and hold the target shape."
                )
        elif j in current_joint_deviations:
            cur_dev = float(current_joint_deviations[j])
            cur_tier, _ = classify_checkpoint_tier_4(cur_dev)
            if cur_dev < 15.0:
                resolved.append(
                    f"{human_j}{beat_lbl} fixed from {prior_dev:.1f}° to {cur_dev:.1f}° ({cur_tier.title()}) vs Take #{prev_take_num}."
                )
            else:
                persistent.append(
                    f"{human_j}{beat_lbl} remains elevated ({cur_dev:.1f}°, {cur_tier.title()}). Repeat isolated mirror reps before full speed."
                )
        else:
            # Joint had no flagged correction event in this take -> improved into Green/Yellow
            resolved.append(
                f"{human_j}{beat_lbl} cleared from {prior_dev:.1f}° (no major error flagged this take vs Take #{prev_take_num})."
            )

    return resolved[:4], persistent[:4]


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
    aligned_video_timestamp_s: Optional[float] = None
    beat_number: Optional[int] = None
    checkpoint_tier: Optional[str] = None
    checkpoint_color_hex: Optional[str] = None
    qwen_preview_status: Optional[str] = None
    qwen_original_url: Optional[str] = None
    qwen_preview_url: Optional[str] = None
    qwen_verified_delta_deg: Optional[float] = None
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
    report_version: str = "2.1.0"
    genre: str
    reference_profile_id: str
    song_name: Optional[str] = None
    routine_key: Optional[str] = None
    take_number: int = 1
    previous_job_id: Optional[str] = None
    overall_score: float
    movement_accuracy_score: float
    alignment_confidence_score: float
    immediate_corrections: List[FeedbackCorrectionItem] = Field(default_factory=list)
    movement_specific_corrections: List[MovementSpecificFeedback] = Field(default_factory=list)
    practice_recommendations: List[PracticeRecommendation] = Field(default_factory=list)
    resolved_from_last_take: List[str] = Field(default_factory=list)
    persistent_focus_areas: List[str] = Field(default_factory=list)
    used_llm_phrasing: bool = False
    coach_summary: Optional[str] = None
    llm_model_used: Optional[str] = None
    llm_fallback_reason: Optional[str] = None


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

    def __init__(
        self,
        llm_phrasing_fn: Optional[LLMPhrasingFn] = None,
        llm_summary_fn: Optional[LLMSummaryFn] = None,
        llm_batch_fn: Optional[LLMBatchFn] = None,
        llm_model_name: Optional[str] = None,
    ):
        self.llm_phrasing_fn = llm_phrasing_fn
        self.llm_summary_fn = llm_summary_fn
        self.llm_batch_fn = llm_batch_fn
        self.llm_model_name = llm_model_name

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
        reference_duration_sec: float = 30.0,
        total_beats: int = 32,
    ) -> FeedbackCorrectionItem:
        movement_name = self._derive_movement_name(seg, genre_name)
        rule = rule_table.get(event.joint_name, GENERIC_JOINT_RULES["spine_torso"])

        is_extend = event.measured_deg < event.target_deg
        template = rule.extend_cue if is_extend else rule.flex_cue
        deterministic_cue = template.format(
            measured=event.measured_deg,
            target=event.target_deg,
        )
        cp_tier, cp_hex = classify_checkpoint_tier_4(event.deviation_deg)
        beat_num = estimate_beat_number(event.reference_timestamp_sec, reference_duration_sec, total_beats=total_beats)

        return FeedbackCorrectionItem(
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
            beat_number=beat_num,
            checkpoint_tier=cp_tier,
            checkpoint_color_hex=cp_hex,
            correction_target=f"{event.target_deg:.1f}° (±{tolerance_deg:.1f}°)",
            suggested_correction=deterministic_cue,
            practice_recommendation=f"{rule.drill_title}: {rule.drill_instructions}",
        )

    @staticmethod
    def _adapt_cached_phrasing(
        cached_entry: Tuple[str, str, str, str, str],
        item: FeedbackCorrectionItem,
    ) -> Optional[str]:
        cached_text, m_old, t_old, d_old, ts_old = cached_entry
        m_new = f"{item.student_angle:.0f}"
        t_new = f"{item.reference_angle:.0f}"
        d_new = f"{item.angular_deviation:.0f}"
        ts_new = f"{item.timestamp:.1f}"

        if m_new == m_old and t_new == t_old and d_new == d_old and ts_new == ts_old:
            return cached_text

        # If cached text contains no numbers at all, reuse verbatim
        if not re.search(r"\d", cached_text):
            return cached_text

        # Require distinct old angle values to avoid ambiguous substitution
        if len({m_old, t_old}) < 2:
            return None

        updated = cached_text
        m_pat = re.compile(rf"(?<![\d.]){re.escape(m_old)}(?:\.0)?(?!(?:\.\d|\d))")
        t_pat = re.compile(rf"(?<![\d.]){re.escape(t_old)}(?:\.0)?(?!(?:\.\d|\d))")
        if not m_pat.search(updated) or not t_pat.search(updated):
            return None

        updated = m_pat.sub("__AIDANCE_M__", updated)
        updated = t_pat.sub("__AIDANCE_T__", updated)

        if d_old not in {m_old, t_old}:
            d_pat = re.compile(rf"(?<![\d.]){re.escape(d_old)}(?:\.0)?(?!(?:\.\d|\d))")
            updated = d_pat.sub("__AIDANCE_D__", updated)
        if ts_old not in {m_old, t_old, d_old}:
            ts_pat = re.compile(rf"(?<![\d.]){re.escape(ts_old)}(?!(?:\.\d|\d))")
            updated = ts_pat.sub("__AIDANCE_TS__", updated)

        updated = updated.replace("__AIDANCE_M__", m_new)
        updated = updated.replace("__AIDANCE_T__", t_new)
        updated = updated.replace("__AIDANCE_D__", d_new)
        updated = updated.replace("__AIDANCE_TS__", ts_new)
        return updated

    def generate_feedback(
        self,
        report: ComparisonReport,
        max_immediate_corrections: int = 8,
        song_name: Optional[str] = None,
        routine_key: Optional[str] = None,
        take_number: int = 1,
        previous_job_id: Optional[str] = None,
        previous_take_summary: Optional[Dict[str, Any]] = None,
        total_beats: int = 32,
    ) -> DanceFeedbackReport:
        """
        Generates deterministic, explainable feedback from a Stage 2 ComparisonReport.
        LLM phrasing is bounded strictly to top-K immediate corrections (<= max_immediate_corrections)
        with per-(joint_name, direction, severity) caching and a per-job circuit breaker.
        When `previous_take_summary` is provided, emits take-over-take memory diffs
        (`resolved_from_last_take` and `persistent_focus_areas`).
        """
        genre_name = report.overall_performance.genre_applied
        profile = self._resolve_genre_profile(genre_name)
        rule_table = self._select_rule_table(genre_name)
        ref_dur = float(report.overall_performance.reference_duration_sec or 30.0)

        seg_map: Dict[int, MovementSegmentScore] = {
            s.segment_id: s for s in report.movement_specific_scores
        }

        # 1. Convert ALL validated timestamped events deterministically (never call LLM in this loop)
        valid_event_items: List[Tuple[TimestampedCorrectionEvent, FeedbackCorrectionItem]] = []
        for ev in report.timestamped_correction_events:
            seg = seg_map.get(ev.segment_id) if ev.segment_id is not None else None
            # Guard: do not emit corrections for completely undetected segments
            if seg is not None and seg.valid_pair_ratio <= 0.0:
                continue
            item = self._build_correction_item(
                event=ev,
                seg=seg,
                genre_name=genre_name,
                tolerance_deg=profile.joint_tolerance_degrees,
                rule_table=rule_table,
                reference_duration_sec=ref_dur,
                total_beats=total_beats,
            )
            valid_event_items.append((ev, item))

        all_items = [it for _, it in valid_event_items]

        # 2. Immediate Corrections (prioritized by severity_level, angular_deviation, confidence)
        immediate = sorted(
            all_items,
            key=lambda x: (x.severity_level, x.angular_deviation, x.confidence),
            reverse=True,
        )[:max_immediate_corrections]

        # 2A. Deterministic Routine Memory diff against previous take (works offline / without LLM)
        cur_joint_devs = {
            j.joint_name.strip().lower(): float(j.mean_deviation_deg)
            for j in report.joint_angle_deviations
        }
        resolved_from_last, persistent_focus = compute_take_memory_diff(
            current_joint_deviations=cur_joint_devs,
            current_corrections=all_items,
            previous_take_summary=previous_take_summary,
        )

        # 2B. Prefer single batched LLM call (1 HTTP call/job instead of 9 sequential calls — fixes P1-19)
        used_llm_any = False
        batch_summary_text: Optional[str] = None
        batch_used = False
        circuit_open = False
        fallback_reason: Optional[str] = None
        phrasing_cache: Dict[Tuple[str, str, str], Tuple[str, str, str, str, str]] = {}

        if self.llm_batch_fn is not None and immediate:
            batch_payloads = [
                {
                    "index": idx,
                    "movement_name": item.movement_name,
                    "joint_name": item.joint_name,
                    "reference_angle": item.reference_angle,
                    "student_angle": item.student_angle,
                    "angular_deviation": item.angular_deviation,
                    "severity": item.severity.lower(),
                    "confidence": item.confidence,
                    "timestamp": item.timestamp,
                    "reference_timestamp": item.reference_timestamp,
                    "beat_number": item.beat_number,
                    "genre": genre_name,
                    "deterministic_cue": item.suggested_correction,
                }
                for idx, item in enumerate(immediate)
            ]
            # Preliminary report for grounded summary validation
            prelim_report = DanceFeedbackReport(
                genre=genre_name,
                reference_profile_id=report.overall_performance.reference_profile_id,
                song_name=song_name,
                routine_key=routine_key,
                take_number=take_number,
                previous_job_id=previous_job_id,
                overall_score=report.overall_performance.overall_score,
                movement_accuracy_score=report.overall_performance.movement_accuracy_score,
                alignment_confidence_score=report.overall_performance.alignment_confidence_score,
                immediate_corrections=immediate,
                movement_specific_corrections=[],
                practice_recommendations=[],
                resolved_from_last_take=resolved_from_last,
                persistent_focus_areas=persistent_focus,
            )
            try:
                try:
                    batch_res = self.llm_batch_fn(
                        batch_payloads,
                        prelim_report,
                        report,
                        previous_take_summary=previous_take_summary,
                    )
                except TypeError:
                    batch_res = self.llm_batch_fn(batch_payloads, prelim_report, report)
                if isinstance(batch_res, dict):
                    batch_used = True
                    phrased_map = batch_res.get("corrections") or {}
                    for idx, item in enumerate(immediate):
                        txt = phrased_map.get(str(idx)) or phrased_map.get(idx)
                        if isinstance(txt, str) and txt.strip():
                            item.suggested_correction = txt.strip()
                            used_llm_any = True
                    raw_summary = batch_res.get("summary")
                    if isinstance(raw_summary, str) and raw_summary.strip():
                        batch_summary_text = raw_summary.strip()
                    llm_resolved = batch_res.get("resolved_from_last_take")
                    if isinstance(llm_resolved, list) and any(isinstance(x, str) and x.strip() for x in llm_resolved):
                        resolved_from_last = [x.strip() for x in llm_resolved if isinstance(x, str) and x.strip()][:4]
                    llm_persistent = batch_res.get("persistent_focus_areas")
                    if isinstance(llm_persistent, list) and any(isinstance(x, str) and x.strip() for x in llm_persistent):
                        persistent_focus = [x.strip() for x in llm_persistent if isinstance(x, str) and x.strip()][:4]
                else:
                    fallback_reason = "empty_batch_llm_response"
            except Exception as exc:
                circuit_open = True
                fallback_reason = f"{type(exc).__name__}: {exc}"
                logger.warning("llm_batch_fallback", extra={"error": fallback_reason})

        elif self.llm_phrasing_fn is not None and immediate:
            for item in immediate:
                if circuit_open:
                    break
                direction = "extend" if item.student_angle < item.reference_angle else "flex"
                cache_key = (item.joint_name, direction, item.severity)

                if cache_key in phrasing_cache:
                    adapted = self._adapt_cached_phrasing(phrasing_cache[cache_key], item)
                    if adapted:
                        item.suggested_correction = adapted
                        used_llm_any = True
                    continue

                payload = {
                    "movement_name": item.movement_name,
                    "joint_name": item.joint_name,
                    "reference_angle": item.reference_angle,
                    "student_angle": item.student_angle,
                    "angular_deviation": item.angular_deviation,
                    "severity": item.severity.lower(),
                    "confidence": item.confidence,
                    "timestamp": item.timestamp,
                    "reference_timestamp": item.reference_timestamp,
                    "genre": genre_name,
                    "deterministic_cue": item.suggested_correction,
                }
                try:
                    phrased = self.llm_phrasing_fn(payload)
                    if isinstance(phrased, str) and phrased.strip():
                        cleaned = phrased.strip()
                        phrasing_cache[cache_key] = (
                            cleaned,
                            f"{item.student_angle:.0f}",
                            f"{item.reference_angle:.0f}",
                            f"{item.angular_deviation:.0f}",
                            f"{item.timestamp:.1f}",
                        )
                        item.suggested_correction = cleaned
                        used_llm_any = True
                    else:
                        circuit_open = True
                        fallback_reason = "empty_or_invalid_llm_phrasing"
                        logger.warning("llm_phrasing_fallback", extra={"reason": fallback_reason})
                        break
                except Exception as exc:
                    circuit_open = True
                    fallback_reason = f"{type(exc).__name__}: {exc}"
                    logger.warning("llm_phrasing_fallback", extra={"error": fallback_reason})
                    break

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

            seg_items = [it for ev, it in valid_event_items if ev.segment_id == seg.segment_id]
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

        fb_report = DanceFeedbackReport(
            genre=genre_name,
            reference_profile_id=report.overall_performance.reference_profile_id,
            song_name=song_name,
            routine_key=routine_key,
            take_number=int(max(1, take_number)),
            previous_job_id=previous_job_id,
            overall_score=report.overall_performance.overall_score,
            movement_accuracy_score=report.overall_performance.movement_accuracy_score,
            alignment_confidence_score=report.overall_performance.alignment_confidence_score,
            immediate_corrections=immediate,
            movement_specific_corrections=movement_feedbacks,
            practice_recommendations=practice_recs,
            resolved_from_last_take=resolved_from_last,
            persistent_focus_areas=persistent_focus,
            used_llm_phrasing=used_llm_any,
        )

        # 5. Holistic session summary (reuses batched call output, zero extra HTTP calls)
        if batch_summary_text is not None:
            fb_report.coach_summary = batch_summary_text
        elif not batch_used and self.llm_summary_fn is not None and not circuit_open:
            try:
                summary_text = self.llm_summary_fn(fb_report, report)
                if isinstance(summary_text, str) and summary_text.strip():
                    fb_report.coach_summary = summary_text.strip()
                else:
                    circuit_open = True
                    if fallback_reason is None:
                        bound_self = getattr(self.llm_summary_fn, "__self__", None)
                        client_err = getattr(bound_self, "last_error", None) if bound_self is not None else None
                        fallback_reason = client_err or "empty_or_invalid_llm_summary"
            except Exception as exc:
                circuit_open = True
                if fallback_reason is None:
                    fallback_reason = f"{type(exc).__name__}: {exc}"
                logger.warning("llm_summary_fallback", extra={"error": fallback_reason})

        if used_llm_any or fb_report.coach_summary is not None:
            ref_fn = self.llm_batch_fn or self.llm_summary_fn
            bound_self = getattr(ref_fn, "__self__", None) if ref_fn else None
            live_model = getattr(bound_self, "model", None) if bound_self is not None else None
            fb_report.llm_model_used = live_model or self.llm_model_name
        fb_report.llm_fallback_reason = fallback_reason
        return fb_report
