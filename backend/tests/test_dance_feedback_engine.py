"""
Unit & Integration Tests for the Deterministic Dance Feedback Engine.

Covers:
1. All three feedback categories: immediate_corrections, movement_specific_corrections, practice_recommendations.
2. Kathak & Indian Classical genre-specific coaching cues & drills.
3. All required per-error fields (movement_name, joint_name, reference_angle, student_angle,
   angular_deviation, severity, confidence, timestamp, correction_target, suggested_correction,
   practice_recommendation).
4. Anti-hallucination: zero-error report produces zero corrections; undetected/occluded segments
   are marked UNDETECTED and never claimed incorrect.
5. Optional LLM phrasing hook: converts validated structured measurements without altering numbers,
   and falls back cleanly on exception.
"""

from __future__ import annotations

import json
from typing import Any, Dict

from app.pipeline.dance_comparison_engine import (
    BodyOrientationMetrics,
    ComparisonReport,
    ConfidenceScores,
    JointDeviationStat,
    JointSpecificError,
    MovementSegmentScore,
    OverallPerformanceMetrics,
    RhythmAlignmentMetrics,
    SpatialSimilarityMetrics,
    TemporalAlignmentMetrics,
    TimestampedCorrectionEvent,
)
from app.pipeline.dance_feedback_engine import DanceFeedbackEngine, DanceFeedbackReport


def _make_sample_report(
    genre: str = "Kathak Classical Dance & Teaching Engine",
    with_errors: bool = True,
    include_undetected_segment: bool = False,
) -> ComparisonReport:
    events = []
    j_errors = []
    if with_errors:
        events = [
            TimestampedCorrectionEvent(
                event_id=1,
                student_timestamp_sec=1.2,
                reference_timestamp_sec=1.1,
                segment_id=0,
                joint_name="right_elbow",
                measured_deg=82.0,
                target_deg=110.0,
                deviation_deg=28.0,
                severity_level=3,
                severity_label="SEVERE",
                color_hex="#F97316",
                severity="severe",
                confidence=0.91,
                persistence_duration_sec=0.6,
                coaching_cue="Raw event cue",
            ),
            TimestampedCorrectionEvent(
                event_id=2,
                student_timestamp_sec=2.4,
                reference_timestamp_sec=2.3,
                segment_id=0,
                joint_name="left_knee",
                measured_deg=150.0,
                target_deg=115.0,
                deviation_deg=35.0,
                severity_level=4,
                severity_label="CRITICAL",
                color_hex="#EF4444",
                severity="critical",
                confidence=0.88,
                persistence_duration_sec=0.8,
                coaching_cue="Raw event cue",
            ),
        ]
        j_errors = [
            JointSpecificError(
                joint_name="right_elbow",
                mean_deviation_deg=24.0,
                max_deviation_deg=28.0,
                severity_level=3,
                severity_label="SEVERE",
                color_hex="#F97316",
                severity="severe",
                detection_confidence=0.91,
                coaching_cue="Right elbow deviated",
            ),
            JointSpecificError(
                joint_name="left_knee",
                mean_deviation_deg=32.0,
                max_deviation_deg=35.0,
                severity_level=4,
                severity_label="CRITICAL",
                color_hex="#EF4444",
                severity="critical",
                detection_confidence=0.88,
                coaching_cue="Left knee deviated",
            ),
        ]

    segments = [
        MovementSegmentScore(
            segment_id=0,
            ref_start_time_sec=0.0,
            ref_end_time_sec=3.0,
            student_start_time_sec=0.0,
            student_end_time_sec=3.1,
            energy_level="medium",
            spatial_score=85.0,
            joint_score=65.0 if with_errors else 98.0,
            orientation_score=90.0,
            segment_similarity_score=76.0 if with_errors else 96.0,
            valid_pair_ratio=1.0,
            dominant_joints=["right_elbow", "left_knee"],
            primary_issue="Right elbow deviated" if with_errors else None,
        )
    ]

    if include_undetected_segment:
        segments.append(
            MovementSegmentScore(
                segment_id=1,
                ref_start_time_sec=3.0,
                ref_end_time_sec=5.0,
                student_start_time_sec=3.1,
                student_end_time_sec=5.0,
                energy_level="high",
                spatial_score=0.0,
                joint_score=0.0,
                orientation_score=0.0,
                segment_similarity_score=0.0,
                valid_pair_ratio=0.0,
                dominant_joints=["left_elbow", "right_elbow"],
                primary_issue="Insufficient pose visibility / occlusion during this movement phase.",
            )
        )

    return ComparisonReport(
        overall_performance=OverallPerformanceMetrics(
            overall_score=74.0 if with_errors else 96.0,
            movement_accuracy_score=74.0 if with_errors else 96.0,
            alignment_confidence_score=90.0,
            genre_applied=genre,
            reference_profile_id="ref_test123",
            reference_duration_sec=5.0,
            student_duration_sec=5.0,
            tempo_ratio=1.0,
        ),
        spatial_similarity=SpatialSimilarityMetrics(
            normalized_geometry_score=85.0,
            mean_procrustes_disparity=0.05,
            camera_relative_trajectory_score=90.0,
            mean_camera_position_error=0.05,
        ),
        body_orientation=BodyOrientationMetrics(
            orientation_similarity_score=78.0 if with_errors else 98.0,
            mean_torso_facing_error_deg=22.0 if with_errors else 2.0,
            mean_torso_lean_error_deg=5.0,
            max_torso_facing_error_deg=28.0 if with_errors else 4.0,
        ),
        joint_angle_deviations=[
            JointDeviationStat(
                joint_name="right_elbow",
                mean_deviation_deg=24.0 if with_errors else 2.0,
                max_deviation_deg=28.0 if with_errors else 4.0,
                p95_deviation_deg=27.0 if with_errors else 3.5,
                within_tolerance_ratio=0.2 if with_errors else 1.0,
                valid_samples=40,
            )
        ],
        temporal_alignment=TemporalAlignmentMetrics(
            dtw_distance=12.0,
            mean_phase_lag_sec=0.1,
            max_abs_phase_lag_sec=0.2,
            start_time_offset_sec=0.05,
            tempo_ratio=1.0,
            total_aligned_pairs=40,
            valid_aligned_pairs=40,
        ),
        rhythm_alignment=RhythmAlignmentMetrics(
            rhythm_score=72.0 if with_errors else 95.0,
            dtw_tempo_score=75.0 if with_errors else 95.0,
            beat_alignment_score=70.0 if with_errors else 95.0,
            kinematic_peak_alignment_score=72.0 if with_errors else 95.0,
            mean_beat_offset_sec=0.12,
            student_has_audio=True,
            reference_has_audio=True,
        ),
        movement_specific_scores=segments,
        movement_specific_errors=segments if with_errors else [],
        joint_specific_errors=j_errors,
        confidence_scores=ConfidenceScores(
            overall_confidence=90.0,
            student_valid_frame_ratio=1.0,
            reference_valid_frame_ratio=1.0,
            mean_student_landmark_confidence=0.9,
            valid_aligned_pair_ratio=1.0,
            dtw_path_monotonicity_score=1.0,
            occluded_frames_excluded=0,
        ),
        timestamped_correction_events=events,
        execution_time_sec=0.5,
    )


def test_kathak_feedback_all_three_categories_and_fields():
    engine = DanceFeedbackEngine()
    report = _make_sample_report(genre="Kathak Classical Dance & Teaching Engine", with_errors=True)
    fb = engine.generate_feedback(report)

    assert isinstance(fb, DanceFeedbackReport)
    assert len(fb.immediate_corrections) == 2
    # Sorted by severity_level desc -> CRITICAL left_knee first
    first = fb.immediate_corrections[0]
    assert first.joint_name == "left_knee"
    assert first.reference_angle == 115.0
    assert first.student_angle == 150.0
    assert first.angular_deviation == 35.0
    assert first.severity == "CRITICAL"
    assert first.confidence == 0.88
    assert first.timestamp == 2.4
    assert "115.0°" in first.correction_target
    assert "knee bend" in first.suggested_correction.lower()
    assert "tatkar" in first.practice_recommendation.lower()

    second = fb.immediate_corrections[1]
    assert second.joint_name == "right_elbow"
    assert "extend your right elbow" in second.suggested_correction.lower()

    # Movement-specific corrections
    assert len(fb.movement_specific_corrections) == 1
    assert fb.movement_specific_corrections[0].assessment_status == "ASSESSED"
    assert len(fb.movement_specific_corrections[0].corrections) == 2

    # Practice recommendations include joint drills + shoulder/orientation + beat sync
    areas = [p.focus_area for p in fb.practice_recommendations]
    assert any("Left Knee" in a for a in areas)
    assert any("Right Elbow" in a for a in areas)
    assert any("Shoulder Alignment" in a for a in areas)
    assert any("Musical Beat" in a for a in areas)

    # JSON serializable
    parsed = json.loads(fb.model_dump_json())
    assert parsed["reference_profile_id"] == "ref_test123"


def test_indian_classical_aramandi_feedback():
    engine = DanceFeedbackEngine()
    report = _make_sample_report(genre="Indian Classical (Bharatanatyam / Kathak)", with_errors=True)
    fb = engine.generate_feedback(report)
    knee_item = next(c for c in fb.immediate_corrections if c.joint_name == "left_knee")
    assert "aramandi" in knee_item.suggested_correction.lower()


def test_no_fabricated_errors_and_undetected_segment_handling():
    engine = DanceFeedbackEngine()
    report = _make_sample_report(with_errors=False, include_undetected_segment=True)
    fb = engine.generate_feedback(report)

    assert len(fb.immediate_corrections) == 0
    assert len(fb.practice_recommendations) == 0
    assert len(fb.movement_specific_corrections) == 2

    undetected = fb.movement_specific_corrections[1]
    assert undetected.assessment_status == "UNDETECTED"
    assert len(undetected.corrections) == 0
    assert "occlusion" in undetected.summary.lower()


def test_optional_llm_phrasing_hook_and_fallback():
    def fake_llm(payload: Dict[str, Any]) -> str:
        return f"Coach tip: {payload['deterministic_cue']}"

    engine = DanceFeedbackEngine(llm_phrasing_fn=fake_llm)
    report = _make_sample_report(with_errors=True)
    fb = engine.generate_feedback(report)

    assert fb.used_llm_phrasing is True
    assert fb.immediate_corrections[0].suggested_correction.startswith("Coach tip:")
    # Numeric measurements remain strictly untouched
    assert fb.immediate_corrections[0].reference_angle == 115.0
    assert fb.immediate_corrections[0].student_angle == 150.0

    # Fallback on LLM exception
    def broken_llm(payload: Dict[str, Any]) -> str:
        raise RuntimeError("LLM unavailable")

    engine_fb = DanceFeedbackEngine(llm_phrasing_fn=broken_llm)
    fb_safe = engine_fb.generate_feedback(report)
    assert fb_safe.used_llm_phrasing is False
    assert len(fb_safe.immediate_corrections) == 2
