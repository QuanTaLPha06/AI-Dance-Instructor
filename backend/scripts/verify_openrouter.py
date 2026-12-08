"""
Live OpenRouter API Verification Script.

Loads OPENROUTER_API_KEY via `get_settings()` (from `.env`), probes `/auth/key`
and `/chat/completions` across configured/fallback models, runs a structured
DanceFeedbackEngine + Numeric Fidelity Guard live check, and writes objective
results (masked key ONLY) to `backend/data/openrouter_verification.json`.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import get_settings, redact_sensitive
from app.infra.openrouter_client import OpenRouterCoachClient, OpenRouterVerificationResult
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
from app.pipeline.dance_feedback_engine import DanceFeedbackEngine


def _build_probe_comparison_report() -> ComparisonReport:
    return ComparisonReport(
        overall_performance=OverallPerformanceMetrics(
            overall_score=76.5,
            movement_accuracy_score=76.5,
            alignment_confidence_score=91.0,
            genre_applied="Kathak Classical Dance & Teaching Engine",
            reference_profile_id="ref_openrouter_probe",
            reference_duration_sec=10.0,
            student_duration_sec=10.2,
            tempo_ratio=1.02,
        ),
        spatial_similarity=SpatialSimilarityMetrics(
            normalized_geometry_score=84.0,
            mean_procrustes_disparity=0.06,
            camera_relative_trajectory_score=88.0,
            mean_camera_position_error=0.05,
        ),
        body_orientation=BodyOrientationMetrics(
            orientation_similarity_score=81.0,
            mean_torso_facing_error_deg=14.0,
            mean_torso_lean_error_deg=6.0,
            max_torso_facing_error_deg=21.0,
        ),
        joint_angle_deviations=[
            JointDeviationStat(
                joint_name="right_elbow",
                mean_deviation_deg=22.0,
                max_deviation_deg=28.0,
                p95_deviation_deg=26.5,
                within_tolerance_ratio=0.3,
                valid_samples=45,
            ),
            JointDeviationStat(
                joint_name="left_knee",
                mean_deviation_deg=29.0,
                max_deviation_deg=35.0,
                p95_deviation_deg=33.0,
                within_tolerance_ratio=0.2,
                valid_samples=45,
            ),
        ],
        temporal_alignment=TemporalAlignmentMetrics(
            dtw_distance=14.2,
            mean_phase_lag_sec=0.12,
            max_abs_phase_lag_sec=0.28,
            start_time_offset_sec=0.05,
            tempo_ratio=1.02,
            total_aligned_pairs=60,
            valid_aligned_pairs=58,
        ),
        rhythm_alignment=RhythmAlignmentMetrics(
            rhythm_score=74.0,
            dtw_tempo_score=76.0,
            beat_alignment_score=72.0,
            kinematic_peak_alignment_score=74.0,
            mean_beat_offset_sec=0.14,
            student_has_audio=True,
            reference_has_audio=True,
        ),
        movement_specific_scores=[
            MovementSegmentScore(
                segment_id=0,
                ref_start_time_sec=0.0,
                ref_end_time_sec=5.0,
                student_start_time_sec=0.0,
                student_end_time_sec=5.1,
                energy_level="medium",
                spatial_score=84.0,
                joint_score=68.0,
                orientation_score=82.0,
                segment_similarity_score=76.0,
                valid_pair_ratio=0.98,
                dominant_joints=["right_elbow", "left_knee"],
                primary_issue="Right elbow Hastak extension short of reference.",
            )
        ],
        movement_specific_errors=[],
        joint_specific_errors=[
            JointSpecificError(
                joint_name="right_elbow",
                mean_deviation_deg=22.0,
                max_deviation_deg=28.0,
                severity_level=3,
                severity_label="SEVERE",
                color_hex="#F97316",
                severity="severe",
                detection_confidence=0.91,
                coaching_cue="Extend right elbow in Hastak.",
            ),
            JointSpecificError(
                joint_name="left_knee",
                mean_deviation_deg=29.0,
                max_deviation_deg=35.0,
                severity_level=4,
                severity_label="CRITICAL",
                color_hex="#EF4444",
                severity="critical",
                detection_confidence=0.89,
                coaching_cue="Deepen left knee bend in Tatkar.",
            ),
        ],
        confidence_scores=ConfidenceScores(
            overall_confidence=91.0,
            student_valid_frame_ratio=0.97,
            reference_valid_frame_ratio=1.0,
            mean_student_landmark_confidence=0.91,
            valid_aligned_pair_ratio=0.97,
            dtw_path_monotonicity_score=0.99,
            occluded_frames_excluded=2,
        ),
        timestamped_correction_events=[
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
                coaching_cue="Extend right elbow",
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
                confidence=0.89,
                persistence_duration_sec=0.8,
                coaching_cue="Bend left knee",
            ),
        ],
        execution_time_sec=0.45,
    )


def main() -> int:
    settings = get_settings()
    base_url = settings.openrouter_base_url.rstrip("/")
    candidate_models: List[str] = []
    for m in (
        settings.openrouter_model,
        "google/gemini-2.0-flash-001",
        "openai/gpt-4o-mini",
        "meta-llama/llama-3.3-70b-instruct",
    ):
        if m and m not in candidate_models:
            candidate_models.append(m)

    client = OpenRouterCoachClient(
        api_key=settings.openrouter_api_key,
        base_url=base_url,
        model=candidate_models[0],
        timeout_sec=settings.openrouter_timeout_sec,
    )

    attempts: List[Dict[str, Any]] = []
    selected_result: OpenRouterVerificationResult | None = None

    for model_id in candidate_models:
        res = client.verify_key_and_completion(model_override=model_id)
        attempts.append(res.model_dump())
        if res.success and res.response_valid:
            selected_result = res
            client.model = model_id
            break
        # Stop probing additional models if the API key itself failed auth (401/403)
        if res.auth_http_status in {401, 403}:
            selected_result = res
            break
        if selected_result is None:
            selected_result = res

    # End-to-end DanceFeedbackEngine integration check using the verified model
    e2e_check: Dict[str, Any] = {
        "executed": False,
        "used_llm_phrasing": False,
        "coach_summary_generated": False,
        "llm_model_used": None,
        "llm_fallback_reason": None,
        "latency_ms": None,
        "sample_corrections": [],
        "coach_summary": None,
    }

    if selected_result and selected_result.success and selected_result.response_valid:
        probe_comp = _build_probe_comparison_report()
        fb_engine = DanceFeedbackEngine(
            llm_phrasing_fn=client.build_phrasing_fn(),
            llm_summary_fn=client.generate_session_summary,
            llm_model_name=client.model,
        )
        t0 = time.perf_counter()
        fb_report = fb_engine.generate_feedback(probe_comp)
        e2e_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        e2e_check = {
            "executed": True,
            "used_llm_phrasing": fb_report.used_llm_phrasing,
            "coach_summary_generated": bool(fb_report.coach_summary),
            "llm_model_used": fb_report.llm_model_used,
            "llm_fallback_reason": fb_report.llm_fallback_reason,
            "latency_ms": e2e_latency_ms,
            "sample_corrections": [
                {
                    "joint_name": c.joint_name,
                    "student_angle": c.student_angle,
                    "reference_angle": c.reference_angle,
                    "timestamp": c.timestamp,
                    "suggested_correction": c.suggested_correction,
                }
                for c in fb_report.immediate_corrections
            ],
            "coach_summary": fb_report.coach_summary,
        }

    # Simulated failure fallback check (HTTP 401 behavior without altering live key)
    broken_client = OpenRouterCoachClient(
        api_key="sk-or-v1-invalid-test-key-0000",
        base_url=base_url,
        model=client.model,
        timeout_sec=5.0,
    )
    probe_comp = _build_probe_comparison_report()
    fallback_engine = DanceFeedbackEngine(
        llm_phrasing_fn=broken_client.build_phrasing_fn(),
        llm_summary_fn=broken_client.generate_session_summary,
        llm_model_name=broken_client.model,
    )
    fb_fallback = fallback_engine.generate_feedback(probe_comp)
    fallback_check = {
        "used_llm_phrasing": fb_fallback.used_llm_phrasing,
        "coach_summary": fb_fallback.coach_summary,
        "llm_fallback_reason": fb_fallback.llm_fallback_reason,
        "immediate_corrections_count": len(fb_fallback.immediate_corrections),
        "overall_score_preserved": fb_fallback.overall_score == probe_comp.overall_performance.overall_score,
    }

    output_payload = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "key_masked": client.masked_key,
        "base_url": base_url,
        "configured_default_model": settings.openrouter_model,
        "openrouter_enabled_flag_in_env": settings.openrouter_enabled,
        "selected_verification": selected_result.model_dump() if selected_result else None,
        "model_attempts": attempts,
        "feedback_engine_live_check": e2e_check,
        "invalid_key_fallback_check": fallback_check,
    }

    out_path = BACKEND_ROOT / "data" / "openrouter_verification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = redact_sensitive(json.dumps(output_payload, indent=2))
    out_path.write_text(serialized, encoding="utf-8")

    print(serialized)
    print(f"\nSaved verification results to: {out_path}")

    if selected_result and selected_result.success and selected_result.response_valid:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
