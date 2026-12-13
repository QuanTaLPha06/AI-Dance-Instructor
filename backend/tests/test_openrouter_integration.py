"""
Deterministic Offline Tests for OpenRouter Integration, Config/Redaction, and Bounded LLM Coaching.

Covers:
1. Config & Redaction: `openrouter_enabled` defaults/PYTEST_CURRENT_TEST suppression,
   `redact_sensitive` for `sk-or-v1-...` and `AIza...` tokens, and `mask_api_key`.
2. OpenRouterCoachClient (with mocked `requests.Session`):
   - `verify_key_and_completion`, `phrase_correction`, `generate_session_summary` happy paths
   - HTTP 404 model promotion fallback
   - Numeric Fidelity Guard rejecting hallucinated/contradictory angles, timestamps, joints, refusals
   - Clean fallback on HTTP 401, 429, 500, timeout, network error, and malformed JSON
3. DanceFeedbackEngine & DanceCriticismEngine:
   - Bounded top-K (<= 8) `immediate_corrections` phrasing + cache adaptation
   - Per-job circuit breaker stopping subsequent LLM calls after 1st failure, setting
     `llm_fallback_reason`, and keeping deterministic cues & `overall_score` intact.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pytest
import requests

from app.core.config import SecuritySettings, get_settings, redact_sensitive
from app.engines.dance_criticism import DanceCriticismEngine
from app.infra.openrouter_client import (
    OpenRouterCoachClient,
    OpenRouterFallbackError,
    get_enabled_openrouter_client,
    mask_api_key,
    validate_phrasing_numeric_fidelity,
    validate_summary_numeric_fidelity,
)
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
from app.pipeline.dance_feedback_engine import DanceFeedbackEngine, FeedbackCorrectionItem


def _mock_response(status_code: int = 200, json_data: Any = None, text: str = "") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text if text else (json.dumps(json_data) if json_data is not None else "")
    if json_data is None and text:
        resp.json.side_effect = ValueError("No JSON")
    else:
        resp.json.return_value = json_data
    return resp


def _make_comparison_report(num_events: int = 10) -> ComparisonReport:
    joints = [
        "right_elbow",
        "left_knee",
        "left_elbow",
        "right_knee",
        "left_hip",
        "right_hip",
        "spine_torso",
    ]
    events: List[TimestampedCorrectionEvent] = []
    for idx in range(num_events):
        j_name = joints[idx % len(joints)]
        # Distinct measured/target values per event so numeric fidelity and cache adaptation can be tested cleanly
        measured = 70.0 + idx * 2.0
        target = 120.0 + idx * 1.5
        dev = abs(target - measured)
        events.append(
            TimestampedCorrectionEvent(
                event_id=idx + 1,
                student_timestamp_sec=round(0.5 + idx * 0.8, 2),
                reference_timestamp_sec=round(0.45 + idx * 0.8, 2),
                segment_id=0,
                joint_name=j_name,
                measured_deg=measured,
                target_deg=target,
                deviation_deg=dev,
                severity_level=4 if idx < 3 else 3,
                severity_label="CRITICAL" if idx < 3 else "SEVERE",
                color_hex="#EF4444" if idx < 3 else "#F97316",
                severity="critical" if idx < 3 else "severe",
                confidence=0.92,
                persistence_duration_sec=0.5,
                coaching_cue=f"Raw cue {idx}",
            )
        )

    return ComparisonReport(
        overall_performance=OverallPerformanceMetrics(
            overall_score=74.5,
            movement_accuracy_score=74.5,
            alignment_confidence_score=91.0,
            genre_applied="Kathak Classical Dance & Teaching Engine",
            reference_profile_id="ref_or_test",
            reference_duration_sec=10.0,
            student_duration_sec=10.2,
            tempo_ratio=1.02,
        ),
        spatial_similarity=SpatialSimilarityMetrics(
            normalized_geometry_score=84.0,
            mean_procrustes_disparity=0.06,
            camera_relative_trajectory_score=88.0,
            mean_camera_position_error=0.06,
        ),
        body_orientation=BodyOrientationMetrics(
            orientation_similarity_score=80.0,
            mean_torso_facing_error_deg=14.0,
            mean_torso_lean_error_deg=6.0,
            max_torso_facing_error_deg=22.0,
        ),
        joint_angle_deviations=[
            JointDeviationStat(
                joint_name="right_elbow",
                mean_deviation_deg=22.0,
                max_deviation_deg=50.0,
                p95_deviation_deg=48.0,
                within_tolerance_ratio=0.3,
                valid_samples=40,
            )
        ],
        temporal_alignment=TemporalAlignmentMetrics(
            dtw_distance=15.0,
            mean_phase_lag_sec=0.1,
            max_abs_phase_lag_sec=0.25,
            start_time_offset_sec=0.05,
            tempo_ratio=1.02,
            total_aligned_pairs=50,
            valid_aligned_pairs=48,
        ),
        rhythm_alignment=RhythmAlignmentMetrics(
            rhythm_score=78.0,
            dtw_tempo_score=80.0,
            beat_alignment_score=75.0,
            kinematic_peak_alignment_score=79.0,
            mean_beat_offset_sec=0.11,
            student_has_audio=True,
            reference_has_audio=True,
        ),
        movement_specific_scores=[
            MovementSegmentScore(
                segment_id=0,
                ref_start_time_sec=0.0,
                ref_end_time_sec=10.0,
                student_start_time_sec=0.0,
                student_end_time_sec=10.2,
                energy_level="medium",
                spatial_score=84.0,
                joint_score=70.0,
                orientation_score=80.0,
                segment_similarity_score=77.0,
                valid_pair_ratio=0.96,
                dominant_joints=["right_elbow", "left_knee"],
                primary_issue="Right elbow deviated",
            )
        ],
        movement_specific_errors=[],
        joint_specific_errors=[
            JointSpecificError(
                joint_name="right_elbow",
                mean_deviation_deg=22.0,
                max_deviation_deg=50.0,
                severity_level=4,
                severity_label="CRITICAL",
                color_hex="#EF4444",
                severity="critical",
                detection_confidence=0.92,
                coaching_cue="Right elbow deviated",
            )
        ],
        confidence_scores=ConfidenceScores(
            overall_confidence=91.0,
            student_valid_frame_ratio=0.96,
            reference_valid_frame_ratio=0.98,
            mean_student_landmark_confidence=0.92,
            valid_aligned_pair_ratio=0.96,
            dtw_path_monotonicity_score=1.0,
            occluded_frames_excluded=2,
        ),
        timestamped_correction_events=events,
        execution_time_sec=0.4,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 1. Config & Redaction Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_openrouter_disabled_by_default_and_suppressed_under_pytest(monkeypatch):
    # Even if OPENROUTER_ENABLED=true in env, PYTEST_CURRENT_TEST suppresses it
    monkeypatch.setenv("OPENROUTER_ENABLED", "true")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-testkey1234567890abcdef")
    get_settings.cache_clear()
    try:
        settings = get_settings()
        assert settings.openrouter_enabled is False
        assert get_enabled_openrouter_client(settings) is None

        # Without PYTEST_CURRENT_TEST and without OPENROUTER_ENABLED=true, default is False
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        monkeypatch.delenv("OPENROUTER_ENABLED", raising=False)
        default_settings = SecuritySettings()
        assert default_settings.openrouter_enabled is False
        assert get_enabled_openrouter_client(default_settings) is None
    finally:
        get_settings.cache_clear()


def test_redact_sensitive_and_mask_api_key():
    or_token = "sk-or-v1-0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcd"
    gem_token = "AIzaSyDummyTokenValue1234567890abcdefg"
    raw = (
        f"Auth error with Bearer {or_token} and fallback {gem_token} "
        f"at D:\\aidance\\backend\\secret.mp4 and api_key=mysecret123"
    )
    redacted = redact_sensitive(raw)
    assert or_token not in redacted
    assert "sk-or-v1-" not in redacted
    assert gem_token not in redacted
    assert "AIza" not in redacted
    assert "mysecret123" not in redacted
    assert "[REDACTED]" in redacted
    assert "[INTERNAL_PATH]" in redacted

    assert mask_api_key(None) == "[UNSET]"
    assert mask_api_key("") == "[UNSET]"
    assert mask_api_key("short") == "***"
    assert mask_api_key("12345678") == "123...78"
    masked = mask_api_key(or_token)
    assert masked == "sk-or-v1...abcd"
    assert or_token not in masked


# ─────────────────────────────────────────────────────────────────────────────
# 2. OpenRouter Client Happy Paths, 404 Promotion & Error Fallbacks
# ─────────────────────────────────────────────────────────────────────────────

def test_openrouter_verify_key_and_completion_happy_path():
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_response(
        200,
        {"data": {"label": "aidance-dev", "limit": 10.0, "usage": 0.1, "is_free_tier": False}},
    )
    session.post.return_value = _mock_response(
        200,
        {
            "choices": [
                {
                    "message": {
                        "content": "At 1.2s, extend your right elbow from 82° to 110° to complete the Hastak line."
                    }
                }
            ],
            "usage": {"prompt_tokens": 90, "completion_tokens": 20, "total_tokens": 110},
        },
    )

    client = OpenRouterCoachClient(
        api_key="sk-or-v1-testkey1234567890f57d",
        base_url="https://openrouter.ai/api/v1",
        model="google/gemini-2.0-flash-001",
        session=session,
    )
    res = client.verify_key_and_completion()
    assert res.success is True
    assert res.response_valid is True
    assert res.http_status == 200
    assert res.auth_http_status == 200
    assert res.key_masked == "sk-or-v1...f57d"
    assert res.usage == {"prompt_tokens": 90, "completion_tokens": 20, "total_tokens": 110}
    assert res.key_info is not None and res.key_info["label"] == "aidance-dev"
    session.get.assert_called_once()
    session.post.assert_called_once()


def test_openrouter_phrase_correction_and_404_model_promotion():
    session = MagicMock(spec=requests.Session)
    session.post.side_effect = [
        _mock_response(404, {"error": {"message": "Model not found"}}),
        _mock_response(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": "At 1.2s, lift your right elbow from 82° to 110° for a crisp Hastak line."
                        }
                    }
                ]
            },
        ),
    ]

    client = OpenRouterCoachClient(
        api_key="sk-or-v1-testkey1234567890f57d",
        model="retired/model-v0",
        fallback_models=("openai/gpt-4o-mini",),
        session=session,
    )
    payload = {
        "movement_name": "Kathak Hastak Phrase #1",
        "joint_name": "right_elbow",
        "reference_angle": 110.0,
        "student_angle": 82.0,
        "angular_deviation": 28.0,
        "severity": "severe",
        "timestamp": 1.2,
        "deterministic_cue": "Extend your right elbow (82° -> 110°).",
    }
    out = client.phrase_correction(payload)
    assert "110°" in out
    assert client.model == "openai/gpt-4o-mini"
    assert client.last_error is None
    assert session.post.call_count == 2


def test_openrouter_generate_session_summary_happy_and_fidelity_guard():
    report = _make_comparison_report(num_events=2)
    fb = DanceFeedbackEngine().generate_feedback(report)

    session = MagicMock(spec=requests.Session)
    session.post.return_value = _mock_response(
        200,
        {
            "choices": [
                {
                    "message": {
                        "content": (
                            "Your Kathak performance scored 74.5% overall with strong 91.0% alignment confidence. "
                            "Focus on extending your right elbow and aligning rhythm (78.0%) to reduce torso facing error."
                        )
                    }
                }
            ]
        },
    )
    client = OpenRouterCoachClient(
        api_key="sk-or-v1-testkey1234567890f57d",
        model="google/gemini-2.0-flash-001",
        session=session,
    )
    summary = client.generate_session_summary(fb, report)
    assert summary is not None
    assert "74.5%" in summary
    assert client.last_error is None

    # Ungrounded hallucinated percentage in summary -> rejected cleanly, returns None
    session.post.return_value = _mock_response(
        200,
        {
            "choices": [
                {
                    "message": {
                        "content": "Great job! You achieved 99.9% perfection on your turns and 42.3° on wrist."
                    }
                }
            ]
        },
    )
    bad_summary = client.generate_session_summary(fb, report)
    assert bad_summary is None
    assert client.last_error is not None
    assert "summary_numeric_fidelity_rejected" in client.last_error


def test_numeric_fidelity_guard_rejects_hallucinations_and_unmentioned_joints():
    payload = {
        "joint_name": "right_elbow",
        "student_angle": 82.0,
        "reference_angle": 110.0,
        "angular_deviation": 28.0,
        "timestamp": 1.2,
    }

    ok, reason = validate_phrasing_numeric_fidelity(
        "At 1.2s, extend your right elbow from 82° to 110° to match the instructor.",
        payload,
    )
    assert ok is True and reason is None

    # Contradictory / fabricated angle
    ok_bad_ang, reason_ang = validate_phrasing_numeric_fidelity(
        "At 1.2s, extend your right elbow from 75° to 135°.",
        payload,
    )
    assert ok_bad_ang is False
    assert reason_ang is not None and "ungrounded_angle" in reason_ang

    # Hallucinated different joint
    ok_bad_joint, reason_joint = validate_phrasing_numeric_fidelity(
        "At 1.2s, bend your left knee while keeping your right elbow at 110°.",
        payload,
    )
    assert ok_bad_joint is False
    assert reason_joint == "hallucinated_joint:left_knee"

    # Unexpected percentage
    ok_pct, reason_pct = validate_phrasing_numeric_fidelity(
        "Improve your right elbow by 25% to reach 110°.",
        payload,
    )
    assert ok_pct is False
    assert reason_pct == "unexpected_percentage:25%"

    # Refusal boilerplate
    ok_ref, reason_ref = validate_phrasing_numeric_fidelity(
        "As an AI language model, I cannot evaluate this right elbow.",
        payload,
    )
    assert ok_ref is False
    assert reason_ref == "refusal_boilerplate"

    # Also verify summary validator directly
    report = _make_comparison_report(num_events=1)
    fb = DanceFeedbackEngine().generate_feedback(report)
    ok_sum, reason_sum = validate_summary_numeric_fidelity(
        "Your overall score was 12.3% with 99.8s delay.", fb, report
    )
    assert ok_sum is False
    assert reason_sum is not None


@pytest.mark.parametrize(
    "mock_behavior,expected_err_prefix",
    [
        (_mock_response(401, {"error": {"message": "Invalid API key sk-or-v1-secret123456"}}), "http_401:"),
        (_mock_response(429, {"error": {"message": "Rate limit exceeded"}}), "http_429:"),
        (_mock_response(500, {"error": {"message": "Internal server error"}}), "http_500:"),
        (requests.Timeout("timed out"), "timeout:"),
        (requests.ConnectionError("dns failure"), "request_error:"),
        (_mock_response(200, json_data=None, text="<html>not json</html>"), "invalid_json_response"),
        (_mock_response(200, json_data={"choices": []}), "missing_choices_in_response"),
        (_mock_response(200, json_data={"choices": [{"message": {"content": "   "}}]}), "empty_completion_content"),
    ],
)
def test_openrouter_clean_fallback_on_http_network_and_json_errors(mock_behavior, expected_err_prefix):
    session = MagicMock(spec=requests.Session)
    if isinstance(mock_behavior, Exception):
        session.post.side_effect = mock_behavior
    else:
        session.post.return_value = mock_behavior

    client = OpenRouterCoachClient(
        api_key="sk-or-v1-testkey1234567890f57d",
        model="google/gemini-2.0-flash-001",
        session=session,
    )
    payload = {
        "movement_name": "Kathak Hastak Phrase #1",
        "joint_name": "right_elbow",
        "reference_angle": 110.0,
        "student_angle": 82.0,
        "angular_deviation": 28.0,
        "severity": "severe",
        "timestamp": 1.2,
        "deterministic_cue": "Extend your right elbow cleanly (82° → 110°).",
    }

    # phrase_correction falls back cleanly to deterministic_cue
    result = client.phrase_correction(payload)
    assert result == payload["deterministic_cue"]
    assert client.last_error is not None
    assert client.last_error.startswith(expected_err_prefix)
    # Secrets redacted even in last_error
    assert "sk-or-v1-secret123456" not in client.last_error

    # build_phrasing_fn raises OpenRouterFallbackError so DanceFeedbackEngine trips circuit breaker
    fn = client.build_phrasing_fn()
    assert fn is not None
    with pytest.raises(OpenRouterFallbackError):
        fn(payload)


# ─────────────────────────────────────────────────────────────────────────────
# 3. DanceFeedbackEngine Bounded Top-K & Circuit Breaker + DanceCriticismEngine
# ─────────────────────────────────────────────────────────────────────────────

def test_feedback_engine_bounded_top_k_and_per_job_circuit_breaker():
    # 12 events > max_immediate_corrections=8, covering 7 distinct joints -> at most 8 immediate items
    report = _make_comparison_report(num_events=12)

    # A. Happy path: bounded top-K <= 8 and cache reuse
    session_ok = MagicMock(spec=requests.Session)

    def _ok_post(*args, **kwargs):
        msgs = kwargs["json"]["messages"][1]["content"]
        # Echo back the exact numbers from the prompt so numeric fidelity passes
        import re

        stu = re.search(r"Student Angle:\s*([\d.]+)", msgs).group(1)
        ref = re.search(r"Reference Angle:\s*([\d.]+)", msgs).group(1)
        ts = re.search(r"Timestamp:\s*([\d.]+)s", msgs).group(1)
        jnt = re.search(r"Target Joint:\s*(\S+)", msgs).group(1).replace("_", " ")
        return _mock_response(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": f"At {ts}s, refine your {jnt} from {stu}° to {ref}°."
                        }
                    }
                ]
            },
        )

    session_ok.post.side_effect = _ok_post
    client_ok = OpenRouterCoachClient(
        api_key="sk-or-v1-testkey1234567890f57d",
        model="google/gemini-2.0-flash-001",
        session=session_ok,
    )
    engine_ok = DanceFeedbackEngine(
        llm_phrasing_fn=client_ok.build_phrasing_fn(),
        llm_summary_fn=client_ok.generate_session_summary,
        llm_model_name=client_ok.model,
    )
    # Wait: generate_session_summary post response needs valid summary text on final call
    call_counter = {"n": 0}

    def _ok_post_with_summary(*args, **kwargs):
        call_counter["n"] += 1
        msgs = kwargs["json"]["messages"][1]["content"]
        if "Overall Score:" in msgs:
            return _mock_response(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": "Overall score is 74.5% with 91.0% confidence; focus on right elbow and rhythm at 78.0%."
                            }
                        }
                    ]
                },
            )
        return _ok_post(*args, **kwargs)

    session_ok.post.side_effect = _ok_post_with_summary
    fb_ok = engine_ok.generate_feedback(report, max_immediate_corrections=8)
    assert len(fb_ok.immediate_corrections) == 8
    assert fb_ok.used_llm_phrasing is True
    assert fb_ok.coach_summary is not None
    assert fb_ok.llm_model_used == "google/gemini-2.0-flash-001"
    assert fb_ok.llm_fallback_reason is None
    # <= 8 phrasing calls + 1 summary call (never 12!)
    assert call_counter["n"] <= 9

    # B. Circuit breaker: 1st call returns HTTP 429 -> stops ALL subsequent phrasing & summary calls
    session_fail = MagicMock(spec=requests.Session)
    session_fail.post.return_value = _mock_response(429, {"error": {"message": "Quota exceeded"}})
    client_fail = OpenRouterCoachClient(
        api_key="sk-or-v1-testkey1234567890f57d",
        model="google/gemini-2.0-flash-001",
        session=session_fail,
    )
    engine_fail = DanceFeedbackEngine(
        llm_phrasing_fn=client_fail.build_phrasing_fn(),
        llm_summary_fn=client_fail.generate_session_summary,
        llm_model_name=client_fail.model,
    )
    fb_fail = engine_fail.generate_feedback(report, max_immediate_corrections=8)

    # Strictly 1 HTTP POST attempt made before circuit breaker opens
    assert session_fail.post.call_count == 1
    assert fb_fail.used_llm_phrasing is False
    assert fb_fail.coach_summary is None
    assert fb_fail.llm_fallback_reason is not None
    assert "http_429" in fb_fail.llm_fallback_reason
    # Deterministic fallback cues and numeric scores remain intact
    assert len(fb_fail.immediate_corrections) == 8
    assert fb_fail.overall_score == report.overall_performance.overall_score
    assert fb_fail.movement_accuracy_score == report.overall_performance.movement_accuracy_score
    assert all(c.suggested_correction for c in fb_fail.immediate_corrections)


def test_dance_criticism_engine_respects_pytest_suppression_and_accepts_injected_hooks(monkeypatch):
    monkeypatch.setenv("OPENROUTER_ENABLED", "true")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-testkey1234567890f57d")
    get_settings.cache_clear()
    try:
        # Auto-wiring suppressed under PYTEST_CURRENT_TEST
        crit = DanceCriticismEngine()
        assert crit.feedback_engine.llm_phrasing_fn is None
        assert crit.feedback_engine.llm_summary_fn is None

        # Explicit injection works deterministically
        crit_injected = DanceCriticismEngine(
            llm_phrasing_fn=lambda p: f"Tip: {p['deterministic_cue']}",
            llm_summary_fn=lambda fb, comp: f"Summary: {comp.overall_performance.overall_score:.1f}%",
            llm_model_name="mock/model",
        )
        fb = crit_injected.feedback_engine.generate_feedback(_make_comparison_report(num_events=2))
        assert fb.used_llm_phrasing is True
        assert fb.coach_summary == "Summary: 74.5%"
        assert fb.llm_model_used == "mock/model"
    finally:
        get_settings.cache_clear()


# ─────────────────────────────────────────────────────────────────────────────
# 4. Gate 2 Regression Tests (Negative Numbers & Fractional Cache Adaptation)
# ─────────────────────────────────────────────────────────────────────────────

def test_negative_number_numeric_fidelity_regressions():
    payload = {
        "joint_name": "right_elbow",
        "student_angle": 82.0,
        "reference_angle": 110.0,
        "angular_deviation": 28.0,
        "timestamp": 1.2,
    }

    # Phrasing guard rejects negative numbers when only positive measurements are grounded
    ok_neg_ang, reason_neg_ang = validate_phrasing_numeric_fidelity(
        "At 1.2s, extend your right elbow from -82° to 110°.",
        payload,
    )
    assert ok_neg_ang is False
    assert reason_neg_ang is not None and "ungrounded_angle" in reason_neg_ang

    ok_neg_ts, reason_neg_ts = validate_phrasing_numeric_fidelity(
        "At -1.2s, extend your right elbow from 82° to 110°.",
        payload,
    )
    assert ok_neg_ts is False
    assert reason_neg_ts is not None and "ungrounded_timestamp" in reason_neg_ts

    # Summary guard rejects negative angle (-28°) when only +28.0° is grounded,
    # rejects ungrounded negative bare numbers, accepts negative mean_phase_lag_sec (-0.26s),
    # and continues to accept range strings like "0.0s-3.1s" and "2-3".
    report = _make_comparison_report(num_events=1)
    report.temporal_alignment.mean_phase_lag_sec = -0.26
    report.movement_specific_scores[0].student_start_time_sec = 0.0
    report.movement_specific_scores[0].student_end_time_sec = 3.1
    fb = DanceFeedbackEngine().generate_feedback(report)

    ok_sum_neg_deg, reason_neg_deg = validate_summary_numeric_fidelity(
        "Overall score is 74.5% with -28° deviation on right elbow.",
        fb,
        report,
    )
    assert ok_sum_neg_deg is False
    assert reason_neg_deg is not None and "ungrounded_summary_metric" in reason_neg_deg

    ok_sum_neg_bare, reason_neg_bare = validate_summary_numeric_fidelity(
        "Overall score is 74.5% across -4 phrases.",
        fb,
        report,
    )
    assert ok_sum_neg_bare is False
    assert reason_neg_bare is not None and "ungrounded_summary_number" in reason_neg_bare

    ok_sum_valid, reason_valid = validate_summary_numeric_fidelity(
        "Overall score is 74.5% across 2-3 phases (0.0s-3.1s), with mean phase lag of -0.26s.",
        fb,
        report,
    )
    assert ok_sum_valid is True and reason_valid is None


def test_fractional_angle_cache_adaptation_regression():
    cached_entry = (
        "At 1.2s, extend your right elbow from 82.4° toward 110°.",
        "82",
        "110",
        "28",
        "1.2",
    )
    next_item = FeedbackCorrectionItem(
        movement_name="Kathak Hastak Phrase #1",
        joint_name="right_elbow",
        reference_angle=125.0,
        student_angle=90.1,
        angular_deviation=34.9,
        severity="SEVERE",
        severity_level=3,
        color_hex="#F97316",
        confidence=0.92,
        timestamp=2.4,
        reference_timestamp=2.3,
        correction_target="125.0° (±12.0°)",
        suggested_correction="Extend your right elbow (90° → 125°).",
        practice_recommendation="Right Hastak Alignment",
    )

    adapted = DanceFeedbackEngine._adapt_cached_phrasing(cached_entry, next_item)
    assert adapted is None

