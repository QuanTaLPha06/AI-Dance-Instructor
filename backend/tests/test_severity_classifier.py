"""
Unit Tests for the 5-Level Biomechanical Severity Classification System.

Covers:
1. All 5 severity levels (EXCELLENT, MINOR, MODERATE, SEVERE, CRITICAL) & colors.
2. Exact threshold boundaries (5.0, 12.0, 20.0, 30.0 degrees).
3. Genre-specific and joint-specific configurable thresholds.
4. Low-confidence cases (never classified as CRITICAL, confidence kept separate).
5. Missing landmark / NaN handling.
6. Temporal EMA smoothing, persistence tracking, and hysteresis anti-flicker.
7. Landmark positional error & JSON output schema consistency.
"""

import json
import pytest

from app.pipeline.severity_classifier import (
    JointThresholdConfig,
    SeverityClassifier,
    SeverityLevel,
)


@pytest.mark.parametrize(
    "deg, expected_level, expected_label, expected_color",
    [
        (0.0, SeverityLevel.EXCELLENT, "EXCELLENT", "Green"),
        (5.0, SeverityLevel.EXCELLENT, "EXCELLENT", "Green"),
        (5.01, SeverityLevel.MINOR, "MINOR", "Light Green"),
        (12.0, SeverityLevel.MINOR, "MINOR", "Light Green"),
        (12.01, SeverityLevel.MODERATE, "MODERATE", "Yellow/Orange"),
        (20.0, SeverityLevel.MODERATE, "MODERATE", "Yellow/Orange"),
        (20.01, SeverityLevel.SEVERE, "SEVERE", "Orange-Red"),
        (30.0, SeverityLevel.SEVERE, "SEVERE", "Orange-Red"),
        (30.01, SeverityLevel.CRITICAL, "CRITICAL", "Red"),
        (55.0, SeverityLevel.CRITICAL, "CRITICAL", "Red"),
    ],
)
def test_five_levels_and_exact_threshold_boundaries(deg, expected_level, expected_label, expected_color):
    clf = SeverityClassifier(genre="indian_classical")
    res = clf.classify_joint(
        joint_name="left_elbow",
        angular_deviation_deg=deg,
        detection_confidence=0.95,
        use_temporal_smoothing=False,
    )
    assert res.severity_level == int(expected_level)
    assert res.severity_label == expected_label
    assert res.color_name == expected_color
    assert res.detection_confidence == 0.95
    assert res.is_uncertain is False
    assert res.is_missing is False


def test_genre_and_joint_specific_thresholds():
    # Kathak spine_torso is stricter (excellent <= 4.0, minor <= 9.0, moderate <= 15.0, severe <= 24.0)
    kathak_clf = SeverityClassifier(genre="kathak")
    res_kathak_spine = kathak_clf.classify_joint("spine_torso", 25.0, use_temporal_smoothing=False)
    assert res_kathak_spine.severity_level == SeverityLevel.CRITICAL

    # Western freestyle is more permissive (excellent <= 7.0, minor <= 15.0, moderate <= 24.0, severe <= 35.0)
    western_clf = SeverityClassifier(genre="western_freestyle")
    res_western_spine = western_clf.classify_joint("spine_torso", 25.0, use_temporal_smoothing=False)
    assert res_western_spine.severity_level == SeverityLevel.SEVERE

    # Custom joint override
    custom_clf = SeverityClassifier(
        custom_thresholds={"left_knee": JointThresholdConfig(excellent_max_deg=2.0, minor_max_deg=6.0, moderate_max_deg=10.0, severe_max_deg=15.0)}
    )
    assert custom_clf.classify_joint("left_knee", 16.0, use_temporal_smoothing=False).severity_level == SeverityLevel.CRITICAL


def test_low_confidence_never_classified_as_critical():
    clf = SeverityClassifier(genre="kathak", min_confidence_threshold=0.35)
    res = clf.classify_joint(
        joint_name="right_knee",
        angular_deviation_deg=45.0,  # Would be CRITICAL if confident
        detection_confidence=0.18,
        use_temporal_smoothing=False,
    )
    assert res.is_uncertain is True
    assert res.severity_level < SeverityLevel.CRITICAL
    assert res.severity_level <= SeverityLevel.MINOR
    assert res.detection_confidence == 0.18
    assert res.recommendation is not None and "confidence" in res.recommendation.lower()


def test_missing_landmark_and_nan_handling():
    clf = SeverityClassifier(genre="kathak")

    res_missing = clf.classify_joint("left_ankle", angular_deviation_deg=15.0, detection_confidence=0.0, is_missing=True)
    assert res_missing.is_missing is True
    assert res_missing.severity_level == SeverityLevel.MISSING
    assert res_missing.severity_label == "MISSING"
    assert res_missing.color_name == "Gray"

    res_nan = clf.classify_joint("left_ankle", angular_deviation_deg=float("nan"), detection_confidence=0.9)
    assert res_nan.is_missing is True
    assert res_nan.severity_level == SeverityLevel.MISSING

    res_none = clf.classify_joint("left_ankle", angular_deviation_deg=None, detection_confidence=0.9)
    assert res_none.is_missing is True


def test_temporal_smoothing_persistence_and_hysteresis():
    clf = SeverityClassifier(
        genre="indian_classical",
        ema_alpha=0.5,
        custom_thresholds={
            "default": JointThresholdConfig(
                excellent_max_deg=5.0,
                minor_max_deg=12.0,
                moderate_max_deg=20.0,
                severe_max_deg=30.0,
                hysteresis_deg=1.5,
            )
        },
    )

    # Frame 1-3: sustained minor error (~10 deg)
    for _ in range(3):
        r = clf.classify_joint("left_elbow", 10.0, dt_sec=0.1, measured_deg=100.0, target_deg=110.0)
    assert r.severity_level == SeverityLevel.MINOR
    assert r.persistence_frames == 3
    assert r.persistence_duration_sec == pytest.approx(0.3, abs=1e-3)

    # Oscillate slightly above 12.0 (12.8 deg) -> hysteresis (12.0 + 1.5 = 13.5) prevents flickering to MODERATE
    r_osc = clf.classify_joint("left_elbow", 12.8, dt_sec=0.1)
    assert r_osc.severity_level == SeverityLevel.MINOR

    # Sustained jump well above 13.5 (e.g. 18 deg for 3 frames) -> upgrades cleanly to MODERATE
    for _ in range(3):
        r_mod = clf.classify_joint("left_elbow", 18.0, dt_sec=0.1)
    assert r_mod.severity_level == SeverityLevel.MODERATE

    # Slight dip to 11.4 deg -> hysteresis (12.0 - 1.5 = 10.5) prevents flickering back to MINOR
    r_hold = clf.classify_joint("left_elbow", 11.4, dt_sec=0.1)
    assert r_hold.severity_level == SeverityLevel.MODERATE

    # Build structured recommendation
    rec = clf.build_recommendation(r_mod)
    assert rec is not None
    assert rec.severity_level == SeverityLevel.MODERATE
    assert rec.priority_score > 0


def test_positional_error_and_json_output():
    clf = SeverityClassifier(genre="kathak")
    res = clf.classify_joint(
        joint_name="left_knee",
        angular_deviation_deg=4.0,
        positional_error=0.5,  # adds 0.5 * 15 = 7.5 deg -> 11.5 deg effective -> MINOR
        detection_confidence=0.9,
        measured_deg=116.0,
        target_deg=120.0,
        use_temporal_smoothing=False,
    )
    assert res.severity_level == SeverityLevel.MINOR
    assert res.normalized_deviation > 0
    payload = json.loads(res.model_dump_json())
    assert set(["severity_level", "severity_label", "color_hex", "detection_confidence", "is_uncertain", "is_missing"]).issubset(payload.keys())
