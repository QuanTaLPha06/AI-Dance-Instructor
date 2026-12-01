"""
Evaluation Benchmark Harness for AiDance Three-Engine Architecture.

Measures:
- Joint-angle MAE and RMSE (degrees)
- Temporal alignment accuracy (mean phase alignment error in seconds)
- 5-level severity classification Precision, Recall, Macro-F1
- Feedback correctness rate (joint + direction)
- Occlusion false-positive rate (must be 0.0)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from app.engines.dance_criticism import DanceCriticismEngine
from app.engines.dance_intelligence import DanceIntelligenceEngine
from app.pipeline.movement_segmenter import MovementSegmenter
from app.pipeline.pose_sequence_extractor import CANONICAL_JOINT_ANGLES, PoseSequenceResult
from app.pipeline.reference_profile_builder import ReferenceProfileBuilder, ReferenceProfileMetadata
from app.pipeline.video_preprocessor import SamplingPlan, VideoProbeMetadata


def _build_pose_sequence_with_elbow_angle(
    num_frames: int,
    fps: float,
    elbow_deg: float,
    confidence: float,
    occluded_frames: set[int],
    delay_frames: int = 0,
) -> PoseSequenceResult:
    """
    Constructs a physically consistent 3D landmark sequence where the left elbow
    angle (Shoulder 11 -> Elbow 13 -> Wrist 15) equals `elbow_deg` exactly.
    """
    lms_3d = np.zeros((num_frames, 33, 3), dtype=np.float32)
    lms_2d = np.zeros((num_frames, 33, 2), dtype=np.float32)
    conf = np.full((num_frames, 33), confidence, dtype=np.float32)
    ts = np.array([round(i / fps, 4) for i in range(num_frames)], dtype=np.float32)
    valid = np.ones((num_frames,), dtype=bool)
    yolo_conf = np.full((num_frames,), confidence, dtype=np.float32)

    for i in range(num_frames):
        if i in occluded_frames:
            valid[i] = False
            conf[i] = 0.0
            continue

        # Slight temporal wave on right arm so DTW has temporal structure
        eff_i = max(0, i - delay_frames)
        wave = 0.08 * math.sin(eff_i * 0.35)

        lms_3d[i, 0] = [0.0, -0.7, 0.0]
        lms_3d[i, 11] = [-0.2, -0.4, 0.0]  # L shoulder
        lms_3d[i, 12] = [0.2, -0.4, 0.0]   # R shoulder
        lms_3d[i, 13] = [-0.2, -0.1, 0.0]  # L elbow (vertical upper arm: BA = (0, -0.3, 0))
        lms_3d[i, 14] = [0.4, -0.2 + wave, 0.0]
        lms_3d[i, 16] = [0.55, -0.05 + wave, 0.0]

        # Vector BA = Shoulder - Elbow = (0, -0.3, 0) (points -Y).
        # Set Wrist = Elbow + 0.3 * (-sin(theta), -cos(theta), 0) so angle(BA, BC) == elbow_deg!
        rad = math.radians(elbow_deg)
        lms_3d[i, 15] = [-0.2 - 0.3 * math.sin(rad), -0.1 - 0.3 * math.cos(rad), 0.0]

        lms_3d[i, 23] = [-0.15, 0.0, 0.0]
        lms_3d[i, 24] = [0.15, 0.0, 0.0]
        lms_3d[i, 25] = [-0.18, 0.4, 0.0]
        lms_3d[i, 26] = [0.18, 0.4, 0.0]
        lms_3d[i, 27] = [-0.18, 0.8, 0.0]
        lms_3d[i, 28] = [0.18, 0.8, 0.0]

        lms_2d[i] = (lms_3d[i, :, :2] + 1.0) * 160.0

    from app.pipeline.joint_analytics import JointAnalyticsEngine
    from app.pipeline.kathak_ai_engine import KathakDataProcessor

    j_angles = np.zeros((num_frames, len(CANONICAL_JOINT_ANGLES)), dtype=np.float32)
    for t in range(num_frames):
        if valid[t]:
            ang = JointAnalyticsEngine.extract_frame_joint_angles(lms_3d[t])
            for j_i, j_n in enumerate(CANONICAL_JOINT_ANGLES):
                j_angles[t, j_i] = ang.get(j_n, 0.0)

    bio = KathakDataProcessor.extract_50d_features(lms_3d).astype(np.float32)
    valid_ratio = float(np.mean(valid.astype(np.float32)))
    mean_c = float(np.mean(conf[valid])) if np.any(valid) else 0.0

    return PoseSequenceResult(
        landmarks_3d=lms_3d,
        landmarks_2d=lms_2d,
        landmark_confidence=conf,
        timestamps_sec=ts,
        valid_frame_mask=valid,
        yolo_confidences=yolo_conf,
        joint_angles=j_angles,
        joint_angle_names=list(CANONICAL_JOINT_ANGLES),
        biomechanical_features=bio,
        valid_frame_ratio=valid_ratio,
        mean_confidence=mean_c,
        interpolated_frames=0,
        occluded_frame_indices=sorted(occluded_frames),
    )


def run_benchmark(dataset_path: str | Path, work_dir: Path) -> Dict[str, Any]:
    data = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    intel = DanceIntelligenceEngine(storage_dir=work_dir)
    criticism = DanceCriticismEngine(profile_storage_dir=work_dir)

    angle_errors: List[float] = []
    phase_errors: List[float] = []
    y_true: List[int] = []
    y_pred: List[int] = []
    fb_checks: List[bool] = []
    occlusion_fps = 0
    occlusion_cases = 0

    for idx, pair in enumerate(data["pairs"]):
        n_frames = int(round(pair["duration_sec"] * pair["fps"]))
        fps = float(pair["fps"])

        ref_seq = _build_pose_sequence_with_elbow_angle(n_frames, fps, pair["ref_left_elbow_deg"], 0.95, set())
        stu_seq = _build_pose_sequence_with_elbow_angle(
            n_frames,
            fps,
            pair["stu_left_elbow_deg"],
            pair["confidence"],
            set(pair["occluded_frames"]),
            delay_frames=pair["temporal_delay_frames"],
        )

        probe = VideoProbeMetadata(
            file_path="eval_synthetic.mp4",
            file_size_bytes=1024,
            container_format="isobmff:mp42",
            video_codec="h264",
            width=320,
            height=320,
            display_width=320,
            display_height=320,
            duration_sec=pair["duration_sec"],
            native_fps=fps,
            frame_count=n_frames,
        )
        plan = SamplingPlan(
            target_fps=fps,
            expected_sampled_frames=n_frames,
            scaled_width=320,
            scaled_height=320,
            max_duration_sec=30.0,
        )
        seg_summary = MovementSegmenter().segment(
            ref_seq.landmarks_3d, ref_seq.timestamps_sec, ref_seq.joint_angles, ref_seq.joint_angle_names, fps
        )
        builder = ReferenceProfileBuilder(storage_dir=work_dir)
        pid = f"eval_{pair['pair_id']}"
        builder.build_and_save(
            profile_id=pid,
            dancer_name="EvalRef",
            genre=pair["genre"],
            notes="",
            probe_meta=probe,
            sampling_plan=plan,
            pose_seq=ref_seq,
            segmentation=seg_summary,
            musical_beats=np.array([], dtype=np.float32),
        )
        ref_meta, ref_arrays = intel.load_reference_profile(pid)

        comp, fb = criticism.evaluate_extracted(
            ref_metadata=ref_meta,
            ref_arrays=ref_arrays,
            stu_probe=probe,
            stu_plan=plan,
            stu_seq=stu_seq,
        )

        exp_lvl = int(pair["expected_severity_level"])
        if exp_lvl == -1:
            occlusion_cases += 1
            if len(comp.joint_specific_errors) > 0 or len(fb.immediate_corrections) > 0:
                occlusion_fps += 1
            continue

        # Joint-angle error vs ground truth
        expected_dev = abs(pair["stu_left_elbow_deg"] - pair["ref_left_elbow_deg"])
        stat = next(s for s in comp.joint_angle_deviations if s.joint_name == "left_elbow")
        angle_errors.append(abs(stat.mean_deviation_deg - expected_dev))

        # Temporal phase error
        expected_lag = pair["temporal_delay_frames"] / fps
        phase_errors.append(abs(comp.temporal_alignment.mean_phase_lag_sec - expected_lag))

        # Severity classification check
        y_true.append(exp_lvl)
        err_match = [e for e in comp.joint_specific_errors if e.joint_name == "left_elbow"]
        pred_lvl = err_match[0].severity_level if err_match else 0
        y_pred.append(pred_lvl)

        # Feedback correctness check
        if pair["expected_feedback_joint"] is None:
            fb_checks.append(len(fb.immediate_corrections) == 0)
        else:
            matches = [
                c for c in fb.immediate_corrections
                if c.joint_name == pair["expected_feedback_joint"]
                and pair["expected_feedback_direction"] in c.suggested_correction.lower()
            ]
            fb_checks.append(len(matches) > 0)

    # Compute Macro-F1 across observed levels
    labels = sorted(set(y_true) | set(y_pred))
    precisions, recalls, f1s = [], [], []
    for lbl in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp == lbl)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != lbl and yp == lbl)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp != lbl)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    return {
        "pairs_evaluated": len(data["pairs"]),
        "joint_angle_mae_deg": round(float(np.mean(angle_errors)), 4),
        "joint_angle_rmse_deg": round(float(np.sqrt(np.mean(np.square(angle_errors)))), 4),
        "temporal_alignment_mae_sec": round(float(np.mean(phase_errors)), 4),
        "severity_precision": round(float(np.mean(precisions)), 4),
        "severity_recall": round(float(np.mean(recalls)), 4),
        "severity_macro_f1": round(float(np.mean(f1s)), 4),
        "feedback_correctness_rate": round(float(np.mean(fb_checks)), 4),
        "occlusion_false_positive_rate": round(occlusion_fps / max(1, occlusion_cases), 4),
    }


if __name__ == "__main__":
    import tempfile
    ds = Path(__file__).parent / "annotated_eval_dataset.json"
    with tempfile.TemporaryDirectory() as td:
        report = run_benchmark(ds, Path(td))
        print(json.dumps(report, indent=2))
