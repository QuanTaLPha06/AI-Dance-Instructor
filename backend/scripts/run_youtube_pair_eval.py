"""
End-to-End YouTube Dance-Video Pair Benchmark Harness for AiDance.

Evaluates a cached pair of normalized CFR H.264/AAC MP4 clips
(`ref_clip.mp4` and `stu_clip.mp4` under `backend/data/youtube_eval/clips/`)
across:
  1. Stage 1: ReferenceAnalyzer
  2. Stage 2: PoseSequenceExtractor + DTWAlignerEngine + DanceComparisonEngine
     + DanceFeedbackEngine (honoring OPENROUTER_ENABLED / OpenRouterCoachClient)
     + ComparisonVideoRenderer
  3. Frame-level CV Analyzer: YoloMediaPipePoseTracker + KinematicDeviationAnalyzer
     across evenly sampled frames covering the entire trimmed clips.

Usage:
    python scripts/run_youtube_pair_eval.py --mode baseline
    python scripts/run_youtube_pair_eval.py --mode improved
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _compute_sequence_angle_stability(
    joint_angles: np.ndarray,
    joint_names: List[str],
    valid_mask: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Computes per-joint standard deviation and mean frame-to-frame jitter over valid frames."""
    stats: Dict[str, Dict[str, float]] = {}
    for j_idx, j_name in enumerate(joint_names):
        vals = joint_angles[:, j_idx]
        valid_vals = vals[valid_mask]
        std_val = float(np.std(valid_vals)) if len(valid_vals) > 1 else 0.0

        diffs: List[float] = []
        for t in range(1, len(vals)):
            if valid_mask[t] and valid_mask[t - 1]:
                diffs.append(abs(float(vals[t] - vals[t - 1])))
        jitter_val = float(np.mean(diffs)) if diffs else 0.0
        stats[j_name] = {
            "std_deg": round(std_val, 3),
            "mean_frame_jitter_deg": round(jitter_val, 3),
        }
    return stats


def _evaluate_cv_tracker_on_clip(
    tracker: Any,
    KinematicDeviationAnalyzer: Any,
    clip_path: Path,
    num_samples: int = 24,
    target_pose_name: str = "kathak_hastak",
    reference_samples: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Runs YoloMediaPipePoseTracker + KinematicDeviationAnalyzer across evenly
    sampled frames spanning the entire trimmed clip (not truncated to 2.85s).
    """
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video clip for CV evaluation: {clip_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    duration_sec = total_frames / max(fps, 1.0)

    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Video clip has zero frames: {clip_path}")

    sample_count = min(num_samples, total_frames)
    indices = sorted(set(int(round(i)) for i in np.linspace(0, max(0, total_frames - 1), sample_count)))

    yolo_confs_all: List[float] = []
    yolo_confs_det: List[float] = []
    mp_det_flags: List[bool] = []
    mp_confs_det: List[float] = []
    mp_core_confs_det: List[float] = []
    per_frame_angles: List[Dict[str, float]] = []
    per_frame_deviations: List[float] = []
    per_frame_accuracy: List[float] = []
    sampled_records: List[Dict[str, Any]] = []

    core_indices = [11, 12, 23, 24, 25, 26, 27, 28]

    for s_i, f_idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        h, w = frame.shape[:2]
        if w > 640:
            new_h = max(2, int(round(h * (640.0 / w))))
            new_h -= new_h % 2
            frame = cv2.resize(frame, (640, new_h))

        pose_data = tracker.process_image(frame)
        y_conf = float(pose_data.get("yolo_confidence", 0.0))
        yolo_confs_all.append(y_conf)
        if y_conf > 0.0:
            yolo_confs_det.append(y_conf)

        mp_det = bool(pose_data.get("landmarks_detected", False))
        mp_det_flags.append(mp_det)
        vis = np.asarray(pose_data.get("mp_visibility", np.zeros((33,), dtype=np.float32)), dtype=np.float32)
        lms_3d = np.asarray(pose_data.get("mp_landmarks_3d", np.zeros((33, 3), dtype=np.float32)), dtype=np.float32)

        if mp_det:
            mp_confs_det.append(float(np.mean(np.clip(vis, 0.0, 1.0))))
            mp_core_confs_det.append(float(np.mean(np.clip(vis[core_indices], 0.0, 1.0))))

        ref_lms_3d = None
        if reference_samples:
            ref_idx = min(len(reference_samples) - 1, int(round((s_i / max(1, len(indices) - 1)) * (len(reference_samples) - 1))))
            if reference_samples[ref_idx].get("landmarks_detected"):
                ref_lms_3d = reference_samples[ref_idx]["mp_landmarks_3d"]

        analysis = KinematicDeviationAnalyzer.analyze_pose(
            current_lms_3d=lms_3d,
            target_pose_name=target_pose_name,
            target_lms_3d=ref_lms_3d,
            current_visibility=vis,
        )

        cur_angles = analysis.get("current_angles", {})
        per_frame_angles.append(cur_angles if mp_det else {})
        devs = analysis.get("deviations", {})
        if devs:
            per_frame_deviations.extend(abs(float(v)) for v in devs.values())
        if cur_angles:
            per_frame_accuracy.append(float(analysis.get("accuracy_score", 0.0)))

        sampled_records.append(
            {
                "frame_idx": f_idx,
                "timestamp_sec": round(f_idx / max(fps, 1.0), 3),
                "yolo_confidence": round(y_conf, 4),
                "landmarks_detected": mp_det,
                "mp_landmarks_3d": lms_3d,
            }
        )

    cap.release()

    # Compute per-joint angle std & jitter across valid sampled frames
    all_joint_names = sorted({jn for d in per_frame_angles for jn in d.keys()})
    joint_stability: Dict[str, Dict[str, float]] = {}
    for jn in all_joint_names:
        seq = [d.get(jn) for d in per_frame_angles]
        valid_vals = [float(v) for v in seq if v is not None]
        diffs = [
            abs(float(seq[t]) - float(seq[t - 1]))
            for t in range(1, len(seq))
            if seq[t] is not None and seq[t - 1] is not None
        ]
        joint_stability[jn] = {
            "valid_samples": len(valid_vals),
            "std_deg": round(float(np.std(valid_vals)), 3) if len(valid_vals) > 1 else 0.0,
            "mean_sample_jitter_deg": round(float(np.mean(diffs)), 3) if diffs else 0.0,
        }

    n_eval = len(sampled_records)
    yolo_det_rate = float(len(yolo_confs_det) / max(n_eval, 1))
    mp_det_rate = float(sum(1 for f in mp_det_flags if f) / max(n_eval, 1))

    return {
        "metrics": {
            "frames_evaluated": n_eval,
            "clip_duration_sec": round(duration_sec, 3),
            "coverage_span_sec": round(
                (sampled_records[-1]["timestamp_sec"] - sampled_records[0]["timestamp_sec"]) if sampled_records else 0.0,
                3,
            ),
            "yolo_detection_rate": round(yolo_det_rate, 4),
            "mean_yolo_confidence_detected": round(float(np.mean(yolo_confs_det)), 4) if yolo_confs_det else 0.0,
            "mean_yolo_confidence_all": round(float(np.mean(yolo_confs_all)), 4) if yolo_confs_all else 0.0,
            "mediapipe_detection_rate": round(mp_det_rate, 4),
            "mean_landmark_confidence_all": round(float(np.mean(mp_confs_det)), 4) if mp_confs_det else 0.0,
            "mean_core_landmark_confidence": round(float(np.mean(mp_core_confs_det)), 4) if mp_core_confs_det else 0.0,
            "mean_joint_deviation_deg": round(float(np.mean(per_frame_deviations)), 3) if per_frame_deviations else 0.0,
            "mean_frame_accuracy_score": round(float(np.mean(per_frame_accuracy)), 2) if per_frame_accuracy else 0.0,
            "per_joint_stability": joint_stability,
        },
        "sampled_records": sampled_records,
    }


def run_eval(
    mode: str,
    eval_dir: Path,
    genre_override: Optional[str] = None,
    skip_render: bool = False,
    cv_samples: int = 24,
) -> Dict[str, Any]:
    if mode == "baseline":
        os.environ["OPENROUTER_ENABLED"] = "false"

    from app.core.config import get_settings

    get_settings.cache_clear()
    settings = get_settings()

    if mode == "baseline" and settings.openrouter_enabled:
        raise RuntimeError("Baseline mode requires OPENROUTER_ENABLED=false.")

    from app.pipeline.beat_tracker import extract_musical_beats
    from app.pipeline.comparison_video_renderer import (
        AudioMode,
        ComparisonVideoRenderer,
        RenderConfig,
        RenderProfile,
    )
    from app.pipeline.dance_comparison_engine import DanceComparisonEngine
    from app.pipeline.dance_feedback_engine import DanceFeedbackEngine
    from app.pipeline.dtw_aligner import DTWAlignerEngine
    from app.pipeline.pose_sequence_extractor import PoseSequenceExtractor
    from app.pipeline.qwen_pose_corrector import KinematicDeviationAnalyzer, YoloMediaPipePoseTracker
    from app.pipeline.reference_analyzer import ReferenceAnalyzer
    from app.pipeline.reference_profile_builder import ReferenceProfileBuilder
    from app.pipeline.video_preprocessor import VideoPreprocessor

    clips_dir = eval_dir / "clips"
    ref_clip = clips_dir / "ref_clip.mp4"
    stu_clip = clips_dir / "stu_clip.mp4"
    meta_path = eval_dir / "pair_metadata.json"

    if not ref_clip.exists() or not stu_clip.exists():
        raise FileNotFoundError(
            f"Normalized clips missing in {clips_dir}. Expected ref_clip.mp4 and stu_clip.mp4."
        )

    pair_meta: Dict[str, Any] = {}
    if meta_path.exists():
        pair_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    genre = genre_override or pair_meta.get("genre", "kathak")
    target_pose_name = pair_meta.get("target_pose_standard", "kathak_hastak")

    ref_storage_dir = eval_dir / f"{mode}_ref_profile"
    ref_storage_dir.mkdir(parents=True, exist_ok=True)

    total_t0 = time.perf_counter()

    # ── 1. Stage 1: ReferenceAnalyzer ─────────────────────────────────────────
    t_s1 = time.perf_counter()
    tracker_s1 = YoloMediaPipePoseTracker()
    pose_ext_s1 = PoseSequenceExtractor(tracker=tracker_s1)
    ref_analyzer = ReferenceAnalyzer(
        storage_dir=ref_storage_dir,
        preprocessor=VideoPreprocessor(max_duration_sec=settings.max_video_duration_sec),
        pose_extractor=pose_ext_s1,
    )
    ref_res = ref_analyzer.analyze_and_build(
        video_path=ref_clip,
        dancer_name=pair_meta.get("reference", {}).get("channel", "ReferenceDancer"),
        genre=genre,
        notes=f"YouTube eval ({mode}) reference clip",
    )
    stage1_latency = round(time.perf_counter() - t_s1, 3)

    # ── 2. Stage 2: Pose Extraction + DTW + Comparison + Feedback + Render ────
    pre = VideoPreprocessor(max_duration_sec=settings.max_video_duration_sec)
    t_pre = time.perf_counter()
    stu_probe = pre.probe_and_validate(stu_clip)
    stu_plan = pre.compute_sampling_plan(stu_probe)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "stu_audio.wav"
        extracted_wav = pre.extract_audio_wav(stu_clip, stu_probe, wav_path)
        stu_beats = extract_musical_beats(extracted_wav) if extracted_wav else np.array([], dtype=np.float32)

        tracker_s2 = YoloMediaPipePoseTracker()
        stu_seq = PoseSequenceExtractor(tracker=tracker_s2).extract_from_stream(
            pre.stream_normalized_frames(stu_clip, stu_probe, stu_plan)
        )
    stage2_pose_latency = round(time.perf_counter() - t_pre, 3)

    ref_meta, ref_arrays = ReferenceProfileBuilder(storage_dir=ref_storage_dir).load_profile(ref_res.profile_id)

    t_dtw = time.perf_counter()
    comp_engine = DanceComparisonEngine(profile_storage_dir=ref_storage_dir)
    ref_feats = comp_engine._build_alignment_features(
        ref_arrays["landmarks_3d"].astype(np.float32),
        ref_arrays["biomechanical_features"].astype(np.float32),
        ref_arrays["joint_angles"].astype(np.float32),
        ref_arrays["valid_frame_mask"].astype(bool),
    )
    stu_feats = comp_engine._build_alignment_features(
        stu_seq.landmarks_3d,
        stu_seq.biomechanical_features,
        stu_seq.joint_angles,
        stu_seq.valid_frame_mask,
    )
    dtw_dist, warp_path, _ = DTWAlignerEngine.align_joint_trajectories(ref_feats, stu_feats)
    dtw_latency = round(time.perf_counter() - t_dtw, 3)

    t_cmp = time.perf_counter()
    comp_report = comp_engine.compare_extracted_sequence(
        ref_metadata=ref_meta,
        ref_arrays=ref_arrays,
        stu_probe=stu_probe,
        stu_plan=stu_plan,
        stu_seq=stu_seq,
        stu_musical_beats=stu_beats,
        genre_override=genre,
        precomputed_warp_path=warp_path,
        precomputed_dtw_distance=dtw_dist,
    )
    comparison_latency = round(time.perf_counter() - t_cmp, 3)

    # OpenRouter LLM Coaching Wiring (when enabled and not baseline)
    llm_phrasing_fn = None
    llm_summary_fn = None
    openrouter_client = None
    openrouter_active = bool(settings.openrouter_enabled and mode != "baseline")
    if openrouter_active:
        try:
            from app.infra.openrouter_client import get_enabled_openrouter_client

            openrouter_client = get_enabled_openrouter_client(settings)
            if openrouter_client is not None:
                llm_phrasing_fn = openrouter_client.build_phrasing_fn()
                llm_summary_fn = getattr(openrouter_client, "generate_session_summary", None)
        except Exception as exc:
            print(f"[OpenRouter] Warning initializing client: {exc}")

    fb_init_params = inspect.signature(DanceFeedbackEngine.__init__).parameters
    fb_kwargs: Dict[str, Any] = {"llm_phrasing_fn": llm_phrasing_fn}
    if "llm_summary_fn" in fb_init_params:
        fb_kwargs["llm_summary_fn"] = llm_summary_fn
    if "llm_model_name" in fb_init_params and openrouter_client is not None:
        fb_kwargs["llm_model_name"] = openrouter_client.model
    feedback_engine = DanceFeedbackEngine(**fb_kwargs)

    t_fb = time.perf_counter()
    fb_report = feedback_engine.generate_feedback(comp_report)
    if (
        openrouter_active
        and openrouter_client is not None
        and getattr(fb_report, "coach_summary", None) is None
        and callable(llm_summary_fn)
    ):
        try:
            summary_txt = llm_summary_fn(fb_report, comp_report)
            if isinstance(summary_txt, str) and summary_txt.strip() and hasattr(fb_report, "coach_summary"):
                fb_report.coach_summary = summary_txt.strip()
        except Exception as exc:
            print(f"[OpenRouter] Session summary fallback: {exc}")
    feedback_latency = round(time.perf_counter() - t_fb, 3)

    render_result_dict: Optional[Dict[str, Any]] = None
    render_latency = 0.0
    out_video = eval_dir / f"{mode}_comparison.mp4"
    if not skip_render:
        t_rnd = time.perf_counter()
        render_res = ComparisonVideoRenderer(
            validator_preprocessor=VideoPreprocessor(max_duration_sec=max(60.0, settings.max_video_duration_sec * 2))
        ).render(
            instructor_video_path=ref_clip,
            student_video_path=stu_clip,
            output_path=out_video,
            warp_path=warp_path,
            ref_arrays=ref_arrays,
            stu_landmarks_2d=stu_seq.landmarks_2d,
            stu_timestamps_sec=stu_seq.timestamps_sec,
            stu_joint_angles=stu_seq.joint_angles,
            stu_valid_mask=stu_seq.valid_frame_mask,
            stu_landmark_confidence=stu_seq.landmark_confidence,
            stu_scaled_size=(stu_plan.scaled_width, stu_plan.scaled_height),
            ref_scaled_size=(ref_meta.sampling_plan.scaled_width, ref_meta.sampling_plan.scaled_height),
            comparison_report=comp_report,
            feedback_report=fb_report,
            config=RenderConfig(profile=RenderProfile.DETAILED_ANALYSIS, audio_mode=AudioMode.AUTO),
        )
        render_latency = round(time.perf_counter() - t_rnd, 3)
        render_result_dict = render_res.model_dump()

    # ── 3. Standalone CV Analyzer (YoloMediaPipePoseTracker + KinematicDeviationAnalyzer)
    t_cv = time.perf_counter()
    cv_tracker = YoloMediaPipePoseTracker()
    cv_ref = _evaluate_cv_tracker_on_clip(
        tracker=cv_tracker,
        KinematicDeviationAnalyzer=KinematicDeviationAnalyzer,
        clip_path=ref_clip,
        num_samples=cv_samples,
        target_pose_name=target_pose_name,
    )
    if hasattr(cv_tracker, "reset_temporal_state"):
        cv_tracker.reset_temporal_state()
    cv_stu = _evaluate_cv_tracker_on_clip(
        tracker=cv_tracker,
        KinematicDeviationAnalyzer=KinematicDeviationAnalyzer,
        clip_path=stu_clip,
        num_samples=cv_samples,
        target_pose_name=target_pose_name,
        reference_samples=cv_ref["sampled_records"],
    )
    cv_latency = round(time.perf_counter() - t_cv, 3)

    # Close trackers cleanly if supported
    for tr in (tracker_s1, tracker_s2, cv_tracker):
        if hasattr(tr, "close"):
            try:
                tr.close()
            except Exception:
                pass

    total_latency = round(time.perf_counter() - total_t0, 3)

    # Compute Stage 1 & Stage 2 sequence-level YOLO & angle-stability stats
    ref_yolo_confs = ref_arrays["yolo_confidences"]
    ref_yolo_det = ref_yolo_confs[ref_yolo_confs > 0]
    stu_yolo_confs = stu_seq.yolo_confidences
    stu_yolo_det = stu_yolo_confs[stu_yolo_confs > 0]

    ref_seq_stability = _compute_sequence_angle_stability(
        ref_arrays["joint_angles"],
        ref_meta.joint_angle_names,
        ref_arrays["valid_frame_mask"].astype(bool),
    )
    stu_seq_stability = _compute_sequence_angle_stability(
        stu_seq.joint_angles,
        stu_seq.joint_angle_names,
        stu_seq.valid_frame_mask,
    )

    comp_dict = comp_report.model_dump()
    fb_dict = fb_report.model_dump()

    results: Dict[str, Any] = {
        "mode": mode,
        "genre": genre,
        "openrouter_enabled_setting": bool(settings.openrouter_enabled),
        "openrouter_active": openrouter_active,
        "openrouter_model_configured": settings.openrouter_model if openrouter_active else None,
        "pair_metadata": {
            "reference_clip": str(ref_clip),
            "student_clip": str(stu_clip),
            "reference_url": pair_meta.get("reference", {}).get("url"),
            "reference_title": pair_meta.get("reference", {}).get("title"),
            "student_url": pair_meta.get("student", {}).get("url"),
            "student_title": pair_meta.get("student", {}).get("title"),
        },
        "latency_sec": {
            "stage1_reference_ingest": stage1_latency,
            "stage2_student_pose_extraction": stage2_pose_latency,
            "stage2_dtw_alignment": dtw_latency,
            "stage2_comparison": comparison_latency,
            "stage2_feedback_generation": feedback_latency,
            "stage2_video_rendering": render_latency,
            "cv_analyzer_sampled_eval": cv_latency,
            "total_end_to_end": total_latency,
        },
        "pose_tracking_summary": {
            "yolo_available": bool(getattr(tracker_s2, "yolo_model", None) is not None),
            "reference_stage1": {
                "total_frames": int(ref_meta.quality_metrics.total_frames),
                "valid_frames": int(ref_meta.quality_metrics.valid_frames),
                "valid_frame_ratio": float(ref_meta.quality_metrics.valid_frame_ratio),
                "mean_landmark_confidence": float(ref_meta.quality_metrics.mean_confidence),
                "interpolated_frames": int(ref_meta.quality_metrics.interpolated_frames),
                "occluded_frames_count": int(ref_meta.quality_metrics.occluded_frames_count),
                "yolo_detection_rate": round(float(len(ref_yolo_det) / max(len(ref_yolo_confs), 1)), 4),
                "mean_yolo_confidence_detected": round(float(np.mean(ref_yolo_det)), 4) if len(ref_yolo_det) else 0.0,
                "joint_angle_stability": ref_seq_stability,
            },
            "student_stage2": {
                "total_frames": int(len(stu_seq.landmarks_3d)),
                "valid_frames": int(np.sum(stu_seq.valid_frame_mask)),
                "valid_frame_ratio": float(stu_seq.valid_frame_ratio),
                "mean_landmark_confidence": float(stu_seq.mean_confidence),
                "interpolated_frames": int(stu_seq.interpolated_frames),
                "occluded_frames_count": int(len(stu_seq.occluded_frame_indices)),
                "yolo_detection_rate": round(float(len(stu_yolo_det) / max(len(stu_yolo_confs), 1)), 4),
                "mean_yolo_confidence_detected": round(float(np.mean(stu_yolo_det)), 4) if len(stu_yolo_det) else 0.0,
                "joint_angle_stability": stu_seq_stability,
            },
        },
        "cv_analyzer_metrics": {
            "reference_clip": cv_ref["metrics"],
            "student_clip": cv_stu["metrics"],
        },
        "key_metrics": {
            "overall_score": comp_dict["overall_performance"]["overall_score"],
            "movement_accuracy_score": comp_dict["overall_performance"]["movement_accuracy_score"],
            "alignment_confidence_score": comp_dict["overall_performance"]["alignment_confidence_score"],
            "normalized_geometry_score": comp_dict["spatial_similarity"]["normalized_geometry_score"],
            "mean_procrustes_disparity": comp_dict["spatial_similarity"]["mean_procrustes_disparity"],
            "camera_relative_trajectory_score": comp_dict["spatial_similarity"]["camera_relative_trajectory_score"],
            "orientation_similarity_score": comp_dict["body_orientation"]["orientation_similarity_score"],
            "mean_torso_facing_error_deg": comp_dict["body_orientation"]["mean_torso_facing_error_deg"],
            "mean_torso_lean_error_deg": comp_dict["body_orientation"]["mean_torso_lean_error_deg"],
            "dtw_distance": comp_dict["temporal_alignment"]["dtw_distance"],
            "mean_phase_lag_sec": comp_dict["temporal_alignment"]["mean_phase_lag_sec"],
            "max_abs_phase_lag_sec": comp_dict["temporal_alignment"]["max_abs_phase_lag_sec"],
            "rhythm_score": comp_dict["rhythm_alignment"]["rhythm_score"],
            "dtw_tempo_score": comp_dict["rhythm_alignment"]["dtw_tempo_score"],
            "beat_alignment_score": comp_dict["rhythm_alignment"]["beat_alignment_score"],
            "kinematic_peak_alignment_score": comp_dict["rhythm_alignment"]["kinematic_peak_alignment_score"],
            "mean_beat_offset_sec": comp_dict["rhythm_alignment"]["mean_beat_offset_sec"],
            "occluded_frames_excluded": comp_dict["confidence_scores"]["occluded_frames_excluded"],
            "valid_aligned_pair_ratio": comp_dict["confidence_scores"]["valid_aligned_pair_ratio"],
            "mirror_detected": comp_dict.get("mirror_detected"),
            "used_llm_phrasing": fb_dict.get("used_llm_phrasing"),
            "llm_model_used": fb_dict.get("llm_model_used"),
            "llm_fallback_reason": fb_dict.get("llm_fallback_reason"),
            "coach_summary": fb_dict.get("coach_summary"),
        },
        "comparison_report": comp_dict,
        "feedback_report": fb_dict,
        "render_result": render_result_dict,
    }

    out_json = eval_dir / f"{mode}_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Eval:{mode}] Saved results to {out_json}")
    print(json.dumps({"latency_sec": results["latency_sec"], "key_metrics": results["key_metrics"]}, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="AiDance YouTube Pair End-to-End Evaluation Harness")
    parser.add_argument("--mode", choices=["baseline", "improved"], required=True)
    parser.add_argument("--genre", default=None, help="Override dance genre (default from pair_metadata.json or 'kathak')")
    parser.add_argument(
        "--eval-dir",
        default=str(BACKEND_DIR / "data" / "youtube_eval"),
        help="Directory containing clips/ and pair_metadata.json",
    )
    parser.add_argument("--cv-samples", type=int, default=24, help="Number of evenly sampled frames for CV analyzer")
    parser.add_argument("--skip-render", action="store_true", help="Skip rendering comparison MP4")
    args = parser.parse_args()

    run_eval(
        mode=args.mode,
        eval_dir=Path(args.eval_dir),
        genre_override=args.genre,
        skip_render=args.skip_render,
        cv_samples=args.cv_samples,
    )


if __name__ == "__main__":
    main()
