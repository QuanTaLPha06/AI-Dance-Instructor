"""
Reference-versus-Student Dance Comparison Engine (Stage 2 of Two-Stage Architecture).

Compares a student's dance video against a previously validated Reference Dance Profile.
Completely independent from the FastAPI/API layer.

Key Engineering Guarantees:
1. Same VideoPreprocessor + PoseSequenceExtractor contract as Stage 1.
2. FastDTW temporal alignment over 50D biomechanical + joint-angle features (never raw frame indices).
3. Preserves original reference and student timestamps.
4. Evaluates BOTH Procrustes-normalized geometry AND un-normalized body orientation +
   camera-relative stage trajectory (does not blindly strip orientation).
5. Excludes occluded/missing-detection frames from accuracy averages (never scores missing poses as 0-error).
6. Separates model/alignment confidence from actual movement accuracy.
7. Evaluates per-movement-segment similarity using Stage 1 choreography phrases.
8. Outputs a deterministic, explainable, reproducible JSON-serializable ComparisonReport.
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

from app.core.genre_configs import GenreProfile, get_genre_profile
from app.pipeline.beat_tracker import (
    compute_beat_alignment_score,
    extract_kinematic_beats,
    extract_musical_beats,
)
from app.pipeline.dtw_aligner import DTWAlignerEngine
from app.pipeline.kathak_ai_engine import KathakDataProcessor
from app.pipeline.movement_segmenter import MovementSegment, MovementSegmenter
from app.pipeline.pose_sequence_extractor import (
    CANONICAL_JOINT_ANGLES,
    PoseSequenceExtractor,
    PoseSequenceResult,
)
from app.pipeline.procrustes_normalizer import ProcrustesNormalizer
from app.pipeline.reference_profile_builder import (
    ReferenceProfileBuilder,
    ReferenceProfileMetadata,
)
from app.pipeline.reference_validator import ReferenceValidator
from app.pipeline.severity_classifier import SeverityClassifier, SeverityLevel
from app.pipeline.video_preprocessor import VideoPreprocessor

logger = logging.getLogger("aidance.dance_comparison_engine")


# ─────────────────────────────────────────────────────────────────────────────
# Typed Structured Report Schemas
# ─────────────────────────────────────────────────────────────────────────────

class OverallPerformanceMetrics(BaseModel):
    overall_score: float
    movement_accuracy_score: float
    alignment_confidence_score: float
    genre_applied: str
    reference_profile_id: str
    reference_duration_sec: float
    student_duration_sec: float
    tempo_ratio: float


class SpatialSimilarityMetrics(BaseModel):
    normalized_geometry_score: float
    mean_procrustes_disparity: float
    camera_relative_trajectory_score: float
    mean_camera_position_error: float


class BodyOrientationMetrics(BaseModel):
    orientation_similarity_score: float
    mean_torso_facing_error_deg: float
    mean_torso_lean_error_deg: float
    max_torso_facing_error_deg: float


class JointDeviationStat(BaseModel):
    joint_name: str
    mean_deviation_deg: float
    max_deviation_deg: float
    p95_deviation_deg: float
    within_tolerance_ratio: float
    valid_samples: int
    joint_similarity_score: float = 0.0


class TemporalAlignmentMetrics(BaseModel):
    dtw_distance: float
    mean_phase_lag_sec: float
    max_abs_phase_lag_sec: float
    start_time_offset_sec: float
    tempo_ratio: float
    total_aligned_pairs: int
    valid_aligned_pairs: int


class RhythmAlignmentMetrics(BaseModel):
    rhythm_score: float
    dtw_tempo_score: float
    beat_alignment_score: Optional[float] = None
    kinematic_peak_alignment_score: float
    mean_beat_offset_sec: Optional[float] = None
    student_has_audio: bool
    reference_has_audio: bool


class MovementSegmentScore(BaseModel):
    segment_id: int
    ref_start_time_sec: float
    ref_end_time_sec: float
    student_start_time_sec: float
    student_end_time_sec: float
    energy_level: str
    spatial_score: float
    joint_score: float
    orientation_score: float
    segment_similarity_score: float
    valid_pair_ratio: float
    dominant_joints: List[str]
    primary_issue: Optional[str] = None


class JointSpecificError(BaseModel):
    joint_name: str
    mean_deviation_deg: float
    max_deviation_deg: float
    severity_level: int = 1
    severity_label: str = "MINOR"
    color_hex: str = "#84CC16"
    severity: str = Field(..., description="'minor', 'moderate', 'severe', or 'critical'")
    detection_confidence: float = 1.0
    coaching_cue: str


class ConfidenceScores(BaseModel):
    overall_confidence: float
    student_valid_frame_ratio: float
    reference_valid_frame_ratio: float
    mean_student_landmark_confidence: float
    valid_aligned_pair_ratio: float
    dtw_path_monotonicity_score: float
    occluded_frames_excluded: int


class TimestampedCorrectionEvent(BaseModel):
    event_id: int
    student_timestamp_sec: float
    reference_timestamp_sec: float
    segment_id: Optional[int] = None
    joint_name: str
    measured_deg: float
    target_deg: float
    deviation_deg: float
    severity_level: int = 1
    severity_label: str = "MINOR"
    color_hex: str = "#84CC16"
    severity: str = Field(..., description="'minor', 'moderate', 'severe', or 'critical'")
    confidence: float
    persistence_duration_sec: float = 0.0
    coaching_cue: str


class ComparisonReport(BaseModel):
    report_version: str = "2.0.0"
    status: str = "COMPARISON_COMPLETE"
    overall_performance: OverallPerformanceMetrics
    spatial_similarity: SpatialSimilarityMetrics
    body_orientation: BodyOrientationMetrics
    joint_angle_deviations: List[JointDeviationStat]
    temporal_alignment: TemporalAlignmentMetrics
    rhythm_alignment: RhythmAlignmentMetrics
    movement_specific_scores: List[MovementSegmentScore]
    movement_specific_errors: List[MovementSegmentScore]
    joint_specific_errors: List[JointSpecificError]
    confidence_scores: ConfidenceScores
    timestamped_correction_events: List[TimestampedCorrectionEvent]
    execution_time_sec: float
    mirror_detected: bool = False


# ─────────────────────────────────────────────────────────────────────────────
# Joint-to-Landmark Index Mapping for Per-Joint Confidence Checks
# ─────────────────────────────────────────────────────────────────────────────

JOINT_LANDMARK_TRIPLETS: Dict[str, Tuple[int, ...]] = {
    "left_knee": (23, 25, 27),
    "right_knee": (24, 26, 28),
    "left_elbow": (11, 13, 15),
    "right_elbow": (12, 14, 16),
    "left_hip": (11, 23, 25),
    "right_hip": (12, 24, 26),
    "spine_torso": (11, 12, 23, 24, 27, 28),
}


class DanceComparisonEngine:
    """
    Stage 2 Reference-versus-Student Dance Comparison Engine.
    Independent from any HTTP/API layer.
    """

    def __init__(
        self,
        preprocessor: Optional[VideoPreprocessor] = None,
        pose_extractor: Optional[PoseSequenceExtractor] = None,
        segmenter: Optional[MovementSegmenter] = None,
        profile_storage_dir: Optional[str | Path] = None,
        min_pair_confidence: float = 0.25,
    ):
        self.preprocessor = preprocessor or VideoPreprocessor(max_duration_sec=35.0)
        self.pose_extractor = pose_extractor or PoseSequenceExtractor()
        self.segmenter = segmenter or MovementSegmenter()
        self.profile_builder = ReferenceProfileBuilder(storage_dir=profile_storage_dir)
        self.validator = ReferenceValidator()
        self.min_pair_confidence = min_pair_confidence

    # ── Body Orientation & Camera-Relative Trajectory Helpers ────────────────

    @staticmethod
    def _compute_torso_orientation(lms_3d: np.ndarray) -> Tuple[float, float]:
        """
        Computes:
        1. Torso facing yaw angle in the XZ plane (degrees, [-180, 180]) using shoulder vector.
        2. Torso vertical lean angle relative to upright Y axis (degrees, [0, 180]).
        Does NOT apply Procrustes rotation, preserving true dancer orientation.
        """
        l_sh = lms_3d[11]
        r_sh = lms_3d[12]
        l_hip = lms_3d[23]
        r_hip = lms_3d[24]

        # Shoulder vector in XZ plane for facing yaw
        sh_vec = l_sh - r_sh
        yaw_deg = float(np.degrees(np.arctan2(sh_vec[2], sh_vec[0] + 1e-8)))

        # Spine vector from mid-hip to mid-shoulder
        mid_sh = 0.5 * (l_sh + r_sh)
        mid_hip = 0.5 * (l_hip + r_hip)
        spine_vec = mid_sh - mid_hip
        norm = float(np.linalg.norm(spine_vec))
        if norm < 1e-6:
            return yaw_deg, 0.0

        # Upright in MediaPipe world coords is -Y (0, -1, 0)
        cos_theta = np.clip(np.dot(spine_vec / norm, np.array([0.0, -1.0, 0.0])), -1.0, 1.0)
        lean_deg = float(np.degrees(np.arccos(cos_theta)))
        return yaw_deg, lean_deg

    @staticmethod
    def _angular_diff_deg(a: float, b: float) -> float:
        """Shortest signed angular difference in degrees in [0, 180]."""
        diff = abs((a - b + 180.0) % 360.0 - 180.0)
        return float(diff)

    @staticmethod
    def _normalized_hip_center_2d(lms_2d: np.ndarray, width: int, height: int) -> np.ndarray:
        """Camera-relative hip midpoint normalized to [0, 1] x [0, 1]."""
        hip_mid = 0.5 * (lms_2d[23] + lms_2d[24])
        return np.array([hip_mid[0] / max(1, width), hip_mid[1] / max(1, height)], dtype=np.float32)

    # ── Temporal Alignment & Active Windowing ────────────────────────────────

    @staticmethod
    def _build_alignment_features(
        landmarks_3d: np.ndarray,
        biomechanical_features: np.ndarray,
        joint_angles: np.ndarray,
        valid_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Constructs a calibrated, scale-balanced (T, 57) feature matrix
        (50D clipped hip-normalized pose + 7D unit-scaled 3D joint angles)
        for FastDTW. Invalid frames are nearest-valid-filled ONLY for DTW path
        continuity, while valid_mask strictly gates all error/accuracy calculations.
        """
        T = len(landmarks_3d)
        bio = np.nan_to_num(
            np.asarray(biomechanical_features, dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        # Prevent sideways hip-width collapse from exploding 50D feature norms
        bio_scaled = (np.clip(bio, -6.0, 6.0) / 3.0) * 0.65

        angles = np.nan_to_num(
            np.asarray(joint_angles, dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        angles_scaled = (np.clip(angles, 0.0, 180.0) / 180.0) * 1.5

        feats = np.hstack([bio_scaled, angles_scaled]).astype(np.float32)

        valid_indices = np.where(valid_mask)[0]
        if len(valid_indices) > 0 and len(valid_indices) < T:
            # Nearest-valid fill for DTW path continuity on occluded frames
            for t in range(T):
                if not valid_mask[t]:
                    nearest = valid_indices[np.argmin(np.abs(valid_indices - t))]
                    feats[t] = feats[nearest]

        return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _joint_confidence(conf_row: np.ndarray, j_name: str, min_conf: float) -> Tuple[bool, float]:
        """
        Evaluates per-joint landmark visibility.
        For `spine_torso`, gates across left+right shoulders/hips/ankles (11,12,23,24,27,28),
        requiring at least one valid shoulder, hip, and ankle landmark.
        """
        indices = JOINT_LANDMARK_TRIPLETS[j_name]
        if j_name == "spine_torso":
            sh_conf = max(float(conf_row[11]), float(conf_row[12]))
            hip_conf = max(float(conf_row[23]), float(conf_row[24]))
            ank_conf = max(float(conf_row[27]), float(conf_row[28]))
            mean_conf = float(np.mean([sh_conf, hip_conf, ank_conf]))
            is_ok = (sh_conf >= min_conf and hip_conf >= min_conf and ank_conf >= min_conf)
            return is_ok, mean_conf
        mean_conf = float(np.mean(conf_row[list(indices)]))
        return mean_conf >= min_conf, mean_conf

    @staticmethod
    def _warp_student_timestamps_to_ref(
        stu_peak_times: np.ndarray,
        stu_timestamps: np.ndarray,
        ref_timestamps: np.ndarray,
        warp_path: List[Tuple[int, int]],
    ) -> np.ndarray:
        """Maps student velocity-peak timestamps onto the reference timeline via DTW warp_path."""
        if (
            len(stu_peak_times) == 0
            or len(stu_timestamps) == 0
            or len(ref_timestamps) == 0
            or not warp_path
        ):
            return stu_peak_times

        stu_to_ref_times: Dict[int, List[float]] = {}
        for r_i, s_i in warp_path:
            if r_i < len(ref_timestamps) and s_i < len(stu_timestamps):
                stu_to_ref_times.setdefault(s_i, []).append(float(ref_timestamps[r_i]))

        if not stu_to_ref_times:
            return stu_peak_times

        mapped_keys = np.asarray(sorted(stu_to_ref_times.keys()), dtype=np.int32)
        warped: List[float] = []
        for t_stu in stu_peak_times:
            s_idx = int(np.argmin(np.abs(stu_timestamps - float(t_stu))))
            if s_idx in stu_to_ref_times:
                warped.append(float(np.mean(stu_to_ref_times[s_idx])))
            else:
                nearest_k = int(mapped_keys[np.argmin(np.abs(mapped_keys - s_idx))])
                warped.append(float(np.mean(stu_to_ref_times[nearest_k])))
        return np.asarray(sorted(warped), dtype=np.float64)

    @classmethod
    def _detect_mirror_diagnostic(
        cls,
        ref_feats: np.ndarray,
        unmirrored_norm_err: float,
        stu_lms_3d: np.ndarray,
        stu_angles: np.ndarray,
        stu_valid_mask: np.ndarray,
    ) -> bool:
        """
        Diagnostic-only mirror check: compares normalized DTW distance against
        a horizontally mirrored + left/right-swapped student trajectory.
        Does NOT mutate warp_path or rendered video frame alignment.
        """
        if (
            len(ref_feats) < 4
            or len(stu_lms_3d) < 4
            or unmirrored_norm_err <= 0.05
            or not np.any(stu_valid_mask)
        ):
            return False

        mirrored_lms = np.array(stu_lms_3d, dtype=np.float32, copy=True)
        mirrored_lms[:, :, 0] *= -1.0
        for l_idx, r_idx in (
            (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
            (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
        ):
            tmp = mirrored_lms[:, l_idx].copy()
            mirrored_lms[:, l_idx] = mirrored_lms[:, r_idx]
            mirrored_lms[:, r_idx] = tmp

        mirrored_angles = np.array(stu_angles, dtype=np.float32, copy=True)
        if mirrored_angles.ndim == 2 and mirrored_angles.shape[1] >= 6:
            for l_col, r_col in ((0, 1), (2, 3), (4, 5)):
                tmp_c = mirrored_angles[:, l_col].copy()
                mirrored_angles[:, l_col] = mirrored_angles[:, r_col]
                mirrored_angles[:, r_col] = tmp_c

        mirrored_bio = KathakDataProcessor.extract_50d_features(mirrored_lms).astype(np.float32)
        mirrored_feats = cls._build_alignment_features(
            mirrored_lms, mirrored_bio, mirrored_angles, stu_valid_mask
        )
        mir_dist, mir_path, _ = DTWAlignerEngine.align_joint_trajectories(ref_feats, mirrored_feats)
        feat_dim = max(int(ref_feats.shape[1]) if ref_feats.ndim == 2 else 1, 1)
        mir_norm_err = float(mir_dist) / (max(len(mir_path), 1) * float(np.sqrt(feat_dim)))
        return bool(mir_norm_err < unmirrored_norm_err * 0.90)

    # ── Main Comparison Entrypoints ──────────────────────────────────────────

    def compare_by_profile_id(
        self,
        profile_id: str,
        student_video_path: str | Path,
        genre_override: Optional[str] = None,
    ) -> ComparisonReport:
        """Loads a saved Stage 1 Reference Profile by ID and compares the student video."""
        meta_path = self.profile_builder.storage_dir / f"{profile_id}_metadata.json"
        validation = self.validator.validate_profile_files(meta_path)
        if not validation.is_valid:
            raise ValueError(f"Reference profile '{profile_id}' failed validation: {validation.errors}")

        ref_meta, ref_arrays = self.profile_builder.load_profile(profile_id)
        return self.compare_against_profile(
            ref_metadata=ref_meta,
            ref_arrays=ref_arrays,
            student_video_path=student_video_path,
            genre_override=genre_override,
        )

    def compare_against_profile(
        self,
        ref_metadata: ReferenceProfileMetadata,
        ref_arrays: Dict[str, np.ndarray],
        student_video_path: str | Path,
        genre_override: Optional[str] = None,
    ) -> ComparisonReport:
        """
        Runs the full Stage 2 Reference-versus-Student comparison pipeline from a video path.
        """
        stu_path = Path(student_video_path)
        stu_probe = self.preprocessor.probe_and_validate(stu_path)
        stu_plan = self.preprocessor.compute_sampling_plan(stu_probe)

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = os.path.join(tmpdir, "student_audio.wav")
            extracted_wav = self.preprocessor.extract_audio_wav(stu_path, stu_probe, wav_path)
            if extracted_wav is not None:
                stu_musical_beats = extract_musical_beats(extracted_wav)
            else:
                stu_musical_beats = np.array([], dtype=np.float32)

            frame_stream = self.preprocessor.stream_normalized_frames(stu_path, stu_probe, stu_plan)
            stu_seq: PoseSequenceResult = self.pose_extractor.extract_from_stream(frame_stream)

        return self.compare_extracted_sequence(
            ref_metadata=ref_metadata,
            ref_arrays=ref_arrays,
            stu_probe=stu_probe,
            stu_plan=stu_plan,
            stu_seq=stu_seq,
            stu_musical_beats=stu_musical_beats,
            genre_override=genre_override,
        )

    def compare_extracted_sequence(
        self,
        ref_metadata: ReferenceProfileMetadata,
        ref_arrays: Dict[str, np.ndarray],
        stu_probe: Any,
        stu_plan: Any,
        stu_seq: PoseSequenceResult,
        stu_musical_beats: Optional[np.ndarray] = None,
        genre_override: Optional[str] = None,
        precomputed_warp_path: Optional[List[Tuple[int, int]]] = None,
        precomputed_dtw_distance: Optional[float] = None,
    ) -> ComparisonReport:
        """
        Compares an already-extracted student PoseSequenceResult against a Reference Dance Profile,
        avoiding duplicate video decoding and pose extraction.
        """
        t0 = time.perf_counter()
        genre_key = genre_override or ref_metadata.genre
        profile: GenreProfile = get_genre_profile(genre_key)
        if stu_musical_beats is None:
            stu_musical_beats = np.array([], dtype=np.float32)

        # 2. Unpack Reference arrays & timestamps
        ref_lms_3d = ref_arrays["landmarks_3d"].astype(np.float32)
        ref_lms_2d = ref_arrays["landmarks_2d"].astype(np.float32)
        ref_conf = ref_arrays["landmark_confidence"].astype(np.float32)
        ref_ts = ref_arrays["timestamps_sec"].astype(np.float32)
        ref_valid = ref_arrays["valid_frame_mask"].astype(bool)
        ref_angles = ref_arrays["joint_angles"].astype(np.float32)
        ref_bio = ref_arrays["biomechanical_features"].astype(np.float32)
        ref_beats = ref_arrays["musical_beats"].astype(np.float32)
        ref_v_peaks = ref_arrays["velocity_peaks_sec"].astype(np.float32)

        ref_w = ref_metadata.sampling_plan.scaled_width
        ref_h = ref_metadata.sampling_plan.scaled_height
        stu_w = stu_plan.scaled_width
        stu_h = stu_plan.scaled_height

        # 3. Build DTW feature matrices and run FastDTW temporal alignment (or reuse precomputed)
        ref_feats = self._build_alignment_features(ref_lms_3d, ref_bio, ref_angles, ref_valid)
        stu_feats = self._build_alignment_features(
            stu_seq.landmarks_3d, stu_seq.biomechanical_features, stu_seq.joint_angles, stu_seq.valid_frame_mask
        )

        if precomputed_warp_path is not None and precomputed_dtw_distance is not None:
            warp_path = precomputed_warp_path
            dtw_dist = precomputed_dtw_distance
        else:
            dtw_dist, warp_path, _ = DTWAlignerEngine.align_joint_trajectories(ref_feats, stu_feats)

        # 4. Evaluate aligned pairs (STRICTLY excluding missing/occluded detections!)
        procrustes_disparities: List[float] = []
        cam_pos_errors: List[float] = []
        yaw_errors: List[float] = []
        lean_errors: List[float] = []
        phase_lags_sec: List[float] = []

        joint_names = list(CANONICAL_JOINT_ANGLES)
        per_joint_diffs: Dict[str, List[float]] = {j: [] for j in joint_names}
        pair_records: List[Dict[str, Any]] = []

        valid_pairs = 0
        occluded_excluded = 0

        for r_idx, s_idx in warp_path:
            if r_idx >= len(ref_lms_3d) or s_idx >= len(stu_seq.landmarks_3d):
                continue

            r_ok = bool(ref_valid[r_idx])
            s_ok = bool(stu_seq.valid_frame_mask[s_idx])
            if not (r_ok and s_ok):
                occluded_excluded += 1
                pair_records.append({
                    "r_idx": r_idx,
                    "s_idx": s_idx,
                    "valid": False,
                })
                continue

            valid_pairs += 1
            r_t = float(ref_ts[r_idx])
            s_t = float(stu_seq.timestamps_sec[s_idx])
            phase_lags_sec.append(s_t - r_t)

            # A. Procrustes-normalized spatial geometry
            disp, _, _ = ProcrustesNormalizer.align_poses_3d(ref_lms_3d[r_idx], stu_seq.landmarks_3d[s_idx])
            procrustes_disparities.append(disp)

            # B. Camera-relative position trajectory
            r_pos = self._normalized_hip_center_2d(ref_lms_2d[r_idx], ref_w, ref_h)
            s_pos = self._normalized_hip_center_2d(stu_seq.landmarks_2d[s_idx], stu_w, stu_h)
            cam_pos_errors.append(float(np.linalg.norm(r_pos - s_pos)))

            # C. Un-normalized body orientation (torso facing yaw & vertical lean)
            r_yaw, r_lean = self._compute_torso_orientation(ref_lms_3d[r_idx])
            s_yaw, s_lean = self._compute_torso_orientation(stu_seq.landmarks_3d[s_idx])
            yaw_err = self._angular_diff_deg(r_yaw, s_yaw)
            lean_err = abs(r_lean - s_lean)
            yaw_errors.append(yaw_err)
            lean_errors.append(lean_err)

            # D. Per-joint angular deviations (gated by triplet/torso landmark confidence)
            frame_joint_errs: Dict[str, float] = {}
            for j_idx, j_name in enumerate(joint_names):
                s_ok_j, _ = self._joint_confidence(stu_seq.landmark_confidence[s_idx], j_name, self.min_pair_confidence)
                r_ok_j, _ = self._joint_confidence(ref_conf[r_idx], j_name, self.min_pair_confidence)
                if s_ok_j and r_ok_j:
                    diff = abs(float(stu_seq.joint_angles[s_idx, j_idx]) - float(ref_angles[r_idx, j_idx]))
                    per_joint_diffs[j_name].append(diff)
                    frame_joint_errs[j_name] = diff

            pair_records.append({
                "r_idx": r_idx,
                "s_idx": s_idx,
                "r_t": r_t,
                "s_t": s_t,
                "valid": True,
                "procrustes_disp": disp,
                "yaw_err": yaw_err,
                "lean_err": lean_err,
                "joint_errs": frame_joint_errs,
            })

        total_pairs = len(warp_path)
        valid_pair_ratio = float(valid_pairs / max(total_pairs, 1))

        # 5. Spatial & Orientation Scores
        if valid_pairs > 0:
            mean_disp = float(np.mean(procrustes_disparities))
            norm_geom_score = float(np.clip(100.0 * (1.0 - mean_disp * profile.keyframe_strictness), 0.0, 100.0))
            mean_cam_err = float(np.mean(cam_pos_errors))
            cam_traj_score = float(np.clip(100.0 * (1.0 - mean_cam_err * 2.0), 0.0, 100.0))
            spatial_score = 0.75 * norm_geom_score + 0.25 * cam_traj_score

            mean_yaw_err = float(np.mean(yaw_errors))
            max_yaw_err = float(np.max(yaw_errors))
            mean_lean_err = float(np.mean(lean_errors))
            orient_score = float(np.clip(100.0 - (mean_yaw_err * 0.8 + mean_lean_err * 1.5), 0.0, 100.0))
        else:
            mean_disp = 1.0
            norm_geom_score = 0.0
            mean_cam_err = 1.0
            cam_traj_score = 0.0
            spatial_score = 0.0
            mean_yaw_err = 180.0
            max_yaw_err = 180.0
            mean_lean_err = 90.0
            orient_score = 0.0

        # 6. Joint Angle Deviation Stats & Joint Score (5-Level Severity Classifier)
        summary_classifier = SeverityClassifier(genre=genre_key)
        joint_stats: List[JointDeviationStat] = []
        joint_specific_errors: List[JointSpecificError] = []
        joint_penalties: List[float] = []

        for j_name in joint_names:
            diffs = per_joint_diffs[j_name]
            if len(diffs) == 0:
                joint_stats.append(
                    JointDeviationStat(
                        joint_name=j_name,
                        mean_deviation_deg=0.0,
                        max_deviation_deg=0.0,
                        p95_deviation_deg=0.0,
                        within_tolerance_ratio=0.0,
                        valid_samples=0,
                    )
                )
                continue

            arr = np.asarray(diffs, dtype=np.float32)
            mean_d = float(np.mean(arr))
            max_d = float(np.max(arr))
            p95_d = float(np.percentile(arr, 95))
            within_tol = float(np.mean(arr <= profile.joint_tolerance_degrees))
            penalty = max(0.0, mean_d - profile.joint_tolerance_degrees)
            joint_penalties.append(penalty)
            calibrated_joint_sim = round(float(np.clip(100.0 - (penalty * 2.8), 0.0, 100.0)), 1)

            joint_stats.append(
                JointDeviationStat(
                    joint_name=j_name,
                    mean_deviation_deg=round(mean_d, 2),
                    max_deviation_deg=round(max_d, 2),
                    p95_deviation_deg=round(p95_d, 2),
                    within_tolerance_ratio=round(within_tol, 4),
                    valid_samples=len(diffs),
                    joint_similarity_score=calibrated_joint_sim,
                )
            )

            assessment = summary_classifier.classify_joint(
                joint_name=j_name,
                angular_deviation_deg=mean_d,
                detection_confidence=stu_seq.mean_confidence,
                use_temporal_smoothing=False,
            )
            if assessment.severity_level >= SeverityLevel.MINOR and not assessment.is_uncertain:
                readable = j_name.replace("_", " ").title()
                joint_specific_errors.append(
                    JointSpecificError(
                        joint_name=j_name,
                        mean_deviation_deg=round(mean_d, 2),
                        max_deviation_deg=round(max_d, 2),
                        severity_level=assessment.severity_level,
                        severity_label=assessment.severity_label,
                        color_hex=assessment.color_hex,
                        severity=assessment.severity_label.lower(),
                        detection_confidence=assessment.detection_confidence,
                        coaching_cue=(
                            f"[{assessment.severity_label}] Adjust {readable}: average deviation is {mean_d:.1f}° "
                            f"(tolerance ≤ {profile.joint_tolerance_degrees:.1f}°)."
                        ),
                    )
                )

        if joint_penalties:
            joint_score = float(np.clip(100.0 - (np.mean(joint_penalties) * 2.8), 0.0, 100.0))
        else:
            joint_score = 0.0

        # 7. Temporal & Rhythm Alignment
        feature_dim = max(int(ref_feats.shape[1]) if ref_feats.ndim == 2 else 1, 1)
        mean_dtw_err = float(dtw_dist) / (max(len(warp_path), 1) * float(np.sqrt(feature_dim)))
        dtw_tempo_score = float(np.clip(100.0 * np.exp(-1.5 * mean_dtw_err), 0.0, 100.0))

        mirror_detected = self._detect_mirror_diagnostic(
            ref_feats=ref_feats,
            unmirrored_norm_err=mean_dtw_err,
            stu_lms_3d=stu_seq.landmarks_3d,
            stu_angles=stu_seq.joint_angles,
            stu_valid_mask=stu_seq.valid_frame_mask,
        )

        mean_lag = float(np.mean(phase_lags_sec)) if phase_lags_sec else 0.0
        max_abs_lag = float(np.max(np.abs(phase_lags_sec))) if phase_lags_sec else 0.0
        start_offset = float(phase_lags_sec[0]) if phase_lags_sec else 0.0

        ref_dur = float(ref_metadata.source_video.duration_sec)
        stu_dur = float(stu_probe.duration_sec)
        tempo_ratio = round(stu_dur / max(ref_dur, 1e-4), 3)

        # Kinematic velocity peak alignment (warped onto reference timeline)
        stu_v_peaks = extract_kinematic_beats(
            [lm for lm in stu_seq.landmarks_3d],
            fps=stu_plan.target_fps,
            joint_indices=[15, 16, 27, 28],
            min_interval_seconds=0.25,
        )
        if len(ref_v_peaks) > 0 and len(stu_v_peaks) > 0:
            warped_stu_v_peaks = self._warp_student_timestamps_to_ref(
                stu_v_peaks, stu_seq.timestamps_sec, ref_ts, warp_path
            )
            kin_bas = compute_beat_alignment_score(ref_v_peaks, warped_stu_v_peaks, tolerance_seconds=0.25)
            kin_peak_score = float(kin_bas["rhythm_score_pct"])
        else:
            kin_peak_score = dtw_tempo_score

        beat_score: Optional[float] = None
        mean_beat_offset: Optional[float] = None
        if stu_probe.has_audio and len(stu_musical_beats) > 0:
            bas = compute_beat_alignment_score(stu_musical_beats, stu_v_peaks, tolerance_seconds=0.18)
            beat_score = float(bas["rhythm_score_pct"])
            mean_beat_offset = float(bas.get("mean_beat_offset_sec", 0.0))
            rhythm_score = 0.45 * dtw_tempo_score + 0.35 * beat_score + 0.20 * kin_peak_score
        else:
            rhythm_score = 0.60 * dtw_tempo_score + 0.40 * kin_peak_score

        # 8. Movement-Specific (Per-Segment) Scoring
        segment_scores: List[MovementSegmentScore] = []
        segment_errors: List[MovementSegmentScore] = []

        for seg in ref_metadata.segments:
            seg_pairs = [
                p for p in pair_records if seg.start_frame <= p["r_idx"] <= seg.end_frame
            ]
            valid_seg_pairs = [p for p in seg_pairs if p["valid"]]
            seg_valid_ratio = len(valid_seg_pairs) / max(len(seg_pairs), 1)

            if seg_pairs:
                s_indices = [p["s_idx"] for p in seg_pairs]
                stu_s_t = float(stu_seq.timestamps_sec[min(s_indices)])
                stu_e_t = float(stu_seq.timestamps_sec[max(s_indices)])
            else:
                stu_s_t, stu_e_t = 0.0, 0.0

            if not valid_seg_pairs:
                seg_model = MovementSegmentScore(
                    segment_id=seg.segment_id,
                    ref_start_time_sec=seg.start_time_sec,
                    ref_end_time_sec=seg.end_time_sec,
                    student_start_time_sec=round(stu_s_t, 4),
                    student_end_time_sec=round(stu_e_t, 4),
                    energy_level=seg.energy_level,
                    spatial_score=0.0,
                    joint_score=0.0,
                    orientation_score=0.0,
                    segment_similarity_score=0.0,
                    valid_pair_ratio=0.0,
                    dominant_joints=seg.dominant_joints,
                    primary_issue="Insufficient pose visibility / occlusion during this movement phase.",
                )
                segment_scores.append(seg_model)
                segment_errors.append(seg_model)
                continue

            seg_disp = float(np.mean([p["procrustes_disp"] for p in valid_seg_pairs]))
            seg_spatial = float(np.clip(100.0 * (1.0 - seg_disp * profile.keyframe_strictness), 0.0, 100.0))

            seg_yaw = float(np.mean([p["yaw_err"] for p in valid_seg_pairs]))
            seg_lean = float(np.mean([p["lean_err"] for p in valid_seg_pairs]))
            seg_orient = float(np.clip(100.0 - (seg_yaw * 0.8 + seg_lean * 1.5), 0.0, 100.0))

            seg_j_errs_all: Dict[str, List[float]] = {}
            for p in valid_seg_pairs:
                for jn, dv in p["joint_errs"].items():
                    seg_j_errs_all.setdefault(jn, []).append(dv)

            seg_j_means = {jn: float(np.mean(vals)) for jn, vals in seg_j_errs_all.items()}
            if seg_j_means:
                seg_pen = [max(0.0, v - profile.joint_tolerance_degrees) for v in seg_j_means.values()]
                seg_joint = float(np.clip(100.0 - (np.mean(seg_pen) * 2.8), 0.0, 100.0))
                worst_j = max(seg_j_means, key=seg_j_means.get)
                worst_j_val = seg_j_means[worst_j]
            else:
                seg_joint = 0.0
                worst_j = ""
                worst_j_val = 0.0

            seg_sim = 0.40 * seg_spatial + 0.45 * seg_joint + 0.15 * seg_orient
            issue = None
            if seg_sim < 75.0 and worst_j:
                issue = f"{worst_j.replace('_', ' ').title()} deviated by {worst_j_val:.1f}° in this phase."

            seg_model = MovementSegmentScore(
                segment_id=seg.segment_id,
                ref_start_time_sec=seg.start_time_sec,
                ref_end_time_sec=seg.end_time_sec,
                student_start_time_sec=round(stu_s_t, 4),
                student_end_time_sec=round(stu_e_t, 4),
                energy_level=seg.energy_level,
                spatial_score=round(seg_spatial, 2),
                joint_score=round(seg_joint, 2),
                orientation_score=round(seg_orient, 2),
                segment_similarity_score=round(seg_sim, 2),
                valid_pair_ratio=round(seg_valid_ratio, 4),
                dominant_joints=seg.dominant_joints,
                primary_issue=issue,
            )
            segment_scores.append(seg_model)
            if seg_sim < 75.0 or issue is not None:
                segment_errors.append(seg_model)

        # 9. Timestamped Correction Events (5-Level Severity + Temporal Smoothing + Hysteresis)
        temporal_classifier = SeverityClassifier(genre=genre_key)
        correction_events: List[TimestampedCorrectionEvent] = []
        last_event_time_by_joint: Dict[str, float] = {}
        min_event_gap_sec = 0.75

        # Build fast lookup from ref frame -> segment_id
        ref_frame_to_seg: Dict[int, int] = {}
        for seg in ref_metadata.segments:
            for rf in range(seg.start_frame, seg.end_frame + 1):
                ref_frame_to_seg[rf] = seg.segment_id

        prev_s_t = 0.0
        for p in pair_records:
            if not p["valid"]:
                continue
            r_idx = p["r_idx"]
            s_idx = p["s_idx"]
            s_t = p["s_t"]
            r_t = p["r_t"]
            dt_sec = max(0.0, s_t - prev_s_t)
            prev_s_t = s_t

            for j_idx, j_name in enumerate(joint_names):
                if j_name not in p["joint_errs"]:
                    continue
                dev = p["joint_errs"][j_name]
                measured = float(stu_seq.joint_angles[s_idx, j_idx])
                target = float(ref_angles[r_idx, j_idx])
                _, ev_conf = self._joint_confidence(
                    stu_seq.landmark_confidence[s_idx], j_name, self.min_pair_confidence
                )

                assessment = temporal_classifier.classify_joint(
                    joint_name=j_name,
                    angular_deviation_deg=dev,
                    detection_confidence=ev_conf,
                    measured_deg=measured,
                    target_deg=target,
                    dt_sec=dt_sec,
                    use_temporal_smoothing=True,
                )

                if assessment.severity_level < SeverityLevel.MINOR or assessment.is_uncertain:
                    continue

                prev_t = last_event_time_by_joint.get(j_name, -999.0)
                if (s_t - prev_t) < min_event_gap_sec:
                    continue

                last_event_time_by_joint[j_name] = s_t
                direction = "extend/open" if measured < target else "flex/bend"

                correction_events.append(
                    TimestampedCorrectionEvent(
                        event_id=len(correction_events) + 1,
                        student_timestamp_sec=round(s_t, 3),
                        reference_timestamp_sec=round(r_t, 3),
                        segment_id=ref_frame_to_seg.get(r_idx),
                        joint_name=j_name,
                        measured_deg=round(measured, 1),
                        target_deg=round(target, 1),
                        deviation_deg=round(dev, 1),
                        severity_level=assessment.severity_level,
                        severity_label=assessment.severity_label,
                        color_hex=assessment.color_hex,
                        severity=assessment.severity_label.lower(),
                        confidence=assessment.detection_confidence,
                        persistence_duration_sec=assessment.persistence_duration_sec,
                        coaching_cue=(
                            f"At {s_t:.2f}s (ref {r_t:.2f}s) [{assessment.severity_label}]: {direction} "
                            f"{j_name.replace('_', ' ')} from {measured:.0f}° to {target:.0f}° (Δ {dev:.0f}°)."
                        ),
                    )
                )

        # 10. Separate Model/Alignment Confidence from Movement Accuracy
        # Path monotonicity/stretch quality: ideal ratio is ~1.0
        len_ratio = len(warp_path) / max(len(ref_feats), len(stu_feats), 1)
        dtw_path_quality = float(np.clip(1.0 - max(0.0, len_ratio - 1.5) * 0.4, 0.0, 1.0))

        overall_confidence = float(
            np.clip(
                100.0
                * (
                    0.35 * stu_seq.valid_frame_ratio
                    + 0.25 * stu_seq.mean_confidence
                    + 0.25 * valid_pair_ratio
                    + 0.15 * dtw_path_quality
                ),
                0.0,
                100.0,
            )
        )

        # Movement accuracy (strictly from valid frames)
        movement_accuracy = (
            profile.weight_form_spatial * (0.70 * spatial_score + 0.30 * orient_score)
            + profile.weight_joint_angles * joint_score
            + profile.weight_temporal_rhythm * rhythm_score
        )
        movement_accuracy = float(np.clip(movement_accuracy, 0.0, 100.0))

        # Overall score blends movement accuracy (not inflating occluded runs)
        overall_score = movement_accuracy if valid_pairs > 0 else 0.0
        elapsed = round(time.perf_counter() - t0, 3)

        logger.info(
            "dance_comparison_complete",
            extra={
                "profile_id": ref_metadata.profile_id,
                "movement_accuracy": round(movement_accuracy, 2),
                "confidence": round(overall_confidence, 2),
                "valid_pairs": valid_pairs,
                "occluded_excluded": occluded_excluded,
                "elapsed_sec": elapsed,
            },
        )

        return ComparisonReport(
            overall_performance=OverallPerformanceMetrics(
                overall_score=round(overall_score, 2),
                movement_accuracy_score=round(movement_accuracy, 2),
                alignment_confidence_score=round(overall_confidence, 2),
                genre_applied=profile.name,
                reference_profile_id=ref_metadata.profile_id,
                reference_duration_sec=round(ref_dur, 3),
                student_duration_sec=round(stu_dur, 3),
                tempo_ratio=tempo_ratio,
            ),
            spatial_similarity=SpatialSimilarityMetrics(
                normalized_geometry_score=round(norm_geom_score, 2),
                mean_procrustes_disparity=round(mean_disp, 5),
                camera_relative_trajectory_score=round(cam_traj_score, 2),
                mean_camera_position_error=round(mean_cam_err, 4),
            ),
            body_orientation=BodyOrientationMetrics(
                orientation_similarity_score=round(orient_score, 2),
                mean_torso_facing_error_deg=round(mean_yaw_err, 2),
                mean_torso_lean_error_deg=round(mean_lean_err, 2),
                max_torso_facing_error_deg=round(max_yaw_err, 2),
            ),
            joint_angle_deviations=joint_stats,
            temporal_alignment=TemporalAlignmentMetrics(
                dtw_distance=round(float(dtw_dist), 4),
                mean_phase_lag_sec=round(mean_lag, 4),
                max_abs_phase_lag_sec=round(max_abs_lag, 4),
                start_time_offset_sec=round(start_offset, 4),
                tempo_ratio=tempo_ratio,
                total_aligned_pairs=total_pairs,
                valid_aligned_pairs=valid_pairs,
            ),
            rhythm_alignment=RhythmAlignmentMetrics(
                rhythm_score=round(rhythm_score, 2),
                dtw_tempo_score=round(dtw_tempo_score, 2),
                beat_alignment_score=round(beat_score, 2) if beat_score is not None else None,
                kinematic_peak_alignment_score=round(kin_peak_score, 2),
                mean_beat_offset_sec=round(mean_beat_offset, 4) if mean_beat_offset is not None else None,
                student_has_audio=stu_probe.has_audio,
                reference_has_audio=ref_metadata.audio_rhythm.has_audio,
            ),
            movement_specific_scores=segment_scores,
            movement_specific_errors=segment_errors,
            joint_specific_errors=joint_specific_errors,
            confidence_scores=ConfidenceScores(
                overall_confidence=round(overall_confidence, 2),
                student_valid_frame_ratio=round(stu_seq.valid_frame_ratio, 4),
                reference_valid_frame_ratio=round(ref_metadata.quality_metrics.valid_frame_ratio, 4),
                mean_student_landmark_confidence=round(stu_seq.mean_confidence, 4),
                valid_aligned_pair_ratio=round(valid_pair_ratio, 4),
                dtw_path_monotonicity_score=round(dtw_path_quality, 4),
                occluded_frames_excluded=occluded_excluded,
            ),
            timestamped_correction_events=correction_events,
            execution_time_sec=elapsed,
            mirror_detected=mirror_detected,
        )
