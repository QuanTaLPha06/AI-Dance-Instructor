"""
Pose Sequence Extractor for Reference Dance Ingestion.

Reuses existing YOLO + MediaPipe pose tracking (YoloMediaPipePoseTracker),
3D Joint Analytics (JointAnalyticsEngine), and 50D Biomechanical Feature Extraction
(KathakDataProcessor) over a streaming frame iterator.

Handles occlusion, low-confidence landmarks, short-gap temporal interpolation,
and preserves exact timestamps and per-landmark confidence scores.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np
from scipy.signal import savgol_filter

from app.pipeline.joint_analytics import JointAnalyticsEngine
from app.pipeline.kathak_ai_engine import KathakDataProcessor
from app.pipeline.qwen_pose_corrector import YoloMediaPipePoseTracker
from app.pipeline.video_preprocessor import SampledFrame

logger = logging.getLogger("aidance.pose_sequence_extractor")

CANONICAL_JOINT_ANGLES: List[str] = [
    "left_knee",
    "right_knee",
    "left_elbow",
    "right_elbow",
    "left_hip",
    "right_hip",
    "spine_torso",
]


@dataclass
class PoseSequenceResult:
    landmarks_3d: np.ndarray            # (T, 33, 3) float32
    landmarks_2d: np.ndarray            # (T, 33, 2) float32
    landmark_confidence: np.ndarray     # (T, 33) float32
    timestamps_sec: np.ndarray          # (T,) float32
    valid_frame_mask: np.ndarray        # (T,) bool
    yolo_confidences: np.ndarray        # (T,) float32
    joint_angles: np.ndarray            # (T, 7) float32
    joint_angle_names: List[str]
    biomechanical_features: np.ndarray  # (T, 50) float32
    valid_frame_ratio: float
    mean_confidence: float
    interpolated_frames: int
    occluded_frame_indices: List[int]


class PoseSequenceExtractor:
    """
    Streams sampled BGR frames through YOLO + MediaPipe and computes
    3D landmarks, confidence masks, joint angles, and 50D biomechanical features.
    """

    def __init__(
        self,
        tracker: Optional[YoloMediaPipePoseTracker] = None,
        min_landmark_confidence: float = 0.25,
        max_interpolation_gap: int = 3,
        enable_temporal_smoothing: bool = True,
    ):
        self.tracker = tracker or YoloMediaPipePoseTracker()
        self.min_landmark_confidence = min_landmark_confidence
        self.max_interpolation_gap = max_interpolation_gap
        self.enable_temporal_smoothing = enable_temporal_smoothing

    @staticmethod
    def _smooth_contiguous_valid_runs(
        landmarks_3d: np.ndarray,
        landmarks_2d: np.ndarray,
        valid_mask: np.ndarray,
        window_length: int = 5,
        polyorder: int = 2,
    ) -> None:
        """
        Applies zero-phase Savitzky-Golay smoothing strictly across contiguous
        valid frames (and per-landmark non-zero sub-runs) to suppress MediaPipe
        high-frequency jitter without bleeding across occluded/invalid gaps
        or distorting static / clean quadratic trajectories.
        """
        T = len(valid_mask)
        if T < window_length:
            return

        def _smooth_array(arr: np.ndarray, start: int, end: int) -> None:
            num_joints = arr.shape[1]
            for j in range(num_joints):
                sub = arr[start:end, j]
                nz = np.any(sub != 0, axis=1)
                k = 0
                n = len(nz)
                while k < n:
                    if nz[k]:
                        s_k = k
                        while k < n and nz[k]:
                            k += 1
                        if (k - s_k) >= window_length:
                            arr[start + s_k : start + k, j] = savgol_filter(
                                sub[s_k:k],
                                window_length=window_length,
                                polyorder=polyorder,
                                axis=0,
                            ).astype(np.float32)
                    else:
                        k += 1

        idx = 0
        while idx < T:
            if valid_mask[idx]:
                run_start = idx
                while idx < T and valid_mask[idx]:
                    idx += 1
                run_end = idx
                if (run_end - run_start) >= window_length:
                    _smooth_array(landmarks_3d, run_start, run_end)
                    _smooth_array(landmarks_2d, run_start, run_end)
            else:
                idx += 1

    @staticmethod
    def _interpolate_short_gaps(
        landmarks_3d: np.ndarray,
        landmarks_2d: np.ndarray,
        valid_mask: np.ndarray,
        max_gap: int,
    ) -> int:
        """
        Deterministically interpolates short occlusion dropouts (<= max_gap consecutive invalid frames)
        between valid neighbor frames. Leaves raw valid_mask untouched.
        """
        T = len(valid_mask)
        if T < 3 or max_gap <= 0:
            return 0

        interpolated_count = 0
        idx = 0
        while idx < T:
            if not valid_mask[idx]:
                gap_start = idx
                while idx < T and not valid_mask[idx]:
                    idx += 1
                gap_end = idx - 1
                gap_len = gap_end - gap_start + 1

                if gap_len <= max_gap and gap_start > 0 and idx < T:
                    left_idx = gap_start - 1
                    right_idx = idx
                    span = float(right_idx - left_idx)
                    for g in range(gap_start, gap_end + 1):
                        alpha = (g - left_idx) / span
                        landmarks_3d[g] = (1.0 - alpha) * landmarks_3d[left_idx] + alpha * landmarks_3d[right_idx]
                        landmarks_2d[g] = (1.0 - alpha) * landmarks_2d[left_idx] + alpha * landmarks_2d[right_idx]
                        interpolated_count += 1
            else:
                idx += 1

        return interpolated_count

    def extract_from_stream(self, frame_stream: Iterable[SampledFrame]) -> PoseSequenceResult:
        """
        Consumes a streaming generator of SampledFrame objects without buffering video frames in RAM.
        """
        if hasattr(self.tracker, "reset_temporal_state"):
            self.tracker.reset_temporal_state()

        lms_3d_list: List[np.ndarray] = []
        lms_2d_list: List[np.ndarray] = []
        conf_list: List[np.ndarray] = []
        ts_list: List[float] = []
        valid_list: List[bool] = []
        yolo_conf_list: List[float] = []
        occluded_indices: List[int] = []

        for sample in frame_stream:
            pose_data = self.tracker.process_image(sample.bgr_frame)

            lms_3d = np.asarray(pose_data["mp_landmarks_3d"], dtype=np.float32)
            lms_2d = np.asarray(pose_data["mp_landmarks_2d"], dtype=np.float32)
            vis = np.asarray(
                pose_data.get("mp_visibility", np.zeros((33,), dtype=np.float32)),
                dtype=np.float32,
            )
            detected = bool(pose_data.get("landmarks_detected", False))
            yolo_conf = float(pose_data.get("yolo_confidence", 0.0))

            # Key body landmarks (shoulders 11-12, hips 23-24, knees 25-26, ankles 27-28)
            core_indices = [11, 12, 23, 24, 25, 26, 27, 28]
            core_vis = float(np.mean(vis[core_indices])) if len(vis) >= 29 else 0.0
            is_valid = bool(
                detected
                and np.any(lms_3d != 0)
                and (core_vis >= self.min_landmark_confidence or yolo_conf >= 0.30)
            )

            if not is_valid:
                occluded_indices.append(sample.sample_index)

            lms_3d_list.append(lms_3d)
            lms_2d_list.append(lms_2d)
            conf_list.append(np.clip(vis, 0.0, 1.0))
            ts_list.append(sample.timestamp_sec)
            valid_list.append(is_valid)
            yolo_conf_list.append(yolo_conf)

        if not lms_3d_list:
            raise ValueError("No frames were decoded from the video stream.")

        landmarks_3d = np.stack(lms_3d_list, axis=0).astype(np.float32)
        landmarks_2d = np.stack(lms_2d_list, axis=0).astype(np.float32)
        landmark_confidence = np.stack(conf_list, axis=0).astype(np.float32)
        timestamps_sec = np.asarray(ts_list, dtype=np.float32)
        valid_frame_mask = np.asarray(valid_list, dtype=bool)
        yolo_confidences = np.asarray(yolo_conf_list, dtype=np.float32)

        # Deterministically smooth valid contiguous runs (never across occluded/invalid gaps)
        if self.enable_temporal_smoothing:
            self._smooth_contiguous_valid_runs(landmarks_3d, landmarks_2d, valid_frame_mask)

        # Smooth short occlusion gaps deterministically
        interpolated_frames = self._interpolate_short_gaps(
            landmarks_3d, landmarks_2d, valid_frame_mask, self.max_interpolation_gap
        )

        # Compute 3D joint angles per frame using JointAnalyticsEngine
        T = len(landmarks_3d)
        joint_angles = np.zeros((T, len(CANONICAL_JOINT_ANGLES)), dtype=np.float32)
        for t in range(T):
            angles_dict: Dict[str, float] = JointAnalyticsEngine.extract_frame_joint_angles(landmarks_3d[t])
            for j_idx, j_name in enumerate(CANONICAL_JOINT_ANGLES):
                val = float(angles_dict.get(j_name, 0.0))
                joint_angles[t, j_idx] = val if np.isfinite(val) else 0.0

        # Compute 50D biomechanical features using KathakDataProcessor
        biomechanical_features = KathakDataProcessor.extract_50d_features(landmarks_3d).astype(np.float32)
        biomechanical_features = np.nan_to_num(biomechanical_features, nan=0.0, posinf=0.0, neginf=0.0)

        valid_ratio = float(np.mean(valid_frame_mask.astype(np.float32)))
        mean_conf = float(np.mean(landmark_confidence[valid_frame_mask])) if np.any(valid_frame_mask) else 0.0

        logger.info(
            "pose_sequence_extracted",
            extra={
                "total_frames": T,
                "valid_ratio": round(valid_ratio, 3),
                "mean_confidence": round(mean_conf, 3),
                "interpolated_frames": interpolated_frames,
            },
        )

        return PoseSequenceResult(
            landmarks_3d=landmarks_3d,
            landmarks_2d=landmarks_2d,
            landmark_confidence=landmark_confidence,
            timestamps_sec=timestamps_sec,
            valid_frame_mask=valid_frame_mask,
            yolo_confidences=yolo_confidences,
            joint_angles=joint_angles,
            joint_angle_names=list(CANONICAL_JOINT_ANGLES),
            biomechanical_features=biomechanical_features,
            valid_frame_ratio=round(valid_ratio, 4),
            mean_confidence=round(mean_conf, 4),
            interpolated_frames=interpolated_frames,
            occluded_frame_indices=occluded_indices,
        )
