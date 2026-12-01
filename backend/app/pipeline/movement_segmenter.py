"""
Movement Sequence Segmenter & Velocity Peak Analyzer.

Segments a choreography's 3D pose trajectory into coherent movement phrases
using deterministic kinematic velocity curves, angular energy, and musical beats.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
from pydantic import BaseModel, Field

from app.pipeline.beat_tracker import extract_kinematic_beats

logger = logging.getLogger("aidance.movement_segmenter")


class MovementSegment(BaseModel):
    segment_id: int
    start_frame: int
    end_frame: int
    start_time_sec: float
    end_time_sec: float
    duration_sec: float
    mean_velocity: float
    peak_velocity: float
    energy_level: str = Field(..., description="'low', 'medium', or 'high'")
    dominant_joints: List[str] = Field(default_factory=list)
    beat_count: int = 0
    velocity_peak_count: int = 0


class SegmentationSummary(BaseModel):
    segments: List[MovementSegment]
    velocity_peaks_sec: List[float]
    mean_choreography_velocity: float
    peak_choreography_velocity: float


class MovementSegmenter:
    """
    Deterministic choreography segmenter driven by 3D joint velocity & angular energy.
    """

    KEY_VELOCITY_JOINTS = [13, 14, 15, 16, 25, 26, 27, 28]  # Elbows, Wrists, Knees, Ankles

    def __init__(self, min_segment_sec: float = 1.5, max_segment_sec: float = 8.0):
        self.min_segment_sec = min_segment_sec
        self.max_segment_sec = max_segment_sec

    @classmethod
    def compute_frame_velocities(
        cls,
        landmarks_3d: np.ndarray,
        timestamps_sec: np.ndarray,
    ) -> np.ndarray:
        """
        Computes per-frame mean 3D joint velocity (units/sec) across key dance joints.
        Returns shape (T,) float32 array.
        """
        T = len(landmarks_3d)
        if T < 2:
            return np.zeros((T,), dtype=np.float32)

        dt = np.diff(timestamps_sec)
        dt = np.where(dt <= 1e-4, 1.0 / 15.0, dt)

        pts = landmarks_3d[:, cls.KEY_VELOCITY_JOINTS, :]  # (T, J, 3)
        displacements = np.linalg.norm(np.diff(pts, axis=0), axis=-1)  # (T-1, J)
        mean_disp = np.mean(displacements, axis=1)  # (T-1,)
        vel = mean_disp / dt

        # Pad frame 0 with vel[0] for length T
        full_vel = np.concatenate([[vel[0]], vel]).astype(np.float32)
        return np.nan_to_num(full_vel, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _smooth_curve(values: np.ndarray, window: int) -> np.ndarray:
        if len(values) < 3 or window <= 1:
            return values
        kernel = np.ones(window, dtype=np.float32) / float(window)
        return np.convolve(values, kernel, mode="same")

    def segment(
        self,
        landmarks_3d: np.ndarray,
        timestamps_sec: np.ndarray,
        joint_angles: np.ndarray,
        joint_angle_names: List[str],
        fps: float,
        musical_beats: Optional[np.ndarray] = None,
    ) -> SegmentationSummary:
        T = len(landmarks_3d)
        if T == 0:
            raise ValueError("Cannot segment an empty pose sequence.")

        velocities = self.compute_frame_velocities(landmarks_3d, timestamps_sec)
        smooth_window = max(3, int(round(fps * 0.4)))
        if smooth_window % 2 == 0:
            smooth_window += 1
        smoothed_vel = self._smooth_curve(velocities, smooth_window)

        # Extract kinematic velocity peaks via existing beat_tracker
        kin_peaks_sec = extract_kinematic_beats(
            [lm for lm in landmarks_3d],
            fps=fps,
            joint_indices=[15, 16, 27, 28],
            min_interval_seconds=0.25,
        )

        # Find deterministic segment boundaries at local velocity minima
        min_gap_frames = max(2, int(round(self.min_segment_sec * fps)))
        max_gap_frames = max(min_gap_frames + 1, int(round(self.max_segment_sec * fps)))

        boundaries: List[int] = [0]
        last_boundary = 0

        for idx in range(1, T - 1):
            if idx - last_boundary < min_gap_frames:
                continue
            if (T - 1) - idx < min_gap_frames:
                continue

            is_local_min = smoothed_vel[idx] <= smoothed_vel[idx - 1] and smoothed_vel[idx] <= smoothed_vel[idx + 1]
            exceeded_max = (idx - last_boundary) >= max_gap_frames

            if is_local_min or exceeded_max:
                boundaries.append(idx)
                last_boundary = idx

        boundaries.append(T - 1)

        # Build typed MovementSegment list
        global_mean_vel = float(np.mean(velocities)) if T > 0 else 0.0
        global_peak_vel = float(np.max(velocities)) if T > 0 else 0.0
        beats_arr = np.asarray(musical_beats, dtype=np.float32) if musical_beats is not None else np.array([], dtype=np.float32)

        segments: List[MovementSegment] = []
        for seg_idx in range(len(boundaries) - 1):
            sf = boundaries[seg_idx]
            ef = boundaries[seg_idx + 1] if seg_idx == len(boundaries) - 2 else boundaries[seg_idx + 1] - 1
            ef = max(sf, ef)

            start_t = float(timestamps_sec[sf])
            end_t = float(timestamps_sec[ef])
            dur = max(0.0, round(end_t - start_t, 4))

            seg_vel = velocities[sf : ef + 1]
            mean_v = float(np.mean(seg_vel))
            peak_v = float(np.max(seg_vel))

            if global_mean_vel > 1e-6:
                ratio = mean_v / global_mean_vel
                energy = "high" if ratio >= 1.25 else ("low" if ratio <= 0.75 else "medium")
            else:
                energy = "low"

            # Dominant joints by angular standard deviation in this segment
            seg_angles = joint_angles[sf : ef + 1]
            if len(seg_angles) > 1:
                stds = np.std(seg_angles, axis=0)
                top_indices = np.argsort(stds)[::-1][:2]
                dom_joints = [joint_angle_names[i] for i in top_indices if i < len(joint_angle_names)]
            else:
                dom_joints = joint_angle_names[:2]

            b_count = int(np.sum((beats_arr >= start_t) & (beats_arr <= end_t))) if len(beats_arr) > 0 else 0
            v_count = int(np.sum((kin_peaks_sec >= start_t) & (kin_peaks_sec <= end_t))) if len(kin_peaks_sec) > 0 else 0

            segments.append(
                MovementSegment(
                    segment_id=seg_idx,
                    start_frame=sf,
                    end_frame=ef,
                    start_time_sec=round(start_t, 4),
                    end_time_sec=round(end_t, 4),
                    duration_sec=dur,
                    mean_velocity=round(mean_v, 4),
                    peak_velocity=round(peak_v, 4),
                    energy_level=energy,
                    dominant_joints=dom_joints,
                    beat_count=b_count,
                    velocity_peak_count=v_count,
                )
            )

        logger.info(
            "choreography_segmented",
            extra={
                "segment_count": len(segments),
                "velocity_peaks": len(kin_peaks_sec),
                "mean_velocity": round(global_mean_vel, 4),
            },
        )

        return SegmentationSummary(
            segments=segments,
            velocity_peaks_sec=[round(float(x), 4) for x in kin_peaks_sec],
            mean_choreography_velocity=round(global_mean_vel, 4),
            peak_choreography_velocity=round(global_peak_vel, 4),
        )
