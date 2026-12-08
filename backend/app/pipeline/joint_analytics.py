"""
3D Kinematic Joint Angles Analytics Engine
Computes 3D joint angles (knees, elbows, hips, shoulders) from 3D pose landmark coordinates.
Translates coordinate deltas into interpretable posture features (e.g. Araimandi knee bend angle).
"""

import numpy as np
from typing import Dict, List, Any, Optional

# Standard MediaPipe 33 landmark index mapping
MP_LANDMARKS = {
    "NOSE": 0,
    "LEFT_SHOULDER": 11, "RIGHT_SHOULDER": 12,
    "LEFT_ELBOW": 13,    "RIGHT_ELBOW": 14,
    "LEFT_WRIST": 15,    "RIGHT_WRIST": 16,
    "LEFT_HIP": 23,      "RIGHT_HIP": 24,
    "LEFT_KNEE": 25,     "RIGHT_KNEE": 26,
    "LEFT_ANKLE": 27,    "RIGHT_ANKLE": 28,
    "LEFT_HEEL": 29,     "RIGHT_HEEL": 30,
    "LEFT_FOOT_INDEX": 31, "RIGHT_FOOT_INDEX": 32,
}

class JointAnalyticsEngine:
    @staticmethod
    def calculate_vector_angle_3d(v1: np.ndarray, v2: np.ndarray) -> float:
        """
        Calculates angle in degrees between two 3D vectors v1 and v2.
        Returns 0.0 if either vector is degenerate (near-zero norm).
        """
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-8 or n2 < 1e-8 or not (np.isfinite(n1) and np.isfinite(n2)):
            return 0.0
        unit_v1 = v1 / n1
        unit_v2 = v2 / n2
        dot_product = np.clip(np.dot(unit_v1, unit_v2), -1.0, 1.0)
        angle_rad = np.arccos(dot_product)
        return float(np.degrees(angle_rad))

    @classmethod
    def calculate_triplet_angle(cls, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        """
        Calculates joint angle at vertex point B given points A, B, C in 3D.
        Vectors: BA = A - B, BC = C - B
        """
        ba = a - b
        bc = c - b
        return cls.calculate_vector_angle_3d(ba, bc)

    @staticmethod
    def _pair_midpoint(p_left: np.ndarray, p_right: np.ndarray) -> Optional[np.ndarray]:
        """Returns midpoint when both landmarks are present, or the single valid side if one is missing."""
        l_ok = bool(np.linalg.norm(p_left) >= 1e-8 and np.all(np.isfinite(p_left)))
        r_ok = bool(np.linalg.norm(p_right) >= 1e-8 and np.all(np.isfinite(p_right)))
        if l_ok and r_ok:
            return (p_left + p_right) / 2.0
        if l_ok:
            return p_left
        if r_ok:
            return p_right
        return None

    @classmethod
    def extract_frame_joint_angles(cls, landmarks: np.ndarray) -> Dict[str, float]:
        """
        Extracts key 3D joint angles for a single frame of pose landmarks.
        landmarks: numpy array of shape (33, 3) or (N, 3)
        """
        angles: Dict[str, float] = {}
        if landmarks is None or len(landmarks) < 29:
            return angles

        # Helper point getter
        def get_pt(name: str) -> np.ndarray:
            idx = MP_LANDMARKS[name]
            return landmarks[idx]

        def safe_triplet(a_name: str, b_name: str, c_name: str) -> float:
            a, b, c = get_pt(a_name), get_pt(b_name), get_pt(c_name)
            if (
                np.linalg.norm(a) < 1e-8
                or np.linalg.norm(b) < 1e-8
                or np.linalg.norm(c) < 1e-8
            ):
                return 0.0
            return cls.calculate_triplet_angle(a, b, c)

        try:
            # Left Knee: Left Hip -> Left Knee -> Left Ankle
            angles["left_knee"] = safe_triplet("LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE")
            # Right Knee: Right Hip -> Right Knee -> Right Ankle
            angles["right_knee"] = safe_triplet("RIGHT_HIP", "RIGHT_KNEE", "RIGHT_ANKLE")
            # Left Elbow: Left Shoulder -> Left Elbow -> Left Wrist
            angles["left_elbow"] = safe_triplet("LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST")
            # Right Elbow: Right Shoulder -> Right Elbow -> Right Wrist
            angles["right_elbow"] = safe_triplet("RIGHT_SHOULDER", "RIGHT_ELBOW", "RIGHT_WRIST")
            # Left Hip / Torso: Left Shoulder -> Left Hip -> Left Knee
            angles["left_hip"] = safe_triplet("LEFT_SHOULDER", "LEFT_HIP", "LEFT_KNEE")
            # Right Hip / Torso: Right Shoulder -> Right Hip -> Right Knee
            angles["right_hip"] = safe_triplet("RIGHT_SHOULDER", "RIGHT_HIP", "RIGHT_KNEE")
            # Spine / Torso Inclination (Mid-Shoulder -> Mid-Hip -> Mid-Ankle)
            mid_shoulder = cls._pair_midpoint(get_pt("LEFT_SHOULDER"), get_pt("RIGHT_SHOULDER"))
            mid_hip = cls._pair_midpoint(get_pt("LEFT_HIP"), get_pt("RIGHT_HIP"))
            mid_ankle = cls._pair_midpoint(get_pt("LEFT_ANKLE"), get_pt("RIGHT_ANKLE"))
            if mid_shoulder is not None and mid_hip is not None and mid_ankle is not None:
                angles["spine_torso"] = cls.calculate_triplet_angle(mid_shoulder, mid_hip, mid_ankle)
            else:
                angles["spine_torso"] = 0.0

        except Exception:
            # Fallback if indices out of bounds or missing
            pass

        return angles

    @classmethod
    def compute_sequence_joint_angles(cls, pose_sequence: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Computes joint angle trajectories over a sequence of frames T.
        pose_sequence: Shape (T, 33, 3)
        Returns dictionary mapping joint_name -> array of shape (T,)
        """
        T = len(pose_sequence)
        joint_names = ["left_knee", "right_knee", "left_elbow", "right_elbow", "left_hip", "right_hip", "spine_torso"]
        trajectories = {j: np.zeros(T) for j in joint_names}

        for t in range(T):
            frame_angles = cls.extract_frame_joint_angles(pose_sequence[t])
            for j in joint_names:
                trajectories[j][t] = frame_angles.get(j, 0.0)

        return trajectories
