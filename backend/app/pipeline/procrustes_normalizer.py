"""
3D Orthogonal Procrustes Normalization Engine
Rigorously normalizes 3D pose landmarks for scale, translation, and 3D rotation invariance.
Calculates rigid transformation (Optimal Rotation Matrix R) using SVD.
"""

import numpy as np
from scipy.spatial import procrustes
from typing import Tuple, Dict

class ProcrustesNormalizer:
    @staticmethod
    def center_and_scale(landmarks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Translates pose coordinates so that pelvis/hip midpoint is at origin (0,0,0)
        and scales by total Frobenius norm or hip-to-neck torso height to achieve unit scale.
        
        Args:
            landmarks: Shape (N_points, 3) representing (x, y, z) coordinates.
        Returns:
            (centered_scaled_landmarks, centroid, scale_factor)
        """
        if landmarks.ndim != 2 or landmarks.shape[1] != 3:
            raise ValueError(f"Expected landmarks array of shape (N, 3), got {landmarks.shape}")

        centroid = np.mean(landmarks, axis=0)
        centered = landmarks - centroid
        
        # Calculate scale factor (Frobenius norm divided by sqrt(N))
        scale = np.linalg.norm(centered)
        if scale == 0:
            scale = 1.0
            
        normalized = centered / scale
        return normalized, centroid, scale

    @staticmethod
    def align_poses_3d(data1: np.ndarray, data2: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Applies Orthogonal Procrustes analysis to align data2 (attempt) onto data1 (reference).
        Removes translation, scale, and rotation differences.
        Guards against all-zero, constant, or non-finite degenerate pose matrices.
        
        Args:
            data1: Reference pose landmarks shape (N, 3)
            data2: Attempt pose landmarks shape (N, 3)
            
        Returns:
            (disparity_error, aligned_reference, aligned_attempt)
            disparity_error: Sum of squared errors between normalized, optimally rotated points.
        """
        if data1.shape != data2.shape:
            raise ValueError(f"Shape mismatch in Procrustes alignment: {data1.shape} vs {data2.shape}")

        d1 = np.nan_to_num(np.asarray(data1, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        d2 = np.nan_to_num(np.asarray(data2, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

        c1 = d1 - np.mean(d1, axis=0)
        c2 = d2 - np.mean(d2, axis=0)
        n1 = float(np.linalg.norm(c1))
        n2 = float(np.linalg.norm(c2))

        if len(d1) < 2 or (n1 < 1e-10 and n2 < 1e-10):
            return 0.0, np.zeros_like(d1), np.zeros_like(d2)

        if n1 < 1e-10 or n2 < 1e-10:
            m1 = c1 / n1 if n1 >= 1e-10 else np.zeros_like(d1)
            m2 = c2 / n2 if n2 >= 1e-10 else np.zeros_like(d2)
            return 1.0, m1, m2

        try:
            mtx1, mtx2, disparity = procrustes(d1, d2)
            return float(disparity), mtx1, mtx2
        except ValueError:
            return 1.0, c1 / n1, c2 / n2

    @staticmethod
    def compute_frame_by_frame_disparity(ref_seq: np.ndarray, att_seq: np.ndarray) -> np.ndarray:
        """
        Computes spatial disparity across a aligned sequence of frames.
        
        Args:
            ref_seq: Shape (T, N, 3)
            att_seq: Shape (T, N, 3)
        Returns:
            Disparity scores array of shape (T,)
        """
        T = min(len(ref_seq), len(att_seq))
        disparities = np.zeros(T)
        for t in range(T):
            disp, _, _ = ProcrustesNormalizer.align_poses_3d(ref_seq[t], att_seq[t])
            disparities[t] = disp
        return disparities
