"""
MediaPipe & YOLO Pose Landmark Extractor
Processes input video files frame-by-frame and extracts 3D normalized landmark matrices (T, 33, 3).
Handles local .task files and video frame decoding via OpenCV.
"""

import cv2
import os
import numpy as np
import mediapipe as mp
from typing import Tuple, List, Optional

class PoseExtractor:
    def __init__(self, model_path: Optional[str] = None):
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        root_dir = os.path.abspath(os.path.join(base_dir, ".."))
        candidates = [
            model_path,
            os.path.join(base_dir, "models", "pose_landmarker_lite.task"),
            os.path.join(root_dir, "frontend", "public", "models", "pose_landmarker_lite.task"),
            os.path.join(root_dir, "pose_landmarker_lite.task"),
        ]
        self.model_path = next((p for p in candidates if p and os.path.exists(p)), candidates[1])
        self.landmarker = None
        self.pose = None
        self.use_tasks_api = False
        self.last_landmark_visibility: Optional[np.ndarray] = None
        self.last_valid_frame_mask: Optional[np.ndarray] = None
        self._init_mediapipe_landmarker()

    def _init_mediapipe_landmarker(self):
        """Initializes Python MediaPipe Vision Task Landmarker if model file exists."""
        if os.path.exists(self.model_path):
            BaseOptions = mp.tasks.BaseOptions
            PoseLandmarker = mp.tasks.vision.PoseLandmarker
            PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
            VisionRunningMode = mp.tasks.vision.RunningMode

            options = PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=self.model_path),
                running_mode=VisionRunningMode.VIDEO,
                num_poses=1
            )
            self.landmarker = PoseLandmarker.create_from_options(options)
            self.use_tasks_api = True
        elif hasattr(mp, "solutions"):
            # Fallback to legacy MP Pose solutions if available
            self.mp_pose = mp.solutions.pose
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                smooth_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.use_tasks_api = False
        else:
            raise FileNotFoundError(f"MediaPipe pose task model not found at {self.model_path}")

    def close(self) -> None:
        """Releases MediaPipe PoseLandmarker / Pose resources cleanly."""
        if getattr(self, "landmarker", None) is not None:
            try:
                self.landmarker.close()
            except Exception:
                pass
            self.landmarker = None
        if getattr(self, "pose", None) is not None:
            try:
                self.pose.close()
            except Exception:
                pass
            self.pose = None

    def __del__(self):
        self.close()

    def process_video(self, video_path: str) -> Tuple[np.ndarray, float, int]:
        """
        Reads video file and extracts 3D landmarks for all frames.
        Also records per-landmark visibility in `self.last_landmark_visibility`
        and frame detection validity in `self.last_valid_frame_mask`.
        
        Returns:
            (landmarks_array, fps, total_frames)
            landmarks_array: Shape (T, 33, 3) representing 3D (x, y, z) coordinates.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {video_path}")

        frame_landmarks_list: List[np.ndarray] = []
        frame_visibility_list: List[np.ndarray] = []
        frame_valid_list: List[bool] = []
        frame_idx = 0

        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0 or np.isnan(fps):
                fps = 30.0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pts = np.zeros((33, 3), dtype=np.float32)
                vis = np.zeros((33,), dtype=np.float32)
                detected = False

                if self.use_tasks_api and self.landmarker is not None:
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    timestamp_ms = int((frame_idx / fps) * 1000)
                    result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

                    if result.pose_world_landmarks and len(result.pose_world_landmarks) > 0:
                        pts = np.array(
                            [[lm.x, lm.y, lm.z] for lm in result.pose_world_landmarks[0]],
                            dtype=np.float32,
                        )
                        vis = np.array(
                            [float(getattr(lm, "visibility", 1.0) or 0.0) for lm in result.pose_world_landmarks[0]],
                            dtype=np.float32,
                        )
                        if result.pose_landmarks and len(result.pose_landmarks) > 0:
                            vis = np.array(
                                [float(getattr(lm, "visibility", 1.0) or 0.0) for lm in result.pose_landmarks[0]],
                                dtype=np.float32,
                            )
                        detected = bool(np.any(pts != 0))
                elif getattr(self, "pose", None) is not None:
                    results = self.pose.process(rgb_frame)
                    if results.pose_landmarks:
                        lms = results.pose_landmarks.landmark
                        pts = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
                        vis = np.array(
                            [float(getattr(lm, "visibility", 1.0) or 0.0) for lm in lms],
                            dtype=np.float32,
                        )
                        detected = bool(np.any(pts != 0))

                frame_landmarks_list.append(pts)
                frame_visibility_list.append(np.clip(vis, 0.0, 1.0))
                frame_valid_list.append(detected)
                frame_idx += 1
        finally:
            cap.release()

        if not frame_landmarks_list:
            raise ValueError(f"No frames could be extracted from video: {video_path}")

        self.last_landmark_visibility = np.stack(frame_visibility_list, axis=0).astype(np.float32)
        self.last_valid_frame_mask = np.asarray(frame_valid_list, dtype=bool)
        landmarks_matrix = np.stack(frame_landmarks_list, axis=0)
        return landmarks_matrix, float(fps), frame_idx
