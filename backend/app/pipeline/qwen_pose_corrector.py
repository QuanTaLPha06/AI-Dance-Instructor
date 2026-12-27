"""
Multimodal AI Dance Pose Corrector Module
Integrates YOLO Pose, MediaPipe Body/Hand Landmarkers, and Qwen Image-to-Image Editing (Qwen/Qwen-Image-Edit-2511).

Workflow:
1. Extract 2D Bounding Boxes & Body Keypoints via YOLO Pose (yolo26n-pose.pt).
2. Extract 33 3D World Landmarks & Hand Keypoints via MediaPipe.
3. Analyze 3D Kinematic Joint Angles (Elbows, Shoulders, Wrists, Hips, Knees, Spine) and compute deviations from target dance standards or reference dancer image.
4. Synthesize surgical anatomical correction prompts for Qwen/Qwen-Image-Edit-2511 to adjust the dancer into the perfect dance position while preserving facial identity, costume, and background.
5. Invoke Qwen/Qwen-Image-Edit-2511 (via local Diffusers GPU or remote HuggingFace InferenceClient API).
6. Generate side-by-side comparison overlays and actionable coaching feedback.
"""

import os
import cv2
import io
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import Dict, Any, List, Tuple, Optional, Union

# MediaPipe Imports
try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False
    mp = None

# YOLO Imports (lazy-loaded in _init_yolo when needed)
HAS_YOLO = False
YOLO = None

# Diffusers / PyTorch Imports (lazy-loaded in _init_local_diffusers when needed)
HAS_DIFFUSERS = False

# HuggingFace Hub Imports
try:
    from huggingface_hub import InferenceClient
    HAS_HF_HUB = True
except ImportError:
    HAS_HF_HUB = False


class DancePoseStandards:
    """Predefined kinematic target standards and styling descriptions for dance stances."""

    STANDARDS: Dict[str, Dict[str, Any]] = {
        "kathak_hastak": {
            "name": "Kathak Hastak (Classical Hand Mudra & Arm Extension)",
            "description": "Arms horizontally outstretched with elbows slightly curved at chest height, shoulders open, erect spine, and hands articulated into traditional Kathak Pataka or Tripataka mudras.",
            "target_angles": {
                "left_elbow": 110.0,
                "right_elbow": 105.0,
                "left_shoulder": 85.0,
                "right_shoulder": 85.0,
                "left_knee": 165.0,
                "right_knee": 165.0,
                "left_hip": 165.0,
                "right_hip": 165.0,
                "spine_torso": 178.0,
            },
            "prompt_style": "classic Indian Kathak dance stance with gracefully arched arms at shoulder height, upright regal spine, dignified poise, and fingers sculpted into precise Kathak Hastak hand mudras with ghungroo bells visible."
        },
        "kathak_aramandi": {
            "name": "Kathak Aramandi / Ardhamandala (Half-Sit Stance)",
            "description": "Deep half-sitting posture with knees flexed outwards in a symmetrical diamond shape, feet turned outwards, spine held perfectly erect, and hands positioned gracefully at the chest.",
            "target_angles": {
                "left_elbow": 95.0,
                "right_elbow": 95.0,
                "left_shoulder": 80.0,
                "right_shoulder": 80.0,
                "left_knee": 115.0,
                "right_knee": 115.0,
                "left_hip": 135.0,
                "right_hip": 135.0,
                "spine_torso": 175.0,
            },
            "prompt_style": "perfect classical Aramandi half-sit dance posture with knees bent outward symmetrically, stable centered weight, torso upright, and hands held in an elegant dance gesture."
        },
        "kathak_tatkar": {
            "name": "Kathak Tatkar (Rhythmic Footwork Stance)",
            "description": "Upright, alert dance stance ready for rapid rhythmic footwork, chest proud, core engaged, arms lightly curved at the waist or chest.",
            "target_angles": {
                "left_elbow": 90.0,
                "right_elbow": 90.0,
                "left_shoulder": 75.0,
                "right_shoulder": 75.0,
                "left_knee": 160.0,
                "right_knee": 160.0,
                "left_hip": 165.0,
                "right_hip": 165.0,
                "spine_torso": 180.0,
            },
            "prompt_style": "upright Kathak Tatkar rhythmic stance with crisp postural alignment, alert spine, grounded balance, and poise ready for rapid rhythmic footwork."
        },
        "kathak_nataraja": {
            "name": "Natarajasana (Lord of the Dance Stance)",
            "description": "Iconic cosmic dance stance with one leg raised and bent, torso gracefully counterbalanced, back arched subtly, and arms positioned in sacred symbolic gestures.",
            "target_angles": {
                "left_elbow": 120.0,
                "right_elbow": 90.0,
                "left_shoulder": 105.0,
                "right_shoulder": 80.0,
                "left_knee": 95.0,
                "right_knee": 170.0,
                "left_hip": 110.0,
                "right_hip": 165.0,
                "spine_torso": 165.0,
            },
            "prompt_style": "divine Natarajasana classical dance pose with one leg gracefully raised and flexed, erect counterbalanced torso, and arms in dynamic cosmic dance mudras."
        },
        "western_freestyle": {
            "name": "Western Freestyle / Hip-Hop Dynamic Pose",
            "description": "Engaged athletic posture with lowered center of gravity, flexed knees, strong angular arm positions, and dynamic stage presence.",
            "target_angles": {
                "left_elbow": 90.0,
                "right_elbow": 90.0,
                "left_shoulder": 90.0,
                "right_shoulder": 90.0,
                "left_knee": 135.0,
                "right_knee": 135.0,
                "left_hip": 145.0,
                "right_hip": 145.0,
                "spine_torso": 170.0,
            },
            "prompt_style": "dynamic modern freestyle dance position with sharp angular arm execution, lowered athletic center of gravity, and strong stage presence."
        }
    }

    @classmethod
    def get_standard(cls, key: str) -> Dict[str, Any]:
        key_lower = key.lower().strip()
        if key_lower in cls.STANDARDS:
            return cls.STANDARDS[key_lower]
        # Partial match
        for k, v in cls.STANDARDS.items():
            if key_lower in k or k in key_lower:
                return v
        return cls.STANDARDS["kathak_hastak"]


class YoloMediaPipePoseTracker:
    """
    Combines YOLO Pose and MediaPipe Pose Landmarker (RunningMode.IMAGE).
    Note: `hand_landmarker.task` mudra wiring is intentionally deferred out-of-scope;
    body pose estimation uses stateless IMAGE mode for thread-safe multi-video reuse
    with YOLO-guided +15% ROI cropping and temporal primary-dancer box tracking.
    """

    def __init__(
        self,
        yolo_weights_path: Optional[str] = None,
        mp_pose_task_path: Optional[str] = None,
        mp_hand_task_path: Optional[str] = None
    ):
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        root_dir = os.path.abspath(os.path.join(base_dir, ".."))

        # Preserve explicit test seam: if yolo_weights_path is explicitly provided,
        # do NOT silently fall back to default weights when that explicit path is missing.
        if yolo_weights_path is not None:
            self.yolo_weights_path = yolo_weights_path
        elif os.path.exists(os.path.join(base_dir, "models", "yolo26n-pose.pt")):
            self.yolo_weights_path = os.path.join(base_dir, "models", "yolo26n-pose.pt")
        else:
            self.yolo_weights_path = os.path.join(root_dir, "yolo26n-pose.pt")

        # Find MediaPipe pose task
        if mp_pose_task_path and os.path.exists(mp_pose_task_path):
            self.mp_pose_task_path = mp_pose_task_path
        elif os.path.exists(os.path.join(base_dir, "models", "pose_landmarker_lite.task")):
            self.mp_pose_task_path = os.path.join(base_dir, "models", "pose_landmarker_lite.task")
        elif os.path.exists(os.path.join(root_dir, "frontend", "public", "models", "pose_landmarker_lite.task")):
            self.mp_pose_task_path = os.path.join(root_dir, "frontend", "public", "models", "pose_landmarker_lite.task")
        else:
            self.mp_pose_task_path = os.path.join(root_dir, "pose_landmarker_lite.task")

        # Hand task path kept for backward-compatible attribute inspection (wiring deferred out-of-scope)
        if mp_hand_task_path and os.path.exists(mp_hand_task_path):
            self.mp_hand_task_path = mp_hand_task_path
        elif os.path.exists(os.path.join(base_dir, "models", "hand_landmarker.task")):
            self.mp_hand_task_path = os.path.join(base_dir, "models", "hand_landmarker.task")
        elif os.path.exists(os.path.join(root_dir, "frontend", "public", "models", "hand_landmarker.task")):
            self.mp_hand_task_path = os.path.join(root_dir, "frontend", "public", "models", "hand_landmarker.task")
        else:
            self.mp_hand_task_path = os.path.join(root_dir, "hand_landmarker.task")

        self.yolo_available = False
        self.yolo_model = None
        self.use_tasks_api = False
        self.landmarker = None
        self.pose = None
        self._prev_bbox: Optional[List[float]] = None

        self._init_yolo()
        self._init_mediapipe()

    def reset_temporal_state(self) -> None:
        """Resets tracked primary dancer bounding box between independent video streams."""
        self._prev_bbox = None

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

    def _init_yolo(self):
        """Initializes YOLO Pose Model when weights exist on disk."""
        self.yolo_model = None
        self.yolo_available = False
        if not self.yolo_weights_path or not os.path.exists(self.yolo_weights_path):
            print(f"[YOLO] Weights not found ({self.yolo_weights_path}); YOLO disabled.")
            return
        try:
            from ultralytics import YOLO as _YOLO
            self.yolo_model = _YOLO(self.yolo_weights_path)
            self.yolo_available = True
            print(f"[YOLO] Loaded YOLO Pose Model: {self.yolo_weights_path}")
        except ImportError as e:
            print(f"[YOLO] ultralytics unavailable ({e}); YOLO disabled.")
        except Exception as e:
            print(f"[YOLO] Warning initializing YOLO model: {e}")

    def _init_mediapipe(self):
        """Initializes MediaPipe Pose Landmarker in RunningMode.IMAGE."""
        self.use_tasks_api = False
        self.landmarker = None
        self.pose = None

        if HAS_MEDIAPIPE and os.path.exists(self.mp_pose_task_path):
            try:
                BaseOptions = mp.tasks.BaseOptions
                PoseLandmarker = mp.tasks.vision.PoseLandmarker
                PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
                VisionRunningMode = mp.tasks.vision.RunningMode

                options = PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=self.mp_pose_task_path),
                    running_mode=VisionRunningMode.IMAGE,
                    num_poses=1
                )
                self.landmarker = PoseLandmarker.create_from_options(options)
                self.use_tasks_api = True
                print(f"[MediaPipe] Loaded MediaPipe Vision Task Landmarker: {self.mp_pose_task_path}")
            except Exception as e:
                print(f"[MediaPipe] Warning initializing MediaPipe Task API: {e}")

        if not self.use_tasks_api and HAS_MEDIAPIPE and hasattr(mp, "solutions"):
            try:
                self.mp_pose = mp.solutions.pose
                self.pose = self.mp_pose.Pose(
                    static_image_mode=True,
                    model_complexity=1,
                    smooth_landmarks=True,
                    min_detection_confidence=0.5
                )
                print("[MediaPipe] Initialized MediaPipe Pose Solution.")
            except Exception as e:
                print(f"[MediaPipe] Warning initializing MediaPipe solutions: {e}")
                self.pose = None

    @staticmethod
    def _compute_iou(box_a: List[float], box_b: List[float]) -> float:
        ax1, ay1, ax2, ay2 = box_a[:4]
        bx1, by1, bx2, by2 = box_b[:4]
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        return float(inter / union) if union > 1e-6 else 0.0

    def _select_primary_dancer(
        self,
        boxes_data: np.ndarray,
        kpts_data: Optional[np.ndarray],
        frame_w: int,
        frame_h: int,
    ) -> Tuple[List[float], float, np.ndarray]:
        """
        Scores candidate YOLO detections by:
            confidence * normalized_area * center_proximity * temporal_IoU_bonus
        to lock onto the lead dancer even in multi-person scenes.
        """
        best_idx = -1
        best_score = -1.0
        frame_area = max(float(frame_w * frame_h), 1.0)
        half_w = max(0.5 * float(frame_w), 1.0)
        half_h = max(0.5 * float(frame_h), 1.0)

        for i in range(len(boxes_data)):
            box = boxes_data[i]
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            conf = float(box[4]) if len(box) > 4 else 0.0
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            if bw < 4.0 or bh < 4.0 or conf < 0.15:
                continue

            norm_area = max((bw * bh) / frame_area, 1e-4)
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            dx = (cx - half_w) / half_w
            dy = (cy - half_h) / half_h
            dist_norm = math.sqrt(0.5 * (dx * dx + dy * dy))
            center_proximity = max(0.2, 1.0 - 0.5 * dist_norm)

            if self._prev_bbox is not None:
                iou = self._compute_iou([x1, y1, x2, y2], self._prev_bbox)
                temporal_iou_bonus = 1.0 + 2.0 * iou
            else:
                temporal_iou_bonus = 1.0

            score = conf * norm_area * center_proximity * temporal_iou_bonus
            if score > best_score:
                best_score = score
                best_idx = i

        if best_idx < 0:
            return [0, 0, frame_w, frame_h], 0.0, np.zeros((17, 3), dtype=np.float32)

        chosen_box = [float(v) for v in boxes_data[best_idx][:4]]
        chosen_conf = float(boxes_data[best_idx][4]) if len(boxes_data[best_idx]) > 4 else 0.0
        if kpts_data is not None and best_idx < len(kpts_data):
            chosen_kpts = np.asarray(kpts_data[best_idx], dtype=np.float32)
        else:
            chosen_kpts = np.zeros((17, 3), dtype=np.float32)

        if chosen_conf >= 0.25:
            self._prev_bbox = chosen_box
        return chosen_box, chosen_conf, chosen_kpts

    def _run_mediapipe_on_rgb(
        self, rgb_slice: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Runs MediaPipe PoseLandmarker (IMAGE mode) on an RGB image or ROI crop."""
        norm_2d = np.zeros((33, 2), dtype=np.float32)
        world_3d = np.zeros((33, 3), dtype=np.float32)
        vis = np.zeros((33,), dtype=np.float32)

        if not HAS_MEDIAPIPE or rgb_slice.size == 0:
            return norm_2d, world_3d, vis, False

        if self.use_tasks_api and self.landmarker is not None:
            try:
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_slice)
                res = self.landmarker.detect(mp_image)
                if res.pose_landmarks and len(res.pose_landmarks) > 0:
                    lms = res.pose_landmarks[0]
                    norm_2d = np.array([[lm.x, lm.y] for lm in lms], dtype=np.float32)
                    vis = np.array([float(getattr(lm, "visibility", 1.0) or 0.0) for lm in lms], dtype=np.float32)
                    if res.pose_world_landmarks and len(res.pose_world_landmarks) > 0:
                        world_3d = np.array(
                            [[lm.x, lm.y, lm.z] for lm in res.pose_world_landmarks[0]],
                            dtype=np.float32,
                        )
                    else:
                        world_3d = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
                    return norm_2d, world_3d, vis, True
            except Exception as e:
                print(f"[MediaPipe Task] Detection error: {e}")

        elif getattr(self, "pose", None) is not None:
            try:
                res = self.pose.process(rgb_slice)
                if res.pose_landmarks:
                    lms = res.pose_landmarks.landmark
                    norm_2d = np.array([[lm.x, lm.y] for lm in lms], dtype=np.float32)
                    vis = np.array([float(getattr(lm, "visibility", 1.0) or 0.0) for lm in lms], dtype=np.float32)
                    if getattr(res, "pose_world_landmarks", None):
                        world_3d = np.array(
                            [[lm.x, lm.y, lm.z] for lm in res.pose_world_landmarks.landmark],
                            dtype=np.float32,
                        )
                    else:
                        world_3d = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
                    return norm_2d, world_3d, vis, True
            except Exception as e:
                print(f"[MediaPipe Legacy] Detection error: {e}")

        return norm_2d, world_3d, vis, False

    @staticmethod
    def _yolo_2d_to_pseudo_3d(
        mp_lms_2d: np.ndarray,
        yolo_bbox: List[float],
        frame_w: int,
        frame_h: int,
    ) -> np.ndarray:
        """
        Converts 2D pixel keypoints from YOLO fallback into hip-centered,
        torso-normalized pseudo-3D meter-scale coordinates (z=0, ~0.5m torso height)
        so Procrustes and angle metrics remain scale-consistent with MediaPipe world landmarks.
        """
        pseudo_3d = np.zeros((33, 3), dtype=np.float32)
        nonzero_mask = np.any(mp_lms_2d != 0, axis=1)
        if not np.any(nonzero_mask):
            return pseudo_3d

        l_hip_ok = bool(nonzero_mask[23])
        r_hip_ok = bool(nonzero_mask[24])
        if l_hip_ok and r_hip_ok:
            hip_mid = 0.5 * (mp_lms_2d[23] + mp_lms_2d[24])
        elif l_hip_ok:
            hip_mid = mp_lms_2d[23].copy()
        elif r_hip_ok:
            hip_mid = mp_lms_2d[24].copy()
        else:
            hip_mid = np.mean(mp_lms_2d[nonzero_mask], axis=0)

        l_sh_ok = bool(nonzero_mask[11])
        r_sh_ok = bool(nonzero_mask[12])
        if l_sh_ok and r_sh_ok:
            sh_mid = 0.5 * (mp_lms_2d[11] + mp_lms_2d[12])
            torso_px = float(np.linalg.norm(sh_mid - hip_mid))
        elif l_sh_ok:
            torso_px = float(np.linalg.norm(mp_lms_2d[11] - hip_mid))
        elif r_sh_ok:
            torso_px = float(np.linalg.norm(mp_lms_2d[12] - hip_mid))
        else:
            torso_px = 0.0

        if torso_px < 10.0:
            bbox_h = max(0.0, float(yolo_bbox[3]) - float(yolo_bbox[1])) if len(yolo_bbox) >= 4 else 0.0
            torso_px = 0.30 * bbox_h if bbox_h >= 20.0 else 0.25 * max(float(frame_w), float(frame_h), 1.0)

        meters_per_px = 0.5 / max(torso_px, 1e-3)
        for idx in np.where(nonzero_mask)[0]:
            pseudo_3d[idx, 0] = (mp_lms_2d[idx, 0] - hip_mid[0]) * meters_per_px
            pseudo_3d[idx, 1] = (mp_lms_2d[idx, 1] - hip_mid[1]) * meters_per_px
            pseudo_3d[idx, 2] = 0.0
        return pseudo_3d

    def process_image(self, bgr_img: np.ndarray) -> Dict[str, Any]:
        """
        Processes a single BGR image frame and extracts YOLO & MediaPipe poses.
        Uses YOLO-guided +15% ROI cropping for MediaPipe with full-frame fallback.
        """
        h, w, _ = bgr_img.shape
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

        # 1. YOLO Pose Extraction & Primary Dancer Selection
        yolo_kpts = np.zeros((17, 3), dtype=np.float32)
        yolo_bbox: List[float] = [0, 0, w, h]
        yolo_confidence = 0.0

        if self.yolo_model is not None:
            try:
                results = self.yolo_model(bgr_img, verbose=False)
                if results and len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
                    boxes_data = results[0].boxes.data.cpu().numpy()
                    kpts_data = (
                        results[0].keypoints.data.cpu().numpy()
                        if results[0].keypoints is not None and len(results[0].keypoints) > 0
                        else None
                    )
                    yolo_bbox, yolo_confidence, yolo_kpts = self._select_primary_dancer(
                        boxes_data=boxes_data,
                        kpts_data=kpts_data,
                        frame_w=w,
                        frame_h=h,
                    )
            except Exception as e:
                print(f"[YOLO] Extraction error: {e}")

        # 2. MediaPipe Pose Extraction (YOLO +15% ROI crop first, full-frame fallback)
        mp_lms_3d = np.zeros((33, 3), dtype=np.float32)
        mp_lms_2d = np.zeros((33, 2), dtype=np.float32)
        mp_visibility = np.zeros((33,), dtype=np.float32)
        landmarks_detected = False

        if HAS_MEDIAPIPE:
            if self.yolo_model is not None and yolo_confidence >= 0.25:
                x1, y1, x2, y2 = yolo_bbox[:4]
                bw = max(1.0, float(x2 - x1))
                bh = max(1.0, float(y2 - y1))
                cx1 = max(0, int(math.floor(x1 - 0.15 * bw)))
                cy1 = max(0, int(math.floor(y1 - 0.15 * bh)))
                cx2 = min(w, int(math.ceil(x2 + 0.15 * bw)))
                cy2 = min(h, int(math.ceil(y2 + 0.15 * bh)))
                crop_w = cx2 - cx1
                crop_h = cy2 - cy1
                if crop_w >= 16 and crop_h >= 16:
                    roi_rgb = np.ascontiguousarray(rgb_img[cy1:cy2, cx1:cx2])
                    norm_2d, world_3d, vis, ok = self._run_mediapipe_on_rgb(roi_rgb)
                    if ok:
                        mp_lms_2d = np.column_stack(
                            [cx1 + norm_2d[:, 0] * crop_w, cy1 + norm_2d[:, 1] * crop_h]
                        ).astype(np.float32)
                        mp_lms_3d = world_3d
                        mp_visibility = vis
                        landmarks_detected = True

            if not landmarks_detected:
                norm_2d, world_3d, vis, ok = self._run_mediapipe_on_rgb(rgb_img)
                if ok:
                    mp_lms_2d = np.column_stack(
                        [norm_2d[:, 0] * w, norm_2d[:, 1] * h]
                    ).astype(np.float32)
                    mp_lms_3d = world_3d
                    mp_visibility = vis
                    landmarks_detected = True

        # 3. Fallback from YOLO keypoints -> hip-centered torso-normalized pseudo-3D meter scale
        if not landmarks_detected and yolo_kpts[:, :2].any():
            yolo_to_mp = {
                0: 0,
                5: 11, 6: 12, 7: 13, 8: 14, 9: 15, 10: 16,
                11: 23, 12: 24, 13: 25, 14: 26, 15: 27, 16: 28
            }
            for y_idx, mp_idx in yolo_to_mp.items():
                if np.any(yolo_kpts[y_idx][:2] > 0):
                    mp_lms_2d[mp_idx] = yolo_kpts[y_idx][:2]
                    mp_visibility[mp_idx] = float(yolo_kpts[y_idx][2]) if yolo_kpts.shape[1] > 2 else yolo_confidence

            mp_lms_3d = self._yolo_2d_to_pseudo_3d(mp_lms_2d, yolo_bbox, w, h)
            landmarks_detected = bool(np.any(mp_lms_3d != 0))

        return {
            "yolo_kpts": yolo_kpts,
            "yolo_bbox": yolo_bbox,
            "yolo_confidence": yolo_confidence,
            "mp_landmarks_3d": mp_lms_3d,
            "mp_landmarks_2d": mp_lms_2d,
            "mp_visibility": mp_visibility,
            "landmarks_detected": landmarks_detected,
            "frame_size": (w, h)
        }


class KinematicDeviationAnalyzer:
    """Computes 3D joint angle flexions and generates anatomical feedback prompts for Qwen."""

    JOINT_DEFINITIONS = {
        "left_elbow": (11, 13, 15),     # Shoulder -> Elbow -> Wrist
        "right_elbow": (12, 14, 16),
        "left_shoulder": (13, 11, 23),  # Elbow -> Shoulder -> Hip
        "right_shoulder": (14, 12, 24),
        "left_knee": (23, 25, 27),      # Hip -> Knee -> Ankle
        "right_knee": (24, 26, 28),
        "left_hip": (11, 23, 25),       # Shoulder -> Hip -> Knee
        "right_hip": (12, 24, 26),
        "spine_torso": (11, 23, 27),    # Mid-Shoulder -> Mid-Hip -> Mid-Ankle
    }

    @staticmethod
    def _calculate_angle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        """Calculates 3D joint angle in degrees at vertex p2."""
        v1 = p1 - p2
        v2 = p3 - p2
        norm_product = np.linalg.norm(v1) * np.linalg.norm(v2)
        if norm_product < 1e-6:
            return 0.0
        cos_angle = np.dot(v1, v2) / norm_product
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        return float(np.degrees(np.arccos(cos_angle)))

    @staticmethod
    def _resolve_spine_torso_points(
        lms_3d: np.ndarray,
        visibility: Optional[np.ndarray] = None,
        min_confidence: float = 0.25,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Resolves (mid_shoulder, mid_hip, mid_ankle) matching JointAnalyticsEngine."""
        if lms_3d is None or len(lms_3d) < 29:
            return None

        def pair_point(idx_l: int, idx_r: int) -> Optional[np.ndarray]:
            pts: List[np.ndarray] = []
            vis_vals: List[float] = []
            for idx in (idx_l, idx_r):
                pt = lms_3d[idx]
                if not np.allclose(pt, 0.0):
                    v = float(visibility[idx]) if (visibility is not None and idx < len(visibility)) else 1.0
                    pts.append(pt)
                    vis_vals.append(v)
            if not pts:
                return None
            if visibility is not None and float(np.mean(vis_vals)) < min_confidence:
                return None
            return np.mean(pts, axis=0)

        mid_sh = pair_point(11, 12)
        mid_hip = pair_point(23, 24)
        mid_ank = pair_point(27, 28)
        if mid_sh is None or mid_hip is None or mid_ank is None:
            return None
        return mid_sh, mid_hip, mid_ank

    @classmethod
    def analyze_pose(
        cls,
        current_lms_3d: np.ndarray,
        target_pose_name: str = "kathak_hastak",
        target_lms_3d: Optional[np.ndarray] = None,
        custom_target_angles: Optional[Dict[str, float]] = None,
        current_visibility: Optional[np.ndarray] = None,
        min_confidence: float = 0.25,
    ) -> Dict[str, Any]:
        """
        Analyzes 3D pose joint angles, computes angular deviations from the target dance standard,
        skips undetected/occluded joints so they are never falsely scored as errors,
        and synthesizes a surgical prompt for Qwen Image-to-Image editing.
        """
        current_angles: Dict[str, float] = {}
        uncertain_joints: List[str] = []
        for j_name, (p1, p2, p3) in cls.JOINT_DEFINITIONS.items():
            if j_name == "spine_torso":
                spine_pts = cls._resolve_spine_torso_points(
                    current_lms_3d, visibility=current_visibility, min_confidence=min_confidence
                )
                if spine_pts is None:
                    uncertain_joints.append(j_name)
                    continue
                angle = cls._calculate_angle(spine_pts[0], spine_pts[1], spine_pts[2])
                current_angles[j_name] = round(angle, 1)
                continue

            pts_zero = (
                np.allclose(current_lms_3d[p1], 0.0)
                or np.allclose(current_lms_3d[p2], 0.0)
                or np.allclose(current_lms_3d[p3], 0.0)
            )
            low_vis = (
                current_visibility is not None
                and len(current_visibility) > max(p1, p2, p3)
                and float(np.mean([current_visibility[p1], current_visibility[p2], current_visibility[p3]])) < min_confidence
            )
            if pts_zero or low_vis:
                uncertain_joints.append(j_name)
                continue
            angle = cls._calculate_angle(current_lms_3d[p1], current_lms_3d[p2], current_lms_3d[p3])
            current_angles[j_name] = round(angle, 1)

        # Determine reference targets
        standard = DancePoseStandards.get_standard(target_pose_name)
        ref_targets = dict(standard["target_angles"])

        # If a reference master dancer image was provided, extract its exact angles
        if target_lms_3d is not None and len(target_lms_3d) >= 29:
            for j_name, (p1, p2, p3) in cls.JOINT_DEFINITIONS.items():
                if j_name == "spine_torso":
                    ref_spine_pts = cls._resolve_spine_torso_points(target_lms_3d)
                    if ref_spine_pts is not None:
                        ref_angle = cls._calculate_angle(ref_spine_pts[0], ref_spine_pts[1], ref_spine_pts[2])
                        ref_targets[j_name] = round(ref_angle, 1)
                    continue
                if not (np.allclose(target_lms_3d[p1], 0.0) or np.allclose(target_lms_3d[p2], 0.0) or np.allclose(target_lms_3d[p3], 0.0)):
                    ref_angle = cls._calculate_angle(target_lms_3d[p1], target_lms_3d[p2], target_lms_3d[p3])
                    ref_targets[j_name] = round(ref_angle, 1)

        # Override with custom target angles if passed
        if custom_target_angles:
            ref_targets.update(custom_target_angles)

        coaching_cues: List[str] = []
        prompt_corrections: List[str] = []
        deviations: Dict[str, float] = {}
        total_error = 0.0

        for j_name, current_deg in current_angles.items():
            target_deg = ref_targets.get(j_name, 90.0)
            diff = current_deg - target_deg
            deviations[j_name] = round(diff, 1)
            total_error += abs(diff)

            readable_name = j_name.replace("_", " ").title()

            if abs(diff) > 12.0:
                if diff < 0:
                    action = f"Extend/open {readable_name} from {current_deg:.0f}° to target {target_deg:.0f}° (+{abs(diff):.0f}°)"
                    prompt_desc = f"straighten and extend the dancer's {readable_name.lower()} outwards to a clean {target_deg:.0f}-degree angle"
                else:
                    action = f"Flex/bend {readable_name} from {current_deg:.0f}° to target {target_deg:.0f}° (-{abs(diff):.0f}°)"
                    prompt_desc = f"bend the dancer's {readable_name.lower()} inward to an elegant {target_deg:.0f}-degree angle"

                coaching_cues.append(action)
                prompt_corrections.append(prompt_desc)

        # Compute overall pose accuracy score (0 - 100%) only over detected joints
        if current_angles:
            avg_error = total_error / len(current_angles)
            accuracy_score = max(0.0, min(100.0, 100.0 - (avg_error * 1.5)))
        else:
            accuracy_score = 0.0

        # Construct surgical Qwen prompt
        pose_style_desc = standard["prompt_style"]
        if not current_angles:
            qwen_prompt = (
                f"Keep the dancer's face, costume, jewelry, skin tone, and stage background identical. "
                f"Ensure full-body posture matches {pose_style_desc}."
            )
            coaching_cues.append("Pose landmarks could not be confidently detected in this frame; ensure full body visibility.")
        elif not prompt_corrections:
            qwen_prompt = (
                f"Keep the dancer's face, costume, jewelry, skin tone, and stage background identical. "
                f"Refine the dancer's posture into a flawless {pose_style_desc}, "
                f"with razor-sharp hand mudra articulation, upright posture, and graceful classical dance poise."
            )
            coaching_cues.append(f"Excellent posture alignment ({accuracy_score:.1f}% accuracy)! Maintain this classical form.")
        else:
            corrections_clause = ", ".join(prompt_corrections[:3])
            qwen_prompt = (
                f"Modify the dancer in this photo into the perfect {standard['name']}. "
                f"Keep the dancer's face, identity, hair, Indian dance attire, ghungroo ankle bells, and background completely unchanged. "
                f"Correct only the dancer's body posture: {corrections_clause}. "
                f"Ensure the hands form authentic Kathak Hastak hand mudras with clear finger positions, "
                f"a straight upright spine, balanced poise, and flawless classical Indian dance geometry. Photorealistic."
            )

        return {
            "current_angles": current_angles,
            "target_angles": ref_targets,
            "deviations": deviations,
            "uncertain_joints": uncertain_joints,
            "coaching_cues": coaching_cues,
            "qwen_prompt": qwen_prompt,
            "accuracy_score": round(accuracy_score, 1),
            "pose_standard_name": standard["name"]
        }


class QwenImageToImageEngine:
    """
    Qwen Image-to-Image Pose Correction Engine (Qwen/Qwen-Image-Edit-2511).
    Supports:
    1. Local PyTorch GPU DiffusionPipeline (BF16 / FP16 CUDA execution)
    2. Remote HuggingFace Serverless InferenceClient API
    3. Intelligent Visual Augmented Synthesizer fallback
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen-Image-Edit-2511",
        hf_token: Optional[str] = None,
        use_local_diffusers: bool = False
    ):
        self.model_id = model_id
        self.hf_token = hf_token or os.environ.get("HF_TOKEN", "")
        self.use_local_diffusers = use_local_diffusers

        self.local_pipe = None
        self.client = None

        if use_local_diffusers:
            self._init_local_diffusers()

        if self.local_pipe is None and HAS_HF_HUB:
            self._init_remote_client()

    def _init_local_diffusers(self):
        """Initializes local PyTorch DiffusionPipeline for GPU execution."""
        try:
            import torch
            from diffusers import DiffusionPipeline
            device = "cuda" if (torch.cuda.is_available()) else "cpu"
            print(f"[Qwen] Loading local DiffusionPipeline for model: {self.model_id} on {device}...")
            dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
            
            self.local_pipe = DiffusionPipeline.from_pretrained(
                self.model_id,
                dtype=dtype,
                device_map="auto" if device == "cuda" else None
            )
            if device != "cuda":
                self.local_pipe.to(device)
            print(f"[Qwen] Local Qwen DiffusionPipeline loaded successfully on {device}.")
        except Exception as e:
            print(f"[Qwen] Local Diffusers loading skipped/failed: {e}")
            self.local_pipe = None

    def _init_remote_client(self):
        """Initializes HuggingFace InferenceClient API."""
        try:
            api_key = self.hf_token if self.hf_token else None
            provider = (os.getenv("HF_INFERENCE_PROVIDER") or "fal-ai").strip() or "auto"
            self.client = InferenceClient(provider=provider, api_key=api_key, timeout=35.0)
            print(f"[Qwen] Initialized HuggingFace Remote InferenceClient (provider={provider}).")
        except Exception as e:
            print(f"[Qwen] Remote InferenceClient initialization failed: {e}")
            self.client = None

    def generate_corrected_image(
        self,
        input_image: Image.Image,
        prompt: str,
        analysis_data: Optional[Dict[str, Any]] = None
    ) -> Tuple[Image.Image, str]:
        """
        Takes input PIL Image and correction prompt, returns corrected PIL Image.
        """
        # 1. Try Local GPU Diffusion Pipeline
        if self.local_pipe is not None:
            try:
                print(f"[Qwen] Generating corrected pose image via Local GPU Pipeline...")
                output_img = self.local_pipe(image=input_image, prompt=prompt).images[0]
                return output_img, "Generated locally via GPU DiffusionPipeline."
            except Exception as e:
                print(f"[Qwen] Local pipeline execution error: {e}")

        # 2. Try Remote HuggingFace InferenceClient API
        if self.client is not None and self.hf_token:
            try:
                print(f"[Qwen] Generating corrected pose image via HuggingFace Inference Client API...")
                buf = io.BytesIO()
                input_image.save(buf, format="PNG")
                img_bytes = buf.getvalue()

                output_img = self.client.image_to_image(
                    img_bytes,
                    prompt=prompt,
                    model=self.model_id
                )
                if isinstance(output_img, Image.Image):
                    return output_img, "Generated via HuggingFace Cloud InferenceClient API."
            except Exception as e:
                print(f"[Qwen] HuggingFace API client execution notice: {e}")

        # 3. Augmented Corrective Overlay Synthesizer Fallback
        print("[Qwen] Rendering Augmented Kinetic Pose Target Overlay.")
        augmented_img = self._generate_augmented_target_pose(input_image, prompt, analysis_data)
        return augmented_img, "Generated via Kinematic Pose Synthesizer (Set HF_TOKEN or run with GPU for neural Qwen weights)."

    def _generate_augmented_target_pose(
        self,
        input_image: Image.Image,
        prompt: str,
        analysis_data: Optional[Dict[str, Any]] = None
    ) -> Image.Image:
        """
        Synthesizes an augmented corrective target image showing the ideal dance pose geometry
        with visible anatomical limb adjustments, highlighting what is changing.
        """
        img = input_image.copy()
        draw = ImageDraw.Draw(img)
        w, h = img.size

        # If analysis data exists, draw corrective alignment arrows & ghost guidelines
        if analysis_data:
            deviations = analysis_data.get("deviations", {})
            current_angles = analysis_data.get("current_angles", {})
            target_angles = analysis_data.get("target_angles", {})

            # Draw visual change badges
            badge_y = 65
            for j_name, diff in deviations.items():
                if abs(diff) > 12.0:
                    badge_text = f"FIX {j_name.replace('_', ' ').upper()}: {current_angles.get(j_name, 0):.0f}° -> {target_angles.get(j_name, 0):.0f}° ({'+' if diff > 0 else ''}{diff:.0f}°)"
                    badge_color = (255, 60, 60) if abs(diff) > 25 else (255, 200, 30)
                    draw.rectangle([15, badge_y, min(w - 15, 15 + len(badge_text) * 8 + 12), badge_y + 20], fill=(20, 24, 36, 220), outline=badge_color, width=1)
                    draw.text((20, badge_y + 3), badge_text, fill=badge_color)
                    badge_y += 24
                    if badge_y > h - 80:
                        break

        # Top Banner Overlay
        banner_h = int(h * 0.11)
        draw.rectangle([0, 0, w, banner_h], fill=(12, 16, 28))
        draw.line([0, banner_h, w, banner_h], fill=(50, 220, 130), width=2)

        title = "PERFECT DANCE POSE TARGET (CORRECTED)"
        draw.text((20, 10), title, fill=(50, 220, 130))

        if analysis_data:
            pose_name = analysis_data.get("pose_standard_name", "Kathak Stance")
            draw.text((20, 32), f"Target Guide: {pose_name} (Illustrative overlay - not re-verified)", fill=(255, 255, 255))
        else:
            snippet = (prompt[:70] + "...") if len(prompt) > 70 else prompt
            draw.text((20, 32), snippet, fill=(220, 220, 220))

        # Bottom Coaching HUD Banner
        bottom_h = int(h * 0.11)
        draw.rectangle([0, h - bottom_h, w, h], fill=(12, 16, 28))
        draw.line([0, h - bottom_h, w, h - bottom_h], fill=(0, 240, 255), width=2)

        draw.text((20, h - bottom_h + 8), "WHAT CHANGED IN THIS POSE:", fill=(0, 240, 255))
        if analysis_data and analysis_data.get("coaching_cues"):
            cues = analysis_data["coaching_cues"][:2]
            cues_str = " | ".join(cues)
            if len(cues_str) > 85:
                cues_str = cues_str[:82] + "..."
            draw.text((20, h - bottom_h + 28), cues_str, fill=(255, 255, 255))
        else:
            draw.text((20, h - bottom_h + 28), "Elbows raised to chest level, spine vertically aligned, mudra fingers sculpted.", fill=(255, 255, 255))

        return img


class QwenPoseCorrectorEngine:
    """
    Unified Orchestrator combining YOLO, MediaPipe, Kinematic Analysis,
    and Qwen Image-to-Image Pose Correction on actual dancer images.
    """

    def __init__(
        self,
        hf_token: Optional[str] = None,
        use_local_diffusers: bool = False,
        yolo_weights_path: Optional[str] = None
    ):
        self.tracker = YoloMediaPipePoseTracker(yolo_weights_path=yolo_weights_path)
        self.qwen_engine = QwenImageToImageEngine(hf_token=hf_token, use_local_diffusers=use_local_diffusers)

    def analyze_and_correct_frame(
        self,
        bgr_frame: np.ndarray,
        target_pose_name: str = "kathak_hastak",
        target_reference_bgr: Optional[np.ndarray] = None,
        custom_target_angles: Optional[Dict[str, float]] = None
    ) -> Dict[str, Any]:
        """
        Main pipeline function for an actual dancer video frame or image:
        1. Extract YOLO bounding box & MediaPipe 3D joints.
        2. If a reference master dancer image is provided, extract its target angles.
        3. Compute kinematic angle deviations and build surgical prompt for Qwen.
        4. Run Qwen Image-to-Image editing to generate the corrected dancer image.
        5. Build side-by-side comparison with skeletal overlay and coaching HUD.
        """
        # 1. Pose Tracking on Actual Dancer Frame
        pose_data = self.tracker.process_image(bgr_frame)

        # 2. Optional: Extract Target Angles from Reference Image
        ref_lms_3d = None
        if target_reference_bgr is not None:
            ref_pose_data = self.tracker.process_image(target_reference_bgr)
            if ref_pose_data["landmarks_detected"]:
                ref_lms_3d = ref_pose_data["mp_landmarks_3d"]

        # 3. Kinematic Analysis & Prompt Generation
        analysis = KinematicDeviationAnalyzer.analyze_pose(
            current_lms_3d=pose_data['mp_landmarks_3d'],
            target_pose_name=target_pose_name,
            target_lms_3d=ref_lms_3d,
            custom_target_angles=custom_target_angles
        )

        # 4. Prepare PIL Input Image
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        input_pil = Image.fromarray(rgb_frame)

        # 5. Generate Corrected Image via Qwen
        corrected_pil, status_msg = self.qwen_engine.generate_corrected_image(
            input_image=input_pil,
            prompt=analysis["qwen_prompt"],
            analysis_data=analysis
        )

        # 6. Generate Annotated Original Frame with YOLO + MediaPipe Skeleton (Before with dots)
        annotated_orig_pil = self.create_annotated_overlay(bgr_frame, pose_data, analysis, title_prefix="BEFORE: ACTUAL DANCER")

        # 7. Generate Annotated Corrected Frame with MediaPipe Skeleton (After with dots)
        # Re-verify landmarks & score directly from the generated image; never fabricate 98.4%.
        corrected_bgr = cv2.cvtColor(np.array(corrected_pil), cv2.COLOR_RGB2BGR)
        corr_pose_data = self.tracker.process_image(corrected_bgr)
        corrected_verified = bool(
            corr_pose_data.get("landmarks_detected", False)
            and not np.all(corr_pose_data["mp_landmarks_2d"] == 0)
        )
        if corrected_verified:
            re_analysis = KinematicDeviationAnalyzer.analyze_pose(
                current_lms_3d=corr_pose_data["mp_landmarks_3d"],
                target_pose_name=target_pose_name,
                target_lms_3d=ref_lms_3d,
                current_visibility=corr_pose_data.get("mp_visibility"),
            )
            corrected_analysis = {
                "deviations": re_analysis.get("deviations", {}),
                "current_angles": re_analysis.get("current_angles", {}),
                "target_angles": re_analysis.get("target_angles", analysis.get("target_angles", {})),
                "accuracy_score": re_analysis.get("accuracy_score"),
                "score_verified": True,
                "pose_standard_name": f"{analysis.get('pose_standard_name', 'Kathak')} (Re-verified)",
            }
            overlay_title = "AFTER: CORRECTED POSE (RE-VERIFIED)"
        else:
            corr_pose_data = pose_data.copy()
            corrected_analysis = {
                "deviations": {},
                "current_angles": {},
                "target_angles": analysis.get("target_angles", {}),
                "accuracy_score": None,
                "score_verified": False,
                "pose_standard_name": f"{analysis.get('pose_standard_name', 'Kathak')} (Unverified Guide)",
            }
            overlay_title = "AFTER: ILLUSTRATIVE GUIDE (UNVERIFIED)"

        annotated_corrected_pil = self.create_annotated_overlay(
            corrected_bgr,
            corr_pose_data,
            corrected_analysis,
            title_prefix=overlay_title,
        )

        # 8. Generate Side-by-Side Comparison Image
        comparison_pil = self.create_comparison_image(annotated_orig_pil, corrected_pil, analysis)

        return {
            "joint_angles": analysis["current_angles"],
            "target_angles": analysis["target_angles"],
            "angle_deviations": analysis["deviations"],
            "coaching_cues": analysis["coaching_cues"],
            "qwen_prompt": analysis["qwen_prompt"],
            "accuracy_score": analysis["accuracy_score"],
            "pose_standard_name": analysis["pose_standard_name"],
            "original_image_pil": input_pil,
            "corrected_image_pil": corrected_pil,
            "annotated_original_pil": annotated_orig_pil,
            "annotated_corrected_pil": annotated_corrected_pil,
            "comparison_image_pil": comparison_pil,
            "generation_status": status_msg,
            "yolo_bbox": pose_data['yolo_bbox'],
            "yolo_confidence": pose_data.get('yolo_confidence', 0.0),
            "yolo_kpts": pose_data['yolo_kpts'].tolist(),
            "mp_landmarks_2d": pose_data['mp_landmarks_2d'].tolist()
        }

    def create_annotated_overlay(
        self,
        bgr_frame: np.ndarray,
        pose_data: Dict[str, Any],
        analysis: Dict[str, Any],
        title_prefix: str = "ORIGINAL FRAME"
    ) -> Image.Image:
        """
        Draws YOLO bounding box and MediaPipe skeleton with color-coded joint angles
        (Green = aligned, Red = deviating) directly onto the actual dancer image.
        """
        vis_frame = bgr_frame.copy()
        h, w, _ = vis_frame.shape

        # 1. Draw YOLO Bounding Box
        bbox = pose_data.get("yolo_bbox", [0, 0, w, h])
        x1, y1, x2, y2 = [int(v) for v in bbox]
        if x2 > x1 and y2 > y1 and (x2 - x1) < w and (y2 - y1) < h:
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
            conf = pose_data.get("yolo_confidence", 0.0)
            label = f"Dancer YOLO Pose: {conf*100:.0f}%" if conf > 0 else "Dancer YOLO Detection"
            cv2.putText(vis_frame, label, (x1 + 6, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)

        # 2. Draw MediaPipe Skeleton Connections
        lms_2d = pose_data.get("mp_landmarks_2d", np.zeros((33, 2)))
        connections = [
            (11, 12), (11, 13), (13, 15), # L Arm
            (12, 14), (14, 16),           # R Arm
            (11, 23), (12, 24), (23, 24), # Torso
            (23, 25), (25, 27),           # L Leg
            (24, 26), (26, 28)            # R Leg
        ]

        deviations = analysis.get("deviations", {})

        # Draw bones
        for p1_idx, p2_idx in connections:
            if p1_idx < len(lms_2d) and p2_idx < len(lms_2d):
                pt1 = (int(lms_2d[p1_idx][0]), int(lms_2d[p1_idx][1]))
                pt2 = (int(lms_2d[p2_idx][0]), int(lms_2d[p2_idx][1]))
                if pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0:
                    cv2.line(vis_frame, pt1, pt2, (0, 230, 255), 2)

        # Draw Joint Circles and Deviation Labels using 5-Level Biomechanical Severity Palette:
        # L0 EXCELLENT (Green) | L1 MINOR (Light Green) | L2 MODERATE (Yellow/Orange)
        # L3 SEVERE (Orange-Red) | L4 CRITICAL (Red)
        from app.pipeline.severity_classifier import SeverityClassifier, SEVERITY_METADATA, SeverityLevel

        sev_classifier = SeverityClassifier(genre=analysis.get("pose_standard_name", "kathak"))
        mp_vis = pose_data.get("mp_visibility", None)

        joint_map = {
            "left_elbow": 13,
            "right_elbow": 14,
            "left_shoulder": 11,
            "right_shoulder": 12,
            "left_knee": 25,
            "right_knee": 26,
            "left_hip": 23,
            "right_hip": 24,
        }

        for j_name, idx in joint_map.items():
            if idx < len(lms_2d):
                pt = (int(lms_2d[idx][0]), int(lms_2d[idx][1]))
                if pt[0] > 0 and pt[1] > 0:
                    diff = abs(deviations.get(j_name, 0.0))
                    j_conf = float(mp_vis[idx]) if (mp_vis is not None and idx < len(mp_vis)) else 1.0
                    assessment = sev_classifier.classify_joint(
                        joint_name=j_name,
                        angular_deviation_deg=diff,
                        detection_confidence=j_conf,
                        use_temporal_smoothing=False,
                    )
                    color = assessment.color_bgr
                    status_label = assessment.severity_label

                    # Outer glow ring
                    cv2.circle(vis_frame, pt, 11, (255, 255, 255), 1)
                    # Main colored joint circle
                    cv2.circle(vis_frame, pt, 8, color, -1)
                    # Inner white dot
                    cv2.circle(vis_frame, pt, 3, (255, 255, 255), -1)

                    # Text label for deviated joints (Level >= 1)
                    if assessment.severity_level >= SeverityLevel.MINOR:
                        cur_deg = analysis["current_angles"].get(j_name, 0)
                        tgt_deg = analysis["target_angles"].get(j_name, 0)
                        tag = f"{cur_deg:.0f}->{tgt_deg:.0f} ({status_label})"
                        cv2.rectangle(vis_frame, (pt[0] + 8, pt[1] - 18), (pt[0] + 8 + len(tag) * 9, pt[1] + 2), (15, 18, 28), -1)
                        cv2.putText(vis_frame, tag, (pt[0] + 10, pt[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

        # Top banner on overlay
        cv2.rectangle(vis_frame, (0, 0), (w, 54), (15, 18, 28), -1)
        score = analysis.get("accuracy_score")
        score_label = "UNVERIFIED" if score is None else f"{float(score):.1f}%"
        pose_name = analysis.get("pose_standard_name", "Pose")
        header_text = f"{title_prefix}: {pose_name} | ACCURACY: {score_label}"
        cv2.putText(vis_frame, header_text, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 230, 255), 2, cv2.LINE_AA)

        # 5-level severity legend
        legend_items = [
            (SeverityLevel.EXCELLENT, "L0:Excl"),
            (SeverityLevel.MINOR, "L1:Min"),
            (SeverityLevel.MODERATE, "L2:Mod"),
            (SeverityLevel.SEVERE, "L3:Sev"),
            (SeverityLevel.CRITICAL, "L4:Crit"),
        ]
        legend_y = 44
        lx = 18
        for lvl, short_lbl in legend_items:
            bgr = SEVERITY_METADATA[lvl]["color_bgr"]
            cv2.circle(vis_frame, (lx, legend_y), 4, bgr, -1)
            cv2.putText(vis_frame, short_lbl, (lx + 8, legend_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (220, 225, 235), 1, cv2.LINE_AA)
            lx += 82

        rgb_vis = cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb_vis)

    def create_comparison_image(
        self,
        orig_pil: Image.Image,
        corrected_pil: Image.Image,
        analysis: Dict[str, Any]
    ) -> Image.Image:
        """
        Constructs a side-by-side comparison between the original dancer image
        with YOLO + MediaPipe tracking and the Qwen corrected perfect pose.
        """
        # Normalize sizes
        w, h = orig_pil.size
        corrected_resized = corrected_pil.resize((w, h), Image.Resampling.LANCZOS)

        banner_top = 65
        banner_bottom = 60
        combined = Image.new("RGB", (w * 2, h + banner_top + banner_bottom), (10, 14, 24))

        draw = ImageDraw.Draw(combined)

        # Top Title Banner
        draw.rectangle([0, 0, w * 2, banner_top], fill=(16, 22, 38))
        draw.line([0, banner_top, w * 2, banner_top], fill=(0, 200, 255), width=2)

        draw.text((25, 14), "ACTUAL DANCER (YOLO + MEDIAPIPE KINEMATICS)", fill=(0, 230, 255))
        draw.text((w + 25, 14), "QWEN GENERATED PERFECT DANCE POSITION", fill=(50, 230, 140))
        score_label = "UNVERIFIED" if analysis.get("accuracy_score") is None else f"{float(analysis['accuracy_score']):.1f}%"
        draw.text((25, 38), f"Target Standard: {analysis.get('pose_standard_name', 'Choreography')} | Measured Pose Score: {score_label}", fill=(200, 210, 230))
        draw.text((w + 25, 38), "Preserved Dancer Identity, Costume & Mudras", fill=(180, 230, 200))

        # Paste side-by-side
        combined.paste(orig_pil, (0, banner_top))
        combined.paste(corrected_resized, (w, banner_top))

        # Bottom Coaching Cues Banner
        bot_y = banner_top + h
        draw.rectangle([0, bot_y, w * 2, bot_y + banner_bottom], fill=(16, 22, 38))
        draw.line([0, bot_y, w * 2, bot_y], fill=(100, 120, 160), width=1)

        draw.text((25, bot_y + 12), "ACTIONABLE COACHING CUES:", fill=(255, 200, 50))
        cues = analysis.get("coaching_cues", [])
        cues_text = " • ".join(cues[:3]) if cues else "Pose is well aligned with classical standards."
        if len(cues_text) > 140:
            cues_text = cues_text[:137] + "..."
        draw.text((25, bot_y + 34), cues_text, fill=(240, 240, 240))

        return combined


def evaluate_closed_loop_acceptance(
    original_angle_deg: float,
    verified_angle_deg: Optional[float],
    target_angle_deg: float,
    min_error_reduction_ratio: float = 0.40,
    max_final_error_deg: float = 10.0,
) -> Tuple[bool, Optional[float]]:
    """
    Closed-loop verification gate: accepts a Qwen-generated pose image ONLY when
    MediaPipe measures a real angle that either reduced error by >= 40% OR landed
    within <= 10° of the choreographer's target angle.
    """
    if verified_angle_deg is None:
        return False, None
    orig_err = abs(float(original_angle_deg) - float(target_angle_deg))
    new_err = abs(float(verified_angle_deg) - float(target_angle_deg))
    delta = round(orig_err - new_err, 1)
    if new_err <= max_final_error_deg:
        return True, delta
    if orig_err > 1e-3 and (delta / orig_err) >= min_error_reduction_ratio:
        return True, delta
    return False, delta


def _extract_gradio_image_pil(res: Any) -> Optional[Image.Image]:
    """Extracts a PIL Image from Gradio Space tuple/gallery/dict/path outputs."""
    import urllib.request

    item = res[0] if isinstance(res, (tuple, list)) and res else res
    if isinstance(item, list) and item:
        item = item[0]
    path_str: Optional[str] = None
    url_str: Optional[str] = None
    if isinstance(item, dict):
        inner = item.get("image") if isinstance(item.get("image"), dict) else item
        path_str = inner.get("path")
        url_str = inner.get("url")
    elif isinstance(item, str):
        if item.startswith("http"):
            url_str = item
        else:
            path_str = item
    if path_str and os.path.exists(path_str):
        return Image.open(path_str).convert("RGB")
    if url_str and url_str.startswith(("https://", "http://")):
        with urllib.request.urlopen(url_str, timeout=20.0) as resp:  # nosec B310
            return Image.open(io.BytesIO(resp.read())).convert("RGB")
    return None


def _invoke_free_qwen_space(
    orig_bytes: bytes,
    prompt: str,
    hf_token: Optional[str] = None,
    pose_ref_bytes: Optional[bytes] = None,
) -> Tuple[Optional[Image.Image], str]:
    """
    Calls FREE Hugging Face ZeroGPU Gradio Spaces (ZERO credit card required).
    Tries fast 4-step public Spaces in order before gracefully giving up.
    """
    import tempfile
    try:
        from gradio_client import Client, handle_file
    except ImportError:
        return None, "gradio_client_missing"

    tok = (hf_token or os.getenv("HF_TOKEN") or "").strip() or None
    fast_space = (os.getenv("QWEN_FAST_SPACE") or "multimodalart/Qwen-Image-Edit-Fast").strip()
    anypose_space = (os.getenv("QWEN_ANYPOSE_SPACE") or "linoyts/Qwen-Image-Edit-2511-AnyPose").strip()

    with tempfile.TemporaryDirectory() as tmpdir:
        stu_path = os.path.join(tmpdir, "student.png")
        with open(stu_path, "wb") as f_out:
            f_out.write(orig_bytes)

        candidates: List[Tuple[str, str]] = []
        if pose_ref_bytes:
            candidates.append((anypose_space, "anypose"))
        candidates.append((fast_space, "fast"))
        candidates.append(("Qwen/Qwen-Image-Edit-2509", "gallery"))

        ref_path: Optional[str] = None
        if pose_ref_bytes:
            ref_path = os.path.join(tmpdir, "choreo.png")
            with open(ref_path, "wb") as f_ref:
                f_ref.write(pose_ref_bytes)

        last_err = "free_space_unavailable"
        for space_id, mode in candidates:
            try:
                client = Client(space_id, token=tok, verbose=False)
                if mode == "anypose" and ref_path:
                    res = client.predict(
                        reference_image=handle_file(stu_path),
                        pose_image=handle_file(ref_path),
                        prompt=prompt,
                        seed=0,
                        randomize_seed=True,
                        true_guidance_scale=1.0,
                        num_inference_steps=4,
                        rewrite_prompt=False,
                        api_name="/infer",
                    )
                elif mode == "fast":
                    res = client.predict(
                        image=handle_file(stu_path),
                        prompt=prompt,
                        seed=0,
                        randomize_seed=True,
                        true_guidance_scale=1.0,
                        num_inference_steps=4,
                        rewrite_prompt=False,
                        api_name="/infer",
                    )
                else:
                    res = client.predict(
                        images=[{"image": handle_file(stu_path), "caption": None}],
                        prompt=prompt,
                        seed=0,
                        randomize_seed=True,
                        true_guidance_scale=2.0,
                        num_inference_steps=8,
                        rewrite_prompt=False,
                        api_name="/infer",
                    )
                img = _extract_gradio_image_pil(res)
                if isinstance(img, Image.Image):
                    return img, f"free_space:{space_id}"
            except Exception as exc:
                last_err = f"free_space_error:{space_id}:{type(exc).__name__}"
                continue
        return None, last_err


def generate_honest_keyframe_fix(
    student_frame_bgr: np.ndarray,
    joint_name: str,
    student_angle: float,
    target_angle: float,
    deviation_deg: float,
    hf_token: Optional[str] = None,
    model_id: str = "Qwen/Qwen-Image-Edit-2511",
    max_attempts: int = 2,
    choreographer_frame_bgr: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Closed-loop Qwen Image-to-Image pose correction + mandatory MediaPipe verification:
    - Defaults to FREE Hugging Face ZeroGPU Gradio Spaces (`QWEN_PROVIDER_MODE=free_spaces`),
      requiring NO payment method or credit card.
    - Uses paid HF `fal-ai` Inference Provider ONLY when `QWEN_PROVIDER_MODE=fal-ai`.
    - Re-runs MediaPipe on the output to measure `verified_angle_deg`.
    - Accepts ONLY if error decreased by >= 40% or landed within <= 10° of target.
    - Retries once with a tighter surgical prompt if attempt 1 fails the gate.
    - NEVER fabricates scores; gracefully returns `qwen_preview_status: "unavailable"`.
    """
    provider_mode = (os.getenv("QWEN_PROVIDER_MODE") or "free_spaces").strip().lower()
    token = (hf_token or os.getenv("HF_TOKEN") or "").strip()
    if provider_mode == "fal-ai" and (not token or not HAS_HF_HUB):
        return {
            "qwen_preview_status": "unavailable",
            "verified": False,
            "reason": "hf_token_unset",
            "attempts": 0,
            "original_png_bytes": None,
            "corrected_png_bytes": None,
            "original_angle_deg": round(float(student_angle), 1),
            "verified_angle_deg": None,
            "target_angle_deg": round(float(target_angle), 1),
            "verified_delta_deg": None,
        }

    orig_buf = io.BytesIO()
    Image.fromarray(cv2.cvtColor(student_frame_bgr, cv2.COLOR_BGR2RGB)).save(orig_buf, format="PNG")
    orig_bytes = orig_buf.getvalue()
    pose_ref_bytes: Optional[bytes] = None
    if choreographer_frame_bgr is not None:
        rb = io.BytesIO()
        Image.fromarray(cv2.cvtColor(choreographer_frame_bgr, cv2.COLOR_BGR2RGB)).save(rb, format="PNG")
        pose_ref_bytes = rb.getvalue()
    human_joint = joint_name.replace("_", " ")

    prompts = [
        (
            f"Move the dancer's {human_joint} from {student_angle:.0f} degrees to {target_angle:.0f} degrees "
            "to match the clean target choreography pose. Keep the dancer's face, body, clothing, camera angle, "
            "lighting, and studio background completely identical."
        ),
        (
            f"Precise anatomical edit: adjust ONLY the dancer's {human_joint} strictly to {target_angle:.0f} degrees "
            f"(currently {student_angle:.0f} degrees, {abs(target_angle - student_angle):.0f} degrees off). "
            "Preserve identity, outfit, framing, floor, and background identically with zero camera movement."
        ),
    ]

    fal_client = None
    if provider_mode == "fal-ai":
        provider = (os.getenv("HF_INFERENCE_PROVIDER") or "fal-ai").strip() or "auto"
        fal_client = InferenceClient(provider=provider, api_key=token, timeout=35.0)
    tracker = YoloMediaPipePoseTracker()
    last_reason = "pose_reverification_failed"
    last_verified_angle: Optional[float] = None
    last_delta: Optional[float] = None

    try:
        attempts = max(1, min(2, int(max_attempts)))
        for idx in range(attempts):
            corrected_pil: Optional[Image.Image] = None
            if provider_mode == "free_spaces":
                corrected_pil, src_info = _invoke_free_qwen_space(
                    orig_bytes=orig_bytes,
                    prompt=prompts[idx],
                    hf_token=token or None,
                    pose_ref_bytes=pose_ref_bytes,
                )
                if corrected_pil is None:
                    last_reason = src_info
                    continue
            else:
                assert fal_client is not None
                try:
                    out = fal_client.image_to_image(orig_bytes, prompt=prompts[idx], model=model_id)
                    if isinstance(out, Image.Image):
                        corrected_pil = out
                except Exception as exc:
                    last_reason = f"qwen_error:{type(exc).__name__}"
                    continue

            if not isinstance(corrected_pil, Image.Image):
                last_reason = "invalid_model_output"
                continue

            corr_bgr = cv2.cvtColor(np.array(corrected_pil.convert("RGB")), cv2.COLOR_RGB2BGR)
            pose_res = tracker.process_image(corr_bgr)
            measured_angle: Optional[float] = None
            if pose_res.get("landmarks_detected") and pose_res.get("mp_landmarks_3d") is not None:
                re_analysis = KinematicDeviationAnalyzer.analyze_pose(
                    current_lms_3d=pose_res["mp_landmarks_3d"],
                    custom_target_angles={joint_name: float(target_angle)},
                    current_visibility=pose_res.get("mp_visibility"),
                )
                cur_angles = re_analysis.get("current_angles") or {}
                if joint_name in cur_angles:
                    measured_angle = round(float(cur_angles[joint_name]), 1)

            accepted, delta = evaluate_closed_loop_acceptance(
                original_angle_deg=student_angle,
                verified_angle_deg=measured_angle,
                target_angle_deg=target_angle,
            )
            last_verified_angle = measured_angle
            last_delta = delta
            if accepted:
                corr_buf = io.BytesIO()
                corrected_pil.save(corr_buf, format="PNG")
                return {
                    "qwen_preview_status": "verified",
                    "verified": True,
                    "reason": None,
                    "attempts": idx + 1,
                    "original_png_bytes": orig_bytes,
                    "corrected_png_bytes": corr_buf.getvalue(),
                    "corrected_bgr": corr_bgr,
                    "original_angle_deg": round(float(student_angle), 1),
                    "verified_angle_deg": measured_angle,
                    "target_angle_deg": round(float(target_angle), 1),
                    "verified_delta_deg": delta,
                }
            last_reason = "gate_rejected_insufficient_correction"
    finally:
        tracker.close()

    return {
        "qwen_preview_status": "unavailable",
        "verified": False,
        "reason": last_reason,
        "attempts": min(2, int(max_attempts)),
        "original_png_bytes": orig_bytes,
        "corrected_png_bytes": None,
        "original_angle_deg": round(float(student_angle), 1),
        "verified_angle_deg": last_verified_angle,
        "target_angle_deg": round(float(target_angle), 1),
        "verified_delta_deg": last_delta,
    }
