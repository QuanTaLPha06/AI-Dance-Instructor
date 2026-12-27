"""
Final Comparison Video Rendering Engine for AiDance.

Produces synchronized, evidence-based MP4 comparison videos using:
- FFmpeg for streaming decoding, H.264/AAC encoding, and audio muxing.
- OpenCV for frame compositing and skeletal/joint geometry rendering.
- Pillow for crisp HUD banners, criticality labels, angle readouts, and timelines.

Rendering Profiles:
1. SIDE_BY_SIDE       - Clean synchronized instructor + student panels with summary & timeline.
2. OVERLAY            - Instructor + student with full skeletal overlays & 5-level joint colors.
3. DETAILED_ANALYSIS  - Full evidence-based layout (default): dual panels, ref + student skeletons,
                        5-level color-coded joints, angle measurements, criticality labels,
                        timestamped correction suggestions, movement timeline & summary.

Engineering Guarantees:
- Zero generative image synthesis per frame.
- Bounded-chunk / streaming O(1)-RAM frame processing.
- Cooperative cancellation support (`threading.Event` / callback).
- Isolated temporary workspace with atomic publish after FFprobe MP4 validation.
- Configurable output retention & cleanup policy.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections import deque
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

from app.pipeline.dance_comparison_engine import ComparisonReport
from app.pipeline.dance_feedback_engine import DanceFeedbackReport, FeedbackCorrectionItem
from app.pipeline.pose_sequence_extractor import CANONICAL_JOINT_ANGLES
from app.pipeline.severity_classifier import (
    SEVERITY_METADATA,
    SeverityClassifier,
    SeverityLevel,
)
from app.pipeline.video_preprocessor import VideoPreprocessor, VideoValidationError

logger = logging.getLogger("aidance.comparison_video_renderer")


class RenderProfile(str, Enum):
    SIDE_BY_SIDE = "side_by_side"
    OVERLAP = "overlap"
    OVERLAY = "overlay"
    DETAILED_ANALYSIS = "detailed_analysis"


class AudioMode(str, Enum):
    NONE = "none"
    INSTRUCTOR = "instructor"
    STUDENT = "student"
    AUTO = "auto"


CHECKPOINT_4_META: Tuple[Tuple[str, float, str, Tuple[int, int, int], str], ...] = (
    ("Green", 8.0, "#22C55E", (94, 197, 34), "<8°"),
    ("Yellow", 15.0, "#EAB308", (8, 179, 234), "8-15°"),
    ("Orange", 25.0, "#F97316", (22, 115, 249), "15-25°"),
    ("Red", float("inf"), "#EF4444", (68, 68, 239), ">25°"),
)


def classify_checkpoint_4(deviation_deg: float) -> Tuple[str, str, Tuple[int, int, int]]:
    """Strict 4-color checkpoint tier: Green (<8°), Yellow (8–15°), Orange (15–25°), Red (>25°)."""
    d = abs(float(deviation_deg))
    if d < 8.0:
        return "green", "#22C55E", (94, 197, 34)
    if d < 15.0:
        return "yellow", "#EAB308", (8, 179, 234)
    if d < 25.0:
        return "orange", "#F97316", (22, 115, 249)
    return "red", "#EF4444", (68, 68, 239)


class VideoRenderingError(RuntimeError):
    """Raised when FFmpeg decoding, encoding, or MP4 validation fails."""


class RenderingCancelledError(RuntimeError):
    """Raised when rendering is cancelled via cancel_event or cancel_check."""


class RenderConfig(BaseModel):
    profile: RenderProfile = RenderProfile.DETAILED_ANALYSIS
    audio_mode: AudioMode = AudioMode.AUTO
    render_mode: str = "side_by_side"  # "side_by_side" | "overlap" | "both"
    overlap_alpha: float = Field(0.42, ge=0.2, le=0.8)
    total_beats: int = Field(32, ge=1, le=256)
    song_name: Optional[str] = None
    panel_width: int = 480
    panel_height: int = 360
    output_fps: float = 15.0
    crf: int = 20
    ffmpeg_preset: str = "veryfast"
    chunk_size: int = 24
    max_rendered_frames: int = 450


class AlignedCorrectionTimestamp(BaseModel):
    student_timestamp_s: float
    aligned_video_timestamp_s: float
    reference_timestamp_s: float
    joint_name: str


class RenderResult(BaseModel):
    status: str = "RENDER_COMPLETE"
    output_path: str
    overlap_output_path: Optional[str] = None
    profile: RenderProfile
    render_mode: str = "side_by_side"
    audio_source_used: str
    rendered_frames: int
    duration_sec: float
    width: int
    height: int
    file_size_bytes: int
    execution_time_sec: float
    audio_tempo_ratio: float = 1.0
    aligned_events: List[AlignedCorrectionTimestamp] = Field(default_factory=list)


def _build_atempo_filter_chain(ratio: float) -> str:
    """
    Constructs a chained FFmpeg `atempo` filter string for any positive speed ratio.
    FFmpeg's `atempo` requires each stage to lie within [0.5, 2.0].
    """
    r = max(0.25, min(4.0, float(ratio)))
    stages: List[float] = []
    while r > 2.0:
        stages.append(2.0)
        r /= 2.0
    while r < 0.5:
        stages.append(0.5)
        r /= 0.5
    stages.append(round(r, 4))
    return ",".join(f"atempo={s:.4f}" for s in stages)


def _map_student_time_to_video_time(
    student_timestamp_s: float,
    schedule: List[Tuple[int, int, float, float]],
    output_fps: float,
) -> float:
    """Maps a raw student timestamp (s) to its exact DTW-aligned playback timestamp (s) in the rendered MP4."""
    if not schedule or output_fps <= 0:
        return round(max(0.0, float(student_timestamp_s)), 3)
    best_idx = 0
    best_diff = abs(schedule[0][3] - student_timestamp_s)
    for i, (_ri, _si, _rt, s_t) in enumerate(schedule):
        d = abs(s_t - student_timestamp_s)
        if d < best_diff:
            best_diff = d
            best_idx = i
    return round(best_idx / float(output_fps), 3)


SKELETON_CONNECTIONS: List[Tuple[int, int]] = [
    (11, 12), (11, 13), (13, 15),  # Left Arm
    (12, 14), (14, 16),            # Right Arm
    (11, 23), (12, 24), (23, 24),  # Torso
    (23, 25), (25, 27),            # Left Leg
    (24, 26), (26, 28),            # Right Leg
]

JOINT_LANDMARK_INDEX: Dict[str, int] = {
    "left_elbow": 13,
    "right_elbow": 14,
    "left_knee": 25,
    "right_knee": 26,
    "left_hip": 23,
    "right_hip": 24,
    "spine_torso": 11,
}


def _drain_stderr_bounded(pipe: Any, lines: deque[str]) -> None:
    """Drains a subprocess stderr pipe in a daemon thread into a bounded buffer to prevent pipe deadlock."""
    if pipe is None:
        return
    try:
        for raw_line in iter(pipe.readline, b""):
            lines.append(raw_line.decode("utf-8", errors="ignore").rstrip("\r\n"))
    except Exception:
        pass
    finally:
        try:
            pipe.close()
        except Exception:
            pass


class _SequentialVideoDecoder:
    """
    Streams BGR24 frames sequentially from FFmpeg stdout pipe in O(1) RAM,
    allowing monotonic forward advancement to any timestamp.
    """

    def __init__(self, video_path: Path, width: int, height: int, fps: float):
        self.video_path = video_path
        self.width = width
        self.height = height
        self.fps = fps
        self.frame_bytes = width * height * 3
        self.current_idx = -1
        self.current_frame: Optional[np.ndarray] = None
        self._eof = False

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-i", str(video_path),
            "-an",
            "-vf", f"setpts=PTS-STARTPTS,fps={fps},scale={width}:{height}:flags=lanczos,setsar=1",
            "-pix_fmt", "bgr24",
            "-f", "rawvideo",
            "pipe:1",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def get_frame_at_time(self, timestamp_sec: float) -> np.ndarray:
        target_idx = max(0, int(round(timestamp_sec * self.fps)))
        while self.current_idx < target_idx and not self._eof:
            assert self.proc.stdout is not None
            raw = self.proc.stdout.read(self.frame_bytes)
            if len(raw) < self.frame_bytes:
                self._eof = True
                break
            self.current_frame = np.frombuffer(raw, dtype=np.uint8).reshape(
                (self.height, self.width, 3)
            ).copy()
            self.current_idx += 1

        if self.current_frame is not None:
            return self.current_frame
        return np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
        except Exception:
            pass
        try:
            if self.proc.stdout:
                self.proc.stdout.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                self.proc.kill()
                self.proc.wait(timeout=2)
            except Exception:
                pass
        except Exception:
            pass


class ComparisonVideoRenderer:
    """
    Renders synchronized, evidence-based MP4 comparison videos with FFmpeg, OpenCV, and Pillow.
    """

    def __init__(self, validator_preprocessor: Optional[VideoPreprocessor] = None):
        self.preprocessor = validator_preprocessor or VideoPreprocessor(max_duration_sec=60.0)
        self._font_sm = ImageFont.load_default()

    @staticmethod
    def cleanup_expired_outputs(
        output_dir: str | Path,
        max_age_hours: float = 24.0,
        max_files: int = 50,
    ) -> int:
        """
        Enforces output retention & cleanup policy by deleting expired or excess MP4 files.
        Returns number of deleted files.
        """
        out_dir = Path(output_dir)
        if not out_dir.exists():
            return 0

        now = time.time()
        max_age_sec = max_age_hours * 3600.0
        mp4_files = sorted(out_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        removed = 0

        for idx, fpath in enumerate(mp4_files):
            age = now - fpath.stat().st_mtime
            if age > max_age_sec or idx >= max_files:
                try:
                    fpath.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed

    @staticmethod
    def _check_cancelled(
        cancel_event: Optional[threading.Event],
        cancel_check: Optional[Callable[[], bool]],
    ) -> None:
        if (cancel_event is not None and cancel_event.is_set()) or (
            cancel_check is not None and cancel_check()
        ):
            raise RenderingCancelledError("Comparison video rendering was cancelled.")

    @staticmethod
    def _draw_skeleton_and_joints(
        bgr_frame: np.ndarray,
        lms_2d: np.ndarray,
        src_w: int,
        src_h: int,
        valid: bool,
        joint_angles: Optional[np.ndarray] = None,
        assessments: Optional[Dict[str, Any]] = None,
        is_reference: bool = False,
        show_angles: bool = True,
    ) -> np.ndarray:
        """Uses OpenCV to draw skeletal connections, 5-level color-coded joints, and angle tags."""
        canvas = bgr_frame.copy()
        h, w = canvas.shape[:2]
        if not valid or lms_2d is None or len(lms_2d) < 29:
            return canvas

        sx = w / float(max(1, src_w))
        sy = h / float(max(1, src_h))

        def to_px(idx: int) -> Tuple[int, int]:
            return (int(round(lms_2d[idx][0] * sx)), int(round(lms_2d[idx][1] * sy)))

        # Map landmark index -> worst 4-color tier & BGR for strict 4-color bone coding
        tier_rank = {"green": 0, "yellow": 1, "orange": 2, "red": 3}
        lm_tier: Dict[int, Tuple[str, Tuple[int, int, int]]] = {}
        for j_name in CANONICAL_JOINT_ANGLES:
            lm_i = JOINT_LANDMARK_INDEX[j_name]
            if is_reference:
                lm_tier[lm_i] = ("green", (94, 197, 34))
            elif assessments and j_name in assessments:
                t_name, _hex, t_bgr = classify_checkpoint_4(assessments[j_name].effective_deviation_deg)
                lm_tier[lm_i] = (t_name, t_bgr)
            else:
                lm_tier[lm_i] = ("green", (94, 197, 34))

        for p1, p2 in SKELETON_CONNECTIONS:
            pt1, pt2 = to_px(p1), to_px(p2)
            if 0 <= pt1[0] < w and 0 <= pt1[1] < h and 0 <= pt2[0] < w and 0 <= pt2[1] < h:
                if pt1 != (0, 0) and pt2 != (0, 0):
                    if is_reference:
                        seg_bgr = (94, 197, 34)
                    else:
                        t1 = lm_tier.get(p1, ("green", (94, 197, 34)))
                        t2 = lm_tier.get(p2, ("green", (94, 197, 34)))
                        seg_bgr = t1[1] if tier_rank[t1[0]] >= tier_rank[t2[0]] else t2[1]
                    cv2.line(canvas, pt1, pt2, seg_bgr, 3, cv2.LINE_AA)

        placed_boxes: List[Tuple[int, int, int, int]] = []
        for j_idx, j_name in enumerate(CANONICAL_JOINT_ANGLES):
            lm_idx = JOINT_LANDMARK_INDEX[j_name]
            pt = to_px(lm_idx)
            if not (0 <= pt[0] < w and 0 <= pt[1] < h) or pt == (0, 0):
                continue

            if is_reference:
                color_bgr = (94, 197, 34)  # Green for reference
                label = ""
            elif assessments and j_name in assessments:
                a = assessments[j_name]
                # Use standardized 4-color checkpoint tier (Green <8°, Yellow 8-15°, Orange 15-25°, Red >25°)
                tier, _, color_bgr = classify_checkpoint_4(a.effective_deviation_deg)
                label = f"{tier.upper()[:3]}"
            else:
                color_bgr = (94, 197, 34)
                label = ""

            cv2.circle(canvas, pt, 8, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(canvas, pt, 6, color_bgr, -1, cv2.LINE_AA)

            if show_angles and joint_angles is not None and j_idx < len(joint_angles):
                ang = float(joint_angles[j_idx])
                tag = f"{ang:.0f}°" + (f" {label}" if label else "")
                box_w = len(tag) * 6 + 6
                box_h = 14
                tx = max(4, min(w - box_w - 4, pt[0] + 10))
                ty = max(16, min(h - 6, pt[1] - 4))
                # Nudge vertically to avoid overlapping previously placed joint labels
                for _ in range(8):
                    cand = (tx - 2, ty - 11, tx - 2 + box_w, ty + 3)
                    overlaps = any(
                        not (cand[2] < b[0] or cand[0] > b[2] or cand[3] < b[1] or cand[1] > b[3])
                        for b in placed_boxes
                    )
                    if not overlaps:
                        break
                    ty = ty + 16 if ty + 18 < h - 4 else max(16, ty - 16)
                placed_boxes.append((tx - 2, ty - 11, tx - 2 + box_w, ty + 3))
                cv2.rectangle(canvas, (tx - 2, ty - 11), (tx - 2 + box_w, ty + 3), (15, 18, 28), -1)
                cv2.putText(canvas, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34, color_bgr, 1, cv2.LINE_AA)

        return canvas

    @staticmethod
    def _blend_overlap_panel(
        ref_frame_bgr: np.ndarray,
        stu_frame_bgr: np.ndarray,
        alpha: float = 0.42,
    ) -> np.ndarray:
        """Alpha-blends choreographer silhouette softly over the student frame for Overlap mode."""
        a = float(np.clip(alpha, 0.2, 0.8))
        ref_resized = (
            cv2.resize(ref_frame_bgr, (stu_frame_bgr.shape[1], stu_frame_bgr.shape[0]))
            if ref_frame_bgr.shape[:2] != stu_frame_bgr.shape[:2]
            else ref_frame_bgr
        )
        # Soft tint on choreographer ghost so separation is obvious even on similar studio walls
        ghost = ref_resized.astype(np.float32)
        ghost[:, :, 1] = np.clip(ghost[:, :, 1] * 1.12, 0, 255)
        ghost[:, :, 2] = np.clip(ghost[:, :, 2] * 0.92, 0, 255)
        blended = cv2.addWeighted(stu_frame_bgr.astype(np.float32), 1.0 - a, ghost, a, 0.0)
        return np.clip(blended, 0, 255).astype(np.uint8)

    @staticmethod
    def build_correction_morph_frames(
        original_bgr: np.ndarray,
        corrected_bgr: np.ndarray,
        target_size: Tuple[int, int],
        timestamp_s: float,
        joint_name: str,
        original_angle_deg: float,
        target_angle_deg: float,
        verified_angle_deg: float,
        brief: str,
        num_frames: int = 18,
    ) -> List[np.ndarray]:
        """
        Generates a smooth crossfade Correction Freeze-and-Morph sequence transitioning
        from Your Frame (Red/Orange) -> Verified Qwen Corrected Frame (Green) with the
        exact timestamp, angle delta, and concise coaching brief burned into the frame.
        """
        out_w, out_h = target_size
        orig_r = cv2.resize(original_bgr, (out_w, out_h))
        corr_r = cv2.resize(corrected_bgr, (out_w, out_h))
        mins = int(timestamp_s // 60)
        secs = timestamp_s % 60
        ts_str = f"{mins:02d}:{secs:04.1f}"
        human_j = joint_name.replace("_", " ").upper()

        frames: List[np.ndarray] = []
        n = max(4, int(num_frames))
        for i in range(n):
            # Smooth ease-in-out crossfade: hold orig slightly, morph, hold corrected
            t = i / max(1, n - 1)
            alpha = float(np.clip((t - 0.15) / 0.55, 0.0, 1.0))
            alpha = alpha * alpha * (3.0 - 2.0 * alpha)
            blended = cv2.addWeighted(orig_r, 1.0 - alpha, corr_r, alpha, 0.0)

            # Dark top & bottom callout bars
            cv2.rectangle(blended, (0, 0), (out_w, 42), (14, 16, 19), -1)
            badge_col = (68, 68, 239) if alpha < 0.5 else (94, 197, 34)
            phase_lbl = "BEFORE: YOUR TAKE" if alpha < 0.5 else "AFTER: VERIFIED QWEN FIX"
            cv2.putText(
                blended,
                f"{phase_lbl}  |  {ts_str}  |  {human_j}",
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                badge_col,
                1,
                cv2.LINE_AA,
            )

            cv2.rectangle(blended, (0, out_h - 48), (out_w, out_h), (14, 16, 19), -1)
            angle_txt = (
                f"{original_angle_deg:.0f}deg -> {verified_angle_deg:.0f}deg "
                f"(target {target_angle_deg:.0f}deg)"
            )
            cv2.putText(
                blended,
                angle_txt,
                (12, out_h - 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (247, 246, 243),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                blended,
                (brief or "")[:88],
                (12, out_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (180, 190, 200),
                1,
                cv2.LINE_AA,
            )
            frames.append(blended)
        return frames

    def _compose_hud_frame(
        self,
        ref_panel: np.ndarray,
        stu_panel: np.ndarray,
        config: RenderConfig,
        comparison_report: ComparisonReport,
        active_corrections: List[FeedbackCorrectionItem],
        ref_t: float,
        stu_t: float,
        progress_ratio: float,
    ) -> np.ndarray:
        """
        Composes either Side-by-Side dual panels or single Overlap panel with Pillow
        top/bottom HUD banners, beat counter, 4-color checkpoint legend, timeline, and active cues.
        """
        pw, ph = config.panel_width, config.panel_height
        is_overlap = config.profile == RenderProfile.OVERLAP
        total_w = pw if is_overlap else pw * 2

        top_h = 56
        if config.profile == RenderProfile.DETAILED_ANALYSIS:
            bot_h = 112
        elif config.profile in (RenderProfile.OVERLAY, RenderProfile.OVERLAP):
            bot_h = 58
        else:
            bot_h = 48

        total_h = top_h + ph + bot_h
        if total_h % 2 != 0:
            total_h += 1

        composite = Image.new("RGB", (total_w, total_h), (14, 16, 19))
        draw = ImageDraw.Draw(composite)

        # Top Summary Banner
        draw.rectangle([0, 0, total_w, top_h], fill=(20, 22, 26))
        draw.line([0, top_h - 1, total_w, top_h - 1], fill=(184, 80, 56), width=2)

        perf = comparison_report.overall_performance
        total_beats = max(1, int(config.total_beats or 32))
        cur_beat = int(np.clip(progress_ratio, 0.0, 0.9999) * total_beats) + 1
        title_tag = (config.song_name or perf.genre_applied).strip()

        if is_overlap:
            header_txt = (
                f"{title_tag}  |  OVERLAP ({int(config.overlap_alpha * 100)}% Ghost)  |  "
                f"Beat {cur_beat}/{total_beats}  |  Acc {perf.movement_accuracy_score:.0f}%"
            )
            draw.text((12, 10), header_txt, fill=(247, 246, 243), font=self._font_sm)
        else:
            header_left = (
                f"CHOREOGRAPHER ({ref_t:05.2f}s)  |  {title_tag}  |  Beat {cur_beat}/{total_beats}"
            )
            header_right = (
                f"YOUR TAKE ({stu_t:05.2f}s)  |  Accuracy: {perf.movement_accuracy_score:.1f}%  |  "
                f"Tempo: {perf.tempo_ratio:.2f}x"
            )
            draw.text((14, 10), header_left, fill=(247, 246, 243), font=self._font_sm)
            draw.text((pw + 14, 10), header_right, fill=(130, 235, 180), font=self._font_sm)

        # Sub-header: strict 4-color checkpoint legend
        if config.profile in (RenderProfile.OVERLAY, RenderProfile.OVERLAP, RenderProfile.DETAILED_ANALYSIS):
            lx = 12
            step_x = 108 if is_overlap else 130
            for label, _thresh, hex_col, _bgr, range_txt in CHECKPOINT_4_META:
                draw.ellipse([lx, 33, lx + 9, 42], fill=hex_col)
                draw.text((lx + 13, 32), f"{label} {range_txt}", fill=(215, 220, 230), font=self._font_sm)
                lx += step_x

        # Paste OpenCV BGR panels converted to RGB
        if is_overlap:
            ov_rgb = Image.fromarray(cv2.cvtColor(stu_panel, cv2.COLOR_BGR2RGB))
            composite.paste(ov_rgb, (0, top_h))
        else:
            ref_rgb = Image.fromarray(cv2.cvtColor(ref_panel, cv2.COLOR_BGR2RGB))
            stu_rgb = Image.fromarray(cv2.cvtColor(stu_panel, cv2.COLOR_BGR2RGB))
            composite.paste(ref_rgb, (0, top_h))
            composite.paste(stu_rgb, (pw, top_h))
            draw.line([pw, top_h, pw, top_h + ph], fill=(184, 80, 56), width=2)

        # Bottom HUD: Movement Timeline + Timestamped Corrections
        bot_y = top_h + ph
        draw.rectangle([0, bot_y, total_w, total_h], fill=(16, 20, 30))
        draw.line([0, bot_y, total_w, bot_y], fill=(60, 75, 100), width=1)

        # Movement Timeline Bar
        tl_x0, tl_x1 = 14, total_w - 14
        tl_y0, tl_y1 = bot_y + 10, bot_y + 24
        draw.rectangle([tl_x0, tl_y0, tl_x1, tl_y1], fill=(35, 42, 58), outline=(90, 105, 130))

        ref_dur = max(perf.reference_duration_sec, 0.1)
        tl_w = tl_x1 - tl_x0
        for seg in comparison_report.movement_specific_scores:
            sx0 = tl_x0 + int((seg.ref_start_time_sec / ref_dur) * tl_w)
            sx1 = tl_x0 + int((seg.ref_end_time_sec / ref_dur) * tl_w)
            sx1 = max(sx0 + 2, min(tl_x1, sx1))
            if seg.valid_pair_ratio <= 0:
                seg_col = (120, 125, 135)
            elif seg.segment_similarity_score >= 85.0:
                seg_col = (16, 185, 129)
            elif seg.segment_similarity_score >= 70.0:
                seg_col = (245, 158, 11)
            else:
                seg_col = (239, 68, 68)
            draw.rectangle([sx0, tl_y0 + 1, sx1, tl_y1 - 1], fill=seg_col)

        # Playhead marker
        px = tl_x0 + int(np.clip(progress_ratio, 0.0, 1.0) * tl_w)
        draw.line([px, tl_y0 - 3, px, tl_y1 + 3], fill=(255, 255, 255), width=2)

        if config.profile == RenderProfile.DETAILED_ANALYSIS:
            draw.text((14, bot_y + 32), "ACTIVE TIMESTAMPED CORRECTIONS:", fill=(245, 208, 100), font=self._font_sm)
            if active_corrections:
                cy = bot_y + 50
                for corr in active_corrections[:2]:
                    safe_cue = (
                        str(corr.suggested_correction or "")
                        .replace("→", "->")
                        .replace("—", "-")
                        .replace("–", "-")
                        .replace("Δ", "d")
                    )
                    txt = (
                        f"[{corr.severity}] {corr.joint_name.upper()} ({corr.student_angle:.0f}° -> {corr.reference_angle:.0f}°): "
                        f"{safe_cue}"
                    )
                    draw.text((14, cy), txt[:135], fill=corr.color_hex, font=self._font_sm)
                    cy += 18
            else:
                draw.text(
                    (14, bot_y + 50),
                    "All tracked joints within acceptable tolerance at this timestamp.",
                    fill=(16, 185, 129),
                    font=self._font_sm,
                )

        return cv2.cvtColor(np.array(composite), cv2.COLOR_RGB2BGR)

    @staticmethod
    def _build_synchronized_schedule(
        warp_path: List[Tuple[int, int]],
        ref_ts: np.ndarray,
        stu_ts: np.ndarray,
        max_frames: int,
    ) -> List[Tuple[int, int, float, float]]:
        """
        Subsamples monotonic warp_path deterministically to respect max_rendered_frames.
        Returns list of (r_idx, s_idx, r_time, s_time).
        """
        if not warp_path:
            return []
        step = max(1, len(warp_path) // max(1, max_frames))
        schedule: List[Tuple[int, int, float, float]] = []
        for idx in range(0, len(warp_path), step):
            r_idx, s_idx = warp_path[idx]
            r_idx = min(r_idx, len(ref_ts) - 1)
            s_idx = min(s_idx, len(stu_ts) - 1)
            schedule.append((r_idx, s_idx, float(ref_ts[r_idx]), float(stu_ts[s_idx])))
        return schedule[:max_frames]

    def render(
        self,
        instructor_video_path: str | Path,
        student_video_path: str | Path,
        output_path: str | Path,
        warp_path: List[Tuple[int, int]],
        ref_arrays: Dict[str, np.ndarray],
        stu_landmarks_2d: np.ndarray,
        stu_timestamps_sec: np.ndarray,
        stu_joint_angles: np.ndarray,
        stu_valid_mask: np.ndarray,
        stu_landmark_confidence: np.ndarray,
        stu_scaled_size: Tuple[int, int],
        ref_scaled_size: Tuple[int, int],
        comparison_report: ComparisonReport,
        feedback_report: DanceFeedbackReport,
        config: Optional[RenderConfig] = None,
        cancel_event: Optional[threading.Event] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        verified_keyframes: Optional[List[Dict[str, Any]]] = None,
    ) -> RenderResult:
        """
        Renders the synchronized MP4 comparison video into isolated temporary storage,
        validates the MP4, and atomically publishes it to `output_path`.
        """
        t0 = time.perf_counter()
        cfg = config or RenderConfig()
        inst_path = Path(instructor_video_path)
        stu_path = Path(student_video_path)
        final_out = Path(output_path)

        schedule = self._build_synchronized_schedule(
            warp_path,
            ref_arrays["timestamps_sec"],
            stu_timestamps_sec,
            cfg.max_rendered_frames,
        )
        if not schedule:
            raise VideoRenderingError("Empty temporal alignment schedule; cannot render comparison video.")

        pw, ph = cfg.panel_width, cfg.panel_height
        is_overlap = cfg.profile == RenderProfile.OVERLAP
        total_w = pw if is_overlap else pw * 2
        top_h = 56
        bot_h = (
            112
            if cfg.profile == RenderProfile.DETAILED_ANALYSIS
            else (58 if cfg.profile in (RenderProfile.OVERLAY, RenderProfile.OVERLAP) else 48)
        )
        total_h = top_h + ph + bot_h
        if total_h % 2 != 0:
            total_h += 1

        ref_lms_2d = ref_arrays["landmarks_2d"]
        ref_angles = ref_arrays["joint_angles"]
        ref_valid = ref_arrays["valid_frame_mask"]
        ref_conf = ref_arrays["landmark_confidence"]

        sev_classifier = SeverityClassifier(genre=comparison_report.overall_performance.genre_applied)
        show_skeleton = cfg.profile in (
            RenderProfile.OVERLAY,
            RenderProfile.OVERLAP,
            RenderProfile.DETAILED_ANALYSIS,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_video_only = Path(tmpdir) / "composed_no_audio.mp4"
            tmp_final = Path(tmpdir) / "composed_final.mp4"

            inst_dec = _SequentialVideoDecoder(inst_path, pw, ph, cfg.output_fps)
            stu_dec = _SequentialVideoDecoder(stu_path, pw, ph, cfg.output_fps)

            enc_cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel", "error",
                "-f", "rawvideo",
                "-pix_fmt", "bgr24",
                "-s", f"{total_w}x{total_h}",
                "-r", str(cfg.output_fps),
                "-i", "pipe:0",
                "-c:v", "libx264",
                "-preset", cfg.ffmpeg_preset,
                "-crf", str(cfg.crf),
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(tmp_video_only),
            ]
            enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            enc_stderr_lines: deque[str] = deque(maxlen=100)
            enc_stderr_thread = threading.Thread(
                target=_drain_stderr_bounded,
                args=(enc_proc.stderr, enc_stderr_lines),
                daemon=True,
            )
            enc_stderr_thread.start()

            rendered_count = 0
            try:
                assert enc_proc.stdin is not None
                total_sched = len(schedule)
                prev_stu_t = 0.0

                # Render in bounded chunks
                for chunk_start in range(0, total_sched, cfg.chunk_size):
                    self._check_cancelled(cancel_event, cancel_check)
                    chunk = schedule[chunk_start : chunk_start + cfg.chunk_size]

                    for idx_in_sched, (r_idx, s_idx, r_t, s_t) in enumerate(chunk):
                        self._check_cancelled(cancel_event, cancel_check)

                        raw_ref = inst_dec.get_frame_at_time(r_t)
                        raw_stu = stu_dec.get_frame_at_time(s_t)

                        dt = max(0.0, s_t - prev_stu_t)
                        prev_stu_t = s_t

                        if show_skeleton:
                            # Classify student joints with 5-level hysteresis classifier
                            assessments: Dict[str, Any] = {}
                            if bool(stu_valid_mask[s_idx]) and bool(ref_valid[r_idx]):
                                for j_i, j_n in enumerate(CANONICAL_JOINT_ANGLES):
                                    diff = abs(float(stu_joint_angles[s_idx, j_i]) - float(ref_angles[r_idx, j_i]))
                                    lm_i = JOINT_LANDMARK_INDEX[j_n]
                                    j_conf = float(min(stu_landmark_confidence[s_idx, lm_i], ref_conf[r_idx, lm_i]))
                                    assessments[j_n] = sev_classifier.classify_joint(
                                        joint_name=j_n,
                                        angular_deviation_deg=diff,
                                        detection_confidence=j_conf,
                                        dt_sec=dt,
                                    )

                            if is_overlap:
                                blended = self._blend_overlap_panel(
                                    raw_ref, raw_stu, alpha=cfg.overlap_alpha
                                )
                                ref_panel = raw_ref
                                stu_panel = self._draw_skeleton_and_joints(
                                    blended,
                                    stu_landmarks_2d[s_idx],
                                    stu_scaled_size[0],
                                    stu_scaled_size[1],
                                    bool(stu_valid_mask[s_idx]),
                                    joint_angles=stu_joint_angles[s_idx],
                                    assessments=assessments,
                                    is_reference=False,
                                    show_angles=True,
                                )
                            else:
                                ref_panel = self._draw_skeleton_and_joints(
                                    raw_ref,
                                    ref_lms_2d[r_idx],
                                    ref_scaled_size[0],
                                    ref_scaled_size[1],
                                    bool(ref_valid[r_idx]),
                                    joint_angles=ref_angles[r_idx],
                                    is_reference=True,
                                    show_angles=True,
                                )
                                stu_panel = self._draw_skeleton_and_joints(
                                    raw_stu,
                                    stu_landmarks_2d[s_idx],
                                    stu_scaled_size[0],
                                    stu_scaled_size[1],
                                    bool(stu_valid_mask[s_idx]),
                                    joint_angles=stu_joint_angles[s_idx],
                                    assessments=assessments,
                                    is_reference=False,
                                    show_angles=True,
                                )
                        else:
                            ref_panel = raw_ref
                            stu_panel = raw_stu

                        # Active timestamped corrections near current student timestamp
                        active_corrs = [
                            c for c in feedback_report.immediate_corrections
                            if abs(c.timestamp - s_t) <= 0.9
                        ]

                        global_idx = chunk_start + idx_in_sched
                        composed = self._compose_hud_frame(
                            ref_panel=ref_panel,
                            stu_panel=stu_panel,
                            config=cfg,
                            comparison_report=comparison_report,
                            active_corrections=active_corrs,
                            ref_t=r_t,
                            stu_t=s_t,
                            progress_ratio=global_idx / max(1, total_sched - 1),
                        )
                        enc_proc.stdin.write(composed.tobytes())
                        rendered_count += 1

                        # Stitch verified Correction Freeze-and-Morph callout at matching Red/Orange beat
                        if verified_keyframes:
                            for kf in verified_keyframes:
                                kf_t = float(kf.get("timestamp", -999.0))
                                if not kf.get("_stitched") and abs(kf_t - s_t) <= (0.6 / max(1.0, cfg.output_fps) + 0.08):
                                    kf["_stitched"] = True
                                    orig_kf = kf.get("original_bgr")
                                    corr_kf = kf.get("corrected_bgr")
                                    if orig_kf is not None and corr_kf is not None:
                                        morph_frames = self.build_correction_morph_frames(
                                            original_bgr=orig_kf,
                                            corrected_bgr=corr_kf,
                                            target_size=(total_w, total_h),
                                            timestamp_s=kf_t,
                                            joint_name=str(kf.get("joint_name", "joint")),
                                            original_angle_deg=float(kf.get("student_angle", 0.0)),
                                            target_angle_deg=float(kf.get("target_angle", 0.0)),
                                            verified_angle_deg=float(kf.get("verified_angle_deg", 0.0)),
                                            brief=str(kf.get("brief", "")),
                                            num_frames=max(8, int(round(cfg.output_fps * 1.4))),
                                        )
                                        for mf in morph_frames:
                                            enc_proc.stdin.write(mf.tobytes())
                                            rendered_count += 1

                enc_proc.stdin.close()
                try:
                    ret = enc_proc.wait(timeout=30)
                except subprocess.TimeoutExpired as exc:
                    enc_proc.kill()
                    enc_proc.wait(timeout=5)
                    enc_stderr_thread.join(timeout=2.0)
                    raise VideoRenderingError("FFmpeg video encoding timed out.") from exc
                enc_stderr_thread.join(timeout=2.0)
                stderr_enc = "\n".join(enc_stderr_lines)
                if ret != 0 or not tmp_video_only.exists():
                    raise VideoRenderingError(f"FFmpeg video encoding failed: {stderr_enc.strip()}")

            except Exception:
                try:
                    if enc_proc.stdin:
                        enc_proc.stdin.close()
                except Exception:
                    pass
                if enc_proc.poll() is None:
                    try:
                        enc_proc.terminate()
                        enc_proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        enc_proc.kill()
                        enc_proc.wait(timeout=2)
                    except Exception:
                        pass
                enc_stderr_thread.join(timeout=1.0)
                raise
            finally:
                inst_dec.close()
                stu_dec.close()

            # Audio muxing synchronized to the DTW-warped video clock (fixes P1-18 AV desync)
            audio_used = "none"
            audio_src_path: Optional[Path] = None
            audio_src_dur: float = 0.0
            stu_has_audio = comparison_report.rhythm_alignment.student_has_audio
            ref_has_audio = comparison_report.rhythm_alignment.reference_has_audio

            if cfg.audio_mode == AudioMode.STUDENT and stu_has_audio:
                audio_src_path = stu_path
                audio_src_dur = float(comparison_report.overall_performance.student_duration_sec or 0.0)
                audio_used = "student"
            elif cfg.audio_mode == AudioMode.INSTRUCTOR and ref_has_audio:
                audio_src_path = inst_path
                audio_src_dur = float(comparison_report.overall_performance.reference_duration_sec or 0.0)
                audio_used = "instructor"
            elif cfg.audio_mode == AudioMode.AUTO:
                # Prefer reference instructor track as the master clock when available
                if ref_has_audio:
                    audio_src_path = inst_path
                    audio_src_dur = float(comparison_report.overall_performance.reference_duration_sec or 0.0)
                    audio_used = "instructor"
                elif stu_has_audio:
                    audio_src_path = stu_path
                    audio_src_dur = float(comparison_report.overall_performance.student_duration_sec or 0.0)
                    audio_used = "student"

            rendered_dur = rendered_count / max(1.0, float(cfg.output_fps))
            applied_tempo = 1.0
            if audio_src_path is not None:
                mux_cmd = [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(tmp_video_only),
                    "-i", str(audio_src_path),
                    "-map", "0:v:0",
                    "-map", "1:a:0?",
                    "-c:v", "copy",
                ]
                if audio_src_dur > 0.25 and rendered_dur > 0.25:
                    raw_ratio = audio_src_dur / rendered_dur
                    if abs(raw_ratio - 1.0) > 0.03:
                        applied_tempo = max(0.25, min(4.0, raw_ratio))
                        mux_cmd.extend(["-filter:a", _build_atempo_filter_chain(applied_tempo)])
                mux_cmd.extend([
                    "-c:a", "aac",
                    "-shortest",
                    str(tmp_final),
                ])
                mux_proc = subprocess.run(mux_cmd, capture_output=True, text=True, timeout=30)
                if mux_proc.returncode != 0 or not tmp_final.exists():
                    logger.warning("audio_mux_failed_falling_back_silent", extra={"err": mux_proc.stderr.strip()})
                    shutil.copy2(tmp_video_only, tmp_final)
                    audio_used = "none"
                    applied_tempo = 1.0
            else:
                shutil.copy2(tmp_video_only, tmp_final)

            # Map raw student correction timestamps -> exact DTW-aligned video playback timestamps (fixes P1-17)
            aligned_events: List[AlignedCorrectionTimestamp] = []
            for item in feedback_report.immediate_corrections:
                aligned_t = _map_student_time_to_video_time(item.timestamp, schedule, cfg.output_fps)
                item.aligned_video_timestamp_s = aligned_t
                aligned_events.append(
                    AlignedCorrectionTimestamp(
                        student_timestamp_s=float(item.timestamp),
                        aligned_video_timestamp_s=aligned_t,
                        reference_timestamp_s=float(item.reference_timestamp),
                        joint_name=item.joint_name,
                    )
                )

            # Validate final MP4 before publishing
            try:
                probe_meta = self.preprocessor.probe_and_validate(tmp_final)
            except VideoValidationError as exc:
                raise VideoRenderingError(f"Final MP4 validation failed: {exc}") from exc

            final_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(tmp_final), str(final_out))

        elapsed = round(time.perf_counter() - t0, 3)
        logger.info(
            "comparison_video_rendered",
            extra={
                "output_path": str(final_out),
                "profile": cfg.profile.value,
                "frames": rendered_count,
                "audio": audio_used,
                "elapsed_sec": elapsed,
            },
        )

        return RenderResult(
            output_path=str(final_out),
            profile=cfg.profile,
            render_mode=cfg.render_mode,
            audio_source_used=audio_used,
            rendered_frames=rendered_count,
            duration_sec=probe_meta.duration_sec,
            width=probe_meta.display_width,
            height=probe_meta.display_height,
            file_size_bytes=final_out.stat().st_size,
            execution_time_sec=elapsed,
            audio_tempo_ratio=round(applied_tempo, 4),
            aligned_events=aligned_events,
        )
