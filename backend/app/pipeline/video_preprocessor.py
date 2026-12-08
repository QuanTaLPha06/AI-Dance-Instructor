"""
Video Preprocessor & Validation Service for Reference Dance Ingestion.

Handles:
1. Magic-byte file signature validation (rejects spoofed extensions / corrupt files).
2. FFprobe inspection of codecs, dimensions, rotation, duration (<= 30s), frame count, and audio presence.
3. Deterministic adaptive frame sampling plan.
4. Streaming FFmpeg frame decoding (normalized rotation, SAR, timestamps, pixel format, scaled even dimensions)
   with O(1) per-frame memory and zero intermediate frame files on disk.
5. Separate audio extraction for musical beat analysis, gracefully handling silent/no-audio videos.
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any, Generator, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

logger = logging.getLogger("aidance.video_preprocessor")


class VideoValidationError(ValueError):
    """Raised when an uploaded video fails signature, codec, dimension, or duration checks."""


class VideoProbeMetadata(BaseModel):
    file_path: str
    file_size_bytes: int
    container_format: str
    video_codec: str
    width: int
    height: int
    rotation_deg: int = 0
    display_width: int
    display_height: int
    duration_sec: float
    native_fps: float
    frame_count: int
    pix_fmt: str = "unknown"
    has_audio: bool = False
    audio_codec: Optional[str] = None
    audio_sample_rate: Optional[int] = None


class SamplingPlan(BaseModel):
    target_fps: float
    expected_sampled_frames: int
    scaled_width: int
    scaled_height: int
    max_duration_sec: float


@dataclass
class SampledFrame:
    sample_index: int
    timestamp_sec: float
    bgr_frame: np.ndarray


class VideoPreprocessor:
    """
    FFmpeg/FFprobe-backed streaming video validator and preprocessor.
    """

    SUPPORTED_VIDEO_CODECS = {
        "h264", "hevc", "h265", "vp8", "vp9", "av1", "mpeg4", "mpeg2video", "msmpeg4v3", "prores"
    }

    def __init__(
        self,
        max_duration_sec: float = 30.0,
        min_duration_sec: float = 0.3,
        min_dimension: int = 64,
        max_scaled_width: int = 640,
        max_sampled_frames: int = 450,
    ):
        self.max_duration_sec = max_duration_sec
        self.min_duration_sec = min_duration_sec
        self.min_dimension = min_dimension
        self.max_scaled_width = max_scaled_width
        self.max_sampled_frames = max_sampled_frames

    @staticmethod
    def validate_file_signature(video_path: str | Path) -> str:
        """
        Inspects magic bytes at the start of the file to verify a real video container.
        Returns detected container name or raises VideoValidationError.
        """
        path = Path(video_path)
        if not path.exists() or not path.is_file():
            raise VideoValidationError(f"Video file does not exist: {path}")

        size = path.stat().st_size
        if size < 16:
            raise VideoValidationError(f"Video file is too small or empty ({size} bytes).")

        with open(path, "rb") as f:
            header = f.read(32)

        # MP4 / MOV / M4V / 3GP (ISO Base Media File Format)
        if len(header) >= 8 and header[4:8] == b"ftyp":
            brand = header[8:12].decode("ascii", errors="ignore").strip()
            return f"isobmff:{brand or 'mp4'}"

        # Matroska / WebM (EBML)
        if header[:4] == b"\x1a\x45\xdf\xa3":
            return "ebml:mkv_webm"

        # AVI (RIFF....AVI )
        if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"AVI ":
            return "riff:avi"

        # FLV
        if header[:3] == b"FLV":
            return "flv"

        # Ogg / OGV
        if header[:4] == b"OggS":
            return "ogg"

        # MPEG-PS
        if header[:4] == b"\x00\x00\x01\xba":
            return "mpeg_ps"

        # MPEG-TS (sync byte 0x47)
        if header[0:1] == b"\x47":
            return "mpeg_ts"

        raise VideoValidationError(
            "Invalid or unsupported video file signature (magic bytes do not match MP4/MOV/WebM/MKV/AVI/FLV/Ogg)."
        )

    @staticmethod
    def _parse_fps(rate_str: str) -> float:
        if not rate_str or rate_str == "0/0":
            return 0.0
        if "/" in rate_str:
            num_s, den_s = rate_str.split("/", 1)
            den = float(den_s)
            return float(num_s) / den if den > 0 else 0.0
        return float(rate_str)

    @staticmethod
    def _extract_rotation(video_stream: dict) -> int:
        # Check stream tags or side_data_list for Display Matrix rotation
        tags = video_stream.get("tags") or {}
        if "rotate" in tags:
            try:
                return int(float(tags["rotate"])) % 360
            except (ValueError, TypeError):
                pass

        for side_data in video_stream.get("side_data_list") or []:
            if "rotation" in side_data:
                try:
                    return int(float(side_data["rotation"])) % 360
                except (ValueError, TypeError):
                    pass
        return 0

    def probe_and_validate(self, video_path: str | Path) -> VideoProbeMetadata:
        """
        Validates file signature and runs ffprobe to inspect codec, dimensions,
        duration, frame count, rotation, and audio stream.
        """
        path = Path(video_path)
        container = self.validate_file_signature(path)
        file_size = path.stat().st_size

        cmd = [
            "ffprobe",
            "-v", "error",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
        except subprocess.CalledProcessError as exc:
            raise VideoValidationError(f"ffprobe failed to inspect video: {exc.stderr.strip()}") from exc
        except FileNotFoundError as exc:
            raise RuntimeError("ffprobe binary not found in PATH.") from exc

        try:
            probe_data = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise VideoValidationError("ffprobe returned invalid JSON metadata.") from exc

        streams = probe_data.get("streams") or []
        fmt = probe_data.get("format") or {}

        video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        if not video_stream:
            raise VideoValidationError("No video stream found in file.")

        audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

        codec = str(video_stream.get("codec_name") or "").lower()
        if not codec or codec not in self.SUPPORTED_VIDEO_CODECS:
            raise VideoValidationError(f"Unsupported or unrecognized video codec: '{codec}'.")

        width = int(video_stream.get("width") or 0)
        height = int(video_stream.get("height") or 0)
        if width < self.min_dimension or height < self.min_dimension:
            raise VideoValidationError(
                f"Video dimensions {width}x{height} are below minimum {self.min_dimension}x{self.min_dimension}."
            )

        rotation_deg = self._extract_rotation(video_stream)
        if rotation_deg in (90, 270):
            display_w, display_h = height, width
        else:
            display_w, display_h = width, height

        # Duration fallback chain: stream.duration -> format.duration
        duration_sec = float(video_stream.get("duration") or fmt.get("duration") or 0.0)
        native_fps = self._parse_fps(str(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "0/1"))
        if native_fps <= 0 or native_fps > 240:
            native_fps = 30.0

        nb_frames_raw = video_stream.get("nb_frames")
        if nb_frames_raw and str(nb_frames_raw).isdigit():
            frame_count = int(nb_frames_raw)
        else:
            frame_count = max(1, int(round(duration_sec * native_fps)))

        if duration_sec <= 0.0 and frame_count > 0:
            duration_sec = frame_count / native_fps

        if duration_sec < self.min_duration_sec:
            raise VideoValidationError(
                f"Video duration {duration_sec:.2f}s is shorter than minimum {self.min_duration_sec:.2f}s."
            )
        if duration_sec > self.max_duration_sec:
            raise VideoValidationError(
                f"Video duration {duration_sec:.2f}s exceeds maximum allowed {self.max_duration_sec:.2f}s."
            )
        if frame_count < 2:
            raise VideoValidationError(f"Insufficient frame count ({frame_count}) for motion analysis.")

        has_audio = audio_stream is not None
        audio_codec = str(audio_stream.get("codec_name")) if audio_stream else None
        audio_sr = int(audio_stream["sample_rate"]) if audio_stream and audio_stream.get("sample_rate") else None

        meta = VideoProbeMetadata(
            file_path=str(path),
            file_size_bytes=file_size,
            container_format=container,
            video_codec=codec,
            width=width,
            height=height,
            rotation_deg=rotation_deg,
            display_width=display_w,
            display_height=display_h,
            duration_sec=round(duration_sec, 4),
            native_fps=round(native_fps, 4),
            frame_count=frame_count,
            pix_fmt=str(video_stream.get("pix_fmt") or "unknown"),
            has_audio=has_audio,
            audio_codec=audio_codec,
            audio_sample_rate=audio_sr,
        )
        logger.info(
            "video_probed",
            extra={
                "codec": meta.video_codec,
                "dims": f"{meta.display_width}x{meta.display_height}",
                "duration_sec": meta.duration_sec,
                "fps": meta.native_fps,
                "has_audio": meta.has_audio,
            },
        )
        return meta

    def compute_sampling_plan(self, meta: VideoProbeMetadata) -> SamplingPlan:
        """
        Deterministically computes adaptive sampling FPS and even scaled dimensions.
        """
        if meta.duration_sec <= 10.0:
            base_fps = 20.0
        elif meta.duration_sec <= 20.0:
            base_fps = 15.0
        else:
            base_fps = 12.0

        target_fps = min(meta.native_fps, base_fps)
        # Enforce total frame budget deterministically
        if target_fps * meta.duration_sec > self.max_sampled_frames:
            target_fps = self.max_sampled_frames / meta.duration_sec

        target_fps = max(2.0, round(target_fps, 3))
        expected_frames = max(1, int(math.floor(meta.duration_sec * target_fps)))

        # Compute even scaled dimensions preserving display aspect ratio
        if meta.display_width > self.max_scaled_width:
            scale_ratio = self.max_scaled_width / float(meta.display_width)
            scaled_w = self.max_scaled_width
            scaled_h = int(round(meta.display_height * scale_ratio))
        else:
            scaled_w = meta.display_width
            scaled_h = meta.display_height

        # Ensure even dimensions for clean codec/pixel alignment
        scaled_w = max(2, scaled_w - (scaled_w % 2))
        scaled_h = max(2, scaled_h - (scaled_h % 2))

        return SamplingPlan(
            target_fps=target_fps,
            expected_sampled_frames=expected_frames,
            scaled_width=scaled_w,
            scaled_height=scaled_h,
            max_duration_sec=self.max_duration_sec,
        )

    def stream_normalized_frames(
        self,
        video_path: str | Path,
        meta: VideoProbeMetadata,
        plan: SamplingPlan,
    ) -> Generator[SampledFrame, None, None]:
        """
        Streams normalized BGR24 frames directly from FFmpeg stdout pipe.
        - Automatically applies display-matrix rotation normalization.
        - Resets PTS timestamps (setpts=PTS-STARTPTS) and forces constant sampled FPS.
        - Normalizes SAR (setsar=1) and scales to (scaled_width, scaled_height).
        - Uses O(1) memory per frame with zero temporary image files on disk.
        """
        vf_chain = (
            f"fps={plan.target_fps},"
            f"scale={plan.scaled_width}:{plan.scaled_height}:flags=lanczos,"
            f"setsar=1,"
            f"setpts=PTS-STARTPTS"
        )

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-i", str(video_path),
            "-an",
            "-vf", vf_chain,
            "-pix_fmt", "bgr24",
            "-f", "rawvideo",
            "pipe:1",
        ]

        frame_bytes = plan.scaled_width * plan.scaled_height * 3
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stderr_lines: deque[str] = deque(maxlen=100)

        def _drain_stderr() -> None:
            if proc.stderr is None:
                return
            try:
                for raw_line in iter(proc.stderr.readline, b""):
                    stderr_lines.append(raw_line.decode("utf-8", errors="ignore").rstrip("\r\n"))
            except Exception:
                pass
            finally:
                try:
                    proc.stderr.close()
                except Exception:
                    pass

        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_thread.start()

        sample_idx = 0
        aborted_early = False
        try:
            assert proc.stdout is not None
            while True:
                raw = proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break

                frame = np.frombuffer(raw, dtype=np.uint8).reshape(
                    (plan.scaled_height, plan.scaled_width, 3)
                ).copy()
                timestamp_sec = round(sample_idx / plan.target_fps, 4)
                yield SampledFrame(
                    sample_index=sample_idx,
                    timestamp_sec=timestamp_sec,
                    bgr_frame=frame,
                )
                sample_idx += 1
        except GeneratorExit:
            aborted_early = True
            raise
        except Exception:
            aborted_early = True
            raise
        finally:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
            try:
                if proc.stdout:
                    proc.stdout.close()
            except Exception:
                pass
            try:
                ret = proc.wait(timeout=5 if aborted_early else 15)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    ret = proc.wait(timeout=2)
                except Exception:
                    ret = -1
            stderr_thread.join(timeout=2.0)
            stderr_out = "\n".join(stderr_lines)
            if not aborted_early and ret != 0 and sample_idx == 0:
                raise VideoValidationError(f"FFmpeg streaming decode failed: {stderr_out.strip()}")

        logger.info("video_stream_completed", extra={"sampled_frames": sample_idx})

    def extract_audio_wav(
        self,
        video_path: str | Path,
        meta: VideoProbeMetadata,
        output_wav_path: str | Path,
    ) -> Optional[str]:
        """
        Extracts mono 22050 Hz PCM WAV audio separately for beat tracking.
        Returns path to WAV file, or None if the video has no audio track.
        """
        if not meta.has_audio:
            logger.info("audio_stream_missing", extra={"video_path": str(video_path)})
            return None

        out_path = str(output_wav_path)
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-i", str(video_path),
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "22050",
            "-ac", "1",
            out_path,
        ]
        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
            if os.path.exists(out_path) and os.path.getsize(out_path) > 44:
                return out_path
            return None
        except subprocess.CalledProcessError as exc:
            logger.warning("audio_extraction_failed", extra={"error": exc.stderr.strip()})
            return None
