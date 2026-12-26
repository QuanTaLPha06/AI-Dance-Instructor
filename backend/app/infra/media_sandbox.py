"""
Secure Video Upload Handling & FFmpeg Worker Sandboxing.

Enforces:
- Streaming upload writes with hard byte-size cutoff (never loads entire video in RAM).
- Magic-byte signature & FFprobe codec/duration/dimension verification.
- Sandboxed FFmpeg execution (no shell=True, network protocols disabled via
  -protocol_whitelist file,pipe, thread caps, and hard execution timeouts).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import List, Optional

from fastapi import HTTPException, UploadFile, status

from app.core.config import get_settings
from app.pipeline.video_preprocessor import VideoPreprocessor, VideoProbeMetadata, VideoValidationError

# Interim Pillow decompression-bomb guard (CVE-2026-137940 mitigation until patched wheel lands)
try:
    from PIL import Image as _PILImage

    _PILImage.MAX_IMAGE_PIXELS = 25_000_000  # ~5000x5000 max decoded image
except ImportError:  # pragma: no cover
    pass


_IMAGE_MAGIC_SIGNATURES = (
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
)

MAX_IMAGE_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


def validate_image_magic_bytes(data: bytes) -> str:
    """Validates raw image upload bytes against known image magic headers."""
    if not data:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded image is empty.")
    for sig, mime in _IMAGE_MAGIC_SIGNATURES:
        if data.startswith(sig):
            return mime
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Unsupported or invalid image format. Allowed: JPEG, PNG, WEBP, GIF, BMP.",
    )


async def read_upload_bytes_with_limit(
    upload_file: UploadFile,
    max_bytes: int = MAX_IMAGE_UPLOAD_BYTES,
    chunk_size: int = 256 * 1024,
    validate_image: bool = False,
) -> bytes:
    """
    Reads an untrusted UploadFile in bounded chunks, aborting immediately with 413
    if the upload exceeds max_bytes (prevents unbounded RAM DoS).
    """
    buf = bytearray()
    while True:
        chunk = await upload_file.read(chunk_size)
        if not chunk:
            break
        if len(buf) + len(chunk) > max_bytes:
            raise HTTPException(
                status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413),
                detail=f"Uploaded file exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).",
            )
        buf.extend(chunk)
    data = bytes(buf)
    if not data:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
    if validate_image:
        validate_image_magic_bytes(data)
    return data


async def stream_upload_with_limit(
    upload_file: UploadFile,
    dest_path: str | Path,
    max_bytes: Optional[int] = None,
    chunk_size: int = 1024 * 1024,
) -> int:
    """
    Streams an untrusted UploadFile to disk in 1MB chunks while enforcing max_bytes.
    Aborts immediately if size limit is exceeded.
    """
    limit = max_bytes or get_settings().max_upload_bytes
    total = 0
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    with open(dest, "wb") as f_out:
        while True:
            chunk = await upload_file.read(chunk_size)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                f_out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413),
                    detail=f"Uploaded file exceeds maximum allowed size ({limit // (1024 * 1024)} MB).",
                )
            f_out.write(chunk)

    if total == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

    return total


def validate_untrusted_video(video_path: str | Path, max_duration_sec: Optional[float] = None) -> VideoProbeMetadata:
    """Validates file signature, codec, dimensions, and duration on untrusted media."""
    settings = get_settings()
    pre = VideoPreprocessor(max_duration_sec=max_duration_sec or settings.max_video_duration_sec)
    try:
        return pre.probe_and_validate(video_path)
    except VideoValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


def run_sandboxed_ffmpeg(
    args: List[str],
    timeout_sec: Optional[int] = None,
) -> subprocess.CompletedProcess:
    """
    Executes FFmpeg with restricted privileges:
    - Never uses shell=True (prevents command injection).
    - Disables network protocols (-protocol_whitelist file,pipe).
    - Caps threads (-threads N) and disables stdin (-nostdin).
    - Enforces hard execution timeout and lower process priority on Windows.
    """
    settings = get_settings()
    for arg in args:
        if "\x00" in arg:
            raise ValueError("Null byte in FFmpeg argument.")

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-protocol_whitelist", "file,pipe",
        "-threads", str(settings.ffmpeg_threads),
        *args,
    ]

    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)

    return subprocess.run(
        cmd,
        shell=False,
        capture_output=True,
        text=True,
        timeout=timeout_sec or settings.job_timeout_sec,
        creationflags=creationflags,
    )
