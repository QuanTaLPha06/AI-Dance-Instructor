"""
Beat Alignment & Musical Rhythm Scoring Module (Adapted from Nitrya-AI)
Extracts musical beat timestamps using Librosa and kinematic movement peaks from 3D pose velocity,
computing the Beat Alignment Score (BAS) to evaluate how accurately the dancer moves to the musical rhythm.
"""

import logging
from typing import Dict, Any, List, Optional
from pathlib import Path
import numpy as np

logger = logging.getLogger("aidance.beat_tracker")


def extract_musical_beats(audio_or_video_path: str) -> np.ndarray:
    """
    Extracts musical beat timestamps (in seconds) from audio or video using Librosa.
    Returns an empty array cleanly if audio is missing or cannot be decoded.
    """
    res = extract_beats_with_confidence(audio_or_video_path)
    return res["beats"]


def extract_beats_with_confidence(
    audio_or_video_path: Optional[str],
    min_confidence: float = 0.35,
    min_beats: int = 4,
) -> Dict[str, Any]:
    """
    Extracts Librosa beat timestamps AND estimates rhythmic regularity confidence [0..1].
    Flags `needs_song_timestamp: True` when audio is missing, noisy, or beat confidence
    falls below `min_confidence` so the UI prompts for Song Name + Start/End Timestamp.
    """
    if not audio_or_video_path:
        return {
            "beats": np.array([], dtype=np.float64),
            "tempo_bpm": None,
            "confidence": 0.0,
            "needs_song_timestamp": True,
            "reason": "no_audio_track",
        }
    try:
        import librosa

        y, sr = librosa.load(str(audio_or_video_path), sr=22050, mono=True)
        if len(y) == 0 or float(np.max(np.abs(y))) < 1e-4:
            return {
                "beats": np.array([], dtype=np.float64),
                "tempo_bpm": None,
                "confidence": 0.0,
                "needs_song_timestamp": True,
                "reason": "silent_audio",
            }
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        beat_times = np.asarray(librosa.frames_to_time(beat_frames, sr=sr), dtype=np.float64)
        tempo_val = float(np.asarray(tempo).reshape(-1)[0]) if np.size(tempo) > 0 else None

        if len(beat_times) < min_beats:
            return {
                "beats": beat_times,
                "tempo_bpm": tempo_val,
                "confidence": 0.15 if len(beat_times) > 0 else 0.0,
                "needs_song_timestamp": True,
                "reason": "too_few_beats",
            }

        # Confidence from inter-beat interval consistency (lower CV => steadier pulse)
        intervals = np.diff(beat_times)
        mean_ibi = float(np.mean(intervals))
        std_ibi = float(np.std(intervals))
        cv = std_ibi / max(mean_ibi, 1e-4)
        conf = float(np.clip(1.0 - (cv * 1.4), 0.0, 1.0))
        return {
            "beats": beat_times,
            "tempo_bpm": round(tempo_val, 1) if tempo_val is not None else None,
            "confidence": round(conf, 3),
            "needs_song_timestamp": bool(conf < min_confidence),
            "reason": None if conf >= min_confidence else "low_beat_confidence",
        }
    except Exception as e:
        logger.warning("Librosa audio extraction failed for %s: %s", audio_or_video_path, e)
        return {
            "beats": np.array([], dtype=np.float64),
            "tempo_bpm": None,
            "confidence": 0.0,
            "needs_song_timestamp": True,
            "reason": "decode_failed",
        }


def build_synthetic_beat_grid(
    song_start_s: float,
    song_end_s: float,
    default_bpm: float = 112.0,
) -> np.ndarray:
    """Locks a clean fallback beat grid to the user-supplied [start, end] song window."""
    dur = max(1.0, float(song_end_s) - float(song_start_s))
    step = 60.0 / max(40.0, min(220.0, float(default_bpm)))
    return np.arange(0.0, dur, step, dtype=np.float64)


def extract_kinematic_beats(
    pose_sequence: List[Optional[np.ndarray]],
    fps: float = 30.0,
    joint_indices: Optional[List[int]] = None,
    min_interval_seconds: float = 0.20
) -> np.ndarray:
    """
    Extracts movement velocity peak times (kinematic beats) from 3D/2D pose sequences.
    
    Args:
        pose_sequence: List of per-frame pose landmarks (Shape (N, 3) or (N, 2))
        fps: Video frame rate
        joint_indices: Joints to track for velocity peaks (defaults to wrists 15, 16 & ankles 27, 28)
        min_interval_seconds: Minimum distance between detected movement peaks
    """
    if fps <= 0:
        fps = 30.0

    valid_frames = [
        (idx, np.asarray(frame, dtype=float))
        for idx, frame in enumerate(pose_sequence)
        if frame is not None and np.any(frame != 0)
    ]

    if len(valid_frames) < 4:
        return np.asarray([], dtype=float)

    frame_indices = np.asarray([idx for idx, _ in valid_frames])
    
    # Default key joints: Left Wrist (15), Right Wrist (16), Left Ankle (27), Right Ankle (28)
    if not joint_indices:
        joint_indices = [15, 16, 27, 28]

    # Compute aggregate movement velocity across joints
    all_velocities = []
    for j_idx in joint_indices:
        pts = np.asarray([frame[min(j_idx, len(frame) - 1)] for _, frame in valid_frames])
        diff = np.diff(pts, axis=0)
        vel = np.linalg.norm(diff, axis=-1)
        all_velocities.append(vel)

    combined_velocity = np.mean(all_velocities, axis=0)
    if len(combined_velocity) < 3:
        return np.asarray([], dtype=float)

    # Local peak finder
    min_dist_frames = max(1, int(fps * min_interval_seconds))
    peaks = _find_local_velocity_peaks(combined_velocity, min_dist_frames)
    
    peak_frame_indices = frame_indices[1:][peaks]
    return peak_frame_indices / fps


def _find_local_velocity_peaks(values: np.ndarray, min_distance: int) -> np.ndarray:
    """Finds local maximum peaks with non-maximum suppression."""
    candidates = [
        idx for idx in range(1, len(values) - 1)
        if values[idx] > values[idx - 1] and values[idx] >= values[idx + 1]
    ]
    if not candidates:
        return np.asarray([], dtype=int)

    # Sort descending by magnitude
    candidates_sorted = sorted(candidates, key=lambda idx: values[idx], reverse=True)
    selected: List[int] = []
    for idx in candidates_sorted:
        if all(abs(idx - chosen) >= min_distance for chosen in selected):
            selected.append(idx)

    return np.asarray(sorted(selected), dtype=int)


def compute_beat_alignment_score(
    musical_beats: np.ndarray,
    kinematic_beats: np.ndarray,
    tolerance_seconds: float = 0.15
) -> Dict[str, Any]:
    """
    Computes the fraction of musical beats that have a nearby kinematic movement peak
    within tolerance_seconds (Beat Alignment Score - BAS).
    
    Returns:
        Dict with bas_score (0.0 to 1.0), matched_beats_count, total_musical_beats, and rhythm_score_pct.
    """
    musical = np.asarray(musical_beats, dtype=float)
    kinematic = np.asarray(kinematic_beats, dtype=float)

    if len(musical) == 0:
        return {
            "bas_score": 0.85,
            "matched_beats": 0,
            "total_musical_beats": 0,
            "rhythm_score_pct": 85.0,
            "mean_beat_offset_sec": 0.0,
        }

    if len(kinematic) == 0:
        return {
            "bas_score": 0.0,
            "matched_beats": 0,
            "total_musical_beats": len(musical),
            "rhythm_score_pct": 0.0,
            "mean_beat_offset_sec": 0.0,
        }

    matched_count = 0
    min_offsets: List[float] = []
    for m_time in musical:
        min_dist = float(np.min(np.abs(kinematic - m_time)))
        min_offsets.append(min_dist)
        if min_dist <= tolerance_seconds:
            matched_count += 1

    bas = matched_count / len(musical)
    rhythm_pct = round(bas * 100.0, 1)
    mean_offset = round(float(np.mean(min_offsets)), 4) if min_offsets else 0.0

    return {
        "bas_score": round(float(bas), 3),
        "matched_beats": matched_count,
        "total_musical_beats": len(musical),
        "rhythm_score_pct": rhythm_pct,
        "mean_beat_offset_sec": mean_offset,
    }
