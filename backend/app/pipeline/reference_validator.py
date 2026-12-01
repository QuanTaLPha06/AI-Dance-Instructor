"""
Reference Profile Validator & Versioning Engine.

Validates generated Reference Dance Profiles (JSON metadata + compressed .npz binary pose arrays)
for schema version compatibility, checksum integrity, tensor shapes, finite values,
monotonic timestamps, valid frame ratios, and choreography segment consistency.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field

logger = logging.getLogger("aidance.reference_validator")

CURRENT_SCHEMA_VERSION = "2.0.0"
SUPPORTED_SCHEMA_VERSIONS = {"2.0.0"}


class ValidationResult(BaseModel):
    is_valid: bool
    status: str = Field(..., description="'REFERENCE_READY' if valid, 'INVALID' otherwise")
    schema_version: str
    profile_id: Optional[str] = None
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    checked_arrays: Dict[str, List[int]] = Field(default_factory=dict)


class ReferenceValidator:
    """
    Validates reference profile metadata and compressed .npz pose tensors.
    """

    REQUIRED_NPZ_KEYS = {
        "landmarks_3d",
        "landmarks_2d",
        "landmark_confidence",
        "timestamps_sec",
        "valid_frame_mask",
        "joint_angles",
        "biomechanical_features",
        "musical_beats",
        "velocity_peaks_sec",
    }

    def __init__(self, min_valid_frame_ratio: float = 0.50, min_frames: int = 2):
        self.min_valid_frame_ratio = min_valid_frame_ratio
        self.min_frames = min_frames

    @staticmethod
    def compute_sha256(file_path: str | Path) -> str:
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def validate_profile_files(
        self,
        metadata_path: str | Path,
        npz_path: Optional[str | Path] = None,
    ) -> ValidationResult:
        errors: List[str] = []
        warnings: List[str] = []
        checked_arrays: Dict[str, List[int]] = {}

        meta_file = Path(metadata_path)
        if not meta_file.exists():
            return ValidationResult(
                is_valid=False,
                status="INVALID",
                schema_version="unknown",
                errors=[f"Metadata file not found: {meta_file}"],
            )

        try:
            metadata: Dict[str, Any] = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception as exc:
            return ValidationResult(
                is_valid=False,
                status="INVALID",
                schema_version="unknown",
                errors=[f"Corrupt metadata JSON: {exc}"],
            )

        schema_version = str(metadata.get("schema_version") or "unknown")
        profile_id = metadata.get("profile_id")

        if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            errors.append(
                f"Unsupported schema_version '{schema_version}'. Supported: {sorted(SUPPORTED_SCHEMA_VERSIONS)}"
            )

        if metadata.get("status") != "REFERENCE_READY":
            errors.append(f"Profile status must be 'REFERENCE_READY', got '{metadata.get('status')}'.")

        # Resolve binary .npz path
        resolved_npz = Path(npz_path) if npz_path else Path(str(metadata.get("binary_pose_path") or ""))
        if not resolved_npz.is_absolute():
            resolved_npz = meta_file.parent / resolved_npz.name

        if not resolved_npz.exists():
            errors.append(f"Binary pose archive not found: {resolved_npz}")
            return ValidationResult(
                is_valid=False,
                status="INVALID",
                schema_version=schema_version,
                profile_id=profile_id,
                errors=errors,
                warnings=warnings,
            )

        # Verify SHA-256 checksum if recorded
        expected_sha = metadata.get("binary_sha256")
        if expected_sha:
            actual_sha = self.compute_sha256(resolved_npz)
            if actual_sha != expected_sha:
                errors.append(f"Binary checksum mismatch: expected {expected_sha}, got {actual_sha}.")
        else:
            warnings.append("Metadata missing 'binary_sha256' integrity checksum.")

        # Load and validate .npz tensors
        try:
            with np.load(str(resolved_npz), allow_pickle=False) as data:
                missing_keys = self.REQUIRED_NPZ_KEYS - set(data.files)
                if missing_keys:
                    errors.append(f"Missing required binary arrays: {sorted(missing_keys)}")
                else:
                    lms_3d = data["landmarks_3d"]
                    lms_2d = data["landmarks_2d"]
                    conf = data["landmark_confidence"]
                    ts = data["timestamps_sec"]
                    valid_mask = data["valid_frame_mask"]
                    j_angles = data["joint_angles"]
                    bio_feats = data["biomechanical_features"]
                    m_beats = data["musical_beats"]
                    v_peaks = data["velocity_peaks_sec"]

                    for k in self.REQUIRED_NPZ_KEYS:
                        checked_arrays[k] = list(data[k].shape)

                    T = int(lms_3d.shape[0]) if lms_3d.ndim >= 1 else 0
                    if T < self.min_frames:
                        errors.append(f"Insufficient frames in profile: {T} < {self.min_frames}.")

                    # Shape checks
                    if lms_3d.shape != (T, 33, 3):
                        errors.append(f"landmarks_3d shape {lms_3d.shape} != ({T}, 33, 3).")
                    if lms_2d.shape != (T, 33, 2):
                        errors.append(f"landmarks_2d shape {lms_2d.shape} != ({T}, 33, 2).")
                    if conf.shape != (T, 33):
                        errors.append(f"landmark_confidence shape {conf.shape} != ({T}, 33).")
                    if ts.shape != (T,):
                        errors.append(f"timestamps_sec shape {ts.shape} != ({T},).")
                    if valid_mask.shape != (T,):
                        errors.append(f"valid_frame_mask shape {valid_mask.shape} != ({T},).")
                    if bio_feats.shape != (T, 50):
                        errors.append(f"biomechanical_features shape {bio_feats.shape} != ({T}, 50).")
                    if j_angles.ndim != 2 or j_angles.shape[0] != T:
                        errors.append(f"joint_angles shape {j_angles.shape} must have {T} rows.")

                    # Finite value checks
                    for name, arr in [
                        ("landmarks_3d", lms_3d),
                        ("landmarks_2d", lms_2d),
                        ("landmark_confidence", conf),
                        ("timestamps_sec", ts),
                        ("joint_angles", j_angles),
                        ("biomechanical_features", bio_feats),
                        ("musical_beats", m_beats),
                        ("velocity_peaks_sec", v_peaks),
                    ]:
                        if not np.all(np.isfinite(arr)):
                            errors.append(f"Array '{name}' contains NaN or Inf values.")

                    # Monotonic timestamps
                    if T > 1 and np.any(np.diff(ts) < 0):
                        errors.append("timestamps_sec is not monotonically non-decreasing.")

                    # Valid frame ratio
                    if T > 0:
                        valid_ratio = float(np.mean(valid_mask.astype(np.float32)))
                        if valid_ratio < self.min_valid_frame_ratio:
                            errors.append(
                                f"Valid pose frame ratio {valid_ratio:.2%} is below minimum {self.min_valid_frame_ratio:.0%}."
                            )
                        elif valid_ratio < 0.75:
                            warnings.append(
                                f"Moderate occlusion/missed frames detected (valid ratio {valid_ratio:.2%})."
                            )

                    # Segment bounds validation
                    segments = metadata.get("segments") or []
                    for seg in segments:
                        sf = seg.get("start_frame", -1)
                        ef = seg.get("end_frame", -1)
                        if sf < 0 or ef >= T or sf > ef:
                            errors.append(
                                f"Invalid segment frame bounds [{sf}, {ef}] for T={T}."
                            )

        except Exception as exc:
            errors.append(f"Failed reading binary pose archive: {exc}")

        is_valid = len(errors) == 0
        status = "REFERENCE_READY" if is_valid else "INVALID"

        logger.info(
            "reference_profile_validated",
            extra={"profile_id": profile_id, "status": status, "error_count": len(errors)},
        )
        return ValidationResult(
            is_valid=is_valid,
            status=status,
            schema_version=schema_version,
            profile_id=profile_id,
            errors=errors,
            warnings=warnings,
            checked_arrays=checked_arrays,
        )
