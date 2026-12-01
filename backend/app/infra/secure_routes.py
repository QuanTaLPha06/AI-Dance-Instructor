"""
Hardened Production API Router (`/api/v1/secure/*`).

Enforces:
- Bearer JWT Authentication & per-user ownership (IDOR prevention).
- Rate limiting & upload throttling.
- Streaming upload size caps + magic-byte/FFprobe validation.
- Idempotency-Key protection.
- Private object storage & short-lived signed download URLs.
- User data deletion workflows & structured audit logging.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse

from app.core.config import get_settings, redact_sensitive
from app.core.security import (
    AuthUser,
    assert_resource_owner,
    get_current_user,
    sanitize_identifier,
)
from app.infra.audit_logger import log_audit_event
from app.infra.media_sandbox import stream_upload_with_limit, validate_untrusted_video
from app.infra.worker_pool import HardenedPipelineCoordinator
from app.pipeline.comparison_video_renderer import AudioMode, RenderProfile
from app.pipeline.reference_analyzer import ReferenceAnalyzer

router = APIRouter(prefix="/api/v1/secure", tags=["Hardened Pipeline"])

_coordinator: Optional[HardenedPipelineCoordinator] = None


def get_coordinator() -> HardenedPipelineCoordinator:
    global _coordinator
    if _coordinator is None:
        _coordinator = HardenedPipelineCoordinator()
    return _coordinator


@router.post("/reference/ingest")
async def secure_ingest_reference(
    video: UploadFile = File(...),
    dancer_name: str = Form("Instructor"),
    genre: str = Form("kathak"),
    notes: str = Form(""),
    current_user: AuthUser = Depends(get_current_user),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    settings = get_settings()
    coord.rate_limiter.check_limit(
        f"upload:{current_user.user_id}", settings.upload_rate_limit_per_min, 60
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        suffix = Path(video.filename or "ref.mp4").suffix or ".mp4"
        if suffix.lower() not in {".mp4", ".mov", ".webm", ".mkv", ".avi"}:
            suffix = ".mp4"
        tmp_vid = Path(tmpdir) / f"ref_upload{suffix}"

        await stream_upload_with_limit(video, tmp_vid, max_bytes=settings.max_upload_bytes)
        validate_untrusted_video(tmp_vid, max_duration_sec=settings.max_video_duration_sec)

        analyzer = ReferenceAnalyzer(storage_dir=Path(tmpdir) / "ref_out")
        result = analyzer.analyze_and_build(
            video_path=tmp_vid,
            dancer_name=dancer_name,
            genre=genre,
            notes=notes,
        )

        # Persist original instructor video + .npz + metadata into private per-user storage
        inst_vid_key = coord.storage.put_file(
            tmp_vid, current_user.user_id, "reference_videos", f"{result.profile_id}{suffix}"
        )
        npz_key = coord.storage.put_file(
            result.binary_pose_path, current_user.user_id, "reference_profiles", f"{result.profile_id}_pose.npz"
        )
        meta_dict = result.metadata.model_dump()
        meta_dict["source_video"]["file_path"] = inst_vid_key
        meta_dict["binary_pose_path"] = npz_key
        meta_key = coord.storage.put_bytes(
            result.metadata.model_copy(update={"binary_pose_path": npz_key}).model_dump_json(indent=2).encode("utf-8"),
            current_user.user_id,
            "reference_profiles",
            f"{result.profile_id}_metadata.json",
        )

        coord.db.save_reference_profile(
            profile_id=result.profile_id,
            owner_id=current_user.user_id,
            dancer_name=dancer_name,
            genre=genre,
            status=result.status,
            schema_version=result.metadata.schema_version,
            npz_storage_key=npz_key,
            meta_storage_key=meta_key,
            metadata_dict=meta_dict,
        )

        log_audit_event(
            "reference_ingested",
            current_user.user_id,
            "reference_profile",
            result.profile_id,
            result.status,
        )
        return {
            "status": result.status,
            "profile_id": result.profile_id,
            "schema_version": result.metadata.schema_version,
            "duration_sec": result.metadata.source_video.duration_sec,
            "segments_count": len(result.metadata.segments),
        }


@router.post("/compare")
async def secure_submit_comparison(
    profile_id: str = Form(...),
    video: UploadFile = File(...),
    render_video: bool = Form(True),
    render_profile: RenderProfile = Form(RenderProfile.DETAILED_ANALYSIS),
    audio_mode: AudioMode = Form(AudioMode.AUTO),
    idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key"),
    current_user: AuthUser = Depends(get_current_user),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    settings = get_settings()
    coord.rate_limiter.check_limit(
        f"upload:{current_user.user_id}", settings.upload_rate_limit_per_min, 60
    )
    sanitize_identifier(profile_id, "profile_id")
    if idempotency_key:
        sanitize_identifier(idempotency_key, "Idempotency-Key")

    ref_row = coord.db.get_reference_profile(profile_id)
    if not ref_row:
        raise HTTPException(status_code=404, detail="Reference profile not found.")
    assert_resource_owner(ref_row["owner_id"], current_user)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_vid = Path(tmpdir) / "student_upload.mp4"
        await stream_upload_with_limit(video, tmp_vid, max_bytes=settings.max_upload_bytes)
        validate_untrusted_video(tmp_vid, max_duration_sec=settings.max_video_duration_sec)
        stu_key = coord.storage.put_file(
            tmp_vid, current_user.user_id, "student_videos", f"stu_{os.urandom(6).hex()}.mp4"
        )

    job = coord.submit_comparison_job(
        owner_id=current_user.user_id,
        profile_id=profile_id,
        student_video_storage_key=stu_key,
        render_video=render_video,
        render_profile=render_profile,
        audio_mode=audio_mode,
        idempotency_key=idempotency_key,
    )
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "stage": job["stage"],
        "idempotency_key": job.get("idempotency_key"),
    }


@router.get("/jobs/{job_id}")
def secure_get_job(
    job_id: str,
    current_user: AuthUser = Depends(get_current_user),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    coord.rate_limiter.check_limit(f"read:{current_user.user_id}", get_settings().rate_limit_per_min, 60)
    sanitize_identifier(job_id, "job_id")
    job = coord.db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    assert_resource_owner(job["owner_id"], current_user)

    resp = {
        "job_id": job["job_id"],
        "profile_id": job["profile_id"],
        "status": job["status"],
        "stage": job["stage"],
        "pct": job["pct"],
        "retry_count": job["retry_count"],
        "error_message": redact_sensitive(job["error_message"]) if job.get("error_message") else None,
        "report_download_url": None,
        "video_download_url": None,
    }
    if job.get("result_storage_key"):
        resp["report_download_url"] = coord.storage.generate_signed_download_url(
            job["result_storage_key"], current_user.user_id
        )
    if job.get("video_storage_key"):
        resp["video_download_url"] = coord.storage.generate_signed_download_url(
            job["video_storage_key"], current_user.user_id
        )
    return resp


@router.post("/jobs/{job_id}/cancel")
def secure_cancel_job(
    job_id: str,
    current_user: AuthUser = Depends(get_current_user),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    sanitize_identifier(job_id, "job_id")
    job = coord.db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    assert_resource_owner(job["owner_id"], current_user)
    updated = coord.cancel_job(job_id, current_user.user_id)
    return {"job_id": job_id, "status": updated.get("status")}


@router.post("/jobs/{job_id}/retry")
def secure_retry_job(
    job_id: str,
    current_user: AuthUser = Depends(get_current_user),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    sanitize_identifier(job_id, "job_id")
    job = coord.db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    assert_resource_owner(job["owner_id"], current_user)
    updated = coord.retry_job(job_id, current_user.user_id)
    return {"job_id": job_id, "status": updated.get("status"), "retry_count": updated.get("retry_count")}


@router.get("/download")
def secure_signed_download(
    key: str = Query(...),
    uid: str = Query(...),
    exp: int = Query(...),
    sig: str = Query(...),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    try:
        local_path = coord.storage.verify_signed_download_url(key, uid, exp, sig)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Object not found.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid storage key.") from exc

    media_type = "video/mp4" if local_path.suffix == ".mp4" else "application/json"
    return FileResponse(path=str(local_path), media_type=media_type, filename=local_path.name)


@router.delete("/users/me/data")
def secure_delete_my_data(
    current_user: AuthUser = Depends(get_current_user),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    """GDPR / User Data Deletion Workflow: purges all DB records and private storage objects."""
    deleted_objs = coord.storage.delete_user_objects(current_user.user_id)
    deleted_db = coord.db.delete_user_records(current_user.user_id)
    log_audit_event(
        "user_data_deleted",
        current_user.user_id,
        "user_account",
        current_user.user_id,
        "deleted",
        {"objects_deleted": deleted_objs, **deleted_db},
    )
    return {
        "status": "deleted",
        "user_id": current_user.user_id,
        "objects_deleted": deleted_objs,
        **deleted_db,
    }
