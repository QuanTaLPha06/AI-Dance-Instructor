"""
Hardened Production API Router (`/api/v1/secure/*`).

Enforces:
- Bearer JWT Authentication & per-user ownership (IDOR prevention).
- Rate limiting & upload throttling.
- Idempotency-Key check BEFORE storing any uploaded bytes (no orphan storage leak).
- Presigned PUT upload URLs for direct client-to-S3/R2 ingress (plus local dev direct PUT).
- Async 202 job submission for heavy reference ingestion & comparison (zero loop blocking).
- Server-Sent Events (SSE) job progress streaming backed by Redis Pub/Sub (DB-poll fallback).
- Private object storage & short-lived signed download URLs.
- User data deletion workflows & structured audit logging.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.core.config import get_settings, redact_sensitive
from app.core.security import (
    AuthUser,
    assert_resource_owner,
    get_current_user,
    sanitize_identifier,
)
from app.infra.audit_logger import log_audit_event
from app.infra.media_sandbox import stream_upload_with_limit, validate_untrusted_video
from app.infra.storage import ALLOWED_UPLOAD_CONTENT_TYPES, LocalObjectStorage
from app.infra.worker_pool import HardenedPipelineCoordinator
from app.pipeline.comparison_video_renderer import AudioMode, RenderProfile

router = APIRouter(prefix="/api/v1/secure", tags=["Hardened Pipeline"])

_coordinator: Optional[HardenedPipelineCoordinator] = None


def get_coordinator() -> HardenedPipelineCoordinator:
    global _coordinator
    if _coordinator is None:
        _coordinator = HardenedPipelineCoordinator()
    return _coordinator


class PresignUploadRequest(BaseModel):
    category: str = Field(..., pattern="^(reference_videos|student_videos)$")
    filename: str = Field(..., min_length=1, max_length=180)
    content_type: str = Field("video/mp4")
    idempotency_key: Optional[str] = None


class CreateReferenceRequest(BaseModel):
    video_object_key: str
    dancer_name: str = Field("Instructor", max_length=120)
    genre: str = Field("hip_hop", max_length=60)
    notes: str = Field("", max_length=500)


class CreateComparisonRequest(BaseModel):
    profile_id: str
    student_video_object_key: str
    song_name: Optional[str] = Field(None, max_length=140)
    song_start_s: Optional[float] = Field(None, ge=0.0, le=3600.0)
    song_end_s: Optional[float] = Field(None, ge=0.0, le=3600.0)
    render_video: bool = True
    render_profile: RenderProfile = RenderProfile.DETAILED_ANALYSIS
    render_mode: str = Field("side_by_side", pattern="^(side_by_side|overlap|both)$")
    audio_mode: AudioMode = AudioMode.AUTO


def _parse_json_list(raw: Optional[str]) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    except Exception:
        pass
    return []


def _safe_video_suffix(filename: Optional[str]) -> str:
    raw = Path(filename or "video.mp4").suffix.lower()
    return raw if raw in {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"} else ".mp4"


def _format_job_response(
    job: dict,
    coord: HardenedPipelineCoordinator,
    user_id: str,
) -> dict:
    resp = {
        "job_id": job["job_id"],
        "profile_id": job["profile_id"],
        "song_name": job.get("song_name"),
        "song_start_s": job.get("song_start_s"),
        "song_end_s": job.get("song_end_s"),
        "routine_key": job.get("routine_key"),
        "take_number": int(job.get("take_number") or 1),
        "previous_job_id": job.get("previous_job_id"),
        "resolved_from_last_take": _parse_json_list(job.get("resolved_from_last_take_json")),
        "persistent_focus_areas": _parse_json_list(job.get("persistent_focus_areas_json")),
        "job_type": job.get("job_type", "compare_and_render"),
        "status": job["status"],
        "stage": job["stage"],
        "pct": job["pct"],
        "retry_count": job["retry_count"],
        "error_message": redact_sensitive(job["error_message"]) if job.get("error_message") else None,
        "report_download_url": None,
        "video_download_url": None,
        "overlap_video_download_url": None,
        "created_at": job.get("created_at"),
        "updated_at": job.get("updated_at"),
    }
    if job.get("result_storage_key"):
        resp["report_download_url"] = coord.storage.generate_signed_download_url(
            job["result_storage_key"], user_id
        )
    if job.get("video_storage_key"):
        resp["video_download_url"] = coord.storage.generate_signed_download_url(
            job["video_storage_key"], user_id
        )
    if job.get("overlap_video_storage_key"):
        resp["overlap_video_download_url"] = coord.storage.generate_signed_download_url(
            job["overlap_video_storage_key"], user_id
        )
    return resp


@router.post("/uploads/presign")
def secure_presign_upload(
    payload: PresignUploadRequest,
    current_user: AuthUser = Depends(get_current_user),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    """Issues a short-lived presigned PUT URL (S3/R2 in prod, HMAC local PUT in dev)."""
    settings = get_settings()
    coord.rate_limiter.check_limit(f"upload:{current_user.user_id}", settings.upload_rate_limit_per_min, 60)

    if payload.content_type not in ALLOWED_UPLOAD_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported content_type: {payload.content_type}")

    if payload.idempotency_key:
        sanitize_identifier(payload.idempotency_key, "idempotency_key")
        existing = coord.db.find_job_by_idempotency_key(current_user.user_id, payload.idempotency_key)
        if existing:
            return {"duplicate": True, "existing_job_id": existing["job_id"], "status": existing["status"]}

    suffix = _safe_video_suffix(payload.filename)
    if suffix == ".mp4" and payload.content_type in ALLOWED_UPLOAD_CONTENT_TYPES:
        suffix = ALLOWED_UPLOAD_CONTENT_TYPES[payload.content_type]
    obj_name = f"{uuid.uuid4().hex}{suffix}"
    signed = coord.storage.generate_presigned_upload_url(
        owner_id=current_user.user_id,
        category=payload.category,
        filename=obj_name,
        content_type=payload.content_type,
        ttl_sec=settings.signed_url_ttl_sec,
    )
    return signed


@router.put("/uploads/direct")
async def secure_local_direct_upload(
    request: Request,
    key: str = Query(...),
    uid: str = Query(...),
    ct: str = Query("video/mp4"),
    exp: int = Query(...),
    sig: str = Query(...),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    """Local dev counterpart to S3 presigned PUT URLs (streams to disk with hard byte limit)."""
    if not isinstance(coord.storage, LocalObjectStorage):
        raise HTTPException(status_code=404, detail="Direct local upload endpoint disabled in S3 mode.")
    try:
        dest = coord.storage.verify_signed_upload_url(key, uid, ct, exp, sig)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    max_bytes = get_settings().max_upload_bytes
    total = 0
    with open(dest, "wb") as f_out:
        async for chunk in request.stream():
            total += len(chunk)
            if total > max_bytes:
                f_out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="Upload exceeds maximum allowed size.")
            f_out.write(chunk)
    if total == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded body is empty.")
    return {"status": "uploaded", "object_key": key, "bytes": total}


@router.get("/references")
def secure_list_references(
    limit: int = Query(50, ge=1, le=200),
    current_user: AuthUser = Depends(get_current_user),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    rows = coord.db.list_reference_profiles(current_user.user_id, limit=limit)
    items = []
    for r in rows:
        meta = {}
        try:
            meta = json.loads(r.get("metadata_json") or "{}")
        except ValueError:
            meta = {}
        src = meta.get("source_video") or {}
        items.append({
            "profile_id": r["profile_id"],
            "dancer_name": r["dancer_name"],
            "genre": r["genre"],
            "status": r["status"],
            "schema_version": r["schema_version"],
            "duration_sec": src.get("duration_sec", 0.0),
            "tempo_bpm": meta.get("tempo_bpm"),
            "segments_count": len(meta.get("segments") or []),
            "created_at": r["created_at"],
        })
    return {"items": items, "count": len(items)}


@router.post("/references", status_code=status.HTTP_202_ACCEPTED)
def secure_create_reference_async(
    payload: CreateReferenceRequest,
    idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key"),
    current_user: AuthUser = Depends(get_current_user),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    """JSON endpoint enqueueing reference ingestion for a presigned-uploaded video key."""
    if idempotency_key:
        sanitize_identifier(idempotency_key, "Idempotency-Key")
        existing = coord.db.find_job_by_idempotency_key(current_user.user_id, idempotency_key)
        if existing:
            return _format_job_response(existing, coord, current_user.user_id)

    if not payload.video_object_key.startswith(f"users/{current_user.user_id}/"):
        raise HTTPException(status_code=403, detail="Object key does not belong to current user.")

    job = coord.submit_reference_job(
        owner_id=current_user.user_id,
        video_storage_key=payload.video_object_key,
        dancer_name=payload.dancer_name,
        genre=payload.genre,
        notes=payload.notes,
        filename_suffix=_safe_video_suffix(payload.video_object_key),
        idempotency_key=idempotency_key,
    )
    return _format_job_response(job, coord, current_user.user_id)


@router.post("/reference/ingest", status_code=status.HTTP_202_ACCEPTED)
async def secure_ingest_reference(
    video: UploadFile = File(...),
    dancer_name: str = Form("Instructor"),
    genre: str = Form("kathak"),
    notes: str = Form(""),
    idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key"),
    current_user: AuthUser = Depends(get_current_user),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    """
    Non-blocking multipart reference ingest: validates stream, persists to private storage,
    and enqueues background worker job (202 Accepted). Never blocks the asyncio event loop.
    """
    settings = get_settings()
    coord.rate_limiter.check_limit(
        f"upload:{current_user.user_id}", settings.upload_rate_limit_per_min, 60
    )
    if idempotency_key:
        sanitize_identifier(idempotency_key, "Idempotency-Key")
        existing = coord.db.find_job_by_idempotency_key(current_user.user_id, idempotency_key)
        if existing:
            return _format_job_response(existing, coord, current_user.user_id)

    with tempfile.TemporaryDirectory() as tmpdir:
        suffix = _safe_video_suffix(video.filename)
        tmp_vid = Path(tmpdir) / f"ref_upload{suffix}"
        await stream_upload_with_limit(video, tmp_vid, max_bytes=settings.max_upload_bytes)
        await asyncio.to_thread(validate_untrusted_video, tmp_vid, settings.max_video_duration_sec)
        vid_key = coord.storage.put_file(
            tmp_vid, current_user.user_id, "reference_videos", f"ref_{uuid.uuid4().hex[:12]}{suffix}"
        )

    job = coord.submit_reference_job(
        owner_id=current_user.user_id,
        video_storage_key=vid_key,
        dancer_name=dancer_name,
        genre=genre,
        notes=notes,
        filename_suffix=suffix,
        idempotency_key=idempotency_key,
    )
    return _format_job_response(job, coord, current_user.user_id)


@router.post("/comparisons", status_code=status.HTTP_202_ACCEPTED)
def secure_create_comparison_async(
    payload: CreateComparisonRequest,
    idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key"),
    current_user: AuthUser = Depends(get_current_user),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    """JSON endpoint enqueueing comparison against a presigned-uploaded student video key."""
    sanitize_identifier(payload.profile_id, "profile_id")
    if idempotency_key:
        sanitize_identifier(idempotency_key, "Idempotency-Key")
        existing = coord.db.find_job_by_idempotency_key(current_user.user_id, idempotency_key)
        if existing:
            return _format_job_response(existing, coord, current_user.user_id)

    ref_row = coord.db.get_reference_profile(payload.profile_id)
    if not ref_row:
        raise HTTPException(status_code=404, detail="Reference profile not found.")
    assert_resource_owner(ref_row["owner_id"], current_user)

    if not payload.student_video_object_key.startswith(f"users/{current_user.user_id}/"):
        raise HTTPException(status_code=403, detail="Object key does not belong to current user.")

    job = coord.submit_comparison_job(
        owner_id=current_user.user_id,
        profile_id=payload.profile_id,
        student_video_storage_key=payload.student_video_object_key,
        render_video=payload.render_video,
        render_profile=payload.render_profile,
        audio_mode=payload.audio_mode,
        idempotency_key=idempotency_key,
        song_name=payload.song_name,
        song_start_s=payload.song_start_s,
        song_end_s=payload.song_end_s,
        render_mode=payload.render_mode,
    )
    return _format_job_response(job, coord, current_user.user_id)


@router.post("/compare", status_code=status.HTTP_202_ACCEPTED)
async def secure_submit_comparison(
    profile_id: str = Form(...),
    video: UploadFile = File(...),
    song_name: Optional[str] = Form(None),
    song_start_s: Optional[float] = Form(None),
    song_end_s: Optional[float] = Form(None),
    render_video: bool = Form(True),
    render_profile: RenderProfile = Form(RenderProfile.DETAILED_ANALYSIS),
    render_mode: str = Form("side_by_side"),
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
        # Check idempotency BEFORE persisting any upload bytes (prevents P1-14 orphan storage leak)
        existing = coord.db.find_job_by_idempotency_key(current_user.user_id, idempotency_key)
        if existing:
            return {
                "job_id": existing["job_id"],
                "status": existing["status"],
                "stage": existing["stage"],
                "idempotency_key": existing.get("idempotency_key"),
                "song_name": existing.get("song_name"),
                "routine_key": existing.get("routine_key"),
                "take_number": int(existing.get("take_number") or 1),
            }

    ref_row = coord.db.get_reference_profile(profile_id)
    if not ref_row:
        raise HTTPException(status_code=404, detail="Reference profile not found.")
    assert_resource_owner(ref_row["owner_id"], current_user)

    with tempfile.TemporaryDirectory() as tmpdir:
        suffix = _safe_video_suffix(video.filename)
        tmp_vid = Path(tmpdir) / f"student_upload{suffix}"
        await stream_upload_with_limit(video, tmp_vid, max_bytes=settings.max_upload_bytes)
        await asyncio.to_thread(validate_untrusted_video, tmp_vid, settings.max_video_duration_sec)
        stu_key = coord.storage.put_file(
            tmp_vid, current_user.user_id, "student_videos", f"stu_{os.urandom(6).hex()}{suffix}"
        )

    job = coord.submit_comparison_job(
        owner_id=current_user.user_id,
        profile_id=profile_id,
        student_video_storage_key=stu_key,
        render_video=render_video,
        render_profile=render_profile,
        audio_mode=audio_mode,
        idempotency_key=idempotency_key,
        song_name=song_name,
        song_start_s=song_start_s,
        song_end_s=song_end_s,
        render_mode=render_mode,
    )
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "stage": job["stage"],
        "idempotency_key": job.get("idempotency_key"),
        "song_name": job.get("song_name"),
        "song_start_s": job.get("song_start_s"),
        "song_end_s": job.get("song_end_s"),
        "routine_key": job.get("routine_key"),
        "take_number": int(job.get("take_number") or 1),
        "previous_job_id": job.get("previous_job_id"),
    }


@router.get("/routines/{routine_key}/history")
def secure_get_routine_history(
    routine_key: str,
    limit: int = Query(20, ge=1, le=100),
    current_user: AuthUser = Depends(get_current_user),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    """Returns chronological takes, resolved improvements, and recurring issues for a song/routine."""
    clean_key = routine_key.strip()
    if not clean_key or len(clean_key) > 140 or "/" in clean_key or ".." in clean_key:
        raise HTTPException(status_code=400, detail="Invalid routine_key.")
    rows = coord.db.get_routine_history(current_user.user_id, clean_key, limit=limit)
    takes = []
    for row in rows:
        item = _format_job_response(row, coord, current_user.user_id)
        item["overall_score"] = None
        if row.get("result_storage_key"):
            try:
                raw = coord.storage.get_bytes(
                    row["result_storage_key"], expected_owner_id=current_user.user_id
                )
                payload = json.loads(raw.decode("utf-8"))
                fb = payload.get("feedback") or {}
                item["overall_score"] = fb.get("overall_score")
            except Exception:
                pass
        takes.append(item)
    return {
        "routine_key": clean_key,
        "song_name": takes[-1]["song_name"] if takes else None,
        "take_count": len(takes),
        "takes": takes,
    }


@router.get("/jobs")
def secure_list_jobs(
    limit: int = Query(50, ge=1, le=200),
    current_user: AuthUser = Depends(get_current_user),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    rows = coord.db.list_jobs(current_user.user_id, limit=limit)
    return {
        "items": [_format_job_response(j, coord, current_user.user_id) for j in rows],
        "count": len(rows),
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
    return _format_job_response(job, coord, current_user.user_id)


@router.get("/comparisons/{job_id}/media")
def secure_get_comparison_media(
    job_id: str,
    current_user: AuthUser = Depends(get_current_user),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    """Returns short-lived signed video URL + full comparison/feedback JSON report."""
    sanitize_identifier(job_id, "job_id")
    job = coord.db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Comparison job not found.")
    assert_resource_owner(job["owner_id"], current_user)

    video_url = None
    if job.get("video_storage_key"):
        video_url = coord.storage.generate_signed_download_url(job["video_storage_key"], current_user.user_id)
    overlap_video_url = None
    if job.get("overlap_video_storage_key"):
        overlap_video_url = coord.storage.generate_signed_download_url(
            job["overlap_video_storage_key"], current_user.user_id
        )
    report_data = None
    if job.get("result_storage_key"):
        try:
            raw = coord.storage.get_bytes(job["result_storage_key"], expected_owner_id=current_user.user_id)
            report_data = json.loads(raw.decode("utf-8"))
            # Sign any Qwen keyframe preview storage keys so the browser can load them safely
            fb = report_data.get("feedback") if isinstance(report_data, dict) else None
            if isinstance(fb, dict):
                for item in fb.get("immediate_corrections") or []:
                    if not isinstance(item, dict):
                        continue
                    for url_field in ("qwen_original_url", "qwen_preview_url"):
                        val = item.get(url_field)
                        if isinstance(val, str) and val.startswith(f"users/{current_user.user_id}/"):
                            item[url_field] = coord.storage.generate_signed_download_url(val, current_user.user_id)
        except Exception:
            report_data = None
    return {
        "job_id": job_id,
        "song_name": job.get("song_name"),
        "song_start_s": job.get("song_start_s"),
        "song_end_s": job.get("song_end_s"),
        "routine_key": job.get("routine_key"),
        "take_number": int(job.get("take_number") or 1),
        "previous_job_id": job.get("previous_job_id"),
        "resolved_from_last_take": _parse_json_list(job.get("resolved_from_last_take_json")),
        "persistent_focus_areas": _parse_json_list(job.get("persistent_focus_areas_json")),
        "status": job["status"],
        "video_url": video_url,
        "overlap_video_url": overlap_video_url,
        "report": report_data,
    }


@router.get("/jobs/{job_id}/events")
async def secure_stream_job_events(
    job_id: str,
    current_user: AuthUser = Depends(get_current_user),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    """
    Server-Sent Events (SSE) endpoint streaming job stage transitions.
    Uses Redis Pub/Sub when configured; falls back cleanly to bounded DB polling.
    """
    sanitize_identifier(job_id, "job_id")
    job = coord.db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    assert_resource_owner(job["owner_id"], current_user)

    async def event_generator():
        # Emit immediate current snapshot
        initial = coord.db.get_job(job_id)
        if not initial:
            return
        snap = _format_job_response(initial, coord, current_user.user_id)
        yield f"event: progress\ndata: {json.dumps(snap)}\n\n"
        if snap["status"] in {"completed", "failed", "cancelled"}:
            yield f"event: done\ndata: {json.dumps(snap)}\n\n"
            return

        # Prefer Redis Pub/Sub when configured (zero DB polling under 1,000 concurrent SSE clients)
        if coord.event_bus.has_redis and coord.event_bus.redis_url:
            import redis.asyncio as aioredis

            r_client = aioredis.from_url(coord.event_bus.redis_url, decode_responses=True)
            pubsub = r_client.pubsub()
            try:
                await pubsub.subscribe(coord.event_bus.channel(job_id))
                async for msg in pubsub.listen():
                    if msg.get("type") != "message":
                        continue
                    try:
                        evt = json.loads(msg["data"])
                    except Exception:
                        continue
                    yield f"event: progress\ndata: {json.dumps(evt)}\n\n"
                    if evt.get("status") in {"completed", "failed", "cancelled"}:
                        final_row = coord.db.get_job(job_id)
                        final_snap = (
                            _format_job_response(final_row, coord, current_user.user_id) if final_row else evt
                        )
                        yield f"event: done\ndata: {json.dumps(final_snap)}\n\n"
                        return
            finally:
                await pubsub.unsubscribe(coord.event_bus.channel(job_id))
                await r_client.aclose()
            return

        last_key = (snap["status"], snap["stage"], snap["pct"])
        for _ in range(180):
            await asyncio.sleep(0.5)
            cur_job = coord.db.get_job(job_id)
            if not cur_job:
                break
            snapshot = _format_job_response(cur_job, coord, current_user.user_id)
            sig = (snapshot["status"], snapshot["stage"], snapshot["pct"])
            if sig != last_key:
                last_key = sig
                yield f"event: progress\ndata: {json.dumps(snapshot)}\n\n"
            if snapshot["status"] in {"completed", "failed", "cancelled"}:
                yield f"event: done\ndata: {json.dumps(snapshot)}\n\n"
                break

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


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
    if not isinstance(coord.storage, LocalObjectStorage):
        raise HTTPException(status_code=404, detail="Local download endpoint disabled in S3 mode.")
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
