"""
Authentication & Session Management API Router (`/api/v1/auth/*`).

Provides:
- POST /api/v1/auth/register — Creates user with Argon2id password hash, issues JWT + rotating refresh cookie.
- POST /api/v1/auth/login    — Verifies credentials, issues JWT + rotating refresh cookie.
- POST /api/v1/auth/refresh  — Rotates HttpOnly refresh cookie, revokes old token, returns new access JWT.
- POST /api/v1/auth/logout   — Revokes refresh token and clears cookie.
- GET  /api/v1/auth/me       — Returns current authenticated user profile.
"""

from __future__ import annotations

import secrets
import time
import uuid
from typing import Optional

import requests
from fastapi import APIRouter, Cookie, Depends, HTTPException, Response, status
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.security import (
    AuthUser,
    create_access_token,
    generate_refresh_token,
    get_current_user,
    hash_password,
    hash_refresh_token,
    validate_email,
    verify_password,
)
from app.infra.audit_logger import log_audit_event
from app.infra.secure_routes import get_coordinator
from app.infra.worker_pool import HardenedPipelineCoordinator

router = APIRouter(prefix="/api/v1/auth", tags=["Authentication"])

REFRESH_COOKIE_NAME = "aidance_refresh"


class RegisterRequest(BaseModel):
    email: str
    password: str = Field(..., min_length=8, max_length=128)
    full_name: str = Field("", max_length=120)


class LoginRequest(BaseModel):
    email: str
    password: str = Field(..., min_length=1, max_length=128)


class RefreshBody(BaseModel):
    refresh_token: Optional[str] = None


class GoogleAuthRequest(BaseModel):
    credential: str = Field(..., min_length=20, max_length=4096)


def _public_user(user_row: dict) -> dict:
    return {
        "user_id": user_row["user_id"],
        "email": user_row["email"],
        "full_name": user_row.get("full_name", ""),
        "role": user_row.get("role", "user"),
        "created_at": user_row.get("created_at"),
    }


def _issue_session(
    response: Response,
    coord: HardenedPipelineCoordinator,
    user_row: dict,
) -> dict:
    settings = get_settings()
    user_id = user_row["user_id"]
    role = user_row.get("role", "user")

    access_token = create_access_token(
        user_id=user_id,
        role=role,
        ttl_sec=settings.access_token_ttl_sec,
    )
    raw_refresh = generate_refresh_token()
    token_id = f"rt_{uuid.uuid4().hex[:16]}"
    expires_at = int(time.time()) + settings.refresh_token_ttl_sec
    coord.db.save_refresh_token(
        token_id=token_id,
        user_id=user_id,
        token_hash=hash_refresh_token(raw_refresh),
        expires_at=expires_at,
    )
    response.set_cookie(
        key=REFRESH_COOKIE_NAME,
        value=raw_refresh,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        max_age=settings.refresh_token_ttl_sec,
        path="/api/v1/auth",
    )
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": settings.access_token_ttl_sec,
        "user": _public_user(user_row),
    }


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(
    payload: RegisterRequest,
    response: Response,
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    email = validate_email(payload.email)
    coord.rate_limiter.check_limit(f"auth_reg:{email}", 10, 300)

    if coord.db.get_user_by_email(email) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user_id = f"usr_{uuid.uuid4().hex[:16]}"
    pw_hash = hash_password(payload.password)
    user_row = coord.db.create_user(
        user_id=user_id,
        email=email,
        password_hash=pw_hash,
        full_name=payload.full_name,
        role="user",
    )
    log_audit_event("user_registered", user_id, "user", user_id, "ok")
    return _issue_session(response, coord, user_row)


@router.post("/login")
def login(
    payload: LoginRequest,
    response: Response,
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    email = validate_email(payload.email)
    coord.rate_limiter.check_limit(f"auth_login:{email}", 20, 300)

    user_row = coord.db.get_user_by_email(email)
    if user_row is None or not user_row.get("is_active", 1):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    if not verify_password(payload.password, user_row["password_hash"]):
        log_audit_event("login_failed", user_row["user_id"], "user", user_row["user_id"], "denied")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    log_audit_event("login_succeeded", user_row["user_id"], "user", user_row["user_id"], "ok")
    return _issue_session(response, coord, user_row)


@router.post("/refresh")
def refresh_session(
    response: Response,
    body: Optional[RefreshBody] = None,
    aidance_refresh: Optional[str] = Cookie(default=None, alias=REFRESH_COOKIE_NAME),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    raw_token = aidance_refresh or (body.refresh_token if body else None)
    if not raw_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token missing.",
        )

    old_hash = hash_refresh_token(raw_token)
    tok_row = coord.db.get_refresh_token_by_hash(old_hash)
    if tok_row is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token.")

    if int(tok_row.get("revoked", 0)) == 1:
        # Token reuse detected -> revoke entire family for safety
        coord.db.revoke_all_user_refresh_tokens(tok_row["user_id"])
        log_audit_event("refresh_token_reuse", tok_row["user_id"], "refresh_token", tok_row["token_id"], "revoked_all")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token has been revoked.")

    if int(tok_row.get("expires_at", 0)) <= int(time.time()):
        coord.db.revoke_refresh_token(old_hash)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token expired.")

    user_row = coord.db.get_user_by_id(tok_row["user_id"])
    if user_row is None or not user_row.get("is_active", 1):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User account inactive.")

    # Rotate: create new token first, then revoke old pointing to new
    settings = get_settings()
    new_raw = generate_refresh_token()
    new_id = f"rt_{uuid.uuid4().hex[:16]}"
    new_hash = hash_refresh_token(new_raw)
    new_exp = int(time.time()) + settings.refresh_token_ttl_sec
    if not coord.db.revoke_refresh_token(old_hash, replaced_by=new_id):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token already used.")
    coord.db.save_refresh_token(new_id, user_row["user_id"], new_hash, new_exp)

    access_token = create_access_token(
        user_id=user_row["user_id"],
        role=user_row.get("role", "user"),
        ttl_sec=settings.access_token_ttl_sec,
    )
    response.set_cookie(
        key=REFRESH_COOKIE_NAME,
        value=new_raw,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        max_age=settings.refresh_token_ttl_sec,
        path="/api/v1/auth",
    )
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": settings.access_token_ttl_sec,
        "user": _public_user(user_row),
    }


@router.post("/logout")
def logout(
    response: Response,
    aidance_refresh: Optional[str] = Cookie(default=None, alias=REFRESH_COOKIE_NAME),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    if aidance_refresh:
        coord.db.revoke_refresh_token(hash_refresh_token(aidance_refresh))
    response.delete_cookie(key=REFRESH_COOKIE_NAME, path="/api/v1/auth")
    return {"status": "logged_out"}


@router.get("/config")
def get_auth_config():
    """Public auth configuration so frontend discovers Google Sign-In dynamically."""
    settings = get_settings()
    return {
        "google_enabled": bool(settings.google_client_id),
        "google_client_id": settings.google_client_id,
    }


@router.post("/google")
def google_login(
    payload: GoogleAuthRequest,
    response: Response,
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    """
    Verifies a real Google Identity Services ID token against Google's tokeninfo endpoint,
    enforces `aud == GOOGLE_CLIENT_ID` and `email_verified == true`, finds or creates the
    account, and issues the same first-party JWT + HttpOnly refresh cookie session.
    """
    settings = get_settings()
    if not settings.google_client_id:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google Sign-In is not configured yet (set GOOGLE_CLIENT_ID).",
        )

    coord.rate_limiter.check_limit("auth_google:global", 60, 60)
    try:
        resp = requests.get(
            "https://oauth2.googleapis.com/tokeninfo",
            params={"id_token": payload.credential},
            timeout=8.0,
        )
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Unable to reach Google token verification endpoint.",
        ) from exc

    if resp.status_code != 200:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Google ID token.",
        )

    info = resp.json() if resp.content else {}
    aud = str(info.get("aud") or "")
    email_verified = str(info.get("email_verified") or "").lower() in {"true", "1"}
    raw_email = str(info.get("email") or "").strip().lower()
    full_name = str(info.get("name") or raw_email.split("@")[0]).strip()[:120]

    if aud != settings.google_client_id or not email_verified or not raw_email:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Google token audience mismatch or email not verified.",
        )

    email = validate_email(raw_email)
    user_row = coord.db.get_user_by_email(email)
    if user_row is None:
        user_id = f"usr_{uuid.uuid4().hex[:16]}"
        # Random unguessable password hash so Google accounts cannot be password-stuffed
        pw_hash = hash_password(secrets.token_urlsafe(32))
        user_row = coord.db.create_user(
            user_id=user_id,
            email=email,
            password_hash=pw_hash,
            full_name=full_name,
            role="user",
        )
        log_audit_event("user_registered_google", user_id, "user", user_id, "ok")
    elif not user_row.get("is_active", 1):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is deactivated.",
        )
    else:
        log_audit_event("login_succeeded_google", user_row["user_id"], "user", user_row["user_id"], "ok")

    return _issue_session(response, coord, user_row)


@router.get("/me")
def get_me(
    current_user: AuthUser = Depends(get_current_user),
    coord: HardenedPipelineCoordinator = Depends(get_coordinator),
):
    user_row = coord.db.get_user_by_id(current_user.user_id)
    if user_row is None:
        return {"user_id": current_user.user_id, "role": current_user.role, "email": None, "full_name": ""}
    return _public_user(user_row)
