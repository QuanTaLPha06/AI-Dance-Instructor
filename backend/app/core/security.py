"""
Authentication, Authorization, Ownership Enforcement, Path-Traversal & SSRF Guards.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import re
import secrets
import socket
import time
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from app.core.config import get_settings

_BEARER_SCHEME = HTTPBearer(auto_error=False)
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_\-]{0,63}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_PASSWORD_HASHER = PasswordHasher()


def hash_password(password: str) -> str:
    """Hashes a plaintext password using Argon2id."""
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    return _PASSWORD_HASHER.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Verifies a plaintext password against an Argon2id hash in constant time."""
    if not password or not password_hash:
        return False
    try:
        return bool(_PASSWORD_HASHER.verify(password_hash, password))
    except (VerifyMismatchError, InvalidHashError):
        return False


def generate_refresh_token() -> str:
    """Generates a cryptographically secure opaque refresh token."""
    return secrets.token_urlsafe(48)


def hash_refresh_token(raw_token: str) -> str:
    """Stores only SHA-256 hash of opaque refresh tokens in PostgreSQL/SQLite."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def validate_email(email: str) -> str:
    normalized = (email or "").strip().lower()
    if len(normalized) > 254 or not _EMAIL_RE.match(normalized):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid email address.",
        )
    return normalized


class AuthUser(BaseModel):
    user_id: str
    role: str = "user"
    exp: int


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(val: str) -> bytes:
    pad = "=" * (-len(val) % 4)
    return base64.urlsafe_b64decode(val + pad)


def create_access_token(
    user_id: str,
    role: str = "user",
    ttl_sec: int = 3600,
    secret: Optional[str] = None,
) -> str:
    """Issues a signed HS256 JWT token."""
    sanitize_identifier(user_id, "user_id")
    key = (secret or get_settings().jwt_secret).encode("utf-8")
    now = int(time.time())
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    payload = _b64url_encode(
        json.dumps({"sub": user_id, "role": role, "iat": now, "exp": now + ttl_sec}, separators=(",", ":")).encode("utf-8")
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = _b64url_encode(hmac.new(key, signing_input, hashlib.sha256).digest())
    return f"{header}.{payload}.{sig}"


def verify_access_token(token: str, secret: Optional[str] = None) -> AuthUser:
    """Verifies HS256 JWT signature and expiration using constant-time comparison."""
    try:
        parts = token.split(".")
        if len(parts) != 3:
            raise ValueError("Malformed token")
        header_b64, payload_b64, sig_b64 = parts
        key = (secret or get_settings().jwt_secret).encode("utf-8")
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = _b64url_encode(hmac.new(key, signing_input, hashlib.sha256).digest())
        if not hmac.compare_digest(sig_b64, expected_sig):
            raise ValueError("Invalid token signature")

        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        exp = int(payload.get("exp", 0))
        if exp <= int(time.time()):
            raise ValueError("Token expired")

        user_id = str(payload.get("sub") or "")
        sanitize_identifier(user_id, "sub")
        return AuthUser(user_id=user_id, role=str(payload.get("role", "user")), exp=exp)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_BEARER_SCHEME),
) -> AuthUser:
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return verify_access_token(credentials.credentials)


def assert_resource_owner(resource_owner_id: str, current_user: AuthUser) -> None:
    """Prevents cross-user data access (IDOR) unless caller has explicit admin role."""
    if current_user.role == "admin":
        return
    if not hmac.compare_digest(resource_owner_id, current_user.user_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: you do not own this resource.",
        )


def sanitize_identifier(value: str, field_name: str = "identifier") -> str:
    if not value or not _SAFE_ID_RE.match(value):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {field_name}: must match ^[a-zA-Z0-9][a-zA-Z0-9_-]{{0,63}}$.",
        )
    return value


def safe_join(base_dir: str | Path, *parts: str) -> Path:
    """
    Prevents path traversal by resolving canonical paths and asserting containment within base_dir.
    """
    base = Path(base_dir).resolve()
    for part in parts:
        if "\x00" in part:
            raise ValueError("Null byte in path component.")
    candidate = (base.joinpath(*parts)).resolve()
    if not candidate.is_relative_to(base):
        raise ValueError("Path traversal attempt blocked.")
    return candidate


def validate_external_url_no_ssrf(url: str) -> str:
    """
    Blocks SSRF against loopback, private RFC1918, link-local (169.254.169.254), and non-HTTP(S) schemes.
    """
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Blocked URL scheme: {parsed.scheme!r}")
    host = parsed.hostname
    if not host:
        raise ValueError("URL missing hostname.")
    if host.lower() in {"localhost", "metadata.google.internal"}:
        raise ValueError(f"Blocked internal hostname: {host}")

    try:
        infos = socket.getaddrinfo(host, None)
        for info in infos:
            ip_str = info[4][0]
            ip_obj = ipaddress.ip_address(ip_str)
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_multicast
                or ip_obj.is_reserved
                or ip_obj.is_unspecified
            ):
                raise ValueError(f"Blocked non-public IP address resolution for {host}.")
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname {host}.") from exc

    return url
