"""
Private Object Storage & Short-Lived Signed Download URL Manager.

Prevents path traversal, isolates objects per user (`users/<owner_id>/...`),
and issues HMAC-SHA256 time-limited download tokens.
"""

from __future__ import annotations

import hashlib
import hmac
import shutil
import time
from pathlib import Path
from typing import Optional
from urllib.parse import urlencode

from app.core.config import get_settings
from app.core.security import safe_join, sanitize_identifier


class PrivateObjectStorage:
    """
    Private object storage abstraction (local private vault or S3-compatible).
    """

    def __init__(self, base_dir: Optional[str | Path] = None, signing_secret: Optional[str] = None):
        settings = get_settings()
        self.base_dir = Path(base_dir or settings.private_storage_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.signing_secret = (signing_secret or settings.signing_secret).encode("utf-8")

    def _resolve_key(self, storage_key: str) -> Path:
        clean_parts = [p for p in storage_key.replace("\\", "/").split("/") if p]
        if not clean_parts:
            raise ValueError("Empty storage key.")
        return safe_join(self.base_dir, *clean_parts)

    def put_file(self, local_src: str | Path, owner_id: str, category: str, filename: str) -> str:
        sanitize_identifier(owner_id, "owner_id")
        sanitize_identifier(category, "category")
        safe_name = Path(filename).name
        if not safe_name or ".." in safe_name:
            raise ValueError("Invalid filename.")

        storage_key = f"users/{owner_id}/{category}/{safe_name}"
        dest = self._resolve_key(storage_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(local_src), str(dest))
        return storage_key

    def put_bytes(self, content: bytes, owner_id: str, category: str, filename: str) -> str:
        sanitize_identifier(owner_id, "owner_id")
        sanitize_identifier(category, "category")
        safe_name = Path(filename).name
        storage_key = f"users/{owner_id}/{category}/{safe_name}"
        dest = self._resolve_key(storage_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        return storage_key

    def get_local_path(self, storage_key: str, expected_owner_id: Optional[str] = None) -> Path:
        if expected_owner_id is not None:
            sanitize_identifier(expected_owner_id, "owner_id")
            if not storage_key.startswith(f"users/{expected_owner_id}/"):
                raise PermissionError("Storage key does not belong to user.")
        path = self._resolve_key(storage_key)
        if not path.exists():
            raise FileNotFoundError("Requested object does not exist.")
        return path

    def generate_signed_download_url(
        self,
        storage_key: str,
        owner_id: str,
        ttl_sec: Optional[int] = None,
    ) -> str:
        sanitize_identifier(owner_id, "owner_id")
        exp = int(time.time()) + int(ttl_sec or get_settings().signed_url_ttl_sec)
        msg = f"{storage_key}|{owner_id}|{exp}".encode("utf-8")
        sig = hmac.new(self.signing_secret, msg, hashlib.sha256).hexdigest()
        qs = urlencode({"key": storage_key, "uid": owner_id, "exp": exp, "sig": sig})
        return f"/api/v1/secure/download?{qs}"

    def verify_signed_download_url(self, storage_key: str, owner_id: str, exp: int, sig: str) -> Path:
        if int(exp) <= int(time.time()):
            raise PermissionError("Signed download URL has expired.")
        msg = f"{storage_key}|{owner_id}|{exp}".encode("utf-8")
        expected_sig = hmac.new(self.signing_secret, msg, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            raise PermissionError("Invalid signed download URL signature.")
        return self.get_local_path(storage_key, expected_owner_id=owner_id)

    def delete_user_objects(self, owner_id: str) -> int:
        sanitize_identifier(owner_id, "owner_id")
        user_dir = safe_join(self.base_dir, "users", owner_id)
        if not user_dir.exists():
            return 0
        count = sum(1 for p in user_dir.rglob("*") if p.is_file())
        shutil.rmtree(user_dir, ignore_errors=True)
        return count
