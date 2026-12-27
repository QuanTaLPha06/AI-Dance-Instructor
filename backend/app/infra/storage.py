"""
Private Object Storage Abstraction: LocalPrivateStorage (dev/test) & S3ObjectStorage (prod via boto3).

Features:
- Strict per-user key isolation (`users/<owner_id>/<category>/<filename>`).
- Path traversal protection for local backend.
- Real AWS S3 / Cloudflare R2 / MinIO backend via boto3 with:
  - Presigned PUT URLs (direct client upload, zero bytes through FastAPI RAM).
  - Presigned GET URLs (short-lived signed media playback).
  - Optional SSE-S3 / KMS server-side encryption.
- Backwards-compatible `PrivateObjectStorage` alias + `build_object_storage()` factory.
"""

from __future__ import annotations

import hashlib
import hmac
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Optional, Protocol
from urllib.parse import urlencode

from app.core.config import get_settings
from app.core.security import safe_join, sanitize_identifier


ALLOWED_UPLOAD_CONTENT_TYPES = {
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "video/x-matroska": ".mkv",
    "video/x-msvideo": ".avi",
    "application/octet-stream": ".mp4",
}


class ObjectStorage(Protocol):
    def put_file(self, local_src: str | Path, owner_id: str, category: str, filename: str) -> str: ...
    def put_bytes(self, content: bytes, owner_id: str, category: str, filename: str) -> str: ...
    def get_bytes(self, storage_key: str, expected_owner_id: Optional[str] = None) -> bytes: ...
    def get_local_path(self, storage_key: str, expected_owner_id: Optional[str] = None) -> Path: ...
    def generate_signed_download_url(
        self, storage_key: str, owner_id: str, ttl_sec: Optional[int] = None
    ) -> str: ...
    def generate_presigned_upload_url(
        self,
        owner_id: str,
        category: str,
        filename: str,
        content_type: str = "video/mp4",
        ttl_sec: Optional[int] = None,
    ) -> Dict[str, Any]: ...
    def delete_object(self, storage_key: str) -> None: ...
    def delete_user_objects(self, owner_id: str) -> int: ...


def _build_key(owner_id: str, category: str, filename: str) -> str:
    sanitize_identifier(owner_id, "owner_id")
    sanitize_identifier(category, "category")
    safe_name = Path(filename).name
    if not safe_name or ".." in safe_name or "/" in safe_name or "\\" in safe_name:
        raise ValueError("Invalid filename.")
    return f"users/{owner_id}/{category}/{safe_name}"


class LocalObjectStorage:
    """
    Local private vault storage for development & unit testing.
    Issues HMAC-SHA256 time-limited download/upload URLs served by FastAPI.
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
        storage_key = _build_key(owner_id, category, filename)
        dest = self._resolve_key(storage_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(local_src), str(dest))
        return storage_key

    def put_bytes(self, content: bytes, owner_id: str, category: str, filename: str) -> str:
        storage_key = _build_key(owner_id, category, filename)
        dest = self._resolve_key(storage_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        return storage_key

    def get_bytes(self, storage_key: str, expected_owner_id: Optional[str] = None) -> bytes:
        return self.get_local_path(storage_key, expected_owner_id=expected_owner_id).read_bytes()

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

    def generate_presigned_upload_url(
        self,
        owner_id: str,
        category: str,
        filename: str,
        content_type: str = "video/mp4",
        ttl_sec: Optional[int] = None,
    ) -> Dict[str, Any]:
        storage_key = _build_key(owner_id, category, filename)
        ttl = int(ttl_sec or get_settings().signed_url_ttl_sec)
        exp = int(time.time()) + ttl
        msg = f"PUT|{storage_key}|{owner_id}|{content_type}|{exp}".encode("utf-8")
        sig = hmac.new(self.signing_secret, msg, hashlib.sha256).hexdigest()
        qs = urlencode({"key": storage_key, "uid": owner_id, "ct": content_type, "exp": exp, "sig": sig})
        return {
            "backend": "local_private",
            "method": "PUT",
            "upload_url": f"/api/v1/secure/uploads/direct?{qs}",
            "object_key": storage_key,
            "content_type": content_type,
            "expires_in": ttl,
            "headers": {"Content-Type": content_type},
        }

    def verify_signed_upload_url(
        self, storage_key: str, owner_id: str, content_type: str, exp: int, sig: str
    ) -> Path:
        if int(exp) <= int(time.time()):
            raise PermissionError("Signed upload URL has expired.")
        if not storage_key.startswith(f"users/{owner_id}/"):
            raise PermissionError("Storage key does not belong to user.")
        msg = f"PUT|{storage_key}|{owner_id}|{content_type}|{exp}".encode("utf-8")
        expected_sig = hmac.new(self.signing_secret, msg, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            raise PermissionError("Invalid signed upload URL signature.")
        dest = self._resolve_key(storage_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        return dest

    def verify_signed_download_url(self, storage_key: str, owner_id: str, exp: int, sig: str) -> Path:
        if int(exp) <= int(time.time()):
            raise PermissionError("Signed download URL has expired.")
        msg = f"{storage_key}|{owner_id}|{exp}".encode("utf-8")
        expected_sig = hmac.new(self.signing_secret, msg, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            raise PermissionError("Invalid signed download URL signature.")
        return self.get_local_path(storage_key, expected_owner_id=owner_id)

    def delete_object(self, storage_key: str) -> None:
        try:
            path = self._resolve_key(storage_key)
            path.unlink(missing_ok=True)
        except ValueError:
            pass

    def delete_user_objects(self, owner_id: str) -> int:
        sanitize_identifier(owner_id, "owner_id")
        user_dir = safe_join(self.base_dir, "users", owner_id)
        if not user_dir.exists():
            return 0
        count = sum(1 for p in user_dir.rglob("*") if p.is_file())
        shutil.rmtree(user_dir, ignore_errors=True)
        return count


class S3ObjectStorage:
    """
    Production S3 / Cloudflare R2 / MinIO object storage backed by boto3.
    Supports SSE-S3 / SSE-KMS encryption and short-lived presigned PUT/GET URLs.
    """

    def __init__(
        self,
        bucket: Optional[str] = None,
        region: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        kms_key_id: Optional[str] = None,
        client: Any = None,
        cache_dir: Optional[str | Path] = None,
    ):
        settings = get_settings()
        self.bucket = bucket or settings.s3_bucket
        if not self.bucket:
            raise ValueError("S3_BUCKET must be configured when STORAGE_BACKEND=s3.")
        self.region = region or settings.s3_region
        self.endpoint_url = endpoint_url if endpoint_url is not None else settings.s3_endpoint_url
        self.kms_key_id = kms_key_id if kms_key_id is not None else settings.s3_kms_key_id
        self.cache_dir = Path(cache_dir or (Path(settings.private_storage_dir) / "_s3_cache")).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        if client is not None:
            self._s3 = client
        else:
            import boto3
            from botocore.config import Config

            kwargs: Dict[str, Any] = {
                "region_name": self.region,
                "config": Config(signature_version="s3v4", retries={"max_attempts": 3, "mode": "standard"}),
            }
            if self.endpoint_url:
                kwargs["endpoint_url"] = self.endpoint_url
            ak = aws_access_key_id if aws_access_key_id is not None else settings.s3_access_key_id
            sk = aws_secret_access_key if aws_secret_access_key is not None else settings.s3_secret_access_key
            if ak and sk:
                kwargs["aws_access_key_id"] = ak
                kwargs["aws_secret_access_key"] = sk
            self._s3 = boto3.client("s3", **kwargs)

    def _sse_args(self) -> Dict[str, str]:
        if self.kms_key_id:
            return {"ServerSideEncryption": "aws:kms", "SSEKMSKeyId": self.kms_key_id}
        return {"ServerSideEncryption": "AES256"}

    def put_file(self, local_src: str | Path, owner_id: str, category: str, filename: str) -> str:
        storage_key = _build_key(owner_id, category, filename)
        self._s3.upload_file(str(local_src), self.bucket, storage_key, ExtraArgs=self._sse_args())
        return storage_key

    def put_bytes(self, content: bytes, owner_id: str, category: str, filename: str) -> str:
        storage_key = _build_key(owner_id, category, filename)
        self._s3.put_object(Bucket=self.bucket, Key=storage_key, Body=content, **self._sse_args())
        return storage_key

    def get_bytes(self, storage_key: str, expected_owner_id: Optional[str] = None) -> bytes:
        if expected_owner_id is not None:
            sanitize_identifier(expected_owner_id, "owner_id")
            if not storage_key.startswith(f"users/{expected_owner_id}/"):
                raise PermissionError("Storage key does not belong to user.")
        resp = self._s3.get_object(Bucket=self.bucket, Key=storage_key)
        return resp["Body"].read()

    def get_local_path(self, storage_key: str, expected_owner_id: Optional[str] = None) -> Path:
        if expected_owner_id is not None:
            sanitize_identifier(expected_owner_id, "owner_id")
            if not storage_key.startswith(f"users/{expected_owner_id}/"):
                raise PermissionError("Storage key does not belong to user.")
        clean_parts = [p for p in storage_key.replace("\\", "/").split("/") if p]
        if not clean_parts:
            raise ValueError("Empty storage key.")
        local_dest = safe_join(self.cache_dir, *clean_parts)
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        self._s3.download_file(self.bucket, storage_key, str(local_dest))
        return local_dest

    def generate_signed_download_url(
        self,
        storage_key: str,
        owner_id: str,
        ttl_sec: Optional[int] = None,
    ) -> str:
        sanitize_identifier(owner_id, "owner_id")
        if not storage_key.startswith(f"users/{owner_id}/"):
            raise PermissionError("Storage key does not belong to user.")
        ttl = int(ttl_sec or get_settings().signed_url_ttl_sec)
        return str(
            self._s3.generate_presigned_url(
                ClientMethod="get_object",
                Params={"Bucket": self.bucket, "Key": storage_key},
                ExpiresIn=ttl,
            )
        )

    def generate_presigned_upload_url(
        self,
        owner_id: str,
        category: str,
        filename: str,
        content_type: str = "video/mp4",
        ttl_sec: Optional[int] = None,
    ) -> Dict[str, Any]:
        storage_key = _build_key(owner_id, category, filename)
        ttl = int(ttl_sec or get_settings().signed_url_ttl_sec)
        sse_args = self._sse_args()
        params: Dict[str, Any] = {
            "Bucket": self.bucket,
            "Key": storage_key,
            "ContentType": content_type,
            **sse_args,
        }
        url = str(
            self._s3.generate_presigned_url(
                ClientMethod="put_object",
                Params=params,
                ExpiresIn=ttl,
            )
        )
        signed_headers: Dict[str, str] = {"Content-Type": content_type}
        if "ServerSideEncryption" in sse_args:
            signed_headers["x-amz-server-side-encryption"] = sse_args["ServerSideEncryption"]
        if "SSEKMSKeyId" in sse_args:
            signed_headers["x-amz-server-side-encryption-aws-kms-key-id"] = sse_args["SSEKMSKeyId"]
        return {
            "backend": "s3",
            "method": "PUT",
            "upload_url": url,
            "object_key": storage_key,
            "content_type": content_type,
            "expires_in": ttl,
            "headers": signed_headers,
        }

    def delete_object(self, storage_key: str) -> None:
        self._s3.delete_object(Bucket=self.bucket, Key=storage_key)

    def delete_user_objects(self, owner_id: str) -> int:
        sanitize_identifier(owner_id, "owner_id")
        prefix = f"users/{owner_id}/"
        deleted = 0
        continuation: Optional[str] = None
        while True:
            kwargs: Dict[str, Any] = {"Bucket": self.bucket, "Prefix": prefix}
            if continuation:
                kwargs["ContinuationToken"] = continuation
            resp = self._s3.list_objects_v2(**kwargs)
            objs = resp.get("Contents", [])
            if objs:
                self._s3.delete_objects(
                    Bucket=self.bucket,
                    Delete={"Objects": [{"Key": o["Key"]} for o in objs], "Quiet": True},
                )
                deleted += len(objs)
            if not resp.get("IsTruncated"):
                break
            continuation = resp.get("NextContinuationToken")
        return deleted


# Backwards-compatible alias used across existing modules and tests
PrivateObjectStorage = LocalObjectStorage


def build_object_storage() -> LocalObjectStorage | S3ObjectStorage:
    """Factory selecting S3ObjectStorage when STORAGE_BACKEND=s3, else LocalObjectStorage."""
    settings = get_settings()
    if settings.storage_backend.lower() in {"s3", "r2", "minio"}:
        return S3ObjectStorage()
    return LocalObjectStorage()
