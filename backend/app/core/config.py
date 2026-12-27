"""
Secure Environment Variable & Secret Management for AiDance.
"""

from __future__ import annotations

import os
import re
import secrets
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional in stripped environments
    load_dotenv = None


def _load_project_dotenv() -> None:
    if load_dotenv is not None:
        env_path = Path(__file__).resolve().parents[3] / ".env"
        load_dotenv(env_path, override=False)


_load_project_dotenv()


class SecuritySettings(BaseModel):
    env: str = Field(default_factory=lambda: os.getenv("AIDANCE_ENV", "development").lower())
    jwt_secret: str = Field(
        default_factory=lambda: os.getenv("AIDANCE_JWT_SECRET") or secrets.token_hex(32)
    )
    signing_secret: str = Field(
        default_factory=lambda: os.getenv("AIDANCE_SIGNING_SECRET") or secrets.token_hex(32)
    )
    database_url: str = Field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL",
            f"sqlite:///{Path(__file__).resolve().parents[2] / 'data' / 'aidance_meta.db'}",
        )
    )
    redis_url: Optional[str] = Field(default_factory=lambda: os.getenv("REDIS_URL"))
    storage_backend: str = Field(default_factory=lambda: os.getenv("STORAGE_BACKEND", "local_private"))
    private_storage_dir: str = Field(
        default_factory=lambda: os.getenv(
            "PRIVATE_STORAGE_DIR",
            str(Path(__file__).resolve().parents[2] / "data" / "private_storage"),
        )
    )

    # Authentication & Token Lifetimes
    access_token_ttl_sec: int = Field(default_factory=lambda: int(os.getenv("ACCESS_TOKEN_TTL_SEC", "900")))
    refresh_token_ttl_sec: int = Field(default_factory=lambda: int(os.getenv("REFRESH_TOKEN_TTL_SEC", str(14 * 86400))))
    cookie_secure: bool = Field(
        default_factory=lambda: os.getenv("AIDANCE_COOKIE_SECURE", "").lower() in {"1", "true", "yes"}
        or os.getenv("AIDANCE_ENV", "development").lower() == "production"
    )
    enable_legacy_visual_corrector: bool = Field(
        default_factory=lambda: os.getenv("ENABLE_LEGACY_VISUAL_CORRECTOR", "false").lower() in {"1", "true", "yes"}
    )

    # S3 / R2 Object Storage
    s3_bucket: Optional[str] = Field(default_factory=lambda: os.getenv("S3_BUCKET"))
    s3_region: str = Field(default_factory=lambda: os.getenv("S3_REGION", "us-east-1"))
    s3_endpoint_url: Optional[str] = Field(default_factory=lambda: os.getenv("S3_ENDPOINT_URL"))
    s3_access_key_id: Optional[str] = Field(default_factory=lambda: os.getenv("S3_ACCESS_KEY_ID"))
    s3_secret_access_key: Optional[str] = Field(default_factory=lambda: os.getenv("S3_SECRET_ACCESS_KEY"))
    s3_kms_key_id: Optional[str] = Field(default_factory=lambda: os.getenv("S3_KMS_KEY_ID"))

    # Database Pooling
    db_pool_min_size: int = Field(default_factory=lambda: int(os.getenv("DB_POOL_MIN_SIZE", "2")))
    db_pool_max_size: int = Field(default_factory=lambda: int(os.getenv("DB_POOL_MAX_SIZE", "20")))

    # Upload & Media Limits
    max_upload_bytes: int = Field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_BYTES", str(250 * 1024 * 1024))))
    max_image_upload_bytes: int = Field(default_factory=lambda: int(os.getenv("MAX_IMAGE_UPLOAD_BYTES", str(10 * 1024 * 1024))))
    max_video_duration_sec: float = Field(default_factory=lambda: float(os.getenv("MAX_VIDEO_DURATION_SEC", "30.0")))

    # Rate Limiting & Throttling
    rate_limit_per_min: int = Field(default_factory=lambda: int(os.getenv("RATE_LIMIT_PER_MIN", "60")))
    upload_rate_limit_per_min: int = Field(default_factory=lambda: int(os.getenv("UPLOAD_RATE_LIMIT_PER_MIN", "10")))

    # Bounded Concurrency & Timeouts
    max_inference_workers: int = Field(default_factory=lambda: int(os.getenv("MAX_INFERENCE_WORKERS", "2")))
    max_render_workers: int = Field(default_factory=lambda: int(os.getenv("MAX_RENDER_WORKERS", "2")))
    job_timeout_sec: int = Field(default_factory=lambda: int(os.getenv("JOB_TIMEOUT_SEC", "180")))
    signed_url_ttl_sec: int = Field(default_factory=lambda: int(os.getenv("SIGNED_URL_TTL_SEC", "300")))

    # FFmpeg Sandboxing Limits
    ffmpeg_threads: int = Field(default_factory=lambda: int(os.getenv("FFMPEG_THREADS", "2")))
    ffmpeg_max_mem_mb: int = Field(default_factory=lambda: int(os.getenv("FFMPEG_MAX_MEM_MB", "1024")))

    # OpenRouter LLM Coaching Integration
    openrouter_api_key: Optional[str] = Field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY"))
    openrouter_base_url: str = Field(
        default_factory=lambda: os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    )
    openrouter_model: str = Field(
        default_factory=lambda: os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    )
    openrouter_timeout_sec: float = Field(
        default_factory=lambda: float(os.getenv("OPENROUTER_TIMEOUT_SEC", "15.0"))
    )
    openrouter_enabled: bool = Field(
        default_factory=lambda: (
            os.getenv("OPENROUTER_ENABLED", "false").lower() in {"1", "true", "yes"}
            and not os.getenv("PYTEST_CURRENT_TEST")
        )
    )

    # Google OAuth / Identity Services Sign-In
    google_client_id: Optional[str] = Field(
        default_factory=lambda: (os.getenv("GOOGLE_CLIENT_ID") or os.getenv("NEXT_PUBLIC_GOOGLE_CLIENT_ID") or "").strip() or None
    )

    # Free Qwen Space Defaults (no payment card required)
    qwen_provider_mode: str = Field(
        default_factory=lambda: (os.getenv("QWEN_PROVIDER_MODE") or "free_spaces").strip().lower()
    )
    qwen_anypose_space: str = Field(
        default_factory=lambda: (os.getenv("QWEN_ANYPOSE_SPACE") or "linoyts/Qwen-Image-Edit-2511-AnyPose").strip()
    )
    qwen_fast_space: str = Field(
        default_factory=lambda: (os.getenv("QWEN_FAST_SPACE") or "linoyts/Qwen-Image-Edit-2511-Fast").strip()
    )

    def validate_production_secrets(self) -> None:
        if self.env == "production":
            if not os.getenv("AIDANCE_JWT_SECRET") or len(self.jwt_secret) < 32:
                raise RuntimeError("AIDANCE_JWT_SECRET must be set (>= 32 chars) in production.")
            if not os.getenv("AIDANCE_SIGNING_SECRET") or len(self.signing_secret) < 32:
                raise RuntimeError("AIDANCE_SIGNING_SECRET must be set (>= 32 chars) in production.")
            if self.database_url.startswith("sqlite"):
                raise RuntimeError("PostgreSQL DATABASE_URL is required in production.")


@lru_cache(maxsize=1)
def get_settings() -> SecuritySettings:
    _load_project_dotenv()
    return SecuritySettings()


_REDACT_PATTERNS = [
    (re.compile(r"(sig|token|secret|password|api_key|aws_secret_access_key)=[^&\s]+", re.I), r"\1=[REDACTED]"),
    (re.compile(r"Bearer\s+[A-Za-z0-9\-_\.]+", re.I), "Bearer [REDACTED]"),
    (re.compile(r"sk-or-v1-[A-Za-z0-9\-_]+"), "[REDACTED]"),
    (re.compile(r"AIza[A-Za-z0-9\-_]+"), "[REDACTED]"),
    (re.compile(r"[A-Za-z]:\\[^\s\"']+"), "[INTERNAL_PATH]"),
    (re.compile(r"/(?:tmp|var|home|app|etc|data)/[^\s\"']+"), "[INTERNAL_PATH]"),
]


def redact_sensitive(text: str) -> str:
    """Strips credentials, signed URL signatures, and internal filesystem paths from logs."""
    out = str(text)
    for pattern, repl in _REDACT_PATTERNS:
        out = pattern.sub(repl, out)
    return out
