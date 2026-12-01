# AiDance Production Deployment & Security Guide

## 1. Required Environment Variables

In `AIDANCE_ENV=production`, the application enforces strict startup validation via `SecuritySettings.validate_production_secrets()` (`backend/app/core/config.py`):

| Variable | Requirement | Description |
| :--- | :--- | :--- |
| `AIDANCE_ENV` | `production` | Enables strict secret & PostgreSQL validation. |
| `AIDANCE_JWT_SECRET` | $\ge 32$ chars random | HS256 JWT signing secret (never commit to git). |
| `AIDANCE_SIGNING_SECRET` | $\ge 32$ chars random | HMAC-SHA256 secret for short-lived download URLs. |
| `DATABASE_URL` | `postgresql://...` | PostgreSQL DSN for `reference_profiles` and `analysis_jobs`. |
| `REDIS_URL` | `redis://...` | Redis DSN for distributed rate limiting & Celery broker. |
| `STORAGE_BACKEND` | `s3` or `local_private` | Private object storage backend (never public web root). |
| `PRIVATE_STORAGE_DIR` | Private volume path | Isolated directory for private vault storage. |
| `MAX_UPLOAD_BYTES` | `104857600` (100 MB) | Streaming upload byte limit. |
| `MAX_VIDEO_DURATION_SEC` | `30.0` | Maximum allowed reference/student video duration. |
| `MAX_INFERENCE_WORKERS` | `2` | Bounded concurrency for AI pose inference pool. |
| `MAX_RENDER_WORKERS` | `2` | Bounded concurrency for FFmpeg rendering pool. |
| `JOB_TIMEOUT_SEC` | `180` | Hard timeout per inference/rendering job. |
| `SIGNED_URL_TTL_SEC` | `300` | Expiration window for signed download URLs. |
| `FFMPEG_THREADS` | `2` | CPU thread cap for sandboxed FFmpeg workers. |

---

## 2. Security Architecture Controls

1. **Authentication & Authorization**: All `/api/v1/secure/*` endpoints require a valid Bearer JWT (`get_current_user`) and enforce per-user resource ownership (`assert_resource_owner`) to prevent cross-user IDOR.
2. **Untrusted Media & FFmpeg Sandboxing**:
   - Uploads are streamed in 1 MB chunks with immediate `413` termination if `MAX_UPLOAD_BYTES` is exceeded.
   - Magic-byte signatures and `ffprobe` codec/dimension/duration checks run before any AI or FFmpeg processing.
   - `run_sandboxed_ffmpeg()` forbids `shell=True`, disables network protocols via `-protocol_whitelist file,pipe`, disables stdin (`-nostdin`), caps `-threads`, and enforces `JOB_TIMEOUT_SEC`.
3. **Path Traversal & SSRF Prevention**: `safe_join()` canonicalizes paths and verifies containment; `validate_external_url_no_ssrf()` blocks loopback, RFC1918 private networks, link-local metadata IPs (`169.254.169.254`), and non-HTTP(S) schemes.
4. **Data Privacy & Retention**:
   - Rendered MP4s and JSON reports are stored in private per-user storage (`users/<user_id>/...`) and served only via HMAC-signed short-lived URLs.
   - `DELETE /api/v1/secure/users/me/data` purges all user database records and private storage objects.
   - `ComparisonVideoRenderer.cleanup_expired_outputs()` enforces retention limits.
   - `audit_logger.py` and `redact_sensitive()` strip tokens, signatures, and internal filesystem paths from logs and 500 error responses.
