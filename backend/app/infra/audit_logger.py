"""
Structured Audit Logging & Resource Consumption Monitoring.

Automatically redacts credentials, signed URLs, and internal filesystem paths.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from typing import Any, Dict, Generator, Optional

from app.core.config import redact_sensitive

_audit_logger = logging.getLogger("aidance.audit")
if not _audit_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    _audit_logger.addHandler(_handler)
    _audit_logger.setLevel(logging.INFO)


def log_audit_event(
    event: str,
    user_id: Optional[str],
    resource_type: str,
    resource_id: Optional[str],
    status: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Emits a sanitized, structured JSON audit log record."""
    safe_meta: Dict[str, Any] = {}
    if metadata:
        for k, v in metadata.items():
            if any(s in k.lower() for s in ("secret", "token", "password", "credential", "signed_url")):
                safe_meta[k] = "[REDACTED]"
            else:
                safe_meta[k] = redact_sensitive(str(v)) if isinstance(v, str) else v

    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "event": event,
        "user_id": user_id or "anonymous",
        "resource_type": resource_type,
        "resource_id": resource_id,
        "status": status,
        "metadata": safe_meta,
    }
    _audit_logger.info(json.dumps(record))
    return record


@contextmanager
def track_resource_usage() -> Generator[Dict[str, float], None, None]:
    """Measures wall-clock duration and CPU time for inference/rendering tasks."""
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    metrics: Dict[str, float] = {}
    try:
        yield metrics
    finally:
        metrics["wall_time_ms"] = round((time.perf_counter() - t_wall0) * 1000.0, 2)
        metrics["cpu_time_ms"] = round((time.process_time() - t_cpu0) * 1000.0, 2)
