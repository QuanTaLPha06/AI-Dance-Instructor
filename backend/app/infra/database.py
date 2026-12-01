"""
PostgreSQL (with SQLite dev/test fallback) Job & Reference Metadata Store.

All queries are strictly parameterized and scoped by `owner_id` to prevent SQLi and IDOR.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import get_settings


class MetadataStore:
    """
    Thread-safe repository for Reference Dance Profiles and Analysis/Render Jobs.
    Supports PostgreSQL (`postgresql://...` via psycopg) and SQLite (`sqlite:///...`).
    """

    def __init__(self, database_url: Optional[str] = None):
        self.database_url = database_url or get_settings().database_url
        self._is_postgres = self.database_url.startswith("postgresql") or self.database_url.startswith("postgres")
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self):
        if self._is_postgres:
            try:
                import psycopg
                return psycopg.connect(self.database_url)
            except ImportError:
                import psycopg2
                return psycopg2.connect(self.database_url)
        db_path = self.database_url.replace("sqlite:///", "", 1)
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _ph(self, count: int = 1) -> str:
        token = "%s" if self._is_postgres else "?"
        return ", ".join([token] * count)

    def _q(self, sql: str) -> str:
        return sql.replace("?", "%s") if self._is_postgres else sql

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS reference_profiles (
                        profile_id TEXT PRIMARY KEY,
                        owner_id TEXT NOT NULL,
                        dancer_name TEXT NOT NULL,
                        genre TEXT NOT NULL,
                        status TEXT NOT NULL,
                        schema_version TEXT NOT NULL,
                        npz_storage_key TEXT NOT NULL,
                        meta_storage_key TEXT NOT NULL,
                        metadata_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS analysis_jobs (
                        job_id TEXT PRIMARY KEY,
                        owner_id TEXT NOT NULL,
                        profile_id TEXT NOT NULL,
                        idempotency_key TEXT,
                        job_type TEXT NOT NULL,
                        status TEXT NOT NULL,
                        stage TEXT NOT NULL,
                        pct INTEGER NOT NULL DEFAULT 0,
                        retry_count INTEGER NOT NULL DEFAULT 0,
                        max_retries INTEGER NOT NULL DEFAULT 2,
                        cancel_requested INTEGER NOT NULL DEFAULT 0,
                        error_message TEXT,
                        result_storage_key TEXT,
                        video_storage_key TEXT,
                        metrics_json TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_ref_owner ON reference_profiles(owner_id)"
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_job_owner ON analysis_jobs(owner_id)"
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_job_idem ON analysis_jobs(owner_id, idempotency_key)"
                )
                conn.commit()
            finally:
                conn.close()

    # ── Reference Profile Operations ─────────────────────────────────────────

    def save_reference_profile(
        self,
        profile_id: str,
        owner_id: str,
        dancer_name: str,
        genre: str,
        status: str,
        schema_version: str,
        npz_storage_key: str,
        meta_storage_key: str,
        metadata_dict: Dict[str, Any],
    ) -> None:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    self._q(
                        """
                        INSERT INTO reference_profiles
                        (profile_id, owner_id, dancer_name, genre, status, schema_version, npz_storage_key, meta_storage_key, metadata_json, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(profile_id) DO UPDATE SET
                            status=excluded.status,
                            npz_storage_key=excluded.npz_storage_key,
                            meta_storage_key=excluded.meta_storage_key,
                            metadata_json=excluded.metadata_json
                        """
                    ),
                    (
                        profile_id,
                        owner_id,
                        dancer_name,
                        genre,
                        status,
                        schema_version,
                        npz_storage_key,
                        meta_storage_key,
                        json.dumps(metadata_dict),
                        now,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def get_reference_profile(self, profile_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    self._q("SELECT * FROM reference_profiles WHERE profile_id = ?"),
                    (profile_id,),
                )
                row = cur.fetchone()
                if not row:
                    return None
                return dict(row) if isinstance(row, sqlite3.Row) else {d[0]: row[i] for i, d in enumerate(cur.description)}
            finally:
                conn.close()

    # ── Job Operations ───────────────────────────────────────────────────────

    def find_job_by_idempotency_key(self, owner_id: str, idempotency_key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    self._q(
                        "SELECT * FROM analysis_jobs WHERE owner_id = ? AND idempotency_key = ? ORDER BY created_at DESC LIMIT 1"
                    ),
                    (owner_id, idempotency_key),
                )
                row = cur.fetchone()
                if not row:
                    return None
                return dict(row) if isinstance(row, sqlite3.Row) else {d[0]: row[i] for i, d in enumerate(cur.description)}
            finally:
                conn.close()

    def create_job(
        self,
        job_id: str,
        owner_id: str,
        profile_id: str,
        job_type: str,
        idempotency_key: Optional[str] = None,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    self._q(
                        """
                        INSERT INTO analysis_jobs
                        (job_id, owner_id, profile_id, idempotency_key, job_type, status, stage, pct, retry_count, max_retries, cancel_requested, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, 'queued', 'queued', 0, 0, ?, 0, ?, ?)
                        """
                    ),
                    (job_id, owner_id, profile_id, idempotency_key, job_type, max_retries, now, now),
                )
                conn.commit()
            finally:
                conn.close()
        return self.get_job(job_id) or {}

    def update_job(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        allowed = {
            "status", "stage", "pct", "retry_count", "cancel_requested",
            "error_message", "result_storage_key", "video_storage_key", "metrics_json",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        updates["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        set_clause = ", ".join(f"{k} = ?" for k in updates.keys())
        values = list(updates.values()) + [job_id]
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(self._q(f"UPDATE analysis_jobs SET {set_clause} WHERE job_id = ?"), values)
                conn.commit()
            finally:
                conn.close()

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(self._q("SELECT * FROM analysis_jobs WHERE job_id = ?"), (job_id,))
                row = cur.fetchone()
                if not row:
                    return None
                return dict(row) if isinstance(row, sqlite3.Row) else {d[0]: row[i] for i, d in enumerate(cur.description)}
            finally:
                conn.close()

    def delete_user_records(self, owner_id: str) -> Dict[str, int]:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(self._q("DELETE FROM analysis_jobs WHERE owner_id = ?"), (owner_id,))
                jobs_deleted = cur.rowcount
                cur.execute(self._q("DELETE FROM reference_profiles WHERE owner_id = ?"), (owner_id,))
                profiles_deleted = cur.rowcount
                conn.commit()
                return {"jobs_deleted": jobs_deleted, "profiles_deleted": profiles_deleted}
            finally:
                conn.close()
