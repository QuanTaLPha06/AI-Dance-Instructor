"""
OpenRouter LLM Coaching Client with Bounded Latency, Numeric Fidelity Guard & Clean Fallback.

Uses `requests.Session` (never `httpx`). Respects `settings.openrouter_enabled` and
suppresses automatic runtime wiring whenever `PYTEST_CURRENT_TEST` is set.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import requests
from pydantic import BaseModel

from app.core.config import get_settings, redact_sensitive

if TYPE_CHECKING:
    from app.pipeline.dance_comparison_engine import ComparisonReport
    from app.pipeline.dance_feedback_engine import DanceFeedbackReport

logger = logging.getLogger("aidance.openrouter_client")

LLMPhrasingFn = Callable[[Dict[str, Any]], str]

CANONICAL_JOINTS: Tuple[str, ...] = (
    "left_elbow",
    "right_elbow",
    "left_knee",
    "right_knee",
    "left_hip",
    "right_hip",
    "spine_torso",
)

_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?)\s*(°|deg|degrees?|%|s|sec|seconds?)?",
    re.IGNORECASE,
)

_REFUSAL_MARKERS = (
    "as an ai",
    "i cannot",
    "i'm sorry, i cannot",
    "i am unable to",
)


class OpenRouterFallbackError(RuntimeError):
    """Raised internally by phrasing callbacks so DanceFeedbackEngine trips its circuit breaker."""


class OpenRouterVerificationResult(BaseModel):
    endpoint: str
    model: str
    http_status: Optional[int]
    latency_ms: float
    success: bool
    response_valid: bool
    key_masked: str
    error: Optional[str] = None
    sample_output_preview: Optional[str] = None
    auth_http_status: Optional[int] = None
    auth_latency_ms: Optional[float] = None
    usage: Optional[Dict[str, Any]] = None
    key_info: Optional[Dict[str, Any]] = None


def mask_api_key(api_key: Optional[str]) -> str:
    """Returns a non-sensitive masked preview such as 'sk-or-v1...f57d'."""
    if not api_key:
        return "[UNSET]"
    stripped = api_key.strip()
    if len(stripped) > 12:
        return f"{stripped[:8]}...{stripped[-4:]}"
    if len(stripped) >= 6:
        return f"{stripped[:3]}...{stripped[-2:]}"
    return "***"


def _numbers_match(candidate: float, allowed: Iterable[float], tol: float = 0.6) -> bool:
    for ref in allowed:
        if abs(candidate - float(ref)) <= tol:
            return True
    return False


def validate_phrasing_numeric_fidelity(
    text: str,
    payload: Dict[str, Any],
) -> Tuple[bool, Optional[str]]:
    """
    Ensures LLM-phrased correction cue:
    - Is non-empty, concise, and not a refusal/error message.
    - Does not invent or contradict measured/target angles or timestamps.
    - Does not hallucinate a different canonical joint name.
    """
    if not isinstance(text, str) or not text.strip():
        return False, "empty_response"

    cleaned = " ".join(text.strip().split())
    if len(cleaned) < 8 or len(cleaned) > 600:
        return False, f"invalid_length:{len(cleaned)}"

    lower = cleaned.lower()
    for marker in _REFUSAL_MARKERS:
        if marker in lower:
            return False, "refusal_boilerplate"

    target_joint = str(payload.get("joint_name", "")).lower().strip()
    for joint in CANONICAL_JOINTS:
        if joint == target_joint:
            continue
        human_joint = joint.replace("_", " ")
        if joint in lower or human_joint in lower:
            return False, f"hallucinated_joint:{joint}"

    angle_candidates: List[float] = []
    for k in ("student_angle", "reference_angle", "angular_deviation"):
        val = payload.get(k)
        if isinstance(val, (int, float)):
            angle_candidates.append(float(val))

    time_candidates: List[float] = []
    for k in ("timestamp", "reference_timestamp"):
        val = payload.get(k)
        if isinstance(val, (int, float)):
            time_candidates.append(float(val))

    all_allowed = angle_candidates + time_candidates

    for num_str, unit in _NUMBER_TOKEN_RE.findall(cleaned):
        val = float(num_str)
        u = (unit or "").lower()
        if u in {"°", "deg", "degree", "degrees"}:
            if not _numbers_match(val, angle_candidates, tol=0.6):
                return False, f"ungrounded_angle:{num_str}{unit}"
        elif u in {"s", "sec", "second", "seconds"}:
            if not _numbers_match(val, time_candidates, tol=0.2):
                return False, f"ungrounded_timestamp:{num_str}{unit}"
        elif u == "%":
            return False, f"unexpected_percentage:{num_str}%"
        else:
            if not _numbers_match(val, all_allowed, tol=0.6):
                return False, f"ungrounded_number:{num_str}"

    return True, None


def _collect_grounded_report_numbers(
    feedback: "DanceFeedbackReport",
    comparison: "ComparisonReport",
) -> Tuple[Set[float], Set[float]]:
    """Collects (all_numeric_metrics, timestamp_metrics) grounded in ComparisonReport & DanceFeedbackReport."""
    metrics: Set[float] = set()
    timestamps: Set[float] = set()

    op = comparison.overall_performance
    metrics.update(
        [
            op.overall_score,
            op.movement_accuracy_score,
            op.alignment_confidence_score,
            op.reference_duration_sec,
            op.student_duration_sec,
            op.tempo_ratio,
        ]
    )
    timestamps.update([op.reference_duration_sec, op.student_duration_sec])

    sp = comparison.spatial_similarity
    metrics.update(
        [
            sp.normalized_geometry_score,
            sp.mean_procrustes_disparity,
            sp.camera_relative_trajectory_score,
            sp.mean_camera_position_error,
        ]
    )

    bo = comparison.body_orientation
    metrics.update(
        [
            bo.orientation_similarity_score,
            bo.mean_torso_facing_error_deg,
            bo.mean_torso_lean_error_deg,
            bo.max_torso_facing_error_deg,
        ]
    )

    ra = comparison.rhythm_alignment
    metrics.update(
        [
            ra.rhythm_score,
            ra.dtw_tempo_score,
            ra.kinematic_peak_alignment_score,
        ]
    )
    if ra.beat_alignment_score is not None:
        metrics.add(ra.beat_alignment_score)
    if ra.mean_beat_offset_sec is not None:
        metrics.add(ra.mean_beat_offset_sec)
        timestamps.add(ra.mean_beat_offset_sec)

    ta = comparison.temporal_alignment
    metrics.update(
        [
            ta.dtw_distance,
            ta.mean_phase_lag_sec,
            ta.max_abs_phase_lag_sec,
            ta.start_time_offset_sec,
            ta.tempo_ratio,
            float(ta.total_aligned_pairs),
            float(ta.valid_aligned_pairs),
        ]
    )
    timestamps.update([ta.mean_phase_lag_sec, ta.max_abs_phase_lag_sec, ta.start_time_offset_sec])

    cs = comparison.confidence_scores
    metrics.update(
        [
            cs.overall_confidence,
            cs.student_valid_frame_ratio,
            cs.student_valid_frame_ratio * 100.0,
            cs.reference_valid_frame_ratio,
            cs.reference_valid_frame_ratio * 100.0,
            cs.mean_student_landmark_confidence,
            cs.mean_student_landmark_confidence * 100.0,
            cs.valid_aligned_pair_ratio,
            cs.valid_aligned_pair_ratio * 100.0,
            float(cs.occluded_frames_excluded),
        ]
    )

    for j in comparison.joint_angle_deviations:
        metrics.update(
            [
                j.mean_deviation_deg,
                j.max_deviation_deg,
                j.p95_deviation_deg,
                j.within_tolerance_ratio,
                j.within_tolerance_ratio * 100.0,
            ]
        )

    for je in comparison.joint_specific_errors:
        metrics.update([je.mean_deviation_deg, je.max_deviation_deg])

    for seg in comparison.movement_specific_scores:
        metrics.update(
            [
                float(seg.segment_id),
                float(seg.segment_id + 1),
                seg.spatial_score,
                seg.joint_score,
                seg.orientation_score,
                seg.segment_similarity_score,
                seg.ref_start_time_sec,
                seg.ref_end_time_sec,
                seg.student_start_time_sec,
                seg.student_end_time_sec,
            ]
        )
        timestamps.update(
            [
                seg.ref_start_time_sec,
                seg.ref_end_time_sec,
                seg.student_start_time_sec,
                seg.student_end_time_sec,
            ]
        )

    for item in feedback.immediate_corrections:
        metrics.update(
            [
                item.reference_angle,
                item.student_angle,
                item.angular_deviation,
                item.timestamp,
                item.reference_timestamp,
                item.confidence,
                item.confidence * 100.0,
            ]
        )
        timestamps.update([item.timestamp, item.reference_timestamp])

    metrics.update(
        [
            float(len(feedback.immediate_corrections)),
            float(len(feedback.movement_specific_corrections)),
            float(len(feedback.practice_recommendations)),
        ]
    )
    return metrics, timestamps


def validate_summary_numeric_fidelity(
    text: str,
    feedback: "DanceFeedbackReport",
    comparison: "ComparisonReport",
) -> Tuple[bool, Optional[str]]:
    """Validates that the holistic coaching summary does not fabricate numeric metrics or timestamps."""
    if not isinstance(text, str) or not text.strip():
        return False, "empty_summary"

    cleaned = " ".join(text.strip().split())
    if len(cleaned) < 20 or len(cleaned) > 1800:
        return False, f"invalid_summary_length:{len(cleaned)}"

    lower = cleaned.lower()
    for marker in _REFUSAL_MARKERS:
        if marker in lower:
            return False, "refusal_boilerplate"

    all_metrics, timestamps = _collect_grounded_report_numbers(feedback, comparison)

    for num_str, unit in _NUMBER_TOKEN_RE.findall(cleaned):
        val = float(num_str)
        u = (unit or "").lower()
        if u in {"s", "sec", "second", "seconds"}:
            if not _numbers_match(val, timestamps.union(all_metrics), tol=0.25):
                return False, f"ungrounded_summary_timestamp:{num_str}{unit}"
        elif u in {"°", "deg", "degree", "degrees", "%"}:
            if not _numbers_match(val, all_metrics, tol=0.6):
                return False, f"ungrounded_summary_metric:{num_str}{unit}"
        else:
            # Allow small positive ordinal/count numbers 1..5 in structured prose, require match otherwise
            if val < 0.0 or val > 5.0 or "." in num_str:
                if not _numbers_match(val, all_metrics, tol=0.6):
                    return False, f"ungrounded_summary_number:{num_str}"

    return True, None


class OpenRouterCoachClient:
    """
    Production-hardened OpenRouter client using `requests.Session`.
    Provides:
    - Key & chat completion live verification (`verify_key_and_completion`).
    - Bounded phrasing callback (`build_phrasing_fn`, `phrase_correction`) with Numeric Fidelity Guard.
    - Holistic session summary generation (`generate_session_summary`).
    """

    DEFAULT_FALLBACK_MODELS: Tuple[str, ...] = (
        "openai/gpt-4o-mini",
        "meta-llama/llama-3.3-70b-instruct",
    )

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_sec: Optional[float] = None,
        session: Optional[requests.Session] = None,
        fallback_models: Optional[Tuple[str, ...]] = None,
    ):
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.openrouter_api_key
        raw_base = base_url if base_url is not None else settings.openrouter_base_url
        self.base_url = raw_base.rstrip("/")
        self.model = model if model is not None else settings.openrouter_model
        self.timeout_sec = float(timeout_sec if timeout_sec is not None else settings.openrouter_timeout_sec)
        self._explicit_session = session
        self._thread_local = threading.local()
        self.fallback_models: Tuple[str, ...] = tuple(fallback_models or ())
        self.last_error: Optional[str] = None
        self.last_usage: Optional[Dict[str, Any]] = None

    @property
    def session(self) -> requests.Session:
        """Thread-local requests.Session so concurrent workers never share mutable connection state."""
        if self._explicit_session is not None:
            return self._explicit_session
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            self._thread_local.session = sess
        return sess

    @session.setter
    def session(self, value: requests.Session) -> None:
        self._explicit_session = value

    @property
    def masked_key(self) -> str:
        return mask_api_key(self.api_key)

    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key.strip())

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://aidance.local",
            "X-Title": "AiDance AI Dance Instructor",
        }

    def _chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        max_tokens: int = 180,
        temperature: float = 0.2,
    ) -> Tuple[int, float, str, Optional[Dict[str, Any]]]:
        """
        Executes POST {base_url}/chat/completions and returns
        (status_code, latency_ms, content_text, usage_dict).
        Raises OpenRouterFallbackError on HTTP failure, timeout, network error, or malformed response.
        """
        if not self.is_configured():
            raise OpenRouterFallbackError("openrouter_api_key_unset")

        target_model = model or self.model
        endpoint = f"{self.base_url}/chat/completions"
        body = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        t0 = time.perf_counter()
        try:
            resp = self.session.post(
                endpoint,
                headers=self._headers(),
                json=body,
                timeout=self.timeout_sec,
            )
        except requests.Timeout as exc:
            raise OpenRouterFallbackError(f"timeout:{self.timeout_sec}s") from exc
        except requests.RequestException as exc:
            raise OpenRouterFallbackError(f"request_error:{redact_sensitive(str(exc))}") from exc

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        status = int(resp.status_code)

        if status != 200:
            snippet = ""
            try:
                err_json = resp.json()
                err_obj = err_json.get("error") if isinstance(err_json, dict) else None
                if isinstance(err_obj, dict) and err_obj.get("message"):
                    snippet = str(err_obj["message"])[:160]
                else:
                    snippet = str(err_json)[:160]
            except Exception:
                snippet = (resp.text or "")[:160]
            raise OpenRouterFallbackError(f"http_{status}:{redact_sensitive(snippet)}")

        try:
            data = resp.json()
        except ValueError as exc:
            raise OpenRouterFallbackError("invalid_json_response") from exc

        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices or not isinstance(choices, list):
            raise OpenRouterFallbackError("missing_choices_in_response")

        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise OpenRouterFallbackError("empty_completion_content")

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
        self.last_usage = usage
        return status, latency_ms, content.strip(), usage

    def verify_key_and_completion(self, model_override: Optional[str] = None) -> OpenRouterVerificationResult:
        """
        Live check against:
        1) GET {base_url}/auth/key
        2) POST {base_url}/chat/completions with a structured dance-coaching prompt.
        """
        target_model = model_override or self.model
        auth_endpoint = f"{self.base_url}/auth/key"
        chat_endpoint = f"{self.base_url}/chat/completions"

        if not self.is_configured():
            return OpenRouterVerificationResult(
                endpoint=auth_endpoint,
                model=target_model,
                http_status=None,
                latency_ms=0.0,
                success=False,
                response_valid=False,
                key_masked=self.masked_key,
                error="OPENROUTER_API_KEY is not configured.",
            )

        auth_status: Optional[int] = None
        auth_latency_ms: float = 0.0
        key_info: Optional[Dict[str, Any]] = None

        t_auth = time.perf_counter()
        try:
            auth_resp = self.session.get(
                auth_endpoint,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=self.timeout_sec,
            )
            auth_latency_ms = round((time.perf_counter() - t_auth) * 1000.0, 2)
            auth_status = int(auth_resp.status_code)
            if auth_status == 200:
                try:
                    raw_auth = auth_resp.json()
                    data_obj = raw_auth.get("data", raw_auth) if isinstance(raw_auth, dict) else {}
                    if isinstance(data_obj, dict):
                        key_info = {
                            k: data_obj[k]
                            for k in ("label", "limit", "limit_remaining", "usage", "is_free_tier", "rate_limit")
                            if k in data_obj
                        }
                except ValueError:
                    key_info = None
            else:
                return OpenRouterVerificationResult(
                    endpoint=auth_endpoint,
                    model=target_model,
                    http_status=auth_status,
                    latency_ms=auth_latency_ms,
                    success=False,
                    response_valid=False,
                    key_masked=self.masked_key,
                    auth_http_status=auth_status,
                    auth_latency_ms=auth_latency_ms,
                    error=f"Auth key check failed with HTTP {auth_status}: {redact_sensitive(auth_resp.text[:160])}",
                )
        except requests.RequestException as exc:
            auth_latency_ms = round((time.perf_counter() - t_auth) * 1000.0, 2)
            return OpenRouterVerificationResult(
                endpoint=auth_endpoint,
                model=target_model,
                http_status=None,
                latency_ms=auth_latency_ms,
                success=False,
                response_valid=False,
                key_masked=self.masked_key,
                auth_http_status=None,
                auth_latency_ms=auth_latency_ms,
                error=f"Auth key network failure: {redact_sensitive(str(exc))}",
            )

        probe_payload = {
            "movement_name": "Kathak Hastak Phrase #1",
            "joint_name": "right_elbow",
            "reference_angle": 110.0,
            "student_angle": 82.0,
            "angular_deviation": 28.0,
            "severity": "severe",
            "confidence": 0.91,
            "timestamp": 1.2,
            "deterministic_cue": "Extend your right elbow cleanly to match the instructor's Hastak reach (82° -> 110°).",
        }
        messages = self._build_phrasing_messages(probe_payload, genre="Kathak Classical Dance")

        try:
            chat_status, chat_latency_ms, content, usage = self._chat_completion(
                messages=messages,
                model=target_model,
                max_tokens=120,
                temperature=0.2,
            )
            valid, invalid_reason = validate_phrasing_numeric_fidelity(content, probe_payload)
            return OpenRouterVerificationResult(
                endpoint=chat_endpoint,
                model=target_model,
                http_status=chat_status,
                latency_ms=chat_latency_ms,
                success=True,
                response_valid=valid,
                key_masked=self.masked_key,
                error=None if valid else f"response_validation_failed:{invalid_reason}",
                sample_output_preview=content[:240],
                auth_http_status=auth_status,
                auth_latency_ms=auth_latency_ms,
                usage=usage,
                key_info=key_info,
            )
        except OpenRouterFallbackError as exc:
            err_str = str(exc)
            parsed_status: Optional[int] = None
            m = re.match(r"http_(\d+):", err_str)
            if m:
                parsed_status = int(m.group(1))
            return OpenRouterVerificationResult(
                endpoint=chat_endpoint,
                model=target_model,
                http_status=parsed_status,
                latency_ms=0.0,
                success=False,
                response_valid=False,
                key_masked=self.masked_key,
                error=err_str,
                auth_http_status=auth_status,
                auth_latency_ms=auth_latency_ms,
                key_info=key_info,
            )

    @staticmethod
    def _build_phrasing_messages(payload: Dict[str, Any], genre: Optional[str] = None) -> List[Dict[str, str]]:
        genre_label = genre or payload.get("genre") or "dance"
        system_prompt = (
            "You are an expert dance coach converting biomechanical measurements into a single concise, "
            "actionable correction sentence. "
            "STRICT RULES: "
            "1) Use ONLY the exact provided angle numbers and timestamp from the input; do NOT invent, round differently, "
            "or introduce any other numbers, percentages, or counts. "
            "2) Refer ONLY to the specified target joint; do NOT name other joints. "
            "3) Keep to 1 concise sentence (max 32 words)."
        )
        user_prompt = (
            f"Genre: {genre_label}\n"
            f"Movement: {payload.get('movement_name')}\n"
            f"Target Joint: {payload.get('joint_name')}\n"
            f"Student Angle: {payload.get('student_angle')}°\n"
            f"Reference Angle: {payload.get('reference_angle')}°\n"
            f"Deviation: {payload.get('angular_deviation')}°\n"
            f"Severity: {payload.get('severity')}\n"
            f"Timestamp: {payload.get('timestamp')}s\n"
            f"Deterministic Cue: {payload.get('deterministic_cue')}\n"
            "Rewrite as one motivating, biomechanically accurate coaching sentence preserving the numbers."
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _request_phrasing(self, payload: Dict[str, Any]) -> str:
        messages = self._build_phrasing_messages(payload)
        try:
            _, _, content, _ = self._chat_completion(messages=messages, max_tokens=110, temperature=0.2)
        except OpenRouterFallbackError as exc:
            if not str(exc).startswith("http_404:") or not self.fallback_models:
                raise
            content = ""
            last_exc: OpenRouterFallbackError = exc
            for fb_model in self.fallback_models:
                if fb_model == self.model:
                    continue
                try:
                    _, _, content, _ = self._chat_completion(
                        messages=messages, model=fb_model, max_tokens=110, temperature=0.2
                    )
                    logger.info("openrouter_model_promoted_after_404", extra={"from": self.model, "to": fb_model})
                    self.model = fb_model
                    break
                except OpenRouterFallbackError as fb_exc:
                    last_exc = fb_exc
            else:
                raise last_exc
        valid, reason = validate_phrasing_numeric_fidelity(content, payload)
        if not valid:
            raise OpenRouterFallbackError(f"numeric_fidelity_rejected:{reason}")
        self.last_error = None
        return content

    def phrase_correction(self, payload: Dict[str, Any]) -> str:
        """
        Converts a validated biomechanical payload into natural-language coaching phrasing.
        Always falls back cleanly to `payload['deterministic_cue']` on any API/validation failure.
        """
        fallback = str(payload.get("deterministic_cue", ""))
        try:
            return self._request_phrasing(payload)
        except OpenRouterFallbackError as exc:
            self.last_error = str(exc)
            logger.warning("openrouter_phrasing_fallback", extra={"reason": self.last_error})
            return fallback
        except Exception as exc:
            self.last_error = f"unexpected:{redact_sensitive(str(exc))}"
            logger.warning("openrouter_phrasing_fallback", extra={"reason": self.last_error})
            return fallback

    def build_phrasing_fn(self) -> Optional[LLMPhrasingFn]:
        """
        Returns a phrasing callback for DanceFeedbackEngine.
        Raises OpenRouterFallbackError on failure so DanceFeedbackEngine trips its per-job circuit breaker
        and falls back cleanly to deterministic cues.
        """
        if not self.is_configured():
            return None

        def _fn(payload: Dict[str, Any]) -> str:
            try:
                return self._request_phrasing(payload)
            except OpenRouterFallbackError as exc:
                self.last_error = str(exc)
                raise

        return _fn

    def generate_batched_coaching(
        self,
        items_payload: List[Dict[str, Any]],
        feedback: "DanceFeedbackReport",
        comparison: "ComparisonReport",
        previous_take_summary: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Consolidates all correction phrasing, the holistic session summary, AND
        take-over-take memory progress into 1 structured JSON LLM call per job.
        Every returned string is individually validated with numeric-fidelity guards;
        any invalid item falls back cleanly to its deterministic cue.
        """
        if not self.is_configured():
            self.last_error = "openrouter_api_key_unset"
            return None

        op = comparison.overall_performance
        ra = comparison.rhythm_alignment
        bo = comparison.body_orientation
        compact_items = [
            {
                "index": p["index"],
                "joint": p["joint_name"],
                "movement": p["movement_name"],
                "student_deg": p["student_angle"],
                "target_deg": p["reference_angle"],
                "dev_deg": p["angular_deviation"],
                "severity": p["severity"],
                "time_s": p["timestamp"],
                "beat": p.get("beat_number"),
                "cue": p["deterministic_cue"],
            }
            for p in items_payload
        ]
        system_prompt = (
            "You are an expert choreography coach. Respond ONLY with a valid JSON object matching:\n"
            '{"corrections": {"0": "..."}, "summary": "...", "resolved_from_last_take": [], "persistent_focus_areas": []}\n'
            "Rules: (1) Keep every number exact (do not invent percentages or angles). "
            "(2) Refer only to each item's joint_name in its correction sentence (<=32 words). "
            "(3) Summary must be 2-3 concise sentences grounded solely in provided metrics. "
            "(4) If previous_take is provided, populate resolved_from_last_take (prior errors now improved) "
            "and persistent_focus_areas (recurring errors with escalated drill cues). Otherwise return empty lists."
        )
        prompt_obj: Dict[str, Any] = {
            "song_name": feedback.song_name,
            "take_number": feedback.take_number,
            "genre": feedback.genre,
            "overall_score": round(op.overall_score, 1),
            "movement_accuracy_score": round(op.movement_accuracy_score, 1),
            "alignment_confidence_score": round(op.alignment_confidence_score, 1),
            "rhythm_score": round(ra.rhythm_score, 1),
            "torso_facing_error_deg": round(bo.mean_torso_facing_error_deg, 1),
            "torso_lean_error_deg": round(bo.mean_torso_lean_error_deg, 1),
            "items": compact_items,
        }
        if previous_take_summary:
            prompt_obj["previous_take"] = {
                "take_number": previous_take_summary.get("take_number"),
                "overall_score": previous_take_summary.get("overall_score"),
                "top_corrections": (previous_take_summary.get("top_corrections") or [])[:3],
            }
        user_prompt = json.dumps(prompt_obj)
        try:
            _, _, raw_content, _ = self._chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=850,
                temperature=0.2,
            )
            cleaned = raw_content.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
            parsed = json.loads(cleaned)
            if not isinstance(parsed, dict):
                self.last_error = "batch_invalid_json_type"
                return None

            valid_corrections: Dict[str, str] = {}
            raw_corrs = parsed.get("corrections") or {}
            if isinstance(raw_corrs, dict):
                for p in items_payload:
                    key = str(p["index"])
                    cand = raw_corrs.get(key)
                    if isinstance(cand, str):
                        ok, _ = validate_phrasing_numeric_fidelity(cand, p)
                        if ok:
                            valid_corrections[key] = cand.strip()

            valid_summary: Optional[str] = None
            raw_sum = parsed.get("summary")
            if isinstance(raw_sum, str):
                ok_s, _ = validate_summary_numeric_fidelity(raw_sum, feedback, comparison)
                if ok_s:
                    valid_summary = raw_sum.strip()

            def _clean_memory_list(raw_list: Any) -> List[str]:
                if not isinstance(raw_list, list):
                    return []
                out: List[str] = []
                for entry in raw_list[:4]:
                    if isinstance(entry, str) and 8 <= len(entry.strip()) <= 260:
                        out.append(entry.strip())
                return out

            self.last_error = None
            return {
                "corrections": valid_corrections,
                "summary": valid_summary,
                "resolved_from_last_take": _clean_memory_list(parsed.get("resolved_from_last_take")),
                "persistent_focus_areas": _clean_memory_list(parsed.get("persistent_focus_areas")),
            }
        except Exception as exc:
            self.last_error = f"batch_error:{redact_sensitive(str(exc))}"
            logger.warning("openrouter_batch_fallback", extra={"reason": self.last_error})
            return None

    def generate_session_summary(
        self,
        feedback: "DanceFeedbackReport",
        comparison: "ComparisonReport",
    ) -> Optional[str]:
        """
        Generates a holistic 2-3 sentence coaching summary grounded strictly in ComparisonReport
        and DanceFeedbackReport facts. Returns None cleanly on any error or numeric-fidelity failure.
        """
        if not self.is_configured():
            self.last_error = "openrouter_api_key_unset"
            return None

        op = comparison.overall_performance
        ra = comparison.rhythm_alignment
        bo = comparison.body_orientation
        top_corrections = [
            (
                f"{c.movement_name} ({c.timestamp:.1f}s): {c.joint_name} "
                f"{c.student_angle:.0f}° vs target {c.reference_angle:.0f}° "
                f"(dev {c.angular_deviation:.0f}°, {c.severity})"
            )
            for c in feedback.immediate_corrections[:4]
        ]
        undetected_segs = [
            f"Segment {s.segment_id + 1} ({s.student_time_range[0]:.1f}s-{s.student_time_range[1]:.1f}s)"
            for s in feedback.movement_specific_corrections
            if s.assessment_status == "UNDETECTED"
        ]

        system_prompt = (
            "You are a master dance instructor writing a concise 2-3 sentence post-session coaching summary. "
            "STRICT RULES: "
            "1) Cite ONLY numbers explicitly provided in the session metrics (scores, angles, timestamps). "
            "Do NOT invent any new numbers or percentages. "
            "2) NEVER claim errors in UNDETECTED segments. "
            "3) Highlight overall performance, top biomechanical priority, and rhythm/posture focus."
        )
        user_prompt = (
            f"Genre: {feedback.genre}\n"
            f"Overall Score: {op.overall_score:.1f}%, Movement Accuracy: {op.movement_accuracy_score:.1f}%, "
            f"Alignment Confidence: {op.alignment_confidence_score:.1f}%\n"
            f"Rhythm Score: {ra.rhythm_score:.1f}%, Beat Alignment: "
            f"{f'{ra.beat_alignment_score:.1f}%' if ra.beat_alignment_score is not None else 'N/A'}\n"
            f"Torso Facing Error: {bo.mean_torso_facing_error_deg:.1f}°, "
            f"Torso Lean Error: {bo.mean_torso_lean_error_deg:.1f}°\n"
            f"Top Corrections: {top_corrections if top_corrections else ['None (clean execution)']}\n"
            f"Undetected Segments (do not penalize): {undetected_segs if undetected_segs else ['None']}\n"
            "Write a clear, encouraging 2-3 sentence coaching summary."
        )

        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            try:
                _, _, content, _ = self._chat_completion(
                    messages=messages,
                    max_tokens=220,
                    temperature=0.2,
                )
            except OpenRouterFallbackError as exc:
                if not str(exc).startswith("http_404:") or not self.fallback_models:
                    raise
                content = ""
                last_exc: OpenRouterFallbackError = exc
                for fb_model in self.fallback_models:
                    if fb_model == self.model:
                        continue
                    try:
                        _, _, content, _ = self._chat_completion(
                            messages=messages,
                            model=fb_model,
                            max_tokens=220,
                            temperature=0.2,
                        )
                        logger.info("openrouter_model_promoted_after_404", extra={"from": self.model, "to": fb_model})
                        self.model = fb_model
                        break
                    except OpenRouterFallbackError as fb_exc:
                        last_exc = fb_exc
                else:
                    raise last_exc
            valid, reason = validate_summary_numeric_fidelity(content, feedback, comparison)
            if not valid:
                self.last_error = f"summary_numeric_fidelity_rejected:{reason}"
                logger.warning("openrouter_summary_fallback", extra={"reason": self.last_error})
                return None
            self.last_error = None
            return content
        except OpenRouterFallbackError as exc:
            self.last_error = str(exc)
            logger.warning("openrouter_summary_fallback", extra={"reason": self.last_error})
            return None
        except Exception as exc:
            self.last_error = f"unexpected:{redact_sensitive(str(exc))}"
            logger.warning("openrouter_summary_fallback", extra={"reason": self.last_error})
            return None


def get_enabled_openrouter_client(settings_override: Optional[Any] = None) -> Optional[OpenRouterCoachClient]:
    """
    Returns an initialized OpenRouterCoachClient ONLY when `settings.openrouter_enabled` is True,
    `PYTEST_CURRENT_TEST` is unset, and `OPENROUTER_API_KEY` is configured.
    """
    if os.getenv("PYTEST_CURRENT_TEST"):
        return None
    settings = settings_override if settings_override is not None else get_settings()
    if not settings.openrouter_enabled:
        return None
    client = OpenRouterCoachClient(
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        model=settings.openrouter_model,
        timeout_sec=settings.openrouter_timeout_sec,
        fallback_models=OpenRouterCoachClient.DEFAULT_FALLBACK_MODELS,
    )
    if not client.is_configured():
        return None
    return client
