# OpenRouter Investigation, Live Verification & Backend Integration Report

**Date:** 2026-12-07  
**Key Verified:** `OPENROUTER_API_KEY` (`sk-or-v1...f57d`, masked — raw key never logged or stored)  
**Verification Artifact:** `backend/data/openrouter_verification.json`  
**Verification Script:** `backend/scripts/verify_openrouter.py`

---

## 1. Root Cause Analysis: Why `OPENROUTER_API_KEY` Was Unused

Inspection of the `d:\aidance` repository revealed four compounding reasons why `OPENROUTER_API_KEY` in `d:\aidance\.env` was completely inactive prior to this upgrade:

1. **`.env` was never loaded by the backend:** `python-dotenv` was installed in `venv`, yet neither `backend/app/core/config.py` nor `backend/app/main.py` called `load_dotenv()`. Environment variables declared in `d:\aidance\.env` were invisible to `SecuritySettings` unless manually exported in the shell.
2. **No OpenRouter HTTP client existed:** Zero modules across `backend/` or `frontend/` read `OPENROUTER_API_KEY` or made requests to `https://openrouter.ai/api/v1`.
3. **Feedback engine LLM hook was unwired:** `DanceFeedbackEngine.__init__(llm_phrasing_fn=None)` in `backend/app/pipeline/dance_feedback_engine.py` exposed an optional phrasing callback, but all three production callers (`DanceCriticismEngine`, `two_stage_routes.py`, and `worker_pool.py`) instantiated `DanceFeedbackEngine()` with no callback.
4. **Visual correction used Hugging Face, not OpenRouter:** `QwenImageToImageEngine` (`backend/app/pipeline/qwen_pose_corrector.py`) checks `HF_TOKEN` (unset in `.env`) and falls back to local Pillow visual overlays; it is an image-to-image model integration separate from OpenRouter text coaching.

---

## 2. Live OpenRouter API Verification Results

Live checks were executed with `d:\aidance\venv\Scripts\python.exe scripts/verify_openrouter.py` from `d:\aidance\backend` (using `requests.Session` against `https://openrouter.ai/api/v1`):

| Check / Model | Endpoint | HTTP Status | Latency (ms) | Success | Response Valid | Key / Usage Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Auth Key Check | `GET https://openrouter.ai/api/v1/auth/key` | `200` | `48.11` (2nd probe) / `608.17` (1st probe) | Yes | N/A | Key `sk-or-v1...f57d` active (`is_free_tier: true`, `limit: null`) |
| `google/gemini-2.0-flash-001` (configured default) | `POST https://openrouter.ai/api/v1/chat/completions` | `404` | — | No | No | `http_404:google/gemini-2.0-flash-001 is no longer available on OpenRouter: no provider serves this model anymore.` |
| `openai/gpt-4o-mini` (verified fallback) | `POST https://openrouter.ai/api/v1/chat/completions` | `200` | `1680.02` | Yes | **Yes** | `prompt_tokens: 201`, `completion_tokens: 31`, `total_tokens: 232`, `cost: $0.00004875` |

### Sample Live Coaching Outputs (`openai/gpt-4o-mini`)
- **Single-Correction Probe Output:**
  > `"At 1.2s, extend your right elbow from 82.0° to 110.0° to achieve the correct Hastak reach."`
- **Live `DanceFeedbackEngine` Integration Check (`3520.33 ms` total for 2 corrections + holistic summary):**
  - `used_llm_phrasing`: `true`
  - `coach_summary_generated`: `true`
  - `llm_model_used`: `"openai/gpt-4o-mini"`
  - `llm_fallback_reason`: `null`
  - **Left Knee Correction (`150.0° -> 115.0°` at `2.4s`):**
    > `"At 2.4s, increase your left knee bend from 150.0° to 115.0° to achieve a balanced half-sit stance."`
  - **Right Elbow Correction (`82.0° -> 110.0°` at `1.2s`):**
    > `"At 1.2s, extend your right elbow to reach 110° for a cleaner Hastak phrase, correcting the current 82° position."`
  - **Holistic `coach_summary`:**
    > `"Great job achieving an overall score of 76.5% with strong alignment confidence at 91.0%. Focus on correcting the left knee angle at 2.4 seconds and the right elbow angle at 1.2 seconds to enhance your movement accuracy and maintain proper posture. Keep working on your rhythm, aiming to improve your beat alignment score of 72.0% for a more cohesive performance."`

### Operational Finding on Default Model
`google/gemini-2.0-flash-001` (currently set as default in `backend/app/core/config.py`) is no longer served on OpenRouter (`HTTP 404`). To guarantee zero disruption when `OPENROUTER_ENABLED=true` is used without an explicit `OPENROUTER_MODEL` override, `OpenRouterCoachClient` (via `get_enabled_openrouter_client()`) automatically falls back on HTTP `404` to `openai/gpt-4o-mini` (or `meta-llama/llama-3.3-70b-instruct`), promoting the working model for the remainder of the job. Setting `OPENROUTER_MODEL=openai/gpt-4o-mini` in `.env` avoids the initial 404 round-trip.

---

## 3. Backend Architecture & Bounded Coaching Design

### 3.1 `OpenRouterCoachClient` (`backend/app/infra/openrouter_client.py`)
- Uses `requests.Session` (avoiding `httpx`, which is absent from the project `venv`).
- Provides `verify_key_and_completion()`, `phrase_correction(payload)`, `build_phrasing_fn()`, and `generate_session_summary(feedback, comparison)`.
- **Numeric Fidelity Guard (`validate_phrasing_numeric_fidelity`, `validate_summary_numeric_fidelity`):**
  - Verifies that LLM phrasing does not fabricate or contradict measured angles, target angles, angular deviations, or timestamps, and does not hallucinate unrequested canonical joint names.
  - Verifies that `coach_summary` cites only grounded metrics from `ComparisonReport` and `DanceFeedbackReport` and respects `UNDETECTED` segments.
  - Rejects empty responses, refusal boilerplate, or ungrounded numbers and cleanly triggers deterministic fallback.

### 3.2 Bounded Top-K Phrasing & Per-Job Circuit Breaker (`backend/app/pipeline/dance_feedback_engine.py`)
- `DanceFeedbackReport` adds backward-compatible optional fields:
  - `coach_summary: Optional[str] = None`
  - `llm_model_used: Optional[str] = None`
  - `llm_fallback_reason: Optional[str] = None`
- **No per-event LLM calls:** `DanceFeedbackEngine.generate_feedback()` constructs all `timestamped_correction_events` deterministically first, preventing 50–140+ sequential LLM calls per video.
- **Top-K Bounded Calls + Cache:** Only the prioritized top-K `immediate_corrections` (`max_immediate_corrections=8`) are eligible for LLM phrasing, with an in-job cache keyed by `(joint_name, direction, severity)` (adapting angle/timestamp tokens safely on cache hits), plus at most 1 call to `llm_summary_fn` for `coach_summary`.
- **Per-Job Circuit Breaker:** On the first exception, timeout, HTTP `401`/`402`/`429`/`5xx`, empty output, or Numeric Fidelity Guard rejection, the circuit breaker trips immediately for the remainder of the job, records `llm_fallback_reason`, skips further LLM calls (including `coach_summary`), and preserves all deterministic biomechanical cues and numeric scores.

### 3.3 Gated Production Wiring
OpenRouter coaching is wired into:
- `backend/app/engines/dance_criticism.py` (`DanceCriticismEngine`)
- `backend/app/infra/two_stage_routes.py` (`_run_compare_job`; also updated `_run_reference_job` to use `get_settings().max_video_duration_sec`)
- `backend/app/infra/worker_pool.py` (`HardenedPipelineCoordinator._run_inference_and_render`)

All automatic wiring is strictly gated by `settings.openrouter_enabled and not os.getenv("PYTEST_CURRENT_TEST")` so offline `pytest` runs and `OPENROUTER_ENABLED=false` baseline runs remain 100% deterministic.

---

## 4. Fallback & Offline Verification

1. **Invalid Key / HTTP 401 Fallback Check (inside `scripts/verify_openrouter.py`):**
   - `used_llm_phrasing`: `false`
   - `coach_summary`: `null`
   - `llm_fallback_reason`: `"OpenRouterFallbackError: http_401:User not found."`
   - `immediate_corrections_count`: `2` (all deterministic cues preserved)
   - `overall_score_preserved`: `true`
2. **`DanceCriticismEngine` Smoke Test with `OPENROUTER_ENABLED=true` (outside `pytest`):**
   - Confirmed HTTP `404` on `google/gemini-2.0-flash-001` promoted cleanly to `openai/gpt-4o-mini` (`used_llm: True`, `model: openai/gpt-4o-mini`, `fallback: None`, `has_summary: True`).
3. **Offline Deterministic Test Suite (`pytest`):**
   - Command: `d:\aidance\venv\Scripts\python.exe -m pytest tests/test_dance_feedback_engine.py tests/test_evaluation_benchmark.py tests/test_audit_regressions.py -v`
   - Result: **12 passed in 8.73s** (`0` failures, `0` live external calls).
