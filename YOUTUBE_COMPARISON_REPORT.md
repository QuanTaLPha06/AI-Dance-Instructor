# AiDance YouTube Dance-Video Pair Comparison Report (Baseline vs. Improved)

**Date:** 2026-12-07  
**Genre / Standard:** `kathak` (`kathak_hastak` — Kathak Classical Dance & Teaching Engine)  
**Baseline Artifact:** `d:\aidance\backend\data\youtube_eval\baseline_results.json` (`OPENROUTER_ENABLED=false`)  
**Improved Artifact:** `d:\aidance\backend\data\youtube_eval\improved_results.json` (`OPENROUTER_ENABLED=true`, `OPENROUTER_MODEL=openai/gpt-4o-mini`)  
**Comparison Videos:** `baseline_comparison.mp4` & `improved_comparison.mp4` (validated via `ffprobe`)

---

## 1. YouTube Video Pair & Normalized Clip Metadata

Both `--mode baseline` and `--mode improved` evaluated the **identical** locally cached CFR H.264/AAC MP4 clips under `d:\aidance\backend\data\youtube_eval\clips\`, trimmed to the matching climax choreography phrase of *Mohe Rang Do Laal* (*Bajirao Mastani*).

| Attribute | Reference Video (Original Movie Choreography) | Student Video (Dancer Cover) |
| --- | --- | --- |
| **YouTube URL** | `https://www.youtube.com/watch?v=XU3eFkY1BTI` | `https://www.youtube.com/watch?v=nbSVRLSQ_B8` |
| **Video ID** | `XU3eFkY1BTI` | `nbSVRLSQ_B8` |
| **Title** | *Mohe Rang Do Laal - Official Video Song \| Deepika Padukone \| Bajirao Mastani \| Shreya Ghoshal* | *Mohe Rang Do Laal - Kathak Dance Cover* |
| **Channel** | Sony Music India | Nayantara Parpia |
| **Original Duration** | `221 s` | `251 s` |
| **Trim Window (`ffmpeg`)** | `-ss 140.0 -t 16.0` | `-ss 152.68 -t 16.0` |
| **Audio Sync Cross-Correlation** | Onset cross-correlation `r = 0.996`, lag `+12.68 s` | Synchronized to reference phrase |
| **Cached Clip Path** | `backend/data/youtube_eval/clips/ref_clip.mp4` | `backend/data/youtube_eval/clips/stu_clip.mp4` |
| **`ffprobe` Container / Size** | `mov,mp4,m4a,3gp,3g2,mj2` (`8,375,554` bytes, `4,187,777 bps`) | `mov,mp4,m4a,3gp,3g2,mj2` (`5,700,013` bytes, `2,850,006 bps`) |
| **`ffprobe` Video Stream** | `h264` (High), `yuv420p`, `1280x720`, `30/1` CFR (`480` frames), `16.0 s` | `h264` (High), `yuv420p`, `1280x720`, `30/1` CFR (`480` frames), `16.0 s` |
| **`ffprobe` Audio Stream** | `aac`, `44100 Hz`, stereo (`2` ch) | `aac`, `44100 Hz`, stereo (`2` ch) |

### Rendered Comparison MP4 Validation (`ffprobe`)

| Output Artifact | Format / Codec | Resolution & FPS | Duration / Frames | Audio Stream | File Size | `probe_score` |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline_comparison.mp4` | MP4 (`h264` High / `yuv420p`) | `960x528`, `15/1` fps | `16.0 s` (`240` video frames, `258` DTW pairs) | `aac` LC `44100 Hz` stereo (student audio) | `4,344,079` bytes | `100` |
| `improved_comparison.mp4` | MP4 (`h264` High / `yuv420p`) | `960x528`, `15/1` fps | `16.0 s` (`240` video frames, `254` DTW pairs) | `aac` LC `44100 Hz` stereo (student audio) | `4,346,450` bytes | `100` |

---

## 2. Baseline vs. Improved Quantitative Comparison

### 2.1 Pose Tracking & Visibility (Stage 1, Stage 2 & Sampled CV Analyzer)

| Metric | Baseline (Ref / Stu) | Improved (Ref / Stu) | Delta (Ref / Stu) |
| --- | --- | --- | --- |
| **YOLO Active (`yolo_available`)** | `true` | `true` | — |
| **Sequence Total Sampled Frames** (`15 fps`) | `240` / `240` | `240` / `240` | `0` / `0` |
| **Valid Frames** | `234` / `240` | `233` / `240` | `-1` / `0` |
| **Valid Frame Ratio (`valid_frame_ratio`)** | `0.9750` / `1.0000` | `0.9708` / `1.0000` | `-0.0042` / `0.0000` |
| **Mean Landmark Confidence** | `0.6174` / `0.8317` | `0.6358` / `0.8245` | **`+0.0184`** / `-0.0072` |
| **Occluded / Interpolated Frames** | `6` / `0` | `7` / `0` | `+1` / `0` |
| **YOLO Detection Rate** | `0.9667` / `1.0000` | `0.9667` / `1.0000` | `0.0000` / `0.0000` |
| **Mean YOLO Confidence (Detected)** | `0.7917` / `0.8584` | `0.7834` / `0.8584` | `-0.0083` / `0.0000` |
| **CV Analyzer (`24` frames, `15.967s` span) — YOLO Det. Rate** | `1.0000` / `1.0000` | `1.0000` / `1.0000` | `0.0000` / `0.0000` |
| **CV Analyzer — Mean YOLO Conf. (Detected)** | `0.8034` / `0.8528` | `0.7883` / `0.8528` | `-0.0151` / `0.0000` |
| **CV Analyzer — MediaPipe Det. Rate** | `1.0000` / `1.0000` | `1.0000` / `1.0000` | `0.0000` / `0.0000` |
| **CV Analyzer — Mean Landmark Conf. (All)** | `0.5980` / `0.8453` | `0.6464` / `0.8292` | **`+0.0484`** / `-0.0161` |
| **CV Analyzer — Mean Core Landmark Conf.** | `0.6021` / `0.7614` | `0.5867` / `0.7392` | `-0.0154` / `-0.0222` |
| **CV Analyzer — Mean Joint Deviation** | `37.127°` / `42.028°` | `35.511°` / `39.112°` | **`-1.616°`** / **`-2.916°`** |
| **CV Analyzer — Mean Frame Accuracy** | `43.73%` / `39.21%` | `46.02%` / `41.77%` | **`+2.29%`** / **`+2.56%`** |

> **Diagnostic Note:** In the CV Analyzer (`KinematicDeviationAnalyzer`), `spine_torso` was completely missing in Baseline (`0` samples) and is now computed in Improved (`6/24` Ref samples, `16/24` Stu samples) thanks to `_resolve_spine_torso_points()`. Meanwhile, YOLO-guided `+15%` ROI cropping raised Reference MediaPipe landmark confidence (`+0.0484` on CV Analyzer, `+0.0184` on Stage 1 sequence) and improved frame accuracy against the `kathak_hastak` standard on both clips.

### 2.2 Joint-Angle Stability Across All 7 Canonical Joints (Reference & Student)

YOLO-guided primary-dancer ROI cropping combined with zero-phase Savitzky-Golay smoothing across contiguous valid runs (`window_length=5, polyorder=2`) reduced frame-to-frame angular jitter on **all 7 joints for both dancers**:

| Joint | Ref `std_deg` (Base → Imp) | Ref `mean_frame_jitter_deg` (Base → Imp) | Ref Jitter Change | Stu `std_deg` (Base → Imp) | Stu `mean_frame_jitter_deg` (Base → Imp) | Stu Jitter Change |
| --- | --- | --- | --- | --- | --- | --- |
| `left_knee` | `48.182°` → `35.106°` | `35.887°` → `16.294°` | **`-54.6%`** | `26.353°` → `25.042°` | `10.919°` → `7.682°` | **`-29.6%`** |
| `right_knee` | `48.008°` → `38.411°` | `32.686°` → `15.353°` | **`-53.0%`** | `27.820°` → `24.508°` | `12.748°` → `7.522°` | **`-41.0%`** |
| `left_elbow` | `37.823°` → `36.370°` | `24.521°` → `12.997°` | **`-47.0%`** | `27.001°` → `29.617°` | `9.053°` → `7.321°` | **`-19.1%`** |
| `right_elbow` | `36.109°` → `35.111°` | `20.945°` → `11.731°` | **`-44.0%`** | `28.309°` → `28.818°` | `8.022°` → `6.904°` | **`-13.9%`** |
| `left_hip` | `42.625°` → `34.827°` | `29.523°` → `14.459°` | **`-51.0%`** | `27.049°` → `22.938°` | `9.687°` → `7.421°` | **`-23.4%`** |
| `right_hip` | `44.733°` → `36.555°` | `30.402°` → `13.055°` | **`-57.1%`** | `27.087°` → `22.479°` | `12.904°` → `7.276°` | **`-43.6%`** |
| `spine_torso` | `37.989°` → `30.347°` | `23.023°` → `8.908°` | **`-61.3%`** | `14.827°` → `12.321°` | `6.850°` → `4.545°` | **`-33.6%`** |

### 2.3 Alignment, Orientation, Rhythm & Scoring Breakdown

| Metric | Baseline (`OPENROUTER_ENABLED=false`) | Improved (`OPENROUTER_ENABLED=true`) | Delta / Interpretation |
| --- | --- | --- | --- |
| **`overall_score`** | `34.15` | **`51.64`** | **`+17.49`** |
| **`movement_accuracy_score`** | `34.15` | **`51.64`** | **`+17.49`** |
| **`alignment_confidence_score`** | `95.21` | `94.92` | `-0.29` |
| **`normalized_geometry_score`** | `15.84` | **`27.30`** | **`+11.46`** |
| **`mean_procrustes_disparity`** | `0.33663` | **`0.29080`** | **`-0.04583` (`-13.6%`)** |
| **`camera_relative_trajectory_score`** | `57.46` | **`58.36`** | **`+0.90`** |
| **`orientation_similarity_score`** | `41.06` | `39.77` | `-1.29` |
| **`mean_torso_facing_error_deg`** | `51.32°` | `54.84°` | `+3.52°` |
| **`mean_torso_lean_error_deg`** | `11.92°` | **`10.90°`** | **`-1.02°`** |
| **`dtw_distance`** | `8629.6141` | **`536.9725`** | **`-93.8%`** (scale-calibrated features) |
| **`dtw_tempo_score`** | `23.73` | **`65.70`** | **`+41.97`** |
| **`mean_phase_lag_sec`** | `+0.5698 s` | **`-0.2564 s`** | **`-55.0%`** abs lag |
| **`max_abs_phase_lag_sec`** | `1.2000 s` | **`0.5334 s`** | **`-55.6%`** |
| **`rhythm_score`** | `64.00` | **`84.21`** | **`+20.21`** |
| **`beat_alignment_score`** | `95.20` | **`100.00`** | **`+4.80`** |
| **`mean_beat_offset_sec`** | `0.0574 s` | `0.0814 s` | `+0.0240 s` (all beats within `0.18s` tolerance) |
| **`kinematic_peak_alignment_score`** | `100.00` | `98.20` | `-1.80` (warped via `warp_path` vs. unwarped baseline) |
| **`occluded_frames_excluded`** | `6` | `7` | `+1` |
| **`valid_aligned_pair_ratio`** | `0.9767` (`252/258`) | `0.9724` (`247/254`) | `-0.0043` |
| **`mirror_detected`** | `null` | `false` | Active diagnostic check |

#### Per-Joint Mean / Max / P95 Deviations (`ComparisonReport.joint_angle_deviations`)

| Joint | Baseline Mean / Max / P95 (Severity) | Improved Mean / Max / P95 (Severity) | Mean Delta | Valid Samples (Base → Imp) | Within Tol. (Base → Imp) |
| --- | --- | --- | --- | --- | --- |
| `left_knee` | `40.32°` / `166.87°` / `112.17°` (`CRITICAL`) | `27.94°` / `128.27°` / `75.92°` (`SEVERE`) | **`-12.38°`** | `227` → `217` | `14.10%` → **`17.97%`** |
| `right_knee` | `42.88°` / `146.84°` / `114.64°` (`CRITICAL`) | `28.11°` / `123.06°` / `93.39°` (`SEVERE`) | **`-14.77°`** | `229` → `222` | `14.85%` → **`24.32%`** |
| `left_elbow` | `44.60°` / `125.55°` / `94.68°` (`CRITICAL`) | `45.94°` / `118.47°` / `99.97°` (`CRITICAL`) | `+1.34°` | `251` → `247` | `11.95%` → **`14.17%`** |
| `right_elbow` | `38.22°` / `119.20°` / `88.43°` (`CRITICAL`) | `40.58°` / `110.73°` / `90.96°` (`CRITICAL`) | `+2.36°` | `247` → `243` | `16.19%` → `10.70%` |
| `left_hip` | `38.14°` / `168.21°` / `111.07°` (`CRITICAL`) | `27.78°` / `144.82°` / `73.41°` (`SEVERE`) | **`-10.36°`** | `248` → `244` | `21.37%` → **`24.59%`** |
| `right_hip` | `40.01°` / `136.07°` / `107.17°` (`CRITICAL`) | `27.50°` / `144.87°` / `74.66°` (`SEVERE`) | **`-12.51°`** | `246` → `239` | `16.67%` → **`18.41%`** |
| `spine_torso` | `25.97°` / `175.09°` / `100.27°` (`CRITICAL`) | `11.68°` / `43.28°` / `29.67°` (`MODERATE`) | **`-14.29°`** | `248` → `55` | `35.08%` → **`47.27%`** |

> **Why `spine_torso` improved dramatically (`25.97° -> 11.68°`, max `175.09° -> 43.28°`):** Baseline checked only left-side landmarks `(11, 23, 27)` for `spine_torso` confidence. In *Mohe Rang Do Laal*, cinematic framing and flowing skirts frequently occlude ankles `(27, 28)`, producing noisy `175°` spikes. Milestone 4 gated `spine_torso` across `(11, 12, 23, 24, 27, 28)` requiring valid shoulders, hips, AND ankles—correctly dropping `valid_samples` from `248` to `55` high-confidence frames and eliminating false `175°` errors.

#### Segment Similarity Scores (`movement_specific_scores`)

| Segment | Baseline Time (Ref) → Score | Improved Time (Ref) → Score |
| --- | --- | --- |
| Seg `0` | `0.00–2.00 s` → `6.14%` | `0.00–1.67 s` → `5.66%` |
| Seg `1` | `2.07–3.93 s` → `13.43%` | `1.73–3.27 s` → **`27.56%`** |
| Seg `2` | `4.00–5.40 s` → `50.20%` | `3.33–4.73 s` → `44.50%` |
| Seg `3` | `5.47–6.87 s` → `47.44%` | `4.80–6.73 s` → **`65.25%`** |
| Seg `4` | `6.93–8.33 s` → `42.05%` | `6.80–8.93 s` → `40.34%` |
| Seg `5` | `8.40–9.80 s` → `38.55%` | `9.00–10.93 s` → `37.19%` |
| Seg `6` | `9.87–11.27 s` → `4.30%` | `11.00–12.93 s` → **`55.32%`** |
| Seg `7` | `11.33–12.93 s` → `41.82%` | `13.00–15.93 s` → `11.69%` |
| Seg `8` | `13.00–15.93 s` → `4.38%` | — (8 segments total) |

### 2.4 Stage-by-Stage Latency (`latency_sec`)

| Pipeline Stage | Baseline (`s`) | Improved (`s`) | Delta (`s`) | Notes |
| --- | --- | --- | --- | --- |
| `stage1_reference_ingest` | `50.306` | **`41.719`** | `-8.587` | Faster steady-state ROI MediaPipe |
| `stage2_student_pose_extraction` | `23.304` | `29.133` | `+5.829` | Primary-dancer tracking + Savitzky-Golay smoothing |
| `stage2_dtw_alignment` | `0.274` | `0.265` | `-0.009` | Scale-calibrated 57D FastDTW |
| `stage2_comparison` | `0.251` | `0.269` | `+0.018` | Includes diagnostic mirror check |
| `stage2_feedback_generation` | `0.003` | `8.721` | `+8.718` | Bounded top-K OpenRouter (`openai/gpt-4o-mini`) + summary |
| `stage2_video_rendering` | `15.387` | `19.872` | `+4.485` | Split-screen H.264/AAC MP4 render |
| `cv_analyzer_sampled_eval` | `7.511` | `11.872` | `+4.361` | 24-frame sampled ROI + `spine_torso` eval |
| **`total_end_to_end`** | **`97.045`** | **`112.422`** | **`+15.377`** | Includes live OpenRouter network calls |

---

## 3. Baseline vs. Improved Coaching Feedback Comparison

### 3.1 Operational Note on OpenRouter Model Resolution
- During the initial `--mode improved` run with only `OPENROUTER_ENABLED=true` (when `config.py` still defaulted to `google/gemini-2.0-flash-001` and `run_youtube_pair_eval.py` instantiated `OpenRouterCoachClient` directly without fallback models), OpenRouter returned `HTTP 404` because `google/gemini-2.0-flash-001` is retired. The per-job circuit breaker tripped cleanly on the first call, logged `llm_fallback_reason`, and emitted deterministic cues with `overall_score=51.64` intact.
- Re-running `--mode improved` with `OPENROUTER_ENABLED=true` and `OPENROUTER_MODEL=openai/gpt-4o-mini` (the verified working model from `OPENROUTER_VERIFICATION_REPORT.md`) succeeded with **`openrouter_active: true`**, **`used_llm_phrasing: true`**, **`llm_model_used: "openai/gpt-4o-mini"`**, and **`llm_fallback_reason: null`**.
- **Post-Run Codebase Sync:** Following this evaluation, `backend/app/core/config.py` was updated so `openrouter_model` defaults directly to `"openai/gpt-4o-mini"`, `get_enabled_openrouter_client()` always attaches `DEFAULT_FALLBACK_MODELS`, and `backend/scripts/run_youtube_pair_eval.py` was updated to use `get_enabled_openrouter_client(settings)` (passing `llm_model_name=openrouter_client.model` to `DanceFeedbackEngine`), so `OPENROUTER_ENABLED=true` now works out-of-the-box without needing `OPENROUTER_MODEL`.

### 3.2 Sample Coaching Outputs (Quoted Verbatim)

- **Baseline (`OPENROUTER_ENABLED=false`):**
  - `coach_summary`: `null`
  - `immediate_corrections[0]` (`left_knee` @ `15.333s`):
    > `"Increase your left knee bend to lower into the balanced half-sit stance (163° → 31°)."`
  - `immediate_corrections[1]` (`right_knee` @ `12.0s`):
    > `"Increase your right knee bend to match the instructor's grounded posture (164° → 38°)."`
  - `immediate_corrections[6]` (`right_elbow` @ `0.8s`):
    > `"Extend your right elbow cleanly to match the instructor's Hastak reach (77° → 177°)."`
  - `practice_recommendations`: 9 static template drills (`Left Elbow`, `Right Knee`, `Left Knee`, `Right Hip`, `Right Elbow`, `Left Hip`, `Spine Torso`, `Body Orientation & Shoulder Alignment`, and `Musical Beat & Laya Synchronization`).

- **Improved (`OPENROUTER_ENABLED=true`, `openai/gpt-4o-mini`):**
  - **`coach_summary`**:
    > `"Your overall performance scored 51.6%, with a strong rhythm score of 84.2% and perfect beat alignment at 100.0%. Focus on correcting the critical alignment issues in your footwork and elbow positioning, particularly in phrases #8, #1, and #6, to enhance your movement accuracy. Maintaining proper torso alignment will also be essential for improving your overall posture and execution."`
  - `immediate_corrections[0]` (`left_hip` @ `13.8s`, LLM-phrased):
    > `"At 13.8s, deepen your left hip hinge from 164.3° to 46.9° to correct the critical deviation of 117.4°."`
  - `immediate_corrections[1]` (`left_elbow` @ `0.8s`, LLM-phrased):
    > `"At 0.8s, extend your left elbow outward to achieve the target angle of 177.6° from your current 69.4°, completing the Kathak Hastak arc."`
  - `immediate_corrections[3]` (`left_elbow` @ `6.4s`, LLM-phrased):
    > `"At 6.4s, soften and bend your left elbow slightly from 170.8° to 69.2° to achieve the classical Hastak curve."`
  - `immediate_corrections[5]` (`right_elbow` @ `0.0s`, LLM-phrased):
    > `"At 0.0s, extend your right elbow to reach 157.1° from the current 65.4° to correct the critical deviation of 91.7°."`
  - `immediate_corrections[6]` (`left_knee` @ `0.867s`, LLM-phrased):
    > `"At 0.867s, increase your left knee bend from 132.9° to 41.4° to achieve a balanced half-sit stance."`
  - `immediate_corrections[2, 4, 7]` (`left_elbow` @ `8.8s`, `1.6s`, `2.4s`): Safely reverted to deterministic cues (`"Extend your left elbow outward to complete the Kathak Hastak arc (41° → 145°)."`) when `_adapt_cached_phrasing` rejected integer substitution into decimal-formatted cached phrasing (`177.6°`, `69.4°`)—guaranteeing zero numeric corruption.

---

## 4. Explicit 5-Dimension Feedback Quality Rubric (0–25 & 0–100%)

| Rubric Dimension (1–5) | Baseline Score | Improved Score | Evidence & Justification |
| --- | :---: | :---: | --- |
| **1. Numeric Grounding & Anti-Hallucination** | **4 / 5** | **5 / 5** | Baseline emits exact measured/target angles (`163° → 31°`) and excludes occluded segments, but `spine_torso` had 248 samples polluted by occluded-ankle `175.09°` spikes. Improved fixes `spine_torso` confidence gating (`max 43.28°`), passes every LLM response through `validate_phrasing_numeric_fidelity` / `validate_summary_numeric_fidelity`, and cites exact verified metrics (`51.6%`, `84.2%`, `100.0%`, `164.3°`, `46.9°`, `117.4°`, `0.867s`). |
| **2. Actionability & Biomechanical Specificity** | **4 / 5** | **5 / 5** | Baseline cues identify joint and direction (`"Extend your right elbow cleanly..."`) with rounded integers. Improved preserves exact joint/direction AND provides tenth-of-a-degree precision (`170.8° to 69.2°`, `132.9° to 41.4°`) plus severity context (`"critical deviation of 117.4°"`). |
| **3. Temporal & Segment Contextualization** | **3 / 5** | **4 / 5** | Baseline puts timestamps only in JSON fields (`"timestamp": 15.333`), leaving `suggested_correction` text timestampless, and suffers `+0.57s` mean DTW phase lag. Improved embeds exact student timestamps directly inside 5/8 coaching sentences (`"At 13.8s..."`, `"At 0.867s..."`), reduces abs phase lag by `55%` (`-0.256s`), and `coach_summary` explicitly pinpoints phrases `#8`, `#1`, and `#6`. (3/8 cache-hit items fell back to timestampless deterministic text, preventing a 5/5.) |
| **4. Genre & Choreography Relevance** | **4 / 5** | **5 / 5** | Both use Kathak terminology (*Hastak*, *Tatkar*, *Sausthava*, *Teental*, *Vilambit Laya*, *Pataka Hastak*), while Improved aligns phrase labels dynamically (`Kathak Hastak Phrase #2/#6` vs. Baseline labeling all 9 segments as `Tatkar / Footwork`) and ties `coach_summary` to beat synchronization (`100.0%`). |
| **5. Clarity, Prioritization & Pedagogical Tone** | **3 / 5** | **5 / 5** | Baseline has `coach_summary: null` and repeats identical template phrasing across top-8 corrections without holistic synthesis. Improved adds an encouraging, prioritized 3-sentence `coach_summary`, ranks top deviations (`117.4°` → `90.7°`), and provides varied, natural coaching prose alongside targeted Kathak drills. |
| **Total Score (0–25)** | **18 / 25** | **24 / 25** | **+6 points improvement** |
| **Normalized Score (0–100%)** | **72.0%** | **96.0%** | **+24.0 percentage points** |

---

## 5. Summary of Measured Improvements

1. **Trajectory Stability & Jitter Reduction:** Frame-to-frame joint-angle jitter fell by **44.0%–61.3%** on the Reference clip and **13.9%–43.6%** on the Student clip across all 7 canonical joints.
2. **Temporal Alignment & Rhythm:** Calibrated 57D DTW reduced `dtw_distance` by **93.8%** (`8629.61` → `536.97`), cut mean phase lag magnitude by **55.0%** (`0.5698s` → `-0.2564s`), raised `dtw_tempo_score` by **+41.97 pts** (`23.73` → `65.70`), and lifted `rhythm_score` from `64.00` to **`84.21`** (`beat_alignment_score = 100.0%`).
3. **Spatial & Kinematic Accuracy:** `mean_procrustes_disparity` improved by **-13.6%** (`0.3366` → `0.2908`), `overall_score` rose **+17.49 pts** (`34.15` → `51.64`), and false `spine_torso` ankle-occlusion spikes dropped from `175.09°` to `43.28°` (`mean 25.97° → 11.68°`).
4. **Coaching Feedback Quality:** OpenRouter `openai/gpt-4o-mini` integration raised the 5-dimension rubric score from **18/25 (72.0%)** to **24/25 (96.0%)** with strictly numeric-grounded phrasing and a holistic `coach_summary`.
