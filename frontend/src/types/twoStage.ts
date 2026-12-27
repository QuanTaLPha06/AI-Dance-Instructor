export type StudioView = "overview" | "practice" | "review" | "library" | "sessions";

export type TwoStageScreen = 1 | 2 | 3 | 4 | 5 | 6;

export type RenderProfile = "detailed_analysis" | "overlay" | "side_by_side" | "overlap";
export type RenderMode = "side_by_side" | "overlap" | "both";
export type AudioMode = "auto" | "student" | "instructor" | "none";

export interface AuthUser {
  user_id: string;
  email: string | null;
  full_name: string;
  role: string;
  created_at?: string;
}

export interface AuthSessionResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  user: AuthUser;
}

export interface ReferenceSummaryItem {
  profile_id: string;
  dancer_name: string;
  genre: string;
  status: string;
  schema_version: string;
  duration_sec: number;
  tempo_bpm?: number | null;
  segments_count: number;
  created_at: string;
}

export interface SecureJobSummary {
  job_id: string;
  profile_id: string;
  song_name?: string | null;
  song_start_s?: number | null;
  song_end_s?: number | null;
  routine_key?: string | null;
  take_number?: number;
  previous_job_id?: string | null;
  resolved_from_last_take?: string[];
  persistent_focus_areas?: string[];
  job_type: string;
  status: "queued" | "processing" | "completed" | "failed" | "cancelled";
  stage: string;
  pct: number;
  retry_count: number;
  error_message: string | null;
  report_download_url: string | null;
  video_download_url: string | null;
  overlap_video_download_url?: string | null;
  created_at?: string;
  updated_at?: string;
}

export interface RoutineHistoryResponse {
  routine_key: string;
  song_name: string | null;
  take_count: number;
  takes: Array<SecureJobSummary & { overall_score?: number | null }>;
}

export interface JointDeviationStat {
  joint_name: string;
  mean_deviation_deg: number;
  max_deviation_deg: number;
  p95_deviation_deg: number;
  within_tolerance_ratio: number;
  valid_samples: number;
  joint_similarity_score: number;
}

export interface MovementSegmentScore {
  segment_id: number;
  ref_start_time_sec: number;
  ref_end_time_sec: number;
  student_start_time_sec: number;
  student_end_time_sec: number;
  energy_level: string;
  spatial_score: number;
  joint_score: number;
  orientation_score: number;
  segment_similarity_score: number;
  valid_pair_ratio: number;
  dominant_joints: string[];
  primary_issue?: string | null;
}

export interface JointSpecificError {
  joint_name: string;
  mean_deviation_deg: number;
  max_deviation_deg: number;
  severity_level: number;
  severity_label: string;
  color_hex: string;
  severity: string;
  detection_confidence: number;
  coaching_cue: string;
}

export interface TimestampedCorrectionEvent {
  event_id: number;
  student_timestamp_sec: number;
  reference_timestamp_sec: number;
  segment_id: number | null;
  joint_name: string;
  measured_deg: number;
  target_deg: number;
  deviation_deg: number;
  severity_level: number;
  severity_label: string;
  color_hex: string;
  severity: string;
  confidence: number;
  persistence_duration_sec: number;
  coaching_cue: string;
}

export interface ComparisonReport {
  report_version: string;
  status: string;
  overall_performance: {
    overall_score: number;
    movement_accuracy_score: number;
    alignment_confidence_score: number;
    genre_applied: string;
    reference_profile_id: string;
    reference_duration_sec: number;
    student_duration_sec: number;
    tempo_ratio: number;
  };
  spatial_similarity: {
    normalized_geometry_score: number;
    mean_procrustes_disparity: number;
    camera_relative_trajectory_score: number;
    mean_camera_position_error: number;
  };
  body_orientation: {
    orientation_similarity_score: number;
    mean_torso_facing_error_deg: number;
    mean_torso_lean_error_deg: number;
    max_torso_facing_error_deg: number;
  };
  joint_angle_deviations?: JointDeviationStat[];
  temporal_alignment: {
    dtw_distance: number;
    mean_phase_lag_sec: number;
    max_abs_phase_lag_sec: number;
    start_time_offset_sec: number;
    tempo_ratio: number;
    total_aligned_pairs: number;
    valid_aligned_pairs: number;
    mirror_detected?: boolean;
  };
  rhythm_alignment: {
    rhythm_score: number;
    dtw_tempo_score: number;
    beat_alignment_score: number | null;
    kinematic_peak_alignment_score: number;
    mean_beat_offset_sec: number | null;
    student_has_audio: boolean;
    reference_has_audio: boolean;
  };
  movement_specific_scores?: MovementSegmentScore[];
  joint_specific_errors: JointSpecificError[];
  confidence_scores: {
    overall_confidence: number;
    student_valid_frame_ratio: number;
    reference_valid_frame_ratio: number;
    mean_student_landmark_confidence: number;
    valid_aligned_pair_ratio: number;
    occluded_frames_excluded: number;
  };
  timestamped_correction_events: TimestampedCorrectionEvent[];
  mirror_detected?: boolean;
  execution_time_sec: number;
}

export interface FeedbackCorrectionItem {
  movement_name: string;
  joint_name: string;
  reference_angle: number;
  student_angle: number;
  angular_deviation: number;
  severity: string;
  severity_level: number;
  color_hex: string;
  confidence: number;
  timestamp: number;
  reference_timestamp: number;
  aligned_video_timestamp_s?: number | null;
  beat_number?: number | null;
  checkpoint_tier?: "green" | "yellow" | "orange" | "red" | null;
  checkpoint_color_hex?: string | null;
  qwen_preview_status?: "verified" | "unavailable" | "skipped" | null;
  qwen_original_url?: string | null;
  qwen_preview_url?: string | null;
  qwen_verified_delta_deg?: number | null;
  correction_target: string;
  suggested_correction: string;
  practice_recommendation: string;
}

export interface DanceFeedbackReport {
  report_version: string;
  genre: string;
  reference_profile_id: string;
  song_name?: string | null;
  song_start_s?: number | null;
  song_end_s?: number | null;
  routine_key?: string | null;
  take_number?: number;
  previous_job_id?: string | null;
  overall_score: number;
  movement_accuracy_score: number;
  alignment_confidence_score: number;
  immediate_corrections: FeedbackCorrectionItem[];
  movement_specific_corrections: Array<{
    segment_id: number;
    movement_name: string;
    student_time_range: [number, number];
    reference_time_range: [number, number];
    segment_similarity_score: number;
    assessment_status: "ASSESSED" | "UNDETECTED";
    summary: string;
    corrections: FeedbackCorrectionItem[];
  }>;
  practice_recommendations: Array<{
    focus_area: string;
    priority: "high" | "medium" | "low";
    drill_title: string;
    instructions: string;
    based_on_metric: string;
  }>;
  resolved_from_last_take?: string[];
  persistent_focus_areas?: string[];
  used_llm_phrasing?: boolean;
  coach_summary?: string | null;
  llm_model_used?: string | null;
  llm_fallback_reason?: string | null;
}

export interface AlignedCorrectionTimestamp {
  student_timestamp_s: number;
  aligned_video_timestamp_s: number;
  reference_timestamp_s: number;
  joint_name: string;
}

export interface RenderResult {
  status: string;
  output_path: string;
  profile: RenderProfile;
  audio_source_used: string;
  rendered_frames: number;
  duration_sec: number;
  width: number;
  height: number;
  file_size_bytes: number;
  execution_time_sec: number;
  audio_tempo_ratio?: number;
  aligned_events?: AlignedCorrectionTimestamp[];
}

export interface ComparisonMediaPayload {
  job_id: string;
  song_name?: string | null;
  song_start_s?: number | null;
  song_end_s?: number | null;
  routine_key?: string | null;
  take_number?: number;
  previous_job_id?: string | null;
  resolved_from_last_take?: string[];
  persistent_focus_areas?: string[];
  status: string;
  video_url: string | null;
  overlap_video_url?: string | null;
  report: {
    comparison: ComparisonReport;
    feedback: DanceFeedbackReport;
    render_result?: RenderResult;
    overlap_render_result?: RenderResult;
    beat_extraction?: {
      confidence: number;
      tempo_bpm: number | null;
      needs_song_timestamp: boolean;
      reason: string | null;
    };
  } | null;
}

/** Strict 4-color universal checkpoint palette (Green / Yellow / Orange / Red). */
export const CHECKPOINT_PALETTE_4 = [
  { tier: "green", label: "Green", desc: "Locked in", hex: "#22C55E", range: "< 8°" },
  { tier: "yellow", label: "Yellow", desc: "Minor drift", hex: "#EAB308", range: "8°–15°" },
  { tier: "orange", label: "Orange", desc: "Moderate off-form", hex: "#F97316", range: "15°–25°" },
  { tier: "red", label: "Red", desc: "Major error", hex: "#EF4444", range: "> 25°" },
] as const;

export function getCheckpointColor4(deviationDeg: number): {
  tier: "green" | "yellow" | "orange" | "red";
  label: string;
  hex: string;
} {
  const d = Math.abs(deviationDeg);
  if (d < 8) return { tier: "green", label: "Locked in", hex: "#22C55E" };
  if (d < 15) return { tier: "yellow", label: "Minor drift", hex: "#EAB308" };
  if (d < 25) return { tier: "orange", label: "Off-form", hex: "#F97316" };
  return { tier: "red", label: "Major error", hex: "#EF4444" };
}

export const SEVERITY_PALETTE = [
  { level: 0, label: "EXCELLENT", hex: "#2D6A68", range: "0–5°" },
  { level: 1, label: "MINOR", hex: "#5C8A3A", range: "5–12°" },
  { level: 2, label: "MODERATE", hex: "#B7791F", range: "12–20°" },
  { level: 3, label: "SEVERE", hex: "#C2592A", range: "20–30°" },
  { level: 4, label: "CRITICAL", hex: "#C53030", range: ">30°" },
] as const;

// Backwards-compatible legacy aliases for existing unit tests / two-stage components
export type ReferenceStage =
  | "uploading"
  | "preprocessing"
  | "audio_beat_analysis"
  | "pose_extraction"
  | "movement_segmentation"
  | "validating"
  | "completed"
  | "failed";

export type ComparisonStage =
  | "uploading"
  | "preprocessing"
  | "pose_extraction"
  | "temporal_alignment"
  | "comparison"
  | "feedback_generation"
  | "video_rendering"
  | "completed"
  | "failed"
  | "cancelled";

export interface MovementSegment {
  segment_id: number;
  start_frame: number;
  end_frame: number;
  start_time_sec: number;
  end_time_sec: number;
  duration_sec: number;
  mean_velocity: number;
  peak_velocity: number;
  energy_level: "low" | "medium" | "high";
  dominant_joints: string[];
  beat_count: number;
  velocity_peak_count: number;
}

export interface ReferenceProfileMetadata {
  schema_version: string;
  status: "REFERENCE_READY" | "INVALID";
  profile_id: string;
  dancer_name: string;
  genre: string;
  notes: string;
  created_at: string;
  source_video: {
    video_codec: string;
    display_width: number;
    display_height: number;
    duration_sec: number;
    native_fps: number;
    frame_count: number;
    has_audio: boolean;
  };
  sampling_plan: {
    target_fps: number;
    expected_sampled_frames: number;
    scaled_width: number;
    scaled_height: number;
  };
  quality_metrics: {
    total_frames: number;
    valid_frames: number;
    valid_frame_ratio: number;
    mean_confidence: number;
    interpolated_frames: number;
    occluded_frames_count: number;
  };
  audio_rhythm: {
    has_audio: boolean;
    musical_beats_count: number;
    velocity_peaks_count: number;
    estimated_tempo_bpm: number | null;
  };
  segments: MovementSegment[];
}

export interface ReferenceJobStatusResponse {
  job_id: string;
  status: "queued" | "processing" | "completed" | "failed";
  stage: ReferenceStage;
  completed_stages: ReferenceStage[];
  error: string | null;
  profile_id?: string;
  reference_status?: "REFERENCE_READY";
  metadata?: ReferenceProfileMetadata;
}

export interface ComparisonJobStatusResponse {
  job_id: string;
  profile_id: string;
  status: "queued" | "processing" | "completed" | "failed" | "cancelled";
  stage: ComparisonStage;
  completed_stages: ComparisonStage[];
  error: string | null;
  comparison_report?: ComparisonReport;
  feedback_report?: DanceFeedbackReport;
  render_result?: RenderResult;
  video_url?: string;
}

export const FIVE_LEVEL_SEVERITY_PALETTE = [
  { level: 0, label: "EXCELLENT", colorName: "Green", hex: "#10B981", range: "0–5°" },
  { level: 1, label: "MINOR", colorName: "Light Green", hex: "#84CC16", range: "5–12°" },
  { level: 2, label: "MODERATE", colorName: "Yellow/Orange", hex: "#F59E0B", range: "12–20°" },
  { level: 3, label: "SEVERE", colorName: "Orange-Red", hex: "#F97316", range: "20–30°" },
  { level: 4, label: "CRITICAL", colorName: "Red", hex: "#EF4444", range: ">30°" },
] as const;
