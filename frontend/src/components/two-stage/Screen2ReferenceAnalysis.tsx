"use client";

import React from "react";
import { AlertCircle, ArrowRight, CheckCircle2, Clock, Music, RefreshCw, Sparkles } from "lucide-react";
import type { ReferenceJobStatusResponse, ReferenceStage } from "../../types/twoStage";

const REF_STAGE_STEPS: Array<{ key: ReferenceStage; label: string; desc: string }> = [
  { key: "uploading", label: "Upload & Validation", desc: "Verifying container signature, codec, and ≤30s duration" },
  { key: "preprocessing", label: "FFmpeg Normalization", desc: "Normalizing rotation, timestamps, and adaptive frame sampling" },
  { key: "audio_beat_analysis", label: "Audio & Beat Analysis", desc: "Extracting musical beat timestamps via Librosa" },
  { key: "pose_extraction", label: "Pose Extraction (YOLO + MediaPipe)", desc: "Extracting 33 3D landmarks, confidence, and joint angles" },
  { key: "movement_segmentation", label: "Movement Segmentation", desc: "Segmenting choreography into velocity-based phrases" },
  { key: "validating", label: "Profile Validation", desc: "Verifying checksums and tensor integrity (REFERENCE_READY)" },
];

interface Screen2ReferenceAnalysisProps {
  jobStatus: ReferenceJobStatusResponse | null;
  error: string | null;
  onRetry: () => void;
  onProceedToStudent: () => void;
}

export function Screen2ReferenceAnalysis({
  jobStatus,
  error,
  onRetry,
  onProceedToStudent,
}: Screen2ReferenceAnalysisProps) {
  const isReady = jobStatus?.status === "completed" && jobStatus?.reference_status === "REFERENCE_READY";
  const isFailed = jobStatus?.status === "failed" || Boolean(error);
  const completed = new Set(jobStatus?.completed_stages || []);
  const meta = jobStatus?.metadata;

  return (
    <section className="kathak-glass p-6 md:p-8 rounded-3xl border border-amber-500/30 flex flex-col gap-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 border-b border-amber-500/20 pb-4">
        <div>
          <span className="text-[11px] font-mono uppercase tracking-widest text-amber-400">
            Screen 2 • Reference Analysis Pipeline
          </span>
          <h2 className="text-xl md:text-2xl font-bold font-cinzel text-gold-gradient mt-1">
            {isReady ? "Reference Dance Profile Ready" : isFailed ? "Reference Analysis Failed" : "Analyzing Instructor Choreography..."}
          </h2>
        </div>

        <span
          className={`px-3 py-1 rounded-full text-xs font-mono font-bold border self-start md:self-auto ${
            isReady
              ? "bg-emerald-950/70 border-emerald-400 text-emerald-300"
              : isFailed
              ? "bg-red-950/70 border-red-400 text-red-300"
              : "bg-amber-950/60 border-amber-400 text-amber-300 animate-pulse"
          }`}
        >
          {isReady ? "REFERENCE_READY" : isFailed ? "FAILED" : (jobStatus?.stage || "PROCESSING").toUpperCase()}
        </span>
      </div>

      {/* Stage Checklist */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
        {REF_STAGE_STEPS.map((step) => {
          const isCurrent = jobStatus?.stage === step.key && !isReady && !isFailed;
          const isDone = isReady || (completed.has(step.key) && jobStatus?.stage !== step.key);

          return (
            <div
              key={step.key}
              className={`p-4 rounded-2xl border transition-all flex items-start gap-3 ${
                isDone
                  ? "bg-emerald-950/30 border-emerald-500/40 text-emerald-200"
                  : isCurrent
                  ? "bg-amber-950/40 border-amber-400 text-amber-100"
                  : "bg-black/30 border-amber-500/15 text-amber-200/50"
              }`}
            >
              <div className="mt-0.5 shrink-0">
                {isDone ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                ) : isCurrent ? (
                  <RefreshCw className="w-4 h-4 text-amber-400 animate-spin" />
                ) : (
                  <Clock className="w-4 h-4 text-amber-500/40" />
                )}
              </div>
              <div>
                <p className="text-xs font-bold font-cinzel">{step.label}</p>
                <p className="text-[11px] opacity-80 mt-0.5">{step.desc}</p>
              </div>
            </div>
          );
        })}
      </div>

      {/* Error State */}
      {isFailed && (
        <div className="p-4 rounded-2xl bg-red-950/50 border border-red-500/50 text-red-200 text-xs flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <AlertCircle className="w-4 h-4 text-red-400 shrink-0" />
            <span>{jobStatus?.error || error || "Reference ingestion failed."}</span>
          </div>
          <button
            type="button"
            onClick={onRetry}
            className="px-4 py-2 rounded-xl bg-red-600 hover:bg-red-700 text-white font-bold text-xs cursor-pointer shrink-0"
          >
            Back to Upload
          </button>
        </div>
      )}

      {/* Ready Summary */}
      {isReady && meta && (
        <div className="flex flex-col gap-4">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <div className="kathak-card p-3.5 rounded-2xl border border-amber-500/25">
              <p className="text-[10px] font-mono uppercase text-amber-300/70">Profile ID</p>
              <p className="text-sm font-mono font-bold text-amber-200 mt-1 truncate">{meta.profile_id}</p>
            </div>
            <div className="kathak-card p-3.5 rounded-2xl border border-amber-500/25">
              <p className="text-[10px] font-mono uppercase text-amber-300/70">Sampled Frames</p>
              <p className="text-sm font-mono font-bold text-emerald-300 mt-1">
                {meta.quality_metrics.valid_frames} / {meta.quality_metrics.total_frames} ({Math.round(meta.quality_metrics.valid_frame_ratio * 100)}%)
              </p>
            </div>
            <div className="kathak-card p-3.5 rounded-2xl border border-amber-500/25">
              <p className="text-[10px] font-mono uppercase text-amber-300/70">Choreography Phrases</p>
              <p className="text-sm font-mono font-bold text-amber-200 mt-1">{meta.segments.length} segments</p>
            </div>
            <div className="kathak-card p-3.5 rounded-2xl border border-amber-500/25">
              <p className="text-[10px] font-mono uppercase text-amber-300/70 flex items-center gap-1">
                <Music className="w-3 h-3" /> Audio &amp; Beats
              </p>
              <p className="text-sm font-mono font-bold text-amber-200 mt-1">
                {meta.audio_rhythm.has_audio
                  ? `${meta.audio_rhythm.musical_beats_count} beats${meta.audio_rhythm.estimated_tempo_bpm ? ` (${meta.audio_rhythm.estimated_tempo_bpm} BPM)` : ""}`
                  : "No audio (kinematic peaks only)"}
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onProceedToStudent}
            className="kathak-btn-gold w-full py-3.5 rounded-xl font-cinzel font-bold text-sm flex items-center justify-center gap-2 cursor-pointer"
          >
            <Sparkles className="w-4 h-4" />
            Continue to Screen 3: Upload or Record Student Performance
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      )}
    </section>
  );
}
