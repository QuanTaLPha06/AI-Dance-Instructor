"use client";

import React from "react";
import { AlertCircle, ArrowRight, CheckCircle2, Clock, RefreshCw, RotateCcw, XCircle } from "lucide-react";
import type { ComparisonJobStatusResponse, ComparisonStage } from "../../types/twoStage";

const COMP_STAGES: Array<{ key: ComparisonStage; label: string; desc: string }> = [
  { key: "uploading", label: "Uploading", desc: "Student video received and validated" },
  { key: "preprocessing", label: "Preprocessing", desc: "FFmpeg normalization and adaptive frame sampling" },
  { key: "pose_extraction", label: "Pose Extraction", desc: "Extracting 33 3D landmarks & confidence masks" },
  { key: "temporal_alignment", label: "Temporal Alignment", desc: "FastDTW synchronization across timelines" },
  { key: "comparison", label: "Comparison", desc: "Computing spatial, orientation & joint deviations" },
  { key: "feedback_generation", label: "Feedback Generation", desc: "Generating deterministic genre-aware coaching" },
  { key: "video_rendering", label: "Video Rendering", desc: "Composing synchronized H.264 MP4 with overlays" },
];

interface Screen4LiveStatusProps {
  jobStatus: ComparisonJobStatusResponse | null;
  error: string | null;
  onCancel: () => void;
  onRetry: () => void;
  onViewResults: () => void;
}

export function Screen4LiveStatus({
  jobStatus,
  error,
  onCancel,
  onRetry,
  onViewResults,
}: Screen4LiveStatusProps) {
  const isDone = jobStatus?.status === "completed";
  const isFailed = jobStatus?.status === "failed" || Boolean(error);
  const isCancelled = jobStatus?.status === "cancelled";
  const completedSet = new Set(jobStatus?.completed_stages || []);

  return (
    <section className="kathak-glass p-6 md:p-8 rounded-3xl border border-amber-500/30 flex flex-col gap-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 border-b border-amber-500/20 pb-4">
        <div>
          <span className="text-[11px] font-mono uppercase tracking-widest text-amber-400">
            Screen 4 • Live Backend Job Status {jobStatus?.job_id ? `(${jobStatus.job_id})` : ""}
          </span>
          <h2 className="text-xl md:text-2xl font-bold font-cinzel text-gold-gradient mt-1">
            {isDone
              ? "Comparison & Video Rendering Complete"
              : isCancelled
              ? "Comparison Job Cancelled"
              : isFailed
              ? "Comparison Job Failed"
              : "Running Authoritative Two-Stage Analysis..."}
          </h2>
        </div>

        <div className="flex items-center gap-2">
          {!isDone && !isFailed && !isCancelled && (
            <button
              type="button"
              onClick={onCancel}
              className="px-3.5 py-2 rounded-xl bg-red-950/70 hover:bg-red-900 border border-red-500/50 text-red-200 text-xs font-bold flex items-center gap-1.5 cursor-pointer"
            >
              <XCircle className="w-4 h-4" />
              Cancel Job
            </button>
          )}
          {(isFailed || isCancelled) && (
            <button
              type="button"
              onClick={onRetry}
              className="px-4 py-2 rounded-xl bg-amber-500 hover:bg-amber-400 text-black text-xs font-bold flex items-center gap-1.5 cursor-pointer"
            >
              <RotateCcw className="w-4 h-4" />
              Retry Job
            </button>
          )}
        </div>
      </div>

      {/* Actual Backend Stage Pipeline */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        {COMP_STAGES.map((st) => {
          const isCurrent = jobStatus?.stage === st.key && !isDone && !isFailed && !isCancelled;
          const isFinished = isDone || (completedSet.has(st.key) && jobStatus?.stage !== st.key);

          return (
            <div
              key={st.key}
              className={`p-4 rounded-2xl border flex items-start gap-3 transition-all ${
                isFinished
                  ? "bg-emerald-950/35 border-emerald-500/40 text-emerald-200"
                  : isCurrent
                  ? "bg-amber-950/45 border-amber-400 text-amber-100 shadow-[0_0_15px_rgba(245,158,11,0.2)]"
                  : "bg-black/30 border-amber-500/15 text-amber-200/45"
              }`}
            >
              <div className="mt-0.5 shrink-0">
                {isFinished ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                ) : isCurrent ? (
                  <RefreshCw className="w-4 h-4 text-amber-400 animate-spin" />
                ) : (
                  <Clock className="w-4 h-4 text-amber-500/35" />
                )}
              </div>
              <div>
                <p className="text-xs font-bold font-cinzel">{st.label}</p>
                <p className="text-[11px] opacity-80 mt-0.5">{st.desc}</p>
              </div>
            </div>
          );
        })}
      </div>

      {(isFailed || isCancelled) && (
        <div className="p-4 rounded-2xl bg-red-950/50 border border-red-500/50 text-red-200 text-xs flex items-center gap-2">
          <AlertCircle className="w-4 h-4 text-red-400 shrink-0" />
          <span>{jobStatus?.error || error || "Job did not complete."}</span>
        </div>
      )}

      {isDone && (
        <button
          type="button"
          onClick={onViewResults}
          className="kathak-btn-gold w-full py-3.5 rounded-xl font-cinzel font-bold text-sm flex items-center justify-center gap-2 cursor-pointer"
        >
          Open Screen 5: Results Dashboard
          <ArrowRight className="w-4 h-4" />
        </button>
      )}
    </section>
  );
}
