"use client";

import React from "react";
import { ArrowRight, BookOpen, Film, Play, Plus, TrendingUp } from "lucide-react";
import type { ReferenceSummaryItem, SecureJobSummary, StudioView } from "../../types/twoStage";

interface OverviewViewProps {
  references: ReferenceSummaryItem[];
  jobs: SecureJobSummary[];
  demoMode?: boolean;
  onNavigate: (view: StudioView) => void;
  onStartPractice: (profileId?: string) => void;
  onOpenReview: (jobId: string) => void;
  onOpenSampleDemo: () => void;
}

const STATUS_BADGE: Record<SecureJobSummary["status"], string> = {
  completed: "bg-[#E6F1F0] text-[#2D6A68]",
  processing: "bg-[#FBF3E2] text-[#97610F]",
  queued: "bg-[#F1F0EB] text-[#5A5E66]",
  failed: "bg-[#FBE9E9] text-[#C53030]",
  cancelled: "bg-[#F1F0EB] text-[#5A5E66]",
};

function MiniSparkline({ points, color }: { points: number[]; color: string }) {
  const max = Math.max(...points, 1);
  const min = Math.min(...points, 0);
  const range = Math.max(1, max - min);
  const d = points
    .map((p, i) => {
      const x = (i / Math.max(1, points.length - 1)) * 84;
      const y = 24 - ((p - min) / range) * 20;
      return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return (
    <svg viewBox="0 0 84 26" className="w-[84px] h-[26px] shrink-0" aria-hidden="true">
      <path d={d} fill="none" stroke={color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function OverviewView({
  references,
  jobs,
  demoMode = false,
  onNavigate,
  onStartPractice,
  onOpenReview,
  onOpenSampleDemo,
}: OverviewViewProps) {
  const comparisonJobs = jobs.filter((j) => j.job_type !== "reference_ingest");
  const completedCount = comparisonJobs.filter((j) => j.status === "completed").length;
  const activeCount = jobs.filter((j) => j.status === "queued" || j.status === "processing").length;

  return (
    <div className="space-y-8 animate-stage-in">
      <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 pb-6 border-b border-[#E5E4DF]">
        <div>
          <p className="font-mono text-[11px] uppercase tracking-wider text-[#5A5E66] mb-1">
            Studio Workspace
          </p>
          <h1 className="text-3xl font-semibold tracking-[-0.025em] text-[#141619]">Overview</h1>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={onOpenSampleDemo}
            className="studio-btn-secondary inline-flex items-center gap-1.5 px-3.5 py-2.5 text-sm"
          >
            <Play className="w-3.5 h-3.5 text-[#B85038]" />
            Live 30s Demo
          </button>
          <button
            type="button"
            onClick={() => onStartPractice()}
            className="studio-btn-primary inline-flex items-center gap-2 px-4 py-2.5 text-sm"
          >
            <Plus className="w-4 h-4" />
            New Practice Session
          </button>
        </div>
      </header>

      {/* Elevated KPI Row with Sparklines */}
      <section aria-label="Studio metrics" className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="studio-card p-5 flex items-start justify-between gap-3">
          <div>
            <p className="text-xs font-medium text-[#5A5E66] flex items-center gap-1.5">
              <BookOpen className="w-3.5 h-3.5" />
              Saved References
            </p>
            <p className="font-mono text-3xl font-semibold tabular-nums text-[#141619] mt-2">
              {references.length}
            </p>
            <p className="text-[11px] text-[#5A5E66] mt-1">Instructor routines ready</p>
          </div>
          <MiniSparkline points={[1, 2, 2, 3, 3, Math.max(1, references.length)]} color="#2D6A68" />
        </div>

        <div className="studio-card p-5 flex items-start justify-between gap-3">
          <div>
            <p className="text-xs font-medium text-[#5A5E66] flex items-center gap-1.5">
              <Film className="w-3.5 h-3.5 text-[#2D6A68]" />
              Completed Reviews
            </p>
            <p className="font-mono text-3xl font-semibold tabular-nums text-[#141619] mt-2">
              {completedCount}
            </p>
            <p className="text-[11px] text-[#2D6A68] mt-1 inline-flex items-center gap-1 font-medium">
              <TrendingUp className="w-3 h-3" />
              {demoMode ? "+27% form delta (sample)" : "Synchronized & scored"}
            </p>
          </div>
          <MiniSparkline points={[54, 61, 65, 70, 76, 81]} color="#B85038" />
        </div>

        <div className="studio-card p-5 flex items-start justify-between gap-3">
          <div>
            <p className="text-xs font-medium text-[#5A5E66] flex items-center gap-1.5">
              <Play className="w-3.5 h-3.5 text-[#B85038]" />
              Pipeline Status
            </p>
            <p className="font-mono text-3xl font-semibold tabular-nums text-[#141619] mt-2">
              {activeCount}
            </p>
            <p className="text-[11px] text-[#5A5E66] mt-1">
              {activeCount > 0 ? "Jobs running on Celery workers" : "Workers idle & ready"}
            </p>
          </div>
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#E6F1F0] text-[#2D6A68] font-mono text-[10px]">
            <span className="w-1.5 h-1.5 rounded-full bg-[#2D6A68]" />
            Online
          </span>
        </div>
      </section>

      {/* Recent Sessions Table */}
      <section aria-labelledby="recent-sessions-heading" className="studio-card overflow-hidden">
        <div className="px-5 py-4 border-b border-[#E5E4DF] flex items-center justify-between">
          <h2 id="recent-sessions-heading" className="text-sm font-semibold text-[#141619]">
            Recent Sessions
          </h2>
          <button
            type="button"
            onClick={() => onNavigate("sessions")}
            className="text-xs font-medium text-[#B85038] hover:text-[#9E422C] inline-flex items-center gap-1"
          >
            View all
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>

        {jobs.length === 0 ? (
          <div className="p-10 text-center space-y-3">
            <p className="text-sm font-semibold text-[#141619]">Your studio is ready for your first take</p>
            <p className="text-xs text-[#5A5E66] max-w-md mx-auto">
              Preview the Side-by-Side, Overlap &amp; Qwen Pose Fix review with a pre-loaded 30-second
              choreography session, or upload any choreographer clip to begin.
            </p>
            <div className="flex flex-wrap items-center justify-center gap-2.5 pt-2">
              <button
                type="button"
                onClick={onOpenSampleDemo}
                className="studio-btn-primary px-4 py-2 text-xs inline-flex items-center gap-1.5"
              >
                <Play className="w-3.5 h-3.5 fill-current" />
                Explore Live 30s Demo
              </button>
              <button
                type="button"
                onClick={() => onStartPractice()}
                className="studio-btn-secondary px-4 py-2 text-xs inline-flex items-center gap-1.5"
              >
                <Plus className="w-3.5 h-3.5" />
                Upload First Routine
              </button>
            </div>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-[#F7F6F3] text-[11px] font-medium uppercase tracking-wider text-[#5A5E66] border-b border-[#E5E4DF]">
                <tr>
                  <th className="py-2.5 px-5">Session</th>
                  <th className="py-2.5 px-4">Type</th>
                  <th className="py-2.5 px-4">Stage</th>
                  <th className="py-2.5 px-4">Status</th>
                  <th className="py-2.5 px-4">Progress</th>
                  <th className="py-2.5 px-5 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E5E4DF]">
                {jobs.slice(0, 6).map((job) => (
                  <tr key={job.job_id} className="group hover:bg-[#F7F6F3]/80 transition-colors">
                    <td className="py-3.5 px-5">
                      <p className="text-xs font-medium text-[#141619] truncate max-w-[220px]">
                        {job.song_name || job.job_id}
                      </p>
                      <p className="font-mono text-[10px] text-[#686D76]">
                        {job.take_number && job.job_type !== "reference_ingest"
                          ? `Take #${job.take_number} · ${job.job_id}`
                          : job.job_id}
                      </p>
                    </td>
                    <td className="py-3.5 px-4 text-xs text-[#5A5E66]">
                      {job.job_type === "reference_ingest" ? "Reference" : "Comparison"}
                    </td>
                    <td className="py-3.5 px-4 text-xs text-[#5A5E66] capitalize">
                      {job.stage.replaceAll("_", " ")}
                    </td>
                    <td className="py-3.5 px-4">
                      <span
                        className={`inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-medium capitalize ${STATUS_BADGE[job.status]}`}
                      >
                        {job.status}
                      </span>
                    </td>
                    <td className="py-3.5 px-4 font-mono text-xs tabular-nums text-[#5A5E66]">
                      {job.pct}%
                    </td>
                    <td className="py-3.5 px-5 text-right">
                      {job.status === "completed" && job.job_type !== "reference_ingest" ? (
                        <button
                          type="button"
                          onClick={() => onOpenReview(job.job_id)}
                          className="text-xs font-medium text-[#B85038] hover:text-[#9E422C] inline-flex items-center gap-1"
                        >
                          Open review
                          <ArrowRight className="w-3 h-3 transition-transform group-hover:translate-x-0.5" />
                        </button>
                      ) : (
                        <span className="text-xs text-[#686D76]">—</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Saved References Strip */}
      <section aria-labelledby="saved-refs-heading">
        <div className="flex items-center justify-between mb-3.5">
          <h2 id="saved-refs-heading" className="text-sm font-semibold text-[#141619]">
            Featured Instructor Routines
          </h2>
          <button
            type="button"
            onClick={() => onNavigate("library")}
            className="text-xs font-medium text-[#B85038] hover:text-[#9E422C] inline-flex items-center gap-1"
          >
            Browse library
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>

        {references.length === 0 ? (
          <div className="studio-card p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <p className="text-sm font-medium text-[#141619]">No saved reference routines yet</p>
              <p className="text-xs text-[#5A5E66] mt-0.5">
                Upload an instructor clip once and reuse its cached 3D pose sequence across unlimited takes.
              </p>
            </div>
            <button
              type="button"
              onClick={() => onStartPractice()}
              className="studio-btn-secondary px-3.5 py-2 text-xs shrink-0"
            >
              Upload Routine
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {references.slice(0, 3).map((ref) => (
              <div
                key={ref.profile_id}
                className="studio-card studio-card-interactive overflow-hidden flex flex-col"
              >
                <div className="h-24 bg-[#0E1013] px-4 py-3 flex flex-col justify-between relative">
                  <div className="flex items-center justify-between">
                    <span className="text-[10px] font-mono uppercase tracking-wider text-[#5EEAD4]">
                      {ref.genre.replaceAll("_", " ")}
                    </span>
                    <span className="font-mono text-[10px] text-[#9CA3AF] tabular-nums">
                      {ref.duration_sec.toFixed(1)}s{ref.tempo_bpm ? ` · ${Math.round(ref.tempo_bpm)} BPM` : ""}
                    </span>
                  </div>
                  <div className="flex items-end gap-1 h-8" aria-hidden="true">
                    {[28, 45, 72, 50, 86, 60, 42, 78, 92, 56, 48, 82, 66, 38, 62, 74].map((v, i) => (
                      <span
                        key={i}
                        className="flex-1 rounded-t-[2px] bg-[#2D9B98]/70"
                        style={{ height: `${v}%` }}
                      />
                    ))}
                  </div>
                </div>
                <div className="p-4 flex flex-col justify-between flex-1 gap-3">
                  <div>
                    <h3 className="text-sm font-semibold text-[#141619] truncate">{ref.dancer_name}</h3>
                    <p className="text-[11px] font-mono text-[#5A5E66] mt-0.5">
                      {ref.segments_count} DTW phrases
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => onStartPractice(ref.profile_id)}
                    className="studio-btn-secondary w-full py-1.5 text-xs"
                  >
                    Practice Routine
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
