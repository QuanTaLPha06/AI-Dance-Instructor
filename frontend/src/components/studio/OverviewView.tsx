"use client";

import React from "react";
import { ArrowRight, BookOpen, Film, Play, Plus } from "lucide-react";
import type { ReferenceSummaryItem, SecureJobSummary, StudioView } from "../../types/twoStage";

interface OverviewViewProps {
  references: ReferenceSummaryItem[];
  jobs: SecureJobSummary[];
  onNavigate: (view: StudioView) => void;
  onStartPractice: (profileId?: string) => void;
  onOpenReview: (jobId: string) => void;
}

const STATUS_BADGE: Record<SecureJobSummary["status"], string> = {
  completed: "bg-[#E6F1F0] text-[#2D6A68] border-[#2D6A68]/20",
  processing: "bg-[#FBF3E2] text-[#97610F] border-[#97610F]/20",
  queued: "bg-[#F1F0EB] text-[#5A5E66] border-[#E5E4DF]",
  failed: "bg-[#FBE9E9] text-[#C53030] border-[#C53030]/20",
  cancelled: "bg-[#F1F0EB] text-[#5A5E66] border-[#E5E4DF]",
};

export function OverviewView({
  references,
  jobs,
  onNavigate,
  onStartPractice,
  onOpenReview,
}: OverviewViewProps) {
  const comparisonJobs = jobs.filter((j) => j.job_type !== "reference_ingest");
  const completedCount = comparisonJobs.filter((j) => j.status === "completed").length;
  const activeCount = jobs.filter((j) => j.status === "queued" || j.status === "processing").length;

  return (
    <div className="space-y-8">
      <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 pb-6 border-b border-[#E5E4DF]">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-[#5A5E66] mb-1">
            Studio Workspace
          </p>
          <h1 className="text-2xl font-semibold tracking-tight text-[#141619]">Overview</h1>
        </div>
        <button
          type="button"
          onClick={() => onStartPractice()}
          className="studio-btn-primary inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm shrink-0"
        >
          <Plus className="w-4 h-4" />
          New Practice Session
        </button>
      </header>

      {/* Summary KPI row */}
      <section aria-label="Studio metrics" className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="studio-card p-5">
          <div className="flex items-center justify-between text-xs text-[#5A5E66] mb-2">
            <span>Saved References</span>
            <BookOpen className="w-4 h-4 text-[#5A5E66]" />
          </div>
          <p className="font-mono text-2xl font-semibold tabular-nums text-[#141619]">
            {references.length}
          </p>
          <p className="text-xs text-[#5A5E66] mt-1">Instructor routines indexed</p>
        </div>

        <div className="studio-card p-5">
          <div className="flex items-center justify-between text-xs text-[#5A5E66] mb-2">
            <span>Completed Reviews</span>
            <Film className="w-4 h-4 text-[#2D6A68]" />
          </div>
          <p className="font-mono text-2xl font-semibold tabular-nums text-[#141619]">
            {completedCount}
          </p>
          <p className="text-xs text-[#5A5E66] mt-1">Synchronized comparisons ready</p>
        </div>

        <div className="studio-card p-5">
          <div className="flex items-center justify-between text-xs text-[#5A5E66] mb-2">
            <span>Active Pipeline Jobs</span>
            <Play className="w-4 h-4 text-[#B85038]" />
          </div>
          <p className="font-mono text-2xl font-semibold tabular-nums text-[#141619]">
            {activeCount}
          </p>
          <p className="text-xs text-[#5A5E66] mt-1">Queued or rendering now</p>
        </div>
      </section>

      {/* Recent sessions table */}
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
          <div className="p-10 text-center">
            <p className="text-sm font-medium text-[#141619]">No practice sessions yet</p>
            <p className="text-xs text-[#5A5E66] mt-1 mb-4">
              Upload an instructor reference and a student attempt to generate your first synchronized review.
            </p>
            <button
              type="button"
              onClick={() => onStartPractice()}
              className="studio-btn-secondary px-3.5 py-2 text-xs inline-flex items-center gap-1.5"
            >
              <Plus className="w-3.5 h-3.5" />
              Start first session
            </button>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-[#F7F6F3] text-xs font-medium text-[#5A5E66] border-b border-[#E5E4DF]">
                <tr>
                  <th className="py-2.5 px-5">Session ID</th>
                  <th className="py-2.5 px-4">Type</th>
                  <th className="py-2.5 px-4">Stage</th>
                  <th className="py-2.5 px-4">Status</th>
                  <th className="py-2.5 px-4">Progress</th>
                  <th className="py-2.5 px-5 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E5E4DF]">
                {jobs.slice(0, 6).map((job) => (
                  <tr key={job.job_id} className="hover:bg-[#F7F6F3]/70 transition-colors">
                    <td className="py-3 px-5 font-mono text-xs text-[#141619]">{job.job_id}</td>
                    <td className="py-3 px-4 text-xs text-[#5A5E66]">
                      {job.job_type === "reference_ingest" ? "Reference" : "Comparison"}
                    </td>
                    <td className="py-3 px-4 text-xs text-[#5A5E66] capitalize">
                      {job.stage.replaceAll("_", " ")}
                    </td>
                    <td className="py-3 px-4">
                      <span
                        className={`inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-medium border capitalize ${STATUS_BADGE[job.status]}`}
                      >
                        {job.status}
                      </span>
                    </td>
                    <td className="py-3 px-4 font-mono text-xs tabular-nums text-[#5A5E66]">
                      {job.pct}%
                    </td>
                    <td className="py-3 px-5 text-right">
                      {job.status === "completed" && job.job_type !== "reference_ingest" ? (
                        <button
                          type="button"
                          onClick={() => onOpenReview(job.job_id)}
                          className="text-xs font-medium text-[#B85038] hover:text-[#9E422C]"
                        >
                          Open review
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

      {/* Saved references strip */}
      <section aria-labelledby="saved-refs-heading">
        <div className="flex items-center justify-between mb-3">
          <h2 id="saved-refs-heading" className="text-sm font-semibold text-[#141619]">
            Saved Reference Routines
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
          <div className="studio-card p-6 text-xs text-[#5A5E66]">
            No reference routines saved yet. Upload one inside Practice Studio.
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {references.slice(0, 3).map((ref) => (
              <div key={ref.profile_id} className="studio-card p-4 flex flex-col justify-between gap-3">
                <div>
                  <div className="flex items-center justify-between gap-2 mb-1">
                    <span className="text-[11px] font-medium uppercase tracking-wide text-[#2D6A68]">
                      {ref.genre}
                    </span>
                    <span className="font-mono text-[11px] tabular-nums text-[#5A5E66]">
                      {ref.duration_sec.toFixed(1)}s
                    </span>
                  </div>
                  <h3 className="text-sm font-semibold text-[#141619] truncate">{ref.dancer_name}</h3>
                  <p className="text-xs text-[#5A5E66] mt-0.5 font-mono">
                    {ref.segments_count} segments{ref.tempo_bpm ? ` · ${Math.round(ref.tempo_bpm)} BPM` : ""}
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
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
