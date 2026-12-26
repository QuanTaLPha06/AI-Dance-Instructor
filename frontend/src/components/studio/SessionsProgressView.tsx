"use client";

import React, { useMemo, useState } from "react";
import { RefreshCw } from "lucide-react";
import type { SecureJobSummary } from "../../types/twoStage";

interface SessionsProgressViewProps {
  jobs: SecureJobSummary[];
  onOpenReview: (jobId: string) => void;
  onRetryJob: (jobId: string) => void;
  onRefresh: () => void;
}

const STATUS_STYLE: Record<SecureJobSummary["status"], string> = {
  completed: "bg-[#E6F1F0] text-[#2D6A68]",
  processing: "bg-[#FBF3E2] text-[#97610F]",
  queued: "bg-[#F1F0EB] text-[#5A5E66]",
  failed: "bg-[#FBE9E9] text-[#C53030]",
  cancelled: "bg-[#F1F0EB] text-[#5A5E66]",
};

export function SessionsProgressView({
  jobs,
  onOpenReview,
  onRetryJob,
  onRefresh,
}: SessionsProgressViewProps) {
  const [statusFilter, setStatusFilter] = useState<string>("all");

  const filtered = useMemo(
    () => jobs.filter((j) => statusFilter === "all" || j.status === statusFilter),
    [jobs, statusFilter]
  );

  // Simple deterministic SVG completion bar trend across recent jobs
  const recentTrend = useMemo(() => jobs.slice(0, 10).reverse(), [jobs]);

  return (
    <div className="space-y-6">
      <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 pb-6 border-b border-[#E5E4DF]">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-[#5A5E66] mb-1">
            History & Telemetry
          </p>
          <h1 className="text-2xl font-semibold tracking-tight text-[#141619]">
            Sessions & Progress
          </h1>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          className="studio-btn-secondary inline-flex items-center gap-1.5 px-3.5 py-2 text-xs"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Refresh
        </button>
      </header>

      {/* Pipeline completion chart */}
      {recentTrend.length > 0 && (
        <section className="studio-card p-5" aria-label="Recent job progress chart">
          <h2 className="text-sm font-semibold text-[#141619] mb-4">
            Recent Pipeline Runs (Progress %)
          </h2>
          <div className="h-32 flex items-end gap-2">
            {recentTrend.map((j) => {
              const heightPct = Math.max(8, Math.min(100, j.pct || (j.status === "completed" ? 100 : 12)));
              const barColor =
                j.status === "completed"
                  ? "#2D6A68"
                  : j.status === "failed"
                  ? "#C53030"
                  : j.status === "processing"
                  ? "#B85038"
                  : "#9CA3AF";
              return (
                <div key={j.job_id} className="flex-1 flex flex-col items-center gap-1.5 h-full justify-end">
                  <span className="font-mono text-[10px] tabular-nums text-[#5A5E66]">{j.pct}%</span>
                  <div
                    className="w-full rounded-t-sm transition-all"
                    style={{ height: `${heightPct}%`, backgroundColor: barColor }}
                    title={`${j.job_id}: ${j.status} (${j.pct}%)`}
                  />
                  <span className="font-mono text-[10px] text-[#5A5E66] truncate max-w-full">
                    {j.job_id.slice(-4)}
                  </span>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Filter pills */}
      <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
        {["all", "completed", "processing", "queued", "failed", "cancelled"].map((s) => (
          <button
            key={s}
            type="button"
            onClick={() => setStatusFilter(s)}
            className={`px-3 py-1.5 rounded-full text-xs font-medium capitalize border transition-colors ${
              statusFilter === s
                ? "bg-[#141619] text-white border-[#141619]"
                : "bg-white text-[#5A5E66] border-[#E5E4DF] hover:border-[#D0CEC7]"
            }`}
          >
            {s}
          </button>
        ))}
      </div>

      {/* Table */}
      <div className="studio-card overflow-hidden">
        {filtered.length === 0 ? (
          <div className="p-10 text-center text-sm text-[#5A5E66]">
            No sessions match this filter.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-[#F7F6F3] text-xs font-medium text-[#5A5E66] border-b border-[#E5E4DF]">
                <tr>
                  <th className="py-2.5 px-5">Job ID</th>
                  <th className="py-2.5 px-4">Reference</th>
                  <th className="py-2.5 px-4">Type</th>
                  <th className="py-2.5 px-4">Status</th>
                  <th className="py-2.5 px-4">Retries</th>
                  <th className="py-2.5 px-4">Progress</th>
                  <th className="py-2.5 px-5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E5E4DF]">
                {filtered.map((job) => (
                  <tr key={job.job_id} className="hover:bg-[#F7F6F3]/70">
                    <td className="py-3 px-5 font-mono text-xs text-[#141619]">{job.job_id}</td>
                    <td className="py-3 px-4 font-mono text-xs text-[#5A5E66]">{job.profile_id}</td>
                    <td className="py-3 px-4 text-xs text-[#5A5E66]">
                      {job.job_type === "reference_ingest" ? "Reference" : "Comparison"}
                    </td>
                    <td className="py-3 px-4">
                      <span
                        className={`inline-flex px-2 py-0.5 rounded-full text-[11px] font-medium capitalize ${STATUS_STYLE[job.status]}`}
                      >
                        {job.status}
                      </span>
                    </td>
                    <td className="py-3 px-4 font-mono text-xs tabular-nums text-[#5A5E66]">
                      {job.retry_count}
                    </td>
                    <td className="py-3 px-4 font-mono text-xs tabular-nums text-[#5A5E66]">
                      {job.pct}%
                    </td>
                    <td className="py-3 px-5 text-right space-x-3">
                      {job.status === "completed" && job.job_type !== "reference_ingest" && (
                        <button
                          type="button"
                          onClick={() => onOpenReview(job.job_id)}
                          className="text-xs font-medium text-[#B85038] hover:text-[#9E422C]"
                        >
                          Review
                        </button>
                      )}
                      {(job.status === "failed" || job.status === "cancelled") && (
                        <button
                          type="button"
                          onClick={() => onRetryJob(job.job_id)}
                          className="text-xs font-medium text-[#141619] hover:text-[#B85038]"
                        >
                          Retry
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
