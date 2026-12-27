"use client";

import React, { useMemo, useState } from "react";
import { RefreshCw } from "lucide-react";
import { DEMO_PROGRESS_POINTS } from "../../lib/demoData";
import type { SecureJobSummary } from "../../types/twoStage";

interface SessionsProgressViewProps {
  jobs: SecureJobSummary[];
  demoMode?: boolean;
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

function DualAxisTrendChart({
  points,
}: {
  points: Array<{ label: string; score: number; meanDevDeg: number }>;
}) {
  const w = 680;
  const h = 190;
  const padL = 38;
  const padR = 40;
  const padT = 18;
  const padB = 30;
  const innerW = w - padL - padR;
  const innerH = h - padT - padB;

  const xPos = (i: number) => padL + (i / Math.max(1, points.length - 1)) * innerW;
  const yScore = (s: number) => padT + innerH - ((s - 40) / 60) * innerH; // 40..100%
  const yDev = (d: number) => padT + innerH - (d / 35) * innerH; // 0..35°

  const scorePath = points
    .map((p, i) => `${i === 0 ? "M" : "L"}${xPos(i).toFixed(1)},${yScore(p.score).toFixed(1)}`)
    .join(" ");
  const devPath = points
    .map((p, i) => `${i === 0 ? "M" : "L"}${xPos(i).toFixed(1)},${yDev(p.meanDevDeg).toFixed(1)}`)
    .join(" ");

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      className="w-full h-auto"
      role="img"
      aria-label="Overall score percentage and mean joint deviation degrees over recent sessions"
    >
      {/* Horizontal gridlines */}
      {[40, 60, 80, 100].map((v) => (
        <g key={v}>
          <line x1={padL} y1={yScore(v)} x2={w - padR} y2={yScore(v)} stroke="#E5E4DF" strokeDasharray="3 3" />
          <text x={padL - 8} y={yScore(v) + 4} textAnchor="end" className="fill-[#686D76] text-[10px] font-mono">
            {v}%
          </text>
        </g>
      ))}
      {[0, 15, 30].map((d) => (
        <text
          key={d}
          x={w - padR + 8}
          y={yDev(d) + 4}
          textAnchor="start"
          className="fill-[#B85038] text-[10px] font-mono"
        >
          {d}°
        </text>
      ))}

      {/* Score line (Slate Teal) */}
      <path d={scorePath} fill="none" stroke="#2D6A68" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
      {/* Mean Deviation line (Terracotta) */}
      <path
        d={devPath}
        fill="none"
        stroke="#B85038"
        strokeWidth="2"
        strokeDasharray="5 4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />

      {points.map((p, i) => (
        <g key={p.label}>
          <circle cx={xPos(i)} cy={yScore(p.score)} r="4" fill="#FFFFFF" stroke="#2D6A68" strokeWidth="2" />
          <circle cx={xPos(i)} cy={yDev(p.meanDevDeg)} r="3.5" fill="#B85038" />
          <text
            x={xPos(i)}
            y={h - 8}
            textAnchor="middle"
            className="fill-[#5A5E66] text-[10px] font-mono"
          >
            {p.label}
          </text>
        </g>
      ))}
    </svg>
  );
}

export function SessionsProgressView({
  jobs,
  demoMode = false,
  onOpenReview,
  onRetryJob,
  onRefresh,
}: SessionsProgressViewProps) {
  const [statusFilter, setStatusFilter] = useState<string>("all");

  const filtered = useMemo(
    () => jobs.filter((j) => statusFilter === "all" || j.status === statusFilter),
    [jobs, statusFilter]
  );

  return (
    <div className="space-y-6 animate-stage-in">
      <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 pb-6 border-b border-[#E5E4DF]">
        <div>
          <p className="font-mono text-[11px] uppercase tracking-wider text-[#5A5E66] mb-1">
            History &amp; Telemetry
          </p>
          <h1 className="text-3xl font-semibold tracking-[-0.025em] text-[#141619]">
            Sessions &amp; Progress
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

      {/* Dual-Axis Longitudinal Chart */}
      <section className="studio-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-[#141619]">
              Form Accuracy vs. Mean Joint Deviation
            </h2>
            <p className="text-xs text-[#5A5E66]">
              {demoMode
                ? "Sample progression from 7 pre-loaded practice sessions."
                : "Reference telemetry trend (completing more sessions populates live points)."}
            </p>
          </div>
          <div className="flex items-center gap-4 text-[11px] font-mono">
            <span className="inline-flex items-center gap-1.5 text-[#2D6A68]">
              <span className="w-3 h-0.5 bg-[#2D6A68]" />
              Overall Score (%)
            </span>
            <span className="inline-flex items-center gap-1.5 text-[#B85038]">
              <span className="w-3 h-0.5 border-t-2 border-dashed border-[#B85038]" />
              Mean Error (°)
            </span>
          </div>
        </div>
        <DualAxisTrendChart points={DEMO_PROGRESS_POINTS} />
      </section>

      {/* Filter pills */}
      <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
        {["all", "completed", "processing", "queued", "failed", "cancelled"].map((s) => (
          <button
            key={s}
            type="button"
            onClick={() => setStatusFilter(s)}
            className={`px-3 py-1.5 rounded-full text-xs font-medium capitalize transition-colors ${
              statusFilter === s
                ? "bg-[#141619] text-white"
                : "bg-white text-[#5A5E66] shadow-[0_0_0_1px_rgba(20,22,25,0.08)] hover:text-[#141619]"
            }`}
          >
            {s}
          </button>
        ))}
      </div>

      {/* Table */}
      <div className="studio-card overflow-hidden">
        {filtered.length === 0 ? (
          <div className="p-10 text-center text-sm text-[#5A5E66]">No sessions match this filter.</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-[#F7F6F3] text-[11px] font-medium uppercase tracking-wider text-[#5A5E66] border-b border-[#E5E4DF]">
                <tr>
                  <th className="py-2.5 px-5">Song / Routine</th>
                  <th className="py-2.5 px-4">Take</th>
                  <th className="py-2.5 px-4">Type</th>
                  <th className="py-2.5 px-4">Status</th>
                  <th className="py-2.5 px-4">Retries</th>
                  <th className="py-2.5 px-4">Progress</th>
                  <th className="py-2.5 px-5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E5E4DF]">
                {filtered.map((job) => (
                  <tr key={job.job_id} className="hover:bg-[#F7F6F3]/80 transition-colors">
                    <td className="py-3.5 px-5">
                      <p className="text-xs font-medium text-[#141619] truncate max-w-[230px]">
                        {job.song_name || job.job_id}
                      </p>
                      <p className="font-mono text-[10px] text-[#686D76]">{job.job_id}</p>
                    </td>
                    <td className="py-3.5 px-4 font-mono text-xs text-[#5A5E66]">
                      {job.job_type === "reference_ingest" ? "Ref" : `Take #${job.take_number || 1}`}
                    </td>
                    <td className="py-3.5 px-4 text-xs text-[#5A5E66]">
                      {job.job_type === "reference_ingest" ? "Reference" : "Comparison"}
                    </td>
                    <td className="py-3.5 px-4">
                      <span
                        className={`inline-flex px-2 py-0.5 rounded-full text-[11px] font-medium capitalize ${STATUS_STYLE[job.status]}`}
                      >
                        {job.status}
                      </span>
                    </td>
                    <td className="py-3.5 px-4 font-mono text-xs tabular-nums text-[#5A5E66]">
                      {job.retry_count}
                    </td>
                    <td className="py-3.5 px-4 font-mono text-xs tabular-nums text-[#5A5E66]">
                      {job.pct}%
                    </td>
                    <td className="py-3.5 px-5 text-right space-x-3">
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
