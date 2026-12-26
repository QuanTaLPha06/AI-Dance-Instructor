"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { Download, FlipHorizontal, Pause, Play, Sparkles } from "lucide-react";
import { getComparisonMedia, resolveApiUrl } from "../../lib/secureApi";
import { SEVERITY_PALETTE, type ComparisonMediaPayload } from "../../types/twoStage";

interface PerformanceReviewViewProps {
  jobId: string | null;
  onStartNewSession: () => void;
}

const SPEED_OPTIONS = [0.25, 0.5, 0.75, 1, 1.5];

export function PerformanceReviewView({
  jobId,
  onStartNewSession,
}: PerformanceReviewViewProps) {
  const [payload, setPayload] = useState<ComparisonMediaPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [showOverlayLegend, setShowOverlayLegend] = useState(true);
  const [activeTab, setActiveTab] = useState<"corrections" | "joints" | "segments">("corrections");
  const videoRef = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    if (!jobId) {
      return;
    }
    let cancelled = false;
    Promise.resolve().then(() => {
      if (cancelled) return;
      setLoading(true);
      setError(null);
      return getComparisonMedia(jobId)
        .then((res) => {
          if (!cancelled) setPayload(res);
        })
        .catch((err) => {
          if (!cancelled) setError(err instanceof Error ? err.message : "Failed to load review.");
        })
        .finally(() => {
          if (!cancelled) setLoading(false);
        });
    });
    return () => {
      cancelled = true;
    };
  }, [jobId]);

  const report = payload?.report;
  const comp = report?.comparison;
  const fb = report?.feedback;
  const alignedEvents = report?.render_result?.aligned_events || [];
  const videoSrc = payload?.video_url ? resolveApiUrl(payload.video_url) : null;

  const seekTo = (seconds: number) => {
    const vid = videoRef.current;
    if (!vid) return;
    vid.currentTime = Math.max(0, Math.min(seconds, vid.duration || seconds));
    setCurrentTime(vid.currentTime);
    vid.play().catch(() => undefined);
    setIsPlaying(true);
  };

  const resolveAlignedSeekTime = (
    studentTimestampS: number,
    explicitAligned?: number | null,
    jointName?: string
  ): number => {
    if (typeof explicitAligned === "number" && Number.isFinite(explicitAligned)) {
      return explicitAligned;
    }
    const matched = alignedEvents.find(
      (ev) =>
        Math.abs(ev.student_timestamp_s - studentTimestampS) < 0.08 &&
        (!jointName || ev.joint_name === jointName)
    );
    return matched ? matched.aligned_video_timestamp_s : studentTimestampS;
  };

  const togglePlay = () => {
    const vid = videoRef.current;
    if (!vid) return;
    if (vid.paused) {
      vid.play().catch(() => undefined);
      setIsPlaying(true);
    } else {
      vid.pause();
      setIsPlaying(false);
    }
  };

  const setSpeed = (rate: number) => {
    setPlaybackRate(rate);
    if (videoRef.current) videoRef.current.playbackRate = rate;
  };

  const mirrorDetected = Boolean(
    comp?.mirror_detected || comp?.temporal_alignment?.mirror_detected
  );

  // Use ONLY backend-calibrated joint_similarity_score + mean_deviation_deg (fixes P1-16)
  const jointStats = useMemo(() => comp?.joint_angle_deviations || [], [comp]);

  if (!jobId) {
    return (
      <div className="studio-card p-12 text-center">
        <h1 className="text-xl font-semibold text-[#141619]">Performance Review</h1>
        <p className="text-sm text-[#5A5E66] mt-2 mb-5">
          Select a completed comparison session from Overview or Sessions to inspect synchronized playback and coaching cues.
        </p>
        <button type="button" onClick={onStartNewSession} className="studio-btn-primary px-4 py-2 text-sm">
          New Practice Session
        </button>
      </div>
    );
  }

  if (loading) {
    return (
      <div className="studio-card p-12 text-center text-sm text-[#5A5E66]">
        Loading synchronized review workspace...
      </div>
    );
  }

  if (error) {
    return (
      <div role="alert" className="studio-card p-8 border-[#C53030]/40 bg-[#FBE9E9] text-sm text-[#C53030]">
        {error}
      </div>
    );
  }

  const formatTime = (s: number) => {
    const mins = Math.floor(s / 60);
    const secs = s % 60;
    return `${String(mins).padStart(2, "0")}:${secs.toFixed(1).padStart(4, "0")}`;
  };

  return (
    <div className="space-y-5">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <p className="font-mono text-xs text-[#5A5E66]">{jobId}</p>
          <div className="flex items-center gap-2.5 mt-0.5">
            <h1 className="text-2xl font-semibold tracking-tight text-[#141619]">
              Performance Review
            </h1>
            {mirrorDetected && (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FBF3E2] text-[#97610F] text-[11px] font-medium border border-[#97610F]/20">
                <FlipHorizontal className="w-3 h-3" />
                Mirror Detected
              </span>
            )}
          </div>
        </div>
        {videoSrc && (
          <a
            href={videoSrc}
            download={`aidance_${jobId}.mp4`}
            className="studio-btn-secondary inline-flex items-center gap-1.5 px-3.5 py-2 text-xs"
          >
            <Download className="w-3.5 h-3.5" />
            Download MP4
          </a>
        )}
      </header>

      {/* Split-screen Flagship Workspace: 65% Dark Video Stage + 35% Coaching Inspector */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        {/* Left: True Studio Dark Stage (#0E1013) */}
        <section
          aria-label="Synchronized comparison video player"
          className="xl:col-span-8 rounded-xl bg-[#0E1013] border border-[#262A31] overflow-hidden text-[#F3F4F6]"
        >
          <div className="aspect-video bg-[#0E1013] flex items-center justify-center relative">
            {videoSrc ? (
              <video
                ref={videoRef}
                src={videoSrc}
                playsInline
                onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
                onPlay={() => setIsPlaying(true)}
                onPause={() => setIsPlaying(false)}
                className="w-full h-full object-contain"
              />
            ) : (
              <p className="text-sm text-[#9CA3AF]">
                No rendered comparison video available for this job.
              </p>
            )}
          </div>

          {/* Transport & Speed Controls */}
          <div className="p-4 border-t border-[#262A31] bg-[#171A1F] space-y-3">
            {/* Scrubber + Movement segments markers */}
            <div className="space-y-1.5">
              <input
                type="range"
                aria-label="Video seek timeline"
                min={0}
                max={duration || 1}
                step={0.05}
                value={currentTime}
                onChange={(e) => seekTo(Number(e.target.value))}
                className="w-full accent-[#B85038] cursor-pointer"
              />
              {comp?.movement_specific_scores && comp.movement_specific_scores.length > 0 && (
                <div className="flex gap-1 h-1.5" aria-label="Movement segments">
                  {comp.movement_specific_scores.map((seg) => (
                    <button
                      key={seg.segment_id}
                      type="button"
                      title={`Segment ${seg.segment_id + 1}: ${seg.segment_similarity_score.toFixed(0)}%`}
                      onClick={() => seekTo(resolveAlignedSeekTime(seg.student_start_time_sec))}
                      className="flex-1 rounded-sm transition-opacity hover:opacity-80"
                      style={{
                        backgroundColor:
                          seg.segment_similarity_score >= 80
                            ? "#2D6A68"
                            : seg.segment_similarity_score >= 60
                            ? "#B7791F"
                            : "#C53030",
                      }}
                    />
                  ))}
                </div>
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-3">
                <button
                  type="button"
                  onClick={togglePlay}
                  disabled={!videoSrc}
                  aria-label={isPlaying ? "Pause video" : "Play video"}
                  className="h-8 w-8 rounded-full bg-[#B85038] text-white flex items-center justify-center hover:bg-[#9E422C] disabled:opacity-40"
                >
                  {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 ml-0.5" />}
                </button>
                <span className="font-mono text-xs tabular-nums text-[#F3F4F6]">
                  {formatTime(currentTime)} <span className="text-[#9CA3AF]">/ {formatTime(duration)}</span>
                </span>
              </div>

              <div className="flex items-center gap-2">
                <div className="inline-flex items-center rounded-md border border-[#262A31] bg-[#0E1013] p-0.5">
                  {SPEED_OPTIONS.map((r) => (
                    <button
                      key={r}
                      type="button"
                      onClick={() => setSpeed(r)}
                      className={`px-2 py-1 font-mono text-[11px] rounded transition-colors ${
                        playbackRate === r
                          ? "bg-[#B85038] text-white"
                          : "text-[#9CA3AF] hover:text-white"
                      }`}
                    >
                      {r}x
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  onClick={() => setShowOverlayLegend((v) => !v)}
                  className="px-2.5 py-1 rounded-md border border-[#262A31] text-[11px] text-[#9CA3AF] hover:text-white"
                >
                  {showOverlayLegend ? "Hide Legend" : "Legend"}
                </button>
              </div>
            </div>

            {showOverlayLegend && (
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 pt-2 border-t border-[#262A31]">
                {SEVERITY_PALETTE.map((lvl) => (
                  <span key={lvl.level} className="inline-flex items-center gap-1.5 text-[11px] text-[#9CA3AF]">
                    <span
                      className="w-2.5 h-2.5 rounded-full"
                      style={{ backgroundColor: lvl.hex }}
                    />
                    <span className="font-mono">{lvl.label}</span>
                    <span>({lvl.range})</span>
                  </span>
                ))}
              </div>
            )}
          </div>
        </section>

        {/* Right: Coaching Inspector (35%) */}
        <aside
          aria-label="Coaching inspector"
          className="xl:col-span-4 space-y-4"
        >
          {/* Overall calibrated scores */}
          <div className="studio-card p-5 space-y-4">
            <div className="flex items-end justify-between">
              <div>
                <p className="text-xs font-medium text-[#5A5E66]">Overall Score</p>
                <p className="font-mono text-3xl font-semibold tabular-nums text-[#141619]">
                  {comp ? `${comp.overall_performance.overall_score.toFixed(1)}%` : "—"}
                </p>
              </div>
              <span className="text-[11px] font-mono text-[#5A5E66] uppercase">
                {comp?.overall_performance.genre_applied || "—"}
              </span>
            </div>

            <div className="grid grid-cols-3 gap-2 pt-3 border-t border-[#E5E4DF] text-xs">
              <div>
                <p className="text-[#5A5E66]">Spatial</p>
                <p className="font-mono font-semibold tabular-nums text-[#141619]">
                  {comp ? `${comp.spatial_similarity.normalized_geometry_score.toFixed(0)}%` : "—"}
                </p>
              </div>
              <div>
                <p className="text-[#5A5E66]">Rhythm</p>
                <p className="font-mono font-semibold tabular-nums text-[#141619]">
                  {comp ? `${comp.rhythm_alignment.rhythm_score.toFixed(0)}%` : "—"}
                </p>
              </div>
              <div>
                <p className="text-[#5A5E66]">Tempo</p>
                <p className="font-mono font-semibold tabular-nums text-[#141619]">
                  {comp ? `${comp.overall_performance.tempo_ratio.toFixed(2)}x` : "—"}
                </p>
              </div>
            </div>
          </div>

          {/* Coach Summary (surfaced from backend — fixes P2-23) */}
          {fb?.coach_summary && (
            <div className="studio-card p-4 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#141619]">
                  <Sparkles className="w-3.5 h-3.5 text-[#B85038]" />
                  Coach Summary
                </span>
                {fb.llm_model_used && (
                  <span className="font-mono text-[10px] text-[#5A5E66] truncate max-w-[160px]">
                    {fb.llm_model_used}
                  </span>
                )}
              </div>
              <p className="text-xs leading-relaxed text-[#5A5E66]">{fb.coach_summary}</p>
            </div>
          )}

          {/* Inspector Tabs */}
          <div className="studio-card overflow-hidden">
            <div className="flex border-b border-[#E5E4DF] bg-[#F7F6F3]" role="tablist">
              {[
                { key: "corrections" as const, label: "Cues" },
                { key: "joints" as const, label: "Joints" },
                { key: "segments" as const, label: "Segments" },
              ].map((t) => (
                <button
                  key={t.key}
                  role="tab"
                  aria-selected={activeTab === t.key}
                  type="button"
                  onClick={() => setActiveTab(t.key)}
                  className={`flex-1 py-2.5 text-xs font-medium border-b-2 transition-colors ${
                    activeTab === t.key
                      ? "border-[#B85038] text-[#141619] bg-white"
                      : "border-transparent text-[#5A5E66] hover:text-[#141619]"
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>

            <div className="max-h-[420px] overflow-y-auto divide-y divide-[#E5E4DF]">
              {activeTab === "corrections" &&
                ((fb?.immediate_corrections || []).length === 0 ? (
                  <p className="p-5 text-xs text-[#5A5E66]">No priority deviations flagged.</p>
                ) : (
                  fb?.immediate_corrections.map((item, idx) => {
                    const seekT = resolveAlignedSeekTime(
                      item.timestamp,
                      item.aligned_video_timestamp_s,
                      item.joint_name
                    );
                    return (
                      <button
                        key={`${item.joint_name}-${idx}`}
                        type="button"
                        onClick={() => seekTo(seekT)}
                        className="w-full text-left p-4 hover:bg-[#F7F6F3] transition-colors space-y-1.5"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-semibold text-[#141619] capitalize">
                            {item.joint_name.replaceAll("_", " ")}
                          </span>
                          <span className="font-mono text-[11px] tabular-nums text-[#B85038]">
                            Seek {formatTime(seekT)}
                          </span>
                        </div>
                        <p className="font-mono text-[11px] tabular-nums text-[#5A5E66]">
                          {item.student_angle.toFixed(0)}° vs target {item.reference_angle.toFixed(0)}° (Δ{" "}
                          {item.angular_deviation.toFixed(0)}°)
                        </p>
                        <p className="text-xs text-[#5A5E66] leading-relaxed">
                          {item.suggested_correction}
                        </p>
                      </button>
                    );
                  })
                ))}

              {activeTab === "joints" &&
                (jointStats.length === 0 ? (
                  <p className="p-5 text-xs text-[#5A5E66]">No joint statistics available.</p>
                ) : (
                  jointStats.map((j) => (
                    <div key={j.joint_name} className="p-4 space-y-1.5">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-medium text-[#141619] capitalize">
                          {j.joint_name.replaceAll("_", " ")}
                        </span>
                        <span className="font-mono tabular-nums font-semibold text-[#141619]">
                          {j.joint_similarity_score.toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-1.5 rounded-full bg-[#E5E4DF] overflow-hidden">
                        <div
                          className="h-full"
                          style={{
                            width: `${Math.max(4, Math.min(100, j.joint_similarity_score))}%`,
                            backgroundColor:
                              j.joint_similarity_score >= 80
                                ? "#2D6A68"
                                : j.joint_similarity_score >= 60
                                ? "#B7791F"
                                : "#C53030",
                          }}
                        />
                      </div>
                      <p className="font-mono text-[11px] tabular-nums text-[#5A5E66]">
                        Mean error {j.mean_deviation_deg.toFixed(1)}° · P95 {j.p95_deviation_deg.toFixed(1)}° ·{" "}
                        {Math.round(j.within_tolerance_ratio * 100)}% in tol
                      </p>
                    </div>
                  ))
                ))}

              {activeTab === "segments" &&
                ((fb?.movement_specific_corrections || []).length === 0 ? (
                  <p className="p-5 text-xs text-[#5A5E66]">No movement segments available.</p>
                ) : (
                  fb?.movement_specific_corrections.map((seg) => (
                    <button
                      key={seg.segment_id}
                      type="button"
                      onClick={() => seekTo(resolveAlignedSeekTime(seg.student_time_range[0]))}
                      className="w-full text-left p-4 hover:bg-[#F7F6F3] transition-colors space-y-1"
                    >
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-semibold text-[#141619]">{seg.movement_name}</span>
                        <span className="font-mono tabular-nums text-[#5A5E66]">
                          {seg.assessment_status === "UNDETECTED"
                            ? "UNDETECTED"
                            : `${seg.segment_similarity_score.toFixed(0)}%`}
                        </span>
                      </div>
                      <p className="font-mono text-[11px] tabular-nums text-[#5A5E66]">
                        {seg.student_time_range[0].toFixed(1)}s – {seg.student_time_range[1].toFixed(1)}s
                      </p>
                      <p className="text-xs text-[#5A5E66]">{seg.summary}</p>
                    </button>
                  ))
                ))}
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}
