"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Download,
  FlipHorizontal,
  Maximize2,
  Pause,
  Play,
  RotateCcw,
  RotateCw,
  Sparkles,
  Volume2,
  VolumeX,
} from "lucide-react";
import { getComparisonMedia, resolveApiUrl } from "../../lib/secureApi";
import { DEMO_REVIEW_PAYLOAD } from "../../lib/demoData";
import {
  CHECKPOINT_PALETTE_4,
  getCheckpointColor4,
  type ComparisonMediaPayload,
  type FeedbackCorrectionItem,
} from "../../types/twoStage";
import { ChoreoStagePreview } from "./ChoreoStagePreview";
import { QwenFixDrawer } from "./QwenFixDrawer";

interface PerformanceReviewViewProps {
  jobId: string | null;
  demoMode?: boolean;
  onStartNewSession: () => void;
}

const SPEED_OPTIONS = [0.25, 0.5, 0.75, 1];

export function PerformanceReviewView({
  jobId,
  demoMode = false,
  onStartNewSession,
}: PerformanceReviewViewProps) {
  const isDemoSession = demoMode || Boolean(jobId && jobId.startsWith("demo_"));

  const [fetchedPayload, setFetchedPayload] = useState<ComparisonMediaPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [playbackRate, setPlaybackRate] = useState(1);
  const [isPlaying, setIsPlaying] = useState(false);
  const [isMuted, setIsMuted] = useState(false);
  const [currentTime, setCurrentTime] = useState(isDemoSession ? 12.6 : 0);
  const [videoDuration, setVideoDuration] = useState(30.0);
  const [stageMode, setStageMode] = useState<"side_by_side" | "overlap">("side_by_side");
  const [overlapOpacity, setOverlapOpacity] = useState(0.42);
  const [showCheckpoints, setShowCheckpoints] = useState(true);
  const [qwenDrawerItem, setQwenDrawerItem] = useState<FeedbackCorrectionItem | null>(null);
  const [activeTab, setActiveTab] = useState<"corrections" | "joints" | "segments">("corrections");
  const [severityFilter, setSeverityFilter] = useState<"all" | "red" | "orange" | "yellow" | "green">("all");

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const stageContainerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!jobId || isDemoSession) {
      return;
    }
    let cancelled = false;
    Promise.resolve().then(() => {
      if (cancelled) return;
      setLoading(true);
      setError(null);
      return getComparisonMedia(jobId)
        .then((res) => {
          if (!cancelled) setFetchedPayload(res);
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
  }, [jobId, isDemoSession]);

  const payload = isDemoSession ? DEMO_REVIEW_PAYLOAD : fetchedPayload;
  const report = payload?.report;
  const comp = report?.comparison;
  const fb = report?.feedback;
  const alignedEvents = report?.render_result?.aligned_events || [];
  const sideBySideVideoSrc = payload?.video_url ? resolveApiUrl(payload.video_url) : null;
  const overlapVideoSrc = payload?.overlap_video_url ? resolveApiUrl(payload.overlap_video_url) : null;
  const videoSrc = stageMode === "overlap" && overlapVideoSrc ? overlapVideoSrc : sideBySideVideoSrc;
  const duration = videoSrc
    ? videoDuration
    : comp?.overall_performance?.reference_duration_sec || report?.render_result?.duration_sec || 30.0;
  const takeNumber = payload?.take_number || fb?.take_number || 1;
  const songName = payload?.song_name || fb?.song_name || "Midnight Pulse — 30s Hip-Hop Chorus";
  const resolvedMemory =
    (payload?.resolved_from_last_take?.length ? payload.resolved_from_last_take : fb?.resolved_from_last_take) || [];
  const persistentMemory =
    (payload?.persistent_focus_areas?.length ? payload.persistent_focus_areas : fb?.persistent_focus_areas) || [];

  // Smooth RAF clock when playing the interactive skeletal canvas stage (demo or pre-MP4)
  useEffect(() => {
    if (videoSrc || !isPlaying) return;
    let rafId = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000) * playbackRate;
      last = now;
      setCurrentTime((prev) => {
        const next = prev + dt;
        return next >= duration ? 0 : next;
      });
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [videoSrc, isPlaying, playbackRate, duration]);

  const seekTo = useCallback(
    (seconds: number) => {
      const clamped = Math.max(0, Math.min(seconds, duration));
      const vid = videoRef.current;
      if (vid && videoSrc) {
        vid.currentTime = clamped;
      }
      setCurrentTime(clamped);
    },
    [duration, videoSrc]
  );

  const togglePlay = useCallback(() => {
    const vid = videoRef.current;
    if (vid && videoSrc) {
      if (vid.paused) {
        vid.play().catch(() => undefined);
        setIsPlaying(true);
      } else {
        vid.pause();
        setIsPlaying(false);
      }
    } else {
      setIsPlaying((p) => !p);
    }
  }, [videoSrc]);

  const setSpeed = (rate: number) => {
    setPlaybackRate(rate);
    if (videoRef.current) videoRef.current.playbackRate = rate;
  };

  const toggleMute = useCallback(() => {
    setIsMuted((m) => {
      if (videoRef.current) videoRef.current.muted = !m;
      return !m;
    });
  }, []);

  const toggleFullscreen = () => {
    const el = stageContainerRef.current;
    if (!el) return;
    if (document.fullscreenElement) {
      document.exitFullscreen().catch(() => undefined);
    } else {
      el.requestFullscreen().catch(() => undefined);
    }
  };

  // Studio keyboard shortcuts: Space play/pause, ←/→ step 0.5s, S skeleton, M mute
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.code === "Space") {
        e.preventDefault();
        togglePlay();
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        seekTo(currentTime - 0.5);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        seekTo(currentTime + 0.5);
      } else if (e.key.toLowerCase() === "s") {
        setShowCheckpoints((v) => !v);
      } else if (e.key.toLowerCase() === "m") {
        toggleMute();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [togglePlay, seekTo, currentTime, toggleMute]);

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

  const formatTime = (s: number) => {
    const mins = Math.floor(s / 60);
    const secs = Math.floor(s % 60);
    const cs = Math.floor((s % 1) * 100);
    return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${String(cs).padStart(2, "0")}`;
  };

  const filteredCorrections = useMemo(() => {
    const all = fb?.immediate_corrections || [];
    if (severityFilter === "all") return all;
    return all.filter((c) => {
      const tier = c.checkpoint_tier || getCheckpointColor4(c.angular_deviation).tier;
      return tier === severityFilter;
    });
  }, [fb, severityFilter]);

  const mirrorDetected = Boolean(comp?.mirror_detected || comp?.temporal_alignment?.mirror_detected);
  const jointStats = useMemo(() => comp?.joint_angle_deviations || [], [comp]);

  if (!jobId && !demoMode) {
    return (
      <div className="studio-card p-10 sm:p-14 text-center max-w-xl mx-auto animate-stage-in">
        <h1 className="text-xl font-semibold tracking-[-0.025em] text-[#141619]">Performance Review</h1>
        <p className="text-sm text-[#5A5E66] mt-2 mb-6">
          Select a completed comparison session from Overview or Sessions to launch synchronized cinema playback.
        </p>
        <button type="button" onClick={onStartNewSession} className="studio-btn-primary px-5 py-2.5 text-sm">
          New Practice Session
        </button>
      </div>
    );
  }

  if (loading && !isDemoSession) {
    return (
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 animate-stage-in">
        <div className="xl:col-span-8 studio-skeleton aspect-video w-full rounded-xl" />
        <div className="xl:col-span-4 space-y-4">
          <div className="studio-skeleton h-32 w-full rounded-xl" />
          <div className="studio-skeleton h-64 w-full rounded-xl" />
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div role="alert" className="studio-card p-6 bg-[#FBE9E9] text-sm text-[#C53030]">
        {error}
      </div>
    );
  }

  const heatmapColor = (score: number) => {
    if (score >= 60) return "#2D6A68";
    if (score >= 45) return "#B7791F";
    return "#C53030";
  };

  return (
    <div className="space-y-5 animate-stage-in">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-mono text-[11px] text-[#5A5E66]">{payload?.job_id}</span>
            <span className="inline-flex items-center px-2 py-0.5 rounded-full bg-[#141619] text-white text-[10px] font-mono font-medium">
              Take #{takeNumber}
            </span>
            {isDemoSession && (
              <span className="inline-flex items-center px-2 py-0.5 rounded-full bg-[#F7EBE7] text-[#B85038] text-[10px] font-mono font-medium uppercase tracking-wide">
                Live 30s Demo
              </span>
            )}
          </div>
          <h1 className="text-2xl font-semibold tracking-[-0.025em] text-[#141619] mt-0.5">
            {isDemoSession ? songName : payload?.song_name || "Performance Review"}
          </h1>
        </div>
        <div className="flex items-center gap-2">
          {videoSrc && (
            <a
              href={videoSrc}
              download={`aidance_${payload?.job_id}.mp4`}
              className="studio-btn-secondary inline-flex items-center gap-1.5 px-3.5 py-2 text-xs"
            >
              <Download className="w-3.5 h-3.5" />
              Export MP4
            </a>
          )}
          <button
            type="button"
            onClick={onStartNewSession}
            className="studio-btn-primary inline-flex items-center gap-1.5 px-3.5 py-2 text-xs"
          >
            Upload Next Take
          </button>
        </div>
      </header>

      {/* Routine Memory Banner (Compared to Your Last Take) */}
      {takeNumber >= 2 && (resolvedMemory.length > 0 || persistentMemory.length > 0) && (
        <section
          aria-label="Compared to your last take"
          className="studio-card p-4 border-l-4 border-l-[#22C55E] space-y-2.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-xs font-semibold text-[#141619]">
              Compared to Take #{takeNumber - 1} · &ldquo;{songName}&rdquo;
            </p>
            <span className="font-mono text-[10px] uppercase tracking-wider text-[#5A5E66]">
              Routine Memory Active
            </span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
            {resolvedMemory.length > 0 && (
              <div className="rounded-lg bg-[#ECFDF5] border border-[#22C55E]/25 px-3 py-2 space-y-1">
                <p className="font-mono text-[10px] font-semibold uppercase text-[#15803D]">
                  Fixed From Last Take
                </p>
                {resolvedMemory.map((line, i) => (
                  <p key={i} className="text-[#14532D] leading-snug">
                    {line}
                  </p>
                ))}
              </div>
            )}
            {persistentMemory.length > 0 && (
              <div className="rounded-lg bg-[#FFF7ED] border border-[#F97316]/30 px-3 py-2 space-y-1">
                <p className="font-mono text-[10px] font-semibold uppercase text-[#C2410C]">
                  Still Needs Work
                </p>
                {persistentMemory.map((line, i) => (
                  <p key={i} className="text-[#7C2D12] leading-snug">
                    {line}
                  </p>
                ))}
              </div>
            )}
          </div>
        </section>
      )}

      {/* Flagship 65 / 35 Split Workspace */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        {/* Left: Cinema-Grade Studio Dark Stage (#0E1013) */}
        <section
          ref={stageContainerRef}
          aria-label="Synchronized comparison video player"
          className="xl:col-span-8 rounded-2xl bg-[#0E1013] border border-[#262A31] overflow-hidden text-[#F3F4F6] shadow-[0_20px_50px_rgba(14,16,19,0.28)]"
        >
          {/* Custom Top Chrome */}
          <div className="px-4 py-2.5 bg-[#14171C] border-b border-[#262A31] flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2.5 min-w-0">
              <span className="text-xs font-medium text-white truncate">
                {isDemoSession
                  ? songName
                  : payload?.song_name || comp?.overall_performance.reference_profile_id || "Comparison Take"}
              </span>
              {mirrorDetected && (
                <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#2B2214] text-[#F5C16C] text-[10px] font-mono border border-[#6E5322]/60 shrink-0">
                  <FlipHorizontal className="w-3 h-3" />
                  Mirror Auto-Aligned
                </span>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-1.5 shrink-0">
              {/* Side-by-Side / Overlap Mode Pill */}
              <div className="inline-flex rounded-md bg-[#0E1013] border border-[#262A31] p-0.5 text-[10px] font-mono">
                <button
                  type="button"
                  onClick={() => setStageMode("side_by_side")}
                  className={`px-2 py-1 rounded transition-colors ${
                    stageMode === "side_by_side" ? "bg-[#262A31] text-white" : "text-[#9CA3AF] hover:text-white"
                  }`}
                >
                  Side-by-Side
                </button>
                <button
                  type="button"
                  onClick={() => setStageMode("overlap")}
                  className={`px-2 py-1 rounded transition-colors ${
                    stageMode === "overlap" ? "bg-[#262A31] text-white" : "text-[#9CA3AF] hover:text-white"
                  }`}
                >
                  Overlap
                </button>
              </div>
              <button
                type="button"
                onClick={() => setShowCheckpoints((v) => !v)}
                className={`px-2.5 py-1 rounded-md border text-[10px] font-mono transition-colors ${
                  showCheckpoints
                    ? "border-[#22C55E]/60 bg-[#12261C] text-[#86EFAC]"
                    : "border-[#262A31] bg-[#0E1013] text-[#9CA3AF] hover:text-white"
                }`}
              >
                Dots {showCheckpoints ? "ON" : "OFF"}
              </button>
              <button
                type="button"
                onClick={toggleFullscreen}
                aria-label="Toggle fullscreen"
                className="p-1.5 rounded-md border border-[#262A31] bg-[#0E1013] text-[#9CA3AF] hover:text-white"
              >
                <Maximize2 className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          {/* Stage Viewport (real MP4 or real-frame ChoreoStagePreview — zero stick figures) */}
          <div className="aspect-[16/9] bg-[#0E1013] relative">
            {videoSrc ? (
              <video
                ref={videoRef}
                src={videoSrc}
                muted={isMuted}
                playsInline
                onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                onLoadedMetadata={(e) => setVideoDuration(e.currentTarget.duration || 30)}
                onPlay={() => setIsPlaying(true)}
                onPause={() => setIsPlaying(false)}
                className="w-full h-full object-contain"
              />
            ) : (
              <ChoreoStagePreview
                mode={stageMode}
                showCheckpoints={showCheckpoints}
                overlapOpacity={overlapOpacity}
                currentTimeSec={currentTime}
                durationSec={duration}
                totalBeats={32}
              />
            )}
          </div>

          {/* Overlap Ghost Opacity Control */}
          {stageMode === "overlap" && !overlapVideoSrc && (
            <div className="px-4 py-2 bg-[#14171C] border-t border-[#262A31] flex items-center gap-3 text-[11px] font-mono text-[#9CA3AF]">
              <span className="shrink-0">Ghost Opacity</span>
              <input
                type="range"
                aria-label="Choreographer ghost opacity"
                min={0.2}
                max={0.8}
                step={0.02}
                value={overlapOpacity}
                onChange={(e) => setOverlapOpacity(Number(e.target.value))}
                className="flex-1 studio-scrubber"
              />
              <span className="tabular-nums text-white w-9 text-right">
                {Math.round(overlapOpacity * 100)}%
              </span>
            </div>
          )}

          {/* Heatmap Bar + Scrubber + Custom Transport */}
          <div className="p-4 border-t border-[#262A31] bg-[#14171C] space-y-3">
            {/* DTW Movement-Segment Heatmap Bar */}
            {comp?.movement_specific_scores && comp.movement_specific_scores.length > 0 && (
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[10px] font-mono text-[#9CA3AF]">
                  <span>DTW SEGMENT HEATMAP</span>
                  <span className="hidden sm:inline">Teal ≥60 · Amber 45–59 · Crimson &lt;45</span>
                </div>
                <div className="flex gap-1 h-2.5" aria-label="Movement segment heatmap">
                  {comp.movement_specific_scores.map((seg) => {
                    const segStart = resolveAlignedSeekTime(seg.student_start_time_sec);
                    const segEnd = resolveAlignedSeekTime(seg.student_end_time_sec);
                    const isActiveSeg = currentTime >= segStart && currentTime < segEnd;
                    return (
                      <button
                        key={seg.segment_id}
                        type="button"
                        onClick={() => seekTo(segStart)}
                        title={`Phrase ${seg.segment_id + 1}: ${seg.segment_similarity_score.toFixed(1)}%`}
                        className={`flex-1 rounded-[3px] transition-all hover:opacity-90 ${
                          isActiveSeg ? "ring-1 ring-white ring-offset-1 ring-offset-[#14171C]" : "opacity-80"
                        }`}
                        style={{ backgroundColor: heatmapColor(seg.segment_similarity_score) }}
                      />
                    );
                  })}
                </div>
              </div>
            )}

            {/* Custom Scrubber */}
            <input
              type="range"
              aria-label="Timeline scrubber"
              min={0}
              max={duration || 1}
              step={0.05}
              value={Math.min(currentTime, duration)}
              onChange={(e) => seekTo(Number(e.target.value))}
              className="w-full studio-scrubber"
            />

            {/* Transport Row */}
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => seekTo(currentTime - 0.5)}
                  aria-label="Step back 0.5 seconds"
                  className="p-1.5 rounded-md text-[#9CA3AF] hover:text-white hover:bg-[#262A31] transition-colors"
                >
                  <RotateCcw className="w-4 h-4" />
                </button>
                <button
                  type="button"
                  onClick={togglePlay}
                  aria-label={isPlaying ? "Pause" : "Play"}
                  className="h-9 w-9 rounded-full bg-[#B85038] text-white flex items-center justify-center hover:bg-[#9E422C] transition-colors"
                >
                  {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 ml-0.5" />}
                </button>
                <button
                  type="button"
                  onClick={() => seekTo(currentTime + 0.5)}
                  aria-label="Step forward 0.5 seconds"
                  className="p-1.5 rounded-md text-[#9CA3AF] hover:text-white hover:bg-[#262A31] transition-colors"
                >
                  <RotateCw className="w-4 h-4" />
                </button>
                <span className="ml-1 font-mono text-xs tabular-nums text-white">
                  {formatTime(currentTime)} <span className="text-[#9CA3AF]">/ {formatTime(duration)}</span>
                </span>
              </div>

              <div className="flex items-center gap-2">
                <div className="inline-flex rounded-md border border-[#262A31] bg-[#0E1013] p-0.5">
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
                      {r === 1 ? "1.0x" : `${r}x`}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  onClick={toggleMute}
                  aria-label={isMuted ? "Unmute" : "Mute"}
                  className="p-1.5 rounded-md border border-[#262A31] bg-[#0E1013] text-[#9CA3AF] hover:text-white"
                >
                  {isMuted ? <VolumeX className="w-3.5 h-3.5" /> : <Volume2 className="w-3.5 h-3.5" />}
                </button>
              </div>
            </div>

            {/* Keyboard hint + strict 4-color checkpoint legend */}
            <div className="pt-2.5 border-t border-[#262A31] flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono text-[#9CA3AF]">
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                {CHECKPOINT_PALETTE_4.map((cp) => (
                  <span key={cp.tier} className="inline-flex items-center gap-1">
                    <span className="w-2 h-2 rounded-full" style={{ backgroundColor: cp.hex }} />
                    <span>
                      {cp.label} {cp.range}
                    </span>
                  </span>
                ))}
              </div>
              <span className="hidden md:inline">
                Space Play · ←/→ ±0.5s · S Dots · M Mute
              </span>
            </div>
          </div>
        </section>

        {/* Right: Coaching Inspector (35%) */}
        <aside aria-label="Coaching inspector" className="xl:col-span-4 space-y-4">
          {/* Score Card */}
          <div className="studio-card p-5 space-y-4">
            <div className="flex items-end justify-between">
              <div>
                <p className="text-[11px] font-medium uppercase tracking-wider text-[#5A5E66]">
                  Overall Score
                </p>
                <p className="font-mono text-3xl font-semibold tabular-nums text-[#141619] mt-0.5">
                  {comp ? `${comp.overall_performance.overall_score.toFixed(1)}%` : "—"}
                </p>
              </div>
              <div className="text-right">
                <span className="inline-flex px-2 py-0.5 rounded-full bg-[#E6F1F0] text-[#2D6A68] text-[10px] font-mono uppercase">
                  {comp?.overall_performance.genre_applied || "—"}
                </span>
                <p className="font-mono text-[10px] text-[#5A5E66] mt-1 tabular-nums">
                  Conf {comp ? `${comp.overall_performance.alignment_confidence_score.toFixed(0)}%` : "—"}
                </p>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-3 pt-3 border-t border-[#E5E4DF] text-xs">
              <div>
                <p className="text-[#5A5E66] text-[11px]">Spatial</p>
                <p className="font-mono font-semibold tabular-nums text-[#141619] mt-0.5">
                  {comp ? `${comp.spatial_similarity.normalized_geometry_score.toFixed(0)}%` : "—"}
                </p>
              </div>
              <div>
                <p className="text-[#5A5E66] text-[11px]">Rhythm</p>
                <p className="font-mono font-semibold tabular-nums text-[#141619] mt-0.5">
                  {comp ? `${comp.rhythm_alignment.rhythm_score.toFixed(0)}%` : "—"}
                </p>
              </div>
              <div>
                <p className="text-[#5A5E66] text-[11px]">Tempo Ratio</p>
                <p className="font-mono font-semibold tabular-nums text-[#141619] mt-0.5">
                  {comp ? `${comp.overall_performance.tempo_ratio.toFixed(2)}x` : "—"}
                </p>
              </div>
            </div>
          </div>

          {/* Editorial Coach Summary */}
          {fb?.coach_summary && (
            <div className="studio-card p-4 border-l-2 border-l-[#B85038] space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#141619]">
                  <Sparkles className="w-3.5 h-3.5 text-[#B85038]" />
                  Coach Summary
                </span>
                {fb.llm_model_used && (
                  <span className="font-mono text-[10px] text-[#5A5E66] truncate max-w-[150px]">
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
                { key: "segments" as const, label: "Phrases" },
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

            {/* 4-color filter pills on Cues tab */}
            {activeTab === "corrections" && (
              <div className="px-3.5 py-2.5 border-b border-[#E5E4DF] flex items-center gap-1.5 overflow-x-auto">
                {(["all", "red", "orange", "yellow", "green"] as const).map((tier) => (
                  <button
                    key={tier}
                    type="button"
                    onClick={() => setSeverityFilter(tier)}
                    className={`px-2.5 py-1 rounded-full text-[11px] font-medium capitalize whitespace-nowrap transition-colors ${
                      severityFilter === tier
                        ? "bg-[#141619] text-white"
                        : "bg-[#F1F0EB] text-[#5A5E66] hover:text-[#141619]"
                    }`}
                  >
                    {tier}
                  </button>
                ))}
              </div>
            )}

            <div className="max-h-[420px] overflow-y-auto divide-y divide-[#E5E4DF]">
              {activeTab === "corrections" &&
                (filteredCorrections.length === 0 ? (
                  <p className="p-5 text-xs text-[#5A5E66]">No checkpoints match this color filter.</p>
                ) : (
                  filteredCorrections.map((item, idx) => {
                    const seekT = resolveAlignedSeekTime(
                      item.timestamp,
                      item.aligned_video_timestamp_s,
                      item.joint_name
                    );
                    const isActive = Math.abs(currentTime - seekT) < 0.85;
                    const cpInfo = getCheckpointColor4(item.angular_deviation);
                    const cpColor = item.checkpoint_color_hex || cpInfo.hex;
                    const canOpenQwen = cpInfo.tier === "red" || cpInfo.tier === "orange";
                    return (
                      <div
                        key={`${item.joint_name}-${idx}`}
                        className={`p-4 transition-colors border-l-[3px] space-y-2 ${
                          isActive ? "bg-[#F7EBE7]/65" : "hover:bg-[#F7F6F3]"
                        }`}
                        style={{ borderLeftColor: cpColor }}
                      >
                        <button
                          type="button"
                          onClick={() => seekTo(seekT)}
                          className="w-full text-left space-y-1.5"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xs font-semibold text-[#141619] capitalize">
                              {item.joint_name.replaceAll("_", " ")}
                              {item.beat_number ? ` · Beat ${item.beat_number}` : ""}
                            </span>
                            <span
                              className="font-mono text-[10px] font-semibold tabular-nums px-1.5 py-0.5 rounded text-white"
                              style={{ backgroundColor: cpColor }}
                            >
                              {item.angular_deviation.toFixed(1)}°
                            </span>
                          </div>
                          <p className="font-mono text-[10px] tabular-nums text-[#5A5E66]">
                            Aligned {seekT.toFixed(2)}s · Raw {item.timestamp.toFixed(2)}s
                          </p>
                          <p className="text-xs text-[#5A5E66] leading-relaxed">
                            {item.suggested_correction}
                          </p>
                        </button>
                        {canOpenQwen && (
                          <button
                            type="button"
                            onClick={() => setQwenDrawerItem(item)}
                            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-[#141619] text-white text-[11px] font-medium hover:bg-[#B85038] transition-colors"
                          >
                            <Sparkles className="w-3 h-3" />
                            View Qwen Pose Fix
                          </button>
                        )}
                      </div>
                    );
                  })
                ))}

              {activeTab === "joints" &&
                (jointStats.length === 0 ? (
                  <p className="p-5 text-xs text-[#5A5E66]">No calibrated joint metrics available.</p>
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
                          className="h-full transition-all"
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
                      <p className="font-mono text-[10px] tabular-nums text-[#5A5E66]">
                        Mean Δ {j.mean_deviation_deg.toFixed(1)}° · Max {j.max_deviation_deg.toFixed(1)}° ·{" "}
                        {Math.round(j.within_tolerance_ratio * 100)}% in tolerance
                      </p>
                    </div>
                  ))
                ))}

              {activeTab === "segments" &&
                ((fb?.movement_specific_corrections || []).length === 0 ? (
                  <p className="p-5 text-xs text-[#5A5E66]">No movement phrases available.</p>
                ) : (
                  fb?.movement_specific_corrections.map((seg) => {
                    const startT = resolveAlignedSeekTime(seg.student_time_range[0]);
                    return (
                      <button
                        key={seg.segment_id}
                        type="button"
                        onClick={() => seekTo(startT)}
                        className="w-full text-left p-4 hover:bg-[#F7F6F3] transition-colors space-y-1"
                      >
                        <div className="flex items-center justify-between text-xs gap-2">
                          <span className="font-semibold text-[#141619] truncate">
                            {seg.movement_name}
                          </span>
                          <span
                            className="font-mono text-[11px] font-semibold tabular-nums shrink-0"
                            style={{ color: heatmapColor(seg.segment_similarity_score) }}
                          >
                            {seg.assessment_status === "UNDETECTED"
                              ? "UNDETECTED"
                              : `${seg.segment_similarity_score.toFixed(0)}%`}
                          </span>
                        </div>
                        <p className="font-mono text-[10px] tabular-nums text-[#5A5E66]">
                          Aligned {startT.toFixed(2)}s · Raw {seg.student_time_range[0].toFixed(1)}s–
                          {seg.student_time_range[1].toFixed(1)}s
                        </p>
                        <p className="text-xs text-[#5A5E66]">{seg.summary}</p>
                      </button>
                    );
                  })
                ))}
            </div>
          </div>
        </aside>
      </div>

      {qwenDrawerItem && (
        <QwenFixDrawer item={qwenDrawerItem} onClose={() => setQwenDrawerItem(null)} />
      )}
    </div>
  );
}
