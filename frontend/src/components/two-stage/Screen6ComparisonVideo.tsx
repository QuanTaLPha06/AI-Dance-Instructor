"use client";

import React, { useRef } from "react";
import { ArrowLeft, Download, Film, Play } from "lucide-react";
import type { DanceFeedbackReport, RenderResult } from "../../types/twoStage";

interface Screen6ComparisonVideoProps {
  videoUrl: string;
  renderResult?: RenderResult;
  feedback: DanceFeedbackReport;
  onBackToDashboard: () => void;
}

export function Screen6ComparisonVideo({
  videoUrl,
  renderResult,
  feedback,
  onBackToDashboard,
}: Screen6ComparisonVideoProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const seekToTimestamp = (sec: number) => {
    if (videoRef.current) {
      videoRef.current.currentTime = Math.max(0, sec);
      videoRef.current.play().catch(() => {});
    }
  };

  return (
    <section className="kathak-glass p-6 md:p-8 rounded-3xl border border-amber-500/35 flex flex-col gap-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-amber-500/20 pb-4">
        <div>
          <span className="text-[11px] font-mono uppercase tracking-widest text-amber-400">
            Screen 6 • Final Synchronized Comparison Video
          </span>
          <h2 className="text-xl md:text-2xl font-bold font-cinzel text-gold-gradient mt-1 flex items-center gap-2">
            <Film className="w-5 h-5 text-amber-400" />
            Instructor &amp; Student Split-Screen with Skeletal Overlays
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={onBackToDashboard}
            className="px-4 py-2.5 rounded-xl bg-black/40 hover:bg-amber-950/50 border border-amber-500/35 text-amber-200 text-xs font-bold flex items-center gap-1.5 cursor-pointer"
          >
            <ArrowLeft className="w-4 h-4" />
            Back to Dashboard
          </button>

          <a
            href={videoUrl}
            download={`aidance_comparison_${feedback.reference_profile_id}.mp4`}
            className="kathak-btn-gold px-5 py-2.5 rounded-xl font-cinzel font-bold text-xs flex items-center gap-2 cursor-pointer"
          >
            <Download className="w-4 h-4" />
            Download Final MP4
          </a>
        </div>
      </div>

      {/* Synchronized Split-Screen MP4 Player */}
      <div className="w-full rounded-2xl overflow-hidden bg-black border-2 border-amber-500/40 shadow-2xl">
        <video
          ref={videoRef}
          src={videoUrl}
          controls
          playsInline
          className="w-full max-h-[540px] object-contain mx-auto"
        />
      </div>

      {renderResult && (
        <div className="flex flex-wrap items-center gap-4 text-[11px] font-mono text-amber-200/80 bg-black/35 px-4 py-2.5 rounded-xl border border-amber-500/20">
          <span>Profile: <strong className="text-amber-300">{renderResult.profile}</strong></span>
          <span>Resolution: <strong className="text-amber-300">{renderResult.width}x{renderResult.height}</strong></span>
          <span>Duration: <strong className="text-amber-300">{renderResult.duration_sec.toFixed(1)}s</strong></span>
          <span>Audio: <strong className="text-amber-300">{renderResult.audio_source_used}</strong></span>
          <span>Size: <strong className="text-amber-300">{(renderResult.file_size_bytes / (1024 * 1024)).toFixed(2)} MB</strong></span>
        </div>
      )}

      {/* Interactive Timestamp Navigation */}
      <div className="flex flex-col gap-3">
        <h3 className="text-sm font-bold font-cinzel text-amber-200">
          Timestamp Navigation &amp; Correction Suggestions (Click to Jump)
        </h3>

        {feedback.immediate_corrections.length === 0 ? (
          <div className="p-4 rounded-2xl bg-emerald-950/30 border border-emerald-500/40 text-emerald-200 text-xs">
            No timestamped corrections flagged in this routine.
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {feedback.immediate_corrections.map((item, idx) => (
              <button
                key={idx}
                type="button"
                onClick={() => seekToTimestamp(item.timestamp)}
                className="text-left p-3.5 rounded-2xl bg-black/40 hover:bg-amber-950/40 border border-amber-500/25 hover:border-amber-400 transition-all flex items-start gap-3 cursor-pointer"
              >
                <span
                  className="mt-0.5 px-2 py-1 rounded-lg text-[10px] font-mono font-bold text-black flex items-center gap-1 shrink-0"
                  style={{ backgroundColor: item.color_hex }}
                >
                  <Play className="w-3 h-3" />
                  {item.timestamp.toFixed(2)}s
                </span>
                <div>
                  <p className="text-xs font-bold text-amber-200">
                    {item.joint_name.replace(/_/g, " ").toUpperCase()} • {item.severity}
                  </p>
                  <p className="text-xs text-amber-100/85 mt-0.5">{item.suggested_correction}</p>
                </div>
              </button>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
