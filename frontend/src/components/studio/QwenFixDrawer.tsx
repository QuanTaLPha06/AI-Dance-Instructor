"use client";

import React, { useState } from "react";
import { AlertCircle, CheckCircle2, Sparkles, X } from "lucide-react";
import type { FeedbackCorrectionItem } from "../../types/twoStage";
import { resolveApiUrl } from "../../lib/secureApi";

interface QwenFixDrawerProps {
  item: FeedbackCorrectionItem;
  onClose: () => void;
}

/**
 * Before/After Qwen Image-to-Image pose correction drawer.
 * Displays ONLY real MediaPipe-verified angle deltas (never fabricated scores).
 * Gracefully explains unavailable status when Qwen / MediaPipe verification is absent.
 */
export function QwenFixDrawer({ item, onClose }: QwenFixDrawerProps) {
  const [splitPct, setSplitPct] = useState(50);

  const origUrl = item.qwen_original_url ? resolveApiUrl(item.qwen_original_url) : null;
  const fixedUrl = item.qwen_preview_url ? resolveApiUrl(item.qwen_preview_url) : null;
  const isVerified = item.qwen_preview_status === "verified" && Boolean(origUrl && fixedUrl);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#0E1013]/75 p-4 overflow-y-auto backdrop-blur-xs animate-stage-in"
      role="dialog"
      aria-modal="true"
      aria-label={`Qwen pose fix for ${item.joint_name.replaceAll("_", " ")}`}
    >
      <div className="w-full max-w-2xl max-h-[90vh] overflow-y-auto rounded-2xl bg-[#14171C] border border-[#262A31] text-white shadow-[0_28px_70px_rgba(0,0,0,0.6)]">
        {/* Header */}
        <div className="px-5 py-4 border-b border-[#262A31] flex items-start justify-between gap-4">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-white">
                <Sparkles className="w-3.5 h-3.5 text-[#B85038]" />
                See Your Corrected Pose
              </span>
              {item.beat_number && (
                <span className="font-mono text-[10px] px-2 py-0.5 rounded bg-[#0E1013] border border-[#262A31] text-[#9CA3AF]">
                  Beat {item.beat_number}
                </span>
              )}
              <span
                className="font-mono text-[10px] font-semibold px-2 py-0.5 rounded text-white"
                style={{ backgroundColor: item.checkpoint_color_hex || item.color_hex || "#EF4444" }}
              >
                {item.angular_deviation.toFixed(1)}° off
              </span>
            </div>
            <p className="text-xs text-[#9CA3AF] capitalize">
              {item.joint_name.replaceAll("_", " ")} · Your {item.student_angle.toFixed(0)}° → Target{" "}
              {item.reference_angle.toFixed(0)}°
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close Qwen Pose Fix drawer"
            className="p-1.5 rounded-md text-[#9CA3AF] hover:text-white hover:bg-[#262A31]"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="p-5 space-y-4">
          {isVerified && origUrl && fixedUrl ? (
            <>
              <div className="relative aspect-[16/9] rounded-xl overflow-hidden bg-[#0E1013] border border-[#262A31] select-none">
                {/* Base: Qwen Corrected Frame */}
                <img
                  src={fixedUrl}
                  alt="Qwen image-to-image corrected pose frame"
                  className="absolute inset-0 w-full h-full object-cover object-center"
                />
                {/* Clipped Overlay: Student Original Frame */}
                <div
                  className="absolute inset-0 overflow-hidden"
                  style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
                >
                  <img
                    src={origUrl}
                    alt="Original student frame before pose correction"
                    className="w-full h-full object-cover object-center"
                  />
                </div>
                {/* Divider Handle */}
                <div
                  className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-white shadow-[0_0_12px_rgba(0,0,0,0.8)]"
                  style={{ left: `${splitPct}%` }}
                >
                  <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 h-7 w-7 rounded-full bg-white text-[#141619] flex items-center justify-center font-mono text-[10px] font-bold shadow-lg">
                    ⇆
                  </div>
                </div>
                <span className="absolute top-2.5 left-2.5 font-mono text-[10px] px-2 py-0.5 rounded bg-[#0E1013]/85 border border-[#EF4444]/60 text-[#FCA5A5]">
                  YOUR FRAME ({item.student_angle.toFixed(0)}°)
                </span>
                <span className="absolute top-2.5 right-2.5 font-mono text-[10px] px-2 py-0.5 rounded bg-[#0E1013]/85 border border-[#22C55E]/60 text-[#86EFAC]">
                  QWEN CORRECTED ({item.reference_angle.toFixed(0)}°)
                </span>
              </div>

              <div className="space-y-1.5">
                <div className="flex items-center justify-between font-mono text-[10px] text-[#9CA3AF]">
                  <span>Your Frame</span>
                  <span>Drag to compare ({splitPct}%)</span>
                  <span>Qwen Corrected</span>
                </div>
                <input
                  type="range"
                  aria-label="Before and after pose comparison slider"
                  min={5}
                  max={95}
                  value={splitPct}
                  onChange={(e) => setSplitPct(Number(e.target.value))}
                  className="w-full studio-scrubber"
                />
              </div>

              <div className="rounded-lg bg-[#12261C] border border-[#22C55E]/35 px-3.5 py-2.5 flex items-center justify-between gap-3 text-xs">
                <span className="inline-flex items-center gap-2 text-[#86EFAC]">
                  <CheckCircle2 className="w-4 h-4 shrink-0" />
                  MediaPipe Re-Verified Angle Improvement
                </span>
                <span className="font-mono font-semibold text-white tabular-nums">
                  {typeof item.qwen_verified_delta_deg === "number"
                    ? `-${item.qwen_verified_delta_deg.toFixed(1)}° error`
                    : "Verified"}
                </span>
              </div>
            </>
          ) : (
            <div className="rounded-xl bg-[#0E1013] border border-[#262A31] p-6 text-center space-y-2">
              <AlertCircle className="w-6 h-6 text-[#F5C16C] mx-auto" />
              <p className="text-sm font-medium text-white">Qwen Pose Preview Unavailable</p>
              <p className="text-xs text-[#9CA3AF] max-w-md mx-auto">
                Visual image-to-image correction requires an active Qwen inference token and passing
                MediaPipe landmark re-verification. We never display unverified placeholder scores.
              </p>
            </div>
          )}

          <div className="rounded-lg bg-[#0E1013] border border-[#262A31] p-3.5 space-y-1">
            <p className="font-mono text-[10px] uppercase tracking-wider text-[#9CA3AF]">
              Actionable Fix Cue
            </p>
            <p className="text-xs text-[#F3F4F6] leading-relaxed">{item.suggested_correction}</p>
            <p className="text-[11px] text-[#9CA3AF] pt-1">{item.practice_recommendation}</p>
          </div>
        </div>
      </div>
    </div>
  );
}
