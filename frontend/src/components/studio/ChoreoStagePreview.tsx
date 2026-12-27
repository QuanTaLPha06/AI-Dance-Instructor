"use client";

import React from "react";

export interface ChoreoStagePreviewProps {
  mode: "side_by_side" | "overlap";
  showCheckpoints?: boolean;
  overlapOpacity?: number; // 0.2 .. 0.8
  currentTimeSec?: number;
  durationSec?: number;
  totalBeats?: number;
  compact?: boolean;
  choreographerSrc?: string;
  studentSrc?: string;
}

interface JointCheckpoint {
  id: string;
  label: string;
  xPct: number;
  yPct: number;
  deviationDeg: number;
  tier: "green" | "yellow" | "orange" | "red";
  hex: string;
  pulse?: boolean;
}

// 4-color biomechanical checkpoint HUD positioned over real studio dance frames:
// Green (<8°), Yellow (8–15°), Orange (15–25°), Red (>25°)
const CHECKPOINTS: JointCheckpoint[] = [
  {
    id: "right_elbow",
    label: "R Elbow 27.8°",
    xPct: 37,
    yPct: 39,
    deviationDeg: 27.8,
    tier: "red",
    hex: "#EF4444",
    pulse: true,
  },
  {
    id: "left_elbow",
    label: "L Elbow 11.2°",
    xPct: 63,
    yPct: 40,
    deviationDeg: 11.2,
    tier: "yellow",
    hex: "#EAB308",
  },
  {
    id: "spine_torso",
    label: "Torso 4.3°",
    xPct: 50,
    yPct: 42,
    deviationDeg: 4.3,
    tier: "green",
    hex: "#22C55E",
  },
  {
    id: "left_knee",
    label: "L Knee 18.4°",
    xPct: 56,
    yPct: 71,
    deviationDeg: 18.4,
    tier: "orange",
    hex: "#F97316",
    pulse: true,
  },
  {
    id: "right_knee",
    label: "R Knee 6.8°",
    xPct: 44,
    yPct: 71,
    deviationDeg: 6.8,
    tier: "green",
    hex: "#22C55E",
  },
];

function CheckpointDots({ compact }: { compact?: boolean }) {
  return (
    <div className="pointer-events-none absolute inset-0" aria-hidden="true">
      {CHECKPOINTS.map((cp) => (
        <div
          key={cp.id}
          className="absolute -translate-x-1/2 -translate-y-1/2 flex items-center gap-1.5"
          style={{ left: `${cp.xPct}%`, top: `${cp.yPct}%` }}
        >
          <span className="relative flex h-3.5 w-3.5 shrink-0 items-center justify-center">
            {cp.pulse && (
              <span
                className="animate-ping absolute inline-flex h-full w-full rounded-full opacity-55"
                style={{ backgroundColor: cp.hex }}
              />
            )}
            <span
              className="relative inline-flex h-3 w-3 rounded-full ring-2 ring-white shadow-[0_0_12px_rgba(0,0,0,0.65)]"
              style={{ backgroundColor: cp.hex }}
            />
          </span>
          {!compact && (
            <span
              className="hidden sm:inline-flex items-center px-1.5 py-0.5 rounded bg-[#0E1013]/88 border text-[9px] font-mono font-medium whitespace-nowrap text-white shadow-md backdrop-blur-xs"
              style={{ borderColor: cp.hex }}
            >
              {cp.label}
            </span>
          )}
        </div>
      ))}
    </div>
  );
}

/**
 * Photorealistic real-frame choreography stage supporting Side-by-Side and Overlap modes
 * with the 4-color biomechanical checkpoint HUD (Green / Yellow / Orange / Red).
 */
export function ChoreoStagePreview({
  mode,
  showCheckpoints = true,
  overlapOpacity = 0.42,
  currentTimeSec = 12.6,
  durationSec = 30,
  totalBeats = 32,
  compact = false,
  choreographerSrc = "/demo/choreographer_frame.jpg",
  studentSrc = "/demo/student_frame.jpg",
}: ChoreoStagePreviewProps) {
  const safeDur = Math.max(durationSec, 0.1);
  const progress = Math.max(0, Math.min(0.9999, currentTimeSec / safeDur));
  const currentBeat = Math.floor(progress * totalBeats) + 1;

  if (mode === "overlap") {
    return (
      <div className="relative w-full h-full bg-[#0E1013] overflow-hidden select-none">
        {/* Student take base */}
        <img
          src={studentSrc}
          alt="Student take frame with choreography overlap"
          className="absolute inset-0 w-full h-full object-cover object-center"
        />
        {/* Choreographer ghost silhouette blended over student */}
        <img
          src={choreographerSrc}
          alt="Choreographer target pose ghost overlay"
          className="absolute inset-0 w-full h-full object-cover object-center transition-opacity duration-150"
          style={{
            opacity: overlapOpacity,
            mixBlendMode: "screen",
            filter: "hue-rotate(115deg) saturate(1.25) contrast(1.08)",
          }}
        />
        {/* Subtle dark vignette for crisp HUD contrast */}
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-[#0E1013]/75 via-transparent to-[#0E1013]/45" />

        {/* HUD Badges */}
        <div className="absolute top-3 left-3 flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
          <span className="px-2 py-0.5 rounded bg-[#0E1013]/85 border border-[#22C55E]/60 text-[#86EFAC]">
            OVERLAP · {Math.round(overlapOpacity * 100)}% Ghost
          </span>
          <span className="px-2 py-0.5 rounded bg-[#0E1013]/85 border border-white/15 text-white tabular-nums">
            Beat {currentBeat} / {totalBeats}
          </span>
        </div>

        {showCheckpoints && <CheckpointDots compact={compact} />}
      </div>
    );
  }

  return (
    <div className="relative w-full h-full grid grid-cols-2 bg-[#0E1013] overflow-hidden select-none">
      {/* Left: Choreographer reference frame */}
      <div className="relative h-full overflow-hidden border-r border-[#B85038]/80">
        <img
          src={choreographerSrc}
          alt="Choreographer target pose reference frame"
          className="w-full h-full object-cover object-center"
        />
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-[#0E1013]/70 via-transparent to-[#0E1013]/45" />
        <div className="absolute top-2.5 left-2.5 flex items-center gap-1.5 font-mono text-[10px]">
          <span className="px-2 py-0.5 rounded bg-[#0E1013]/85 border border-[#22C55E]/60 text-[#86EFAC]">
            CHOREOGRAPHER
          </span>
        </div>
        {!compact && (
          <div className="absolute bottom-2.5 left-2.5 font-mono text-[10px] px-2 py-0.5 rounded bg-[#0E1013]/85 border border-white/15 text-white tabular-nums">
            Beat {currentBeat} / {totalBeats}
          </div>
        )}
      </div>

      {/* Right: Student take with 4-color checkpoints */}
      <div className="relative h-full overflow-hidden">
        <img
          src={studentSrc}
          alt="Student practice take with 4-color biomechanical checkpoints"
          className="w-full h-full object-cover object-center"
        />
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-[#0E1013]/70 via-transparent to-[#0E1013]/45" />
        <div className="absolute top-2.5 left-2.5 flex items-center gap-1.5 font-mono text-[10px]">
          <span className="px-2 py-0.5 rounded bg-[#0E1013]/85 border border-[#EF4444]/60 text-[#FCA5A5]">
            YOUR TAKE · TAKE #3
          </span>
        </div>
        {showCheckpoints && <CheckpointDots compact={compact} />}
      </div>
    </div>
  );
}
