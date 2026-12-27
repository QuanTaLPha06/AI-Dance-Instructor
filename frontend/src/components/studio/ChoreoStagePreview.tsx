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

type Pt = readonly [number, number];
type LandmarkMap = Record<number, Pt>;

// Natural dimensions of /demo/choreographer_frame.jpg and /demo/student_frame.jpg.
// Using preserveAspectRatio="xMidYMid slice" keeps SVG coordinates locked pixel-for-pixel
// to <img className="object-cover object-center" /> across every screen size & aspect ratio.
const FRAME_W = 1344;
const FRAME_H = 756;

// Real MediaPipe PoseLandmarker (pose_landmarker_lite.task) 2D landmarks in pixels.
const REF_LANDMARKS: LandmarkMap = {
  11: [740.4, 234.4], // left shoulder
  12: [607.4, 234.4], // right shoulder
  13: [815.0, 291.7], // left elbow
  14: [513.2, 240.8], // right elbow
  15: [884.7, 353.9], // left wrist
  16: [513.6, 146.3], // right wrist
  23: [714.6, 428.4], // left hip
  24: [636.2, 428.6], // right hip
  25: [776.4, 553.2], // left knee
  26: [574.6, 549.8], // right knee
  27: [806.3, 672.9], // left ankle
  28: [552.6, 672.9], // right ankle
};

const STU_LANDMARKS: LandmarkMap = {
  11: [736.4, 199.6], // left shoulder
  12: [612.0, 221.0], // right shoulder
  13: [775.5, 283.6], // left elbow
  14: [549.7, 286.8], // right elbow
  15: [769.9, 376.7], // left wrist
  16: [467.1, 272.8], // right wrist
  23: [712.0, 404.4], // left hip
  24: [638.0, 404.3], // right hip
  25: [722.2, 541.0], // left knee
  26: [627.2, 536.5], // right knee
  27: [709.2, 666.0], // left ankle
  28: [642.0, 664.9], // right ankle
};

interface JointSpec {
  id: string;
  idx: number;
  label: string;
  deviationDeg: number;
  hex: string;
  side: "left" | "right";
  labelDx: number;
  labelDy: number;
}

// Exact 3D world-landmark angle differences computed between choreographer_frame.jpg & student_frame.jpg:
// Green (<8°), Yellow (8–15°), Orange (15–25°), Red (>25°)
const STU_JOINTS: JointSpec[] = [
  {
    id: "right_shoulder",
    idx: 12,
    label: "R Shldr 53.9°",
    deviationDeg: 53.9,
    hex: "#EF4444",
    side: "left",
    labelDx: -76,
    labelDy: -68,
  },
  {
    id: "right_elbow",
    idx: 14,
    label: "R Elbow 8.1°",
    deviationDeg: 8.1,
    hex: "#EAB308",
    side: "left",
    labelDx: -40,
    labelDy: 66,
  },
  {
    id: "right_knee",
    idx: 26,
    label: "R Knee 8.3°",
    deviationDeg: 8.3,
    hex: "#EAB308",
    side: "left",
    labelDx: -60,
    labelDy: 4,
  },
  {
    id: "left_shoulder",
    idx: 11,
    label: "L Shldr 23.3°",
    deviationDeg: 23.3,
    hex: "#F97316",
    side: "right",
    labelDx: 64,
    labelDy: -46,
  },
  {
    id: "left_elbow",
    idx: 13,
    label: "L Elbow 15.0°",
    deviationDeg: 15.0,
    hex: "#F97316",
    side: "right",
    labelDx: 44,
    labelDy: 24,
  },
  {
    id: "left_knee",
    idx: 25,
    label: "L Knee 7.9°",
    deviationDeg: 7.9,
    hex: "#22C55E",
    side: "right",
    labelDx: 58,
    labelDy: 4,
  },
];

// Bones colored by the worst connected joint deviation (matches backend comparison_video_renderer.py).
const STU_BONES: Array<readonly [number, number, string]> = [
  [11, 12, "#22C55E"], // shoulders / torso top (torso lean 0.7°)
  [11, 23, "#22C55E"], // left torso
  [12, 24, "#22C55E"], // right torso
  [23, 24, "#22C55E"], // hips
  [12, 14, "#EF4444"], // right upper arm (R Shoulder 53.9° Red)
  [14, 16, "#EAB308"], // right forearm (R Elbow 8.1° Yellow)
  [11, 13, "#F97316"], // left upper arm (L Shoulder 23.3° Orange)
  [13, 15, "#F97316"], // left forearm (L Elbow 15.0° Orange)
  [24, 26, "#EAB308"], // right thigh (R Knee 8.3° Yellow)
  [26, 28, "#EAB308"], // right shin (R Knee 8.3° Yellow)
  [23, 25, "#22C55E"], // left thigh (L Knee 7.9° Green)
  [25, 27, "#22C55E"], // left shin (L Knee 7.9° Green)
];

const REF_BONES: Array<readonly [number, number]> = [
  [11, 12],
  [11, 23],
  [12, 24],
  [23, 24],
  [12, 14],
  [14, 16],
  [11, 13],
  [13, 15],
  [24, 26],
  [26, 28],
  [23, 25],
  [25, 27],
];

function ReferenceSkeletonOverlay() {
  return (
    <svg
      viewBox={`0 0 ${FRAME_W} ${FRAME_H}`}
      preserveAspectRatio="xMidYMid slice"
      className="pointer-events-none absolute inset-0 w-full h-full"
      aria-hidden="true"
    >
      {REF_BONES.map(([a, b]) => {
        const [x1, y1] = REF_LANDMARKS[a];
        const [x2, y2] = REF_LANDMARKS[b];
        return (
          <line
            key={`${a}-${b}`}
            x1={x1}
            y1={y1}
            x2={x2}
            y2={y2}
            stroke="#22C55E"
            strokeOpacity={0.78}
            strokeWidth={5}
            strokeLinecap="round"
          />
        );
      })}
      {Object.entries(REF_LANDMARKS).map(([k, [x, y]]) => (
        <circle
          key={k}
          cx={x}
          cy={y}
          r={6.5}
          fill="#22C55E"
          stroke="#FFFFFF"
          strokeWidth={2.5}
        />
      ))}
    </svg>
  );
}

function StudentSkeletonOverlay({ compact }: { compact?: boolean }) {
  return (
    <svg
      viewBox={`0 0 ${FRAME_W} ${FRAME_H}`}
      preserveAspectRatio="xMidYMid slice"
      className="pointer-events-none absolute inset-0 w-full h-full"
      aria-hidden="true"
    >
      {/* 4-color skeleton bones */}
      {STU_BONES.map(([a, b, hex]) => {
        const [x1, y1] = STU_LANDMARKS[a];
        const [x2, y2] = STU_LANDMARKS[b];
        return (
          <line
            key={`${a}-${b}`}
            x1={x1}
            y1={y1}
            x2={x2}
            y2={y2}
            stroke={hex}
            strokeOpacity={0.92}
            strokeWidth={6}
            strokeLinecap="round"
          />
        );
      })}

      {/* All secondary landmarks (wrists, hips, ankles) */}
      {[15, 16, 23, 24, 27, 28].map((idx) => {
        const [x, y] = STU_LANDMARKS[idx];
        return (
          <circle
            key={`pt-${idx}`}
            cx={x}
            cy={y}
            r={6.5}
            fill="#141619"
            stroke="#FFFFFF"
            strokeWidth={2.5}
          />
        );
      })}

      {/* Primary 4-color joint checkpoints + optional leader-line labels */}
      {STU_JOINTS.map((j) => {
        const [x, y] = STU_LANDMARKS[j.idx];
        const lx = x + j.labelDx;
        const ly = y + j.labelDy;
        const pillW = compact ? 0 : Math.max(122, j.label.length * 8.6 + 26);
        const pillH = 28;
        const pillX = j.side === "left" ? lx - pillW : lx;
        const pillY = ly - pillH / 2;
        const anchorX = j.side === "left" ? lx : lx;

        return (
          <g key={j.id}>
            {!compact && (
              <>
                <line
                  x1={x}
                  y1={y}
                  x2={anchorX}
                  y2={ly}
                  stroke={j.hex}
                  strokeOpacity={0.85}
                  strokeWidth={2}
                  strokeDasharray="4 3"
                />
                <rect
                  x={pillX}
                  y={pillY}
                  width={pillW}
                  height={pillH}
                  rx={6}
                  fill="#0E1013"
                  fillOpacity={0.88}
                  stroke={j.hex}
                  strokeOpacity={0.8}
                  strokeWidth={1.5}
                />
                <circle cx={pillX + 13} cy={ly} r={4.5} fill={j.hex} />
                <text
                  x={pillX + 24}
                  y={ly + 4.5}
                  fill="#FFFFFF"
                  fontSize={13.5}
                  fontWeight={600}
                  fontFamily="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
                >
                  {j.label}
                </text>
              </>
            )}
            <circle
              cx={x}
              cy={y}
              r={11}
              fill={j.hex}
              stroke="#FFFFFF"
              strokeWidth={3}
            />
          </g>
        );
      })}
    </svg>
  );
}

/**
 * Photorealistic real-frame choreography stage supporting Side-by-Side and Overlap modes
 * with pixel-exact MediaPipe PoseLandmarker 4-color skeleton & joint checkpoints.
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
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-[#0E1013]/70 via-transparent to-[#0E1013]/40" />

        {showCheckpoints && <StudentSkeletonOverlay compact={compact} />}

        <div className="absolute top-3 left-3 flex items-center gap-2 font-mono text-[10px] text-white/95">
          <span className="px-2 py-0.5 rounded bg-[#0E1013]/75">
            Overlap · {Math.round(overlapOpacity * 100)}%
          </span>
          <span className="px-2 py-0.5 rounded bg-[#0E1013]/75 tabular-nums">
            Beat {currentBeat} / {totalBeats}
          </span>
        </div>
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
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-[#0E1013]/65 via-transparent to-[#0E1013]/40" />
        {showCheckpoints && <ReferenceSkeletonOverlay />}
        <div className="absolute top-2.5 left-2.5 font-mono text-[10px] text-white/95">
          <span className="px-2 py-0.5 rounded bg-[#0E1013]/75">Choreographer</span>
        </div>
        {!compact && (
          <div className="absolute bottom-2.5 left-2.5 font-mono text-[10px] px-2 py-0.5 rounded bg-[#0E1013]/75 text-white/90 tabular-nums">
            Beat {currentBeat} / {totalBeats}
          </div>
        )}
      </div>

      {/* Right: Student take with pixel-exact MediaPipe 4-color skeleton */}
      <div className="relative h-full overflow-hidden">
        <img
          src={studentSrc}
          alt="Student practice take with 4-color biomechanical checkpoints"
          className="w-full h-full object-cover object-center"
        />
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-[#0E1013]/65 via-transparent to-[#0E1013]/40" />
        {showCheckpoints && <StudentSkeletonOverlay compact={compact} />}
        <div className="absolute top-2.5 left-2.5 font-mono text-[10px] text-white/95">
          <span className="px-2 py-0.5 rounded bg-[#0E1013]/75">Your take</span>
        </div>
      </div>
    </div>
  );
}
