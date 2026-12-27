"use client";

import React, { useEffect, useRef } from "react";

interface BiomechanicalCanvasProps {
  mode?: "split" | "overlay";
  showSkeleton?: boolean;
  /** Controlled playback timestamp in seconds (0..16). If omitted, auto-plays smoothly. */
  timeSec?: number;
  durationSec?: number;
  isPlaying?: boolean;
  compact?: boolean;
  className?: string;
}

type Pt = [number, number];

interface Pose {
  head: Pt;
  neck: Pt;
  lShoulder: Pt;
  rShoulder: Pt;
  lElbow: Pt;
  rElbow: Pt;
  lWrist: Pt;
  rWrist: Pt;
  lHip: Pt;
  rHip: Pt;
  lKnee: Pt;
  rKnee: Pt;
  lAnkle: Pt;
  rAnkle: Pt;
}

const BONES: Array<[keyof Pose, keyof Pose]> = [
  ["neck", "lShoulder"],
  ["neck", "rShoulder"],
  ["lShoulder", "lElbow"],
  ["lElbow", "lWrist"],
  ["rShoulder", "rElbow"],
  ["rElbow", "rWrist"],
  ["lShoulder", "lHip"],
  ["rShoulder", "rHip"],
  ["lHip", "rHip"],
  ["lHip", "lKnee"],
  ["lKnee", "lAnkle"],
  ["rHip", "rKnee"],
  ["rKnee", "rAnkle"],
];

function computeChoreoPose(t: number, isStudent: boolean): Pose {
  const phase = (t / 16) * Math.PI * 4;
  const sway = Math.sin(phase * 0.5) * 0.04;
  const breath = Math.cos(phase) * 0.012;
  const stepL = Math.max(0, Math.sin(phase)) * 0.05;
  const stepR = Math.max(0, -Math.sin(phase)) * 0.05;

  // Deliberate realistic student elbow/knee deviation during phrase 3 (t = 5..8s) and phrase 4 (t = 8..11s)
  const elbowWindow = isStudent ? Math.max(0, 1 - Math.abs(t - 6.4) / 2.2) : 0;
  const kneeWindow = isStudent ? Math.max(0, 1 - Math.abs(t - 9.35) / 2.0) : 0;

  const cx = 0.5 + sway;
  const hipY = 0.56 + breath;
  const shY = 0.34 + breath;

  const lArmAngle = -0.55 + Math.sin(phase * 0.85) * 0.45;
  const rArmAngle = 0.55 - Math.cos(phase * 0.85) * 0.45 + elbowWindow * 0.52;

  const lShoulder: Pt = [cx - 0.095, shY];
  const rShoulder: Pt = [cx + 0.095, shY];

  const lElbow: Pt = [
    lShoulder[0] - Math.cos(lArmAngle) * 0.13,
    lShoulder[1] + Math.sin(lArmAngle) * 0.12 - 0.02,
  ];
  const rElbow: Pt = [
    rShoulder[0] + Math.cos(rArmAngle) * 0.13,
    rShoulder[1] + Math.sin(rArmAngle) * 0.12 - 0.02 + elbowWindow * 0.045,
  ];

  const lWrist: Pt = [
    lElbow[0] - 0.09 * Math.cos(lArmAngle - 0.8),
    lElbow[1] + 0.1 * Math.sin(lArmAngle - 0.8) - 0.04,
  ];
  const rWrist: Pt = [
    rElbow[0] + 0.09 * Math.cos(rArmAngle - 0.75 + elbowWindow * 0.45),
    rElbow[1] + 0.1 * Math.sin(rArmAngle - 0.75 + elbowWindow * 0.45) - 0.04 + elbowWindow * 0.06,
  ];

  const lHip: Pt = [cx - 0.058, hipY];
  const rHip: Pt = [cx + 0.058, hipY];

  const lKnee: Pt = [lHip[0] - 0.025, hipY + 0.155 - stepL * 0.6];
  const rKnee: Pt = [rHip[0] + 0.025 + kneeWindow * 0.035, hipY + 0.155 - stepR * 0.6 - kneeWindow * 0.02];

  const lAnkle: Pt = [lKnee[0] - 0.015, 0.86 - stepL];
  const rAnkle: Pt = [rKnee[0] + 0.015, 0.86 - stepR];

  return {
    head: [cx, shY - 0.105],
    neck: [cx, shY - 0.02],
    lShoulder,
    rShoulder,
    lElbow,
    rElbow,
    lWrist,
    rWrist,
    lHip,
    rHip,
    lKnee,
    rKnee,
    lAnkle,
    rAnkle,
  };
}

function drawGrid(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number) {
  ctx.save();
  ctx.strokeStyle = "rgba(255,255,255,0.035)";
  ctx.lineWidth = 1;
  const step = 36;
  for (let gx = x; gx <= x + w; gx += step) {
    ctx.beginPath();
    ctx.moveTo(gx, y);
    ctx.lineTo(gx, y + h);
    ctx.stroke();
  }
  for (let gy = y; gy <= y + h; gy += step) {
    ctx.beginPath();
    ctx.moveTo(x, gy);
    ctx.lineTo(x + w, gy);
    ctx.stroke();
  }
  // Subtle stage floor baseline
  ctx.strokeStyle = "rgba(255,255,255,0.1)";
  ctx.beginPath();
  ctx.moveTo(x + 24, y + h * 0.87);
  ctx.lineTo(x + w - 24, y + h * 0.87);
  ctx.stroke();
  ctx.restore();
}

function drawSilhouetteAndSkeleton(
  ctx: CanvasRenderingContext2D,
  pose: Pose,
  boxX: number,
  boxY: number,
  boxW: number,
  boxH: number,
  options: {
    color: string;
    dashed?: boolean;
    alpha?: number;
    showSkeleton: boolean;
    elbowHighlight?: number;
    kneeHighlight?: number;
  }
) {
  const map = (pt: Pt): Pt => [boxX + pt[0] * boxW, boxY + pt[1] * boxH];

  ctx.save();
  ctx.globalAlpha = options.alpha ?? 1;

  // Soft studio body silhouette (gives realistic figure depth behind skeleton)
  const shL = map(pose.lShoulder);
  const shR = map(pose.rShoulder);
  const hL = map(pose.lHip);
  const hR = map(pose.rHip);
  const head = map(pose.head);

  ctx.fillStyle = "rgba(255,255,255,0.045)";
  ctx.beginPath();
  ctx.moveTo(shL[0], shL[1]);
  ctx.lineTo(shR[0], shR[1]);
  ctx.lineTo(hR[0] + 6, hR[1] + 6);
  ctx.lineTo(hL[0] - 6, hL[1] + 6);
  ctx.closePath();
  ctx.fill();

  ctx.beginPath();
  ctx.arc(head[0], head[1], Math.max(10, boxH * 0.046), 0, Math.PI * 2);
  ctx.fill();

  if (options.showSkeleton) {
    ctx.strokeStyle = options.color;
    ctx.lineWidth = options.dashed ? 2 : 2.6;
    ctx.lineCap = "round";
    if (options.dashed) ctx.setLineDash([5, 5]);

    for (const [a, b] of BONES) {
      const p1 = map(pose[a]);
      const p2 = map(pose[b]);
      ctx.beginPath();
      ctx.moveTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // Head outline
    ctx.beginPath();
    ctx.arc(head[0], head[1], Math.max(10, boxH * 0.046), 0, Math.PI * 2);
    ctx.stroke();

    // Joints
    const jointKeys: Array<keyof Pose> = [
      "lShoulder",
      "rShoulder",
      "lElbow",
      "rElbow",
      "lWrist",
      "rWrist",
      "lHip",
      "rHip",
      "lKnee",
      "rKnee",
      "lAnkle",
      "rAnkle",
    ];
    for (const k of jointKeys) {
      const p = map(pose[k]);
      const isErrElbow = k === "rElbow" && (options.elbowHighlight ?? 0) > 0.25;
      const isErrKnee = k === "rKnee" && (options.kneeHighlight ?? 0) > 0.25;
      if (isErrElbow || isErrKnee) {
        const ringColor = isErrElbow ? "#C53030" : "#B7791F";
        ctx.save();
        ctx.strokeStyle = ringColor;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(p[0], p[1], 14, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillStyle = ringColor;
        ctx.beginPath();
        ctx.arc(p[0], p[1], 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      } else {
        ctx.fillStyle = options.color;
        ctx.beginPath();
        ctx.arc(p[0], p[1], 3.8, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  ctx.restore();
}

export function BiomechanicalCanvas({
  mode = "split",
  showSkeleton = true,
  timeSec,
  durationSec = 16,
  isPlaying = true,
  compact = false,
  className = "",
}: BiomechanicalCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const internalTimeRef = useRef(timeSec ?? 2.4);

  useEffect(() => {
    if (typeof timeSec === "number") {
      internalTimeRef.current = timeSec;
    }
  }, [timeSec]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let rafId = 0;
    let lastTs = performance.now();

    const renderFrame = (now: number) => {
      const dt = Math.min(0.05, (now - lastTs) / 1000);
      lastTs = now;

      if (typeof timeSec !== "number" && isPlaying) {
        internalTimeRef.current = (internalTimeRef.current + dt) % durationSec;
      }

      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const targetW = Math.max(1, Math.round(rect.width * dpr));
      const targetH = Math.max(1, Math.round(rect.height * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const w = rect.width;
      const h = rect.height;

      // Studio dark background
      ctx.fillStyle = "#0E1013";
      ctx.fillRect(0, 0, w, h);

      const t = internalTimeRef.current;
      const refPose = computeChoreoPose(t, false);
      const stuPose = computeChoreoPose(t, true);
      const elbowDev = Math.max(0, 1 - Math.abs(t - 6.4) / 2.2);
      const kneeDev = Math.max(0, 1 - Math.abs(t - 9.35) / 2.0);
      const liveElbowDeg = (6.2 + elbowDev * 18.4).toFixed(1);

      if (mode === "split") {
        const half = w / 2;
        drawGrid(ctx, 0, 0, half, h);
        drawGrid(ctx, half, 0, half, h);

        // Center divider hairline
        ctx.strokeStyle = "#262A31";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(half, 0);
        ctx.lineTo(half, h);
        ctx.stroke();

        drawSilhouetteAndSkeleton(ctx, refPose, 0, 0, half, h, {
          color: "#2D9B98",
          showSkeleton,
        });
        drawSilhouetteAndSkeleton(ctx, stuPose, half, 0, half, h, {
          color: "#E5E7EB",
          showSkeleton,
          elbowHighlight: elbowDev,
          kneeHighlight: kneeDev,
        });

        // Subtle panel tags
        ctx.font = "500 10px 'JetBrains Mono', ui-monospace, monospace";
        ctx.fillStyle = "#2D9B98";
        ctx.fillText("INSTRUCTOR · REF", 14, 22);
        ctx.fillStyle = "#D1D5DB";
        ctx.fillText("STUDENT · DTW ALIGNED", half + 14, 22);
      } else {
        drawGrid(ctx, 0, 0, w, h);
        drawSilhouetteAndSkeleton(ctx, refPose, 0, 0, w, h, {
          color: "#2D9B98",
          dashed: true,
          alpha: 0.72,
          showSkeleton,
        });
        drawSilhouetteAndSkeleton(ctx, stuPose, 0, 0, w, h, {
          color: "#E5E7EB",
          showSkeleton,
          elbowHighlight: elbowDev,
          kneeHighlight: kneeDev,
        });

        ctx.font = "500 10px 'JetBrains Mono', ui-monospace, monospace";
        ctx.fillStyle = "#9CA3AF";
        ctx.fillText("OVERLAY · DASHED = INSTRUCTOR REF", 14, 22);
      }

      // Live joint deviation telemetry chip inside canvas
      if (!compact && showSkeleton) {
        const badgeW = 178;
        const badgeH = 26;
        const bx = w - badgeW - 14;
        const by = h - badgeH - 14;
        const isHigh = Number(liveElbowDeg) >= 18;
        ctx.fillStyle = "rgba(23,26,31,0.9)";
        ctx.strokeStyle = isHigh ? "rgba(197,48,48,0.7)" : "rgba(45,155,152,0.5)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(bx, by, badgeW, badgeH, 6);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = isHigh ? "#F87171" : "#5EEAD4";
        ctx.beginPath();
        ctx.arc(bx + 12, by + badgeH / 2, 3.5, 0, Math.PI * 2);
        ctx.fill();

        ctx.font = "500 10.5px 'JetBrains Mono', ui-monospace, monospace";
        ctx.fillStyle = "#F3F4F6";
        ctx.fillText(`R. ELBOW Δ ${liveElbowDeg}°`, bx + 23, by + 16.5);
      }

      rafId = requestAnimationFrame(renderFrame);
    };

    rafId = requestAnimationFrame(renderFrame);
    return () => cancelAnimationFrame(rafId);
  }, [mode, showSkeleton, timeSec, durationSec, isPlaying, compact]);

  return (
    <canvas
      ref={canvasRef}
      aria-label="Animated Instructor vs Student biomechanical skeleton comparison"
      className={`block w-full h-full ${className}`}
    />
  );
}
