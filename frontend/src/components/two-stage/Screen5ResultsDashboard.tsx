"use client";

import React from "react";
import { Award, Film, ShieldCheck, Sparkles, TrendingUp } from "lucide-react";
import {
  FIVE_LEVEL_SEVERITY_PALETTE,
  type ComparisonReport,
  type DanceFeedbackReport,
} from "../../types/twoStage";

interface Screen5ResultsDashboardProps {
  comparison: ComparisonReport;
  feedback: DanceFeedbackReport;
  hasVideo: boolean;
  onOpenComparisonVideo: () => void;
}

export function Screen5ResultsDashboard({
  comparison,
  feedback,
  hasVideo,
  onOpenComparisonVideo,
}: Screen5ResultsDashboardProps) {
  const perf = comparison.overall_performance;
  const spatial = comparison.spatial_similarity;
  const rhythm = comparison.rhythm_alignment;
  const temporal = comparison.temporal_alignment;

  // Use backend-calibrated joint_similarity_score (never fabricate 100 - avg(deg) — Audit P1-16)
  const jointStats = comparison.joint_angle_deviations || [];
  const jointAccuracyDisplay =
    jointStats.length > 0
      ? Math.round(
          jointStats.reduce((acc, j) => acc + j.joint_similarity_score, 0) / jointStats.length
        )
      : Math.min(100, Math.round(perf.movement_accuracy_score));

  return (
    <section className="flex flex-col gap-6">
      {/* Top KPI Summary Card */}
      <div className="kathak-glass p-6 md:p-8 rounded-3xl border border-amber-500/35 flex flex-col gap-6">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-amber-500/20 pb-4">
          <div>
            <span className="text-[11px] font-mono uppercase tracking-widest text-amber-400">
              Screen 5 • Authoritative Biomechanical Results Dashboard
            </span>
            <h2 className="text-xl md:text-2xl font-bold font-cinzel text-gold-gradient mt-1">
              {perf.genre_applied}
            </h2>
          </div>

          {hasVideo && (
            <button
              type="button"
              onClick={onOpenComparisonVideo}
              className="kathak-btn-gold px-5 py-3 rounded-xl font-cinzel font-bold text-xs flex items-center gap-2 cursor-pointer self-start md:self-auto"
            >
              <Film className="w-4 h-4" />
              Watch Screen 6: Final Comparison Video
            </button>
          )}
        </div>

        {/* Core Accuracy & Confidence Metrics */}
        <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
          <div className="kathak-card p-4 rounded-2xl border border-amber-500/35">
            <p className="text-[10px] font-mono uppercase text-amber-300/75 flex items-center gap-1">
              <Award className="w-3.5 h-3.5 text-amber-400" /> Overall Score
            </p>
            <p className="text-2xl font-extrabold font-cinzel text-amber-300 mt-1">
              {perf.overall_score.toFixed(1)}%
            </p>
          </div>

          <div className="kathak-card p-4 rounded-2xl border border-amber-500/25">
            <p className="text-[10px] font-mono uppercase text-amber-300/75">Spatial Accuracy</p>
            <p className="text-2xl font-bold font-cinzel text-emerald-300 mt-1">
              {spatial.normalized_geometry_score.toFixed(1)}%
            </p>
          </div>

          <div className="kathak-card p-4 rounded-2xl border border-amber-500/25">
            <p className="text-[10px] font-mono uppercase text-amber-300/75">Joint Accuracy</p>
            <p className="text-2xl font-bold font-cinzel text-amber-200 mt-1">
              {jointAccuracyDisplay}%
            </p>
          </div>

          <div className="kathak-card p-4 rounded-2xl border border-amber-500/25">
            <p className="text-[10px] font-mono uppercase text-amber-300/75">Rhythm Accuracy</p>
            <p className="text-2xl font-bold font-cinzel text-amber-200 mt-1">
              {rhythm.rhythm_score.toFixed(1)}%
            </p>
          </div>

          <div className="kathak-card p-4 rounded-2xl border border-emerald-500/30">
            <p className="text-[10px] font-mono uppercase text-emerald-300/80 flex items-center gap-1">
              <ShieldCheck className="w-3.5 h-3.5" /> Alignment Confidence
            </p>
            <p className="text-2xl font-bold font-cinzel text-emerald-300 mt-1">
              {perf.alignment_confidence_score.toFixed(1)}%
            </p>
          </div>
        </div>

        {/* Temporal Alignment & 5-Level Criticality Legend */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="p-4 rounded-2xl bg-black/35 border border-amber-500/20 flex flex-wrap items-center justify-between gap-3 text-xs font-mono">
            <div>
              <span className="text-amber-300/70">Temporal Tempo Ratio: </span>
              <span className="text-amber-200 font-bold">{temporal.tempo_ratio.toFixed(2)}x</span>
            </div>
            <div>
              <span className="text-amber-300/70">Mean Phase Lag: </span>
              <span className="text-amber-200 font-bold">{temporal.mean_phase_lag_sec.toFixed(2)}s</span>
            </div>
            <div>
              <span className="text-amber-300/70">Aligned Pairs: </span>
              <span className="text-amber-200 font-bold">
                {temporal.valid_aligned_pairs}/{temporal.total_aligned_pairs}
              </span>
            </div>
          </div>

          <div className="p-4 rounded-2xl bg-black/35 border border-amber-500/20 flex flex-wrap items-center gap-3 text-[10px] font-mono">
            {FIVE_LEVEL_SEVERITY_PALETTE.map((lvl) => (
              <span key={lvl.level} className="flex items-center gap-1.5 text-amber-100">
                <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: lvl.hex }} />
                L{lvl.level} {lvl.label} ({lvl.range})
              </span>
            ))}
          </div>
          {feedback.coach_summary && (
            <div className="p-4 rounded-2xl bg-black/35 border border-amber-500/20 text-xs text-amber-100/90 space-y-1">
              <div className="flex items-center justify-between font-mono text-[10px] text-amber-300/80">
                <span>COACH SUMMARY</span>
                {feedback.llm_model_used && <span>{feedback.llm_model_used}</span>}
              </div>
              <p>{feedback.coach_summary}</p>
            </div>
          )}
        </div>
      </div>

      {/* Problematic Joints & Timestamped Suggestions */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Most Problematic Joints */}
        <div className="kathak-glass p-6 rounded-3xl border border-amber-500/30 flex flex-col gap-4">
          <h3 className="text-lg font-bold font-cinzel text-gold-gradient flex items-center gap-2">
            <TrendingUp className="w-4 h-4 text-amber-400" />
            Most Problematic Joints
          </h3>

          {comparison.joint_specific_errors.length === 0 ? (
            <div className="p-4 rounded-2xl bg-emerald-950/30 border border-emerald-500/40 text-emerald-200 text-xs">
              All measured joints stayed within acceptable genre tolerances.
            </div>
          ) : (
            <div className="flex flex-col gap-3">
              {comparison.joint_specific_errors.map((err, idx) => (
                <div
                  key={idx}
                  className="p-4 rounded-2xl bg-black/40 border flex flex-col gap-1.5"
                  style={{ borderColor: err.color_hex }}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-bold font-cinzel text-amber-100 flex items-center gap-2">
                      <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: err.color_hex }} />
                      {err.joint_name.replace(/_/g, " ").toUpperCase()}
                    </span>
                    <span
                      className="text-[10px] font-mono font-bold px-2 py-0.5 rounded-full text-black"
                      style={{ backgroundColor: err.color_hex }}
                    >
                      L{err.severity_level} {err.severity_label} • Avg {err.mean_deviation_deg.toFixed(1)}°
                    </span>
                  </div>
                  <p className="text-xs text-amber-100/90">{err.coaching_cue}</p>
                  <p className="text-[10px] font-mono text-amber-300/65">
                    Max: {err.max_deviation_deg.toFixed(1)}° | Detection Confidence: {(err.detection_confidence * 100).toFixed(0)}%
                  </p>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Immediate Timestamped Suggestions & Practice Drills */}
        <div className="kathak-glass p-6 rounded-3xl border border-amber-500/30 flex flex-col gap-4">
          <h3 className="text-lg font-bold font-cinzel text-gold-gradient flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-amber-400" />
            Timestamped Suggestions &amp; Practice Drills
          </h3>

          {feedback.immediate_corrections.length === 0 ? (
            <div className="p-4 rounded-2xl bg-emerald-950/30 border border-emerald-500/40 text-emerald-200 text-xs">
              No immediate timestamped corrections required.
            </div>
          ) : (
            <div className="flex flex-col gap-2.5 max-h-80 overflow-y-auto pr-1">
              {feedback.immediate_corrections.map((item, idx) => (
                <div
                  key={idx}
                  className="p-3.5 rounded-2xl bg-black/40 border border-amber-500/25 flex flex-col gap-1"
                >
                  <div className="flex items-center justify-between text-[11px] font-mono">
                    <span className="text-amber-300 font-bold">
                      @{item.timestamp.toFixed(2)}s (Ref {item.reference_timestamp.toFixed(2)}s) • {item.movement_name}
                    </span>
                    <span
                      className="px-2 py-0.5 rounded-full text-[10px] font-bold text-black"
                      style={{ backgroundColor: item.color_hex }}
                    >
                      {item.severity}
                    </span>
                  </div>
                  <p className="text-xs text-amber-50">{item.suggested_correction}</p>
                  <p className="text-[10px] text-amber-300/75 font-mono">
                    Target: {item.correction_target} | Confidence: {(item.confidence * 100).toFixed(0)}%
                  </p>
                </div>
              ))}
            </div>
          )}

          {feedback.practice_recommendations.length > 0 && (
            <div className="mt-2 pt-3 border-t border-amber-500/20 flex flex-col gap-2">
              <p className="text-xs font-bold font-cinzel text-amber-300">Practice Recommendations</p>
              {feedback.practice_recommendations.map((rec, i) => (
                <div key={i} className="p-3 rounded-xl bg-amber-950/30 border border-amber-500/25 text-xs">
                  <p className="font-bold text-amber-200">{rec.drill_title} ({rec.priority.toUpperCase()})</p>
                  <p className="text-amber-100/85 mt-0.5">{rec.instructions}</p>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
