"use client";

import React from "react";
import { CheckCircle2 } from "lucide-react";
import type { TwoStageScreen } from "../../types/twoStage";

const STEPS: Array<{ id: TwoStageScreen; label: string }> = [
  { id: 1, label: "Instructor Video" },
  { id: 2, label: "Reference Analysis" },
  { id: 3, label: "Student Video" },
  { id: 4, label: "Live Status" },
  { id: 5, label: "Results Dashboard" },
  { id: 6, label: "Comparison Video" },
];

interface StepperHeaderProps {
  currentScreen: TwoStageScreen;
  maxReachedScreen: TwoStageScreen;
  onSelectScreen: (screen: TwoStageScreen) => void;
}

export function StepperHeader({
  currentScreen,
  maxReachedScreen,
  onSelectScreen,
}: StepperHeaderProps) {
  return (
    <nav
      aria-label="Two-Stage Comparison Progress"
      className="w-full kathak-glass rounded-2xl p-3 border border-amber-500/30 overflow-x-auto"
    >
      <ol className="flex items-center justify-between gap-2 min-w-[680px]">
        {STEPS.map((step) => {
          const isCurrent = step.id === currentScreen;
          const isCompleted = step.id < currentScreen;
          const isReachable = step.id <= maxReachedScreen;

          return (
            <li key={step.id} className="flex-1">
              <button
                type="button"
                disabled={!isReachable}
                onClick={() => isReachable && onSelectScreen(step.id)}
                className={`w-full flex items-center gap-2 px-3 py-2 rounded-xl text-xs font-cinzel transition-all ${
                  isCurrent
                    ? "bg-gradient-to-r from-amber-500 to-amber-600 text-[#140207] font-bold shadow-md shadow-amber-500/25 cursor-pointer"
                    : isCompleted
                    ? "bg-emerald-950/50 border border-emerald-500/40 text-emerald-300 hover:bg-emerald-900/50 cursor-pointer"
                    : isReachable
                    ? "bg-[#160309] border border-amber-500/30 text-amber-200 hover:border-amber-400 cursor-pointer"
                    : "bg-black/30 border border-amber-500/10 text-amber-200/35 cursor-not-allowed"
                }`}
              >
                <span
                  className={`w-5 h-5 rounded-full flex items-center justify-center text-[10px] font-mono shrink-0 ${
                    isCurrent
                      ? "bg-[#140207] text-amber-300"
                      : isCompleted
                      ? "bg-emerald-500/20 text-emerald-300"
                      : "bg-amber-500/15 text-amber-300/70"
                  }`}
                >
                  {isCompleted ? <CheckCircle2 className="w-3.5 h-3.5" /> : step.id}
                </span>
                <span className="truncate">{step.label}</span>
              </button>
            </li>
          );
        })}
      </ol>
    </nav>
  );
}
