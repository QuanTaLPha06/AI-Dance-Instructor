"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BookOpen,
  Film,
  History,
  LayoutDashboard,
  LogOut,
  Menu,
  X,
} from "lucide-react";
import type {
  AuthUser,
  ReferenceSummaryItem,
  SecureJobSummary,
  StudioView,
} from "../../types/twoStage";
import { listJobs, listReferences, logoutUser, retryJob } from "../../lib/secureApi";
import { OverviewView } from "./OverviewView";
import { PracticeStudioView } from "./PracticeStudioView";
import { PerformanceReviewView } from "./PerformanceReviewView";
import { ReferenceLibraryView } from "./ReferenceLibraryView";
import { SessionsProgressView } from "./SessionsProgressView";

interface StudioShellProps {
  user: AuthUser;
  onSignedOut: () => void;
}

const NAV_ITEMS: Array<{ id: StudioView; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "practice", label: "Practice Studio", icon: Activity },
  { id: "review", label: "Performance Review", icon: Film },
  { id: "library", label: "Reference Library", icon: BookOpen },
  { id: "sessions", label: "Sessions & Progress", icon: History },
];

export function StudioShell({ user, onSignedOut }: StudioShellProps) {
  const [view, setView] = useState<StudioView>("overview");
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [references, setReferences] = useState<ReferenceSummaryItem[]>([]);
  const [jobs, setJobs] = useState<SecureJobSummary[]>([]);
  const [selectedProfileId, setSelectedProfileId] = useState<string | undefined>(undefined);
  const [activeReviewJobId, setActiveReviewJobId] = useState<string | null>(null);

  const refreshData = useCallback(async () => {
    try {
      const [refs, jList] = await Promise.all([listReferences(), listJobs()]);
      setReferences(refs);
      setJobs(jList);
      if (!activeReviewJobId) {
        const latestCompleted = jList.find(
          (j) => j.status === "completed" && j.job_type !== "reference_ingest"
        );
        if (latestCompleted) setActiveReviewJobId(latestCompleted.job_id);
      }
    } catch {
      // swallow transient offline state on initial mount
    }
  }, [activeReviewJobId]);

  useEffect(() => {
    let active = true;
    Promise.all([listReferences(), listJobs()])
      .then(([refs, jList]) => {
        if (!active) return;
        setReferences(refs);
        setJobs(jList);
        setActiveReviewJobId((prev) => {
          if (prev) return prev;
          const latestCompleted = jList.find(
            (j) => j.status === "completed" && j.job_type !== "reference_ingest"
          );
          return latestCompleted ? latestCompleted.job_id : null;
        });
      })
      .catch(() => {
        // swallow transient offline state on initial mount
      });
    return () => {
      active = false;
    };
  }, []);

  const handleNavigate = (next: StudioView) => {
    setView(next);
    setDrawerOpen(false);
  };

  const handleStartPractice = (profileId?: string) => {
    setSelectedProfileId(profileId);
    handleNavigate("practice");
  };

  const handleOpenReview = (jobId: string) => {
    setActiveReviewJobId(jobId);
    handleNavigate("review");
  };

  const handleRetryJob = async (jobId: string) => {
    await retryJob(jobId).catch(() => undefined);
    refreshData();
  };

  const handleLogout = async () => {
    await logoutUser();
    onSignedOut();
  };

  const sidebarContent = (
    <div className="flex flex-col h-full bg-white border-r border-[#E5E4DF]">
      <div className="px-5 py-5 border-b border-[#E5E4DF] flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <div className="h-7 w-7 rounded-md bg-[#141619] text-white flex items-center justify-center font-mono text-[11px] font-semibold">
            AD
          </div>
          <span className="text-sm font-semibold tracking-tight text-[#141619]">AiDance Studio</span>
        </div>
        <button
          type="button"
          onClick={() => setDrawerOpen(false)}
          className="lg:hidden p-1 text-[#5A5E66] hover:text-[#141619]"
          aria-label="Close navigation menu"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      <nav aria-label="Primary" className="flex-1 p-3 space-y-1">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = view === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => handleNavigate(item.id)}
              aria-current={active ? "page" : undefined}
              className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm font-medium transition-colors ${
                active
                  ? "bg-[#F7EBE7] text-[#B85038]"
                  : "text-[#5A5E66] hover:bg-[#F7F6F3] hover:text-[#141619]"
              }`}
            >
              <Icon className="w-4 h-4 shrink-0" />
              <span className="truncate">{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="p-4 border-t border-[#E5E4DF] space-y-3">
        <div className="min-w-0">
          <p className="text-xs font-medium text-[#141619] truncate">
            {user.full_name || "Dancer"}
          </p>
          <p className="text-[11px] text-[#5A5E66] truncate">{user.email || user.user_id}</p>
        </div>
        <button
          type="button"
          onClick={handleLogout}
          className="studio-btn-secondary w-full py-1.5 px-3 text-xs inline-flex items-center justify-center gap-1.5"
        >
          <LogOut className="w-3.5 h-3.5" />
          Sign out
        </button>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex bg-[#F7F6F3] text-[#141619]">
      {/* Desktop persistent 240px sidebar */}
      <aside className="hidden lg:block w-60 shrink-0 sticky top-0 h-screen">
        {sidebarContent}
      </aside>

      {/* Mobile slide-over drawer */}
      {drawerOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div className="w-64 max-w-[80vw] h-full shadow-xl">{sidebarContent}</div>
          <button
            type="button"
            aria-label="Close overlay"
            className="flex-1 bg-[#141619]/40"
            onClick={() => setDrawerOpen(false)}
          />
        </div>
      )}

      <div className="flex-1 min-w-0 flex flex-col">
        {/* Mobile top header */}
        <div className="lg:hidden sticky top-0 z-30 bg-white border-b border-[#E5E4DF] px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={() => setDrawerOpen(true)}
              aria-label="Open navigation menu"
              className="p-1.5 -ml-1.5 text-[#141619]"
            >
              <Menu className="w-5 h-5" />
            </button>
            <span className="text-sm font-semibold tracking-tight text-[#141619]">
              AiDance Studio
            </span>
          </div>
        </div>

        <main className="flex-1 p-5 sm:p-8 max-w-7xl w-full mx-auto">
          {view === "overview" && (
            <OverviewView
              references={references}
              jobs={jobs}
              onNavigate={handleNavigate}
              onStartPractice={handleStartPractice}
              onOpenReview={handleOpenReview}
            />
          )}
          {view === "practice" && (
            <PracticeStudioView
              key={selectedProfileId || "new"}
              references={references}
              initialProfileId={selectedProfileId}
              onReferencesChanged={refreshData}
              onJobCompleted={(job) => {
                refreshData();
                handleOpenReview(job.job_id);
              }}
            />
          )}
          {view === "review" && (
            <PerformanceReviewView
              jobId={activeReviewJobId}
              onStartNewSession={() => handleStartPractice()}
            />
          )}
          {view === "library" && (
            <ReferenceLibraryView
              references={references}
              onPracticeReference={handleStartPractice}
              onNewReference={() => handleStartPractice()}
            />
          )}
          {view === "sessions" && (
            <SessionsProgressView
              jobs={jobs}
              onOpenReview={handleOpenReview}
              onRetryJob={handleRetryJob}
              onRefresh={refreshData}
            />
          )}
        </main>
      </div>
    </div>
  );
}
