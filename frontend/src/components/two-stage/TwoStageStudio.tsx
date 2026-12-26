"use client";

import React, { useEffect, useRef, useState } from "react";
import { RotateCcw } from "lucide-react";
import {
  cancelComparisonJob,
  pollComparisonJob,
  pollReferenceJob,
  resolveVideoUrl,
  retryComparisonJob,
  startReferenceIngestion,
  startStudentComparison,
} from "../../lib/twoStageApi";
import type {
  AudioMode,
  ComparisonJobStatusResponse,
  ReferenceJobStatusResponse,
  RenderProfile,
  TwoStageScreen,
} from "../../types/twoStage";
import { Screen1InstructorUpload } from "./Screen1InstructorUpload";
import { Screen2ReferenceAnalysis } from "./Screen2ReferenceAnalysis";
import { Screen3StudentPerformance } from "./Screen3StudentPerformance";
import { Screen4LiveStatus } from "./Screen4LiveStatus";
import { Screen5ResultsDashboard } from "./Screen5ResultsDashboard";
import { Screen6ComparisonVideo } from "./Screen6ComparisonVideo";
import { StepperHeader } from "./StepperHeader";

export function TwoStageStudio() {
  const [screen, setScreen] = useState<TwoStageScreen>(1);
  const [maxScreen, setMaxScreen] = useState<TwoStageScreen>(1);

  // Stage 1 state
  const [genre, setGenre] = useState<string>("kathak");
  const [dancerName, setDancerName] = useState<string>("Kathak Master");
  const [isRefUploading, setIsRefUploading] = useState(false);
  const [refUploadPct, setRefUploadPct] = useState(0);
  const [refError, setRefError] = useState<string | null>(null);
  const [refJobId, setRefJobId] = useState<string | null>(null);
  const [refJobStatus, setRefJobStatus] = useState<ReferenceJobStatusResponse | null>(null);
  const refAbortRef = useRef<AbortController | null>(null);

  // Stage 2 state
  const [isStuUploading, setIsStuUploading] = useState(false);
  const [stuUploadPct, setStuUploadPct] = useState(0);
  const [compError, setCompError] = useState<string | null>(null);
  const [compJobId, setCompJobId] = useState<string | null>(null);
  const [compJobStatus, setCompJobStatus] = useState<ComparisonJobStatusResponse | null>(null);
  const stuAbortRef = useRef<AbortController | null>(null);

  const advanceScreen = (next: TwoStageScreen) => {
    setScreen(next);
    setMaxScreen((prev) => (next > prev ? next : prev));
  };

  // Poll Stage 1 Reference Analysis Job
  useEffect(() => {
    if (!refJobId || screen !== 2) return;
    let active = true;

    const timer = setInterval(async () => {
      try {
        const st = await pollReferenceJob(refJobId);
        if (!active) return;
        setRefJobStatus(st);
        if (st.status === "completed" || st.status === "failed") {
          clearInterval(timer);
        }
      } catch (err: unknown) {
        if (!active) return;
        setRefError(err instanceof Error ? err.message : "Failed polling reference analysis.");
        clearInterval(timer);
      }
    }, 1000);

    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [refJobId, screen]);

  // Poll Stage 2 Comparison & Rendering Job
  useEffect(() => {
    if (!compJobId || screen !== 4) return;
    let active = true;

    const timer = setInterval(async () => {
      try {
        const st = await pollComparisonJob(compJobId);
        if (!active) return;
        setCompJobStatus(st);
        if (st.status === "completed" || st.status === "failed" || st.status === "cancelled") {
          clearInterval(timer);
        }
      } catch (err: unknown) {
        if (!active) return;
        setCompError(err instanceof Error ? err.message : "Failed polling comparison job.");
        clearInterval(timer);
      }
    }, 1000);

    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [compJobId, screen]);

  const handleStartReference = async (file: File) => {
    setRefError(null);
    setRefUploadPct(0);
    setIsRefUploading(true);
    const ac = new AbortController();
    refAbortRef.current = ac;

    try {
      const res = await startReferenceIngestion(
        { video: file, dancerName, genre },
        (p) => setRefUploadPct(p.percent),
        ac.signal
      );
      setRefJobId(res.job_id);
      setRefJobStatus({
        job_id: res.job_id,
        status: "queued",
        stage: "uploading",
        completed_stages: ["uploading"],
        error: null,
      });
      advanceScreen(2);
    } catch (err: unknown) {
      if (!(err instanceof Error && err.name === "AbortError")) {
        setRefError(err instanceof Error ? err.message : "Failed to upload instructor video.");
      }
    } finally {
      setIsRefUploading(false);
    }
  };

  const handleSubmitComparison = async (params: {
    video: File | Blob;
    renderProfile: RenderProfile;
    audioMode: AudioMode;
  }) => {
    const profileId = refJobStatus?.profile_id;
    if (!profileId) {
      setCompError("Missing validated Reference Dance Profile.");
      return;
    }

    setCompError(null);
    setStuUploadPct(0);
    setIsStuUploading(true);
    const ac = new AbortController();
    stuAbortRef.current = ac;

    try {
      const res = await startStudentComparison(
        {
          profileId,
          video: params.video,
          renderProfile: params.renderProfile,
          audioMode: params.audioMode,
        },
        (p) => setStuUploadPct(p.percent),
        ac.signal
      );
      setCompJobId(res.job_id);
      setCompJobStatus({
        job_id: res.job_id,
        profile_id: profileId,
        status: "queued",
        stage: "uploading",
        completed_stages: ["uploading"],
        error: null,
      });
      advanceScreen(4);
    } catch (err: unknown) {
      if (!(err instanceof Error && err.name === "AbortError")) {
        setCompError(err instanceof Error ? err.message : "Failed to submit student video.");
      }
    } finally {
      setIsStuUploading(false);
    }
  };

  const handleResetAll = () => {
    refAbortRef.current?.abort();
    stuAbortRef.current?.abort();
    setScreen(1);
    setMaxScreen(1);
    setRefJobId(null);
    setRefJobStatus(null);
    setRefError(null);
    setCompJobId(null);
    setCompJobStatus(null);
    setCompError(null);
  };

  return (
    <div className="w-full flex flex-col gap-5">
      <div className="flex items-center justify-between gap-3">
        <StepperHeader
          currentScreen={screen}
          maxReachedScreen={maxScreen}
          onSelectScreen={setScreen}
        />
        <button
          type="button"
          onClick={handleResetAll}
          title="Start a new two-stage comparison"
          className="px-3 py-2.5 rounded-2xl kathak-glass border border-amber-500/30 text-amber-300 hover:text-amber-100 text-xs font-mono flex items-center gap-1.5 shrink-0 cursor-pointer"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          New Session
        </button>
      </div>

      {screen === 1 && (
        <Screen1InstructorUpload
          genre={genre}
          onGenreChange={setGenre}
          dancerName={dancerName}
          onDancerNameChange={setDancerName}
          isUploading={isRefUploading}
          uploadPercent={refUploadPct}
          error={refError}
          onStartIngestion={handleStartReference}
          onCancelUpload={() => refAbortRef.current?.abort()}
        />
      )}

      {screen === 2 && (
        <Screen2ReferenceAnalysis
          jobStatus={refJobStatus}
          error={refError}
          onRetry={() => setScreen(1)}
          onProceedToStudent={() => advanceScreen(3)}
        />
      )}

      {screen === 3 && refJobStatus?.profile_id && (
        <Screen3StudentPerformance
          referenceProfileId={refJobStatus.profile_id}
          isSubmitting={isStuUploading}
          uploadPercent={stuUploadPct}
          error={compError}
          onSubmitComparison={handleSubmitComparison}
          onCancelUpload={() => stuAbortRef.current?.abort()}
        />
      )}

      {screen === 4 && (
        <Screen4LiveStatus
          jobStatus={compJobStatus}
          error={compError}
          onCancel={() => compJobId && cancelComparisonJob(compJobId)}
          onRetry={async () => {
            if (!compJobId) return;
            setCompError(null);
            await retryComparisonJob(compJobId);
            setCompJobStatus((prev) =>
              prev ? { ...prev, status: "queued", stage: "uploading", error: null } : prev
            );
          }}
          onViewResults={() => advanceScreen(5)}
        />
      )}

      {screen === 5 && compJobStatus?.comparison_report && compJobStatus?.feedback_report && (
        <Screen5ResultsDashboard
          comparison={compJobStatus.comparison_report}
          feedback={compJobStatus.feedback_report}
          hasVideo={Boolean(compJobStatus.video_url)}
          onOpenComparisonVideo={() => advanceScreen(6)}
        />
      )}

      {screen === 6 && compJobStatus?.video_url && compJobStatus?.feedback_report && (
        <Screen6ComparisonVideo
          videoUrl={resolveVideoUrl(compJobStatus.video_url)}
          renderResult={compJobStatus.render_result}
          feedback={compJobStatus.feedback_report}
          onBackToDashboard={() => setScreen(5)}
        />
      )}
    </div>
  );
}
