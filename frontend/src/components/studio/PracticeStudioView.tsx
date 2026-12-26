"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Camera,
  CheckCircle2,
  Loader2,
  Square,
  Upload,
  XCircle,
} from "lucide-react";
import { useMediaPipe } from "../../hooks/useMediaPipe";
import {
  cancelJob,
  createComparisonJob,
  createReferenceJob,
  retryJob,
  subscribeJobEvents,
  uploadVideoDirect,
} from "../../lib/secureApi";
import type {
  AudioMode,
  ReferenceSummaryItem,
  RenderProfile,
  SecureJobSummary,
} from "../../types/twoStage";

interface PracticeStudioViewProps {
  references: ReferenceSummaryItem[];
  initialProfileId?: string;
  onJobCompleted: (job: SecureJobSummary) => void;
  onReferencesChanged: () => void;
}

const PIPELINE_STAGES = [
  { key: "queued", label: "Queued" },
  { key: "loading_reference", label: "Load Reference" },
  { key: "pose_extraction", label: "3D Pose Extraction" },
  { key: "dtw_alignment", label: "DTW Alignment" },
  { key: "biomechanics", label: "Biomechanics" },
  { key: "coaching", label: "AI Coaching" },
  { key: "rendering", label: "Video Render" },
  { key: "finalized", label: "Complete" },
];

export function PracticeStudioView({
  references,
  initialProfileId,
  onJobCompleted,
  onReferencesChanged,
}: PracticeStudioViewProps) {
  const [phase, setPhase] = useState<1 | 2 | 3>(initialProfileId ? 2 : 1);

  // Phase 1: Reference selection / upload
  const [selectedProfileId, setSelectedProfileId] = useState<string>(initialProfileId || "");
  const [refFile, setRefFile] = useState<File | null>(null);
  const [refPreviewUrl, setRefPreviewUrl] = useState<string | null>(null);
  const [dancerName, setDancerName] = useState("Instructor");
  const [genre, setGenre] = useState("kathak");
  const [refUploadPct, setRefUploadPct] = useState<number>(0);
  const [refBusy, setRefBusy] = useState(false);

  // Phase 2: Student attempt (explicit Upload vs opt-in Record)
  const [attemptMode, setAttemptMode] = useState<"upload" | "record">("upload");
  const [studentFile, setStudentFile] = useState<File | Blob | null>(null);
  const [studentPreviewUrl, setStudentPreviewUrl] = useState<string | null>(null);
  const [renderProfile, setRenderProfile] = useState<RenderProfile>("detailed_analysis");
  const [audioMode, setAudioMode] = useState<AudioMode>("auto");
  const [stuUploadPct, setStuUploadPct] = useState<number>(0);
  const [stuBusy, setStuBusy] = useState(false);

  // Camera opt-in state (never opens on mount — fixes P2-22)
  const [cameraActive, setCameraActive] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const videoElRef = useRef<HTMLVideoElement | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const rafRef = useRef<number | null>(null);

  // Real MediaPipe hook wired ONLY while camera is active
  const { isLoaded: mpLoaded, detectionResult, processVideoFrame } = useMediaPipe(cameraActive);

  // Phase 3: Live SSE job tracking
  const [activeJob, setActiveJob] = useState<SecureJobSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const unsubRef = useRef<(() => void) | null>(null);

  // Use key={selectedProfileId} on parent StudioShell to reset phase/selection cleanly.

  // Revoke ObjectURLs on change/unmount (fixes P2-23)
  useEffect(() => {
    return () => {
      if (refPreviewUrl) URL.revokeObjectURL(refPreviewUrl);
    };
  }, [refPreviewUrl]);

  useEffect(() => {
    return () => {
      if (studentPreviewUrl) URL.revokeObjectURL(studentPreviewUrl);
    };
  }, [studentPreviewUrl]);

  const stopCamera = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (recorderRef.current && recorderRef.current.state !== "inactive") {
      try {
        recorderRef.current.stop();
      } catch {
        // ignore
      }
    }
    recorderRef.current = null;
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      mediaStreamRef.current = null;
    }
    if (videoElRef.current) {
      videoElRef.current.srcObject = null;
    }
    setIsRecording(false);
    setCameraActive(false);
  }, []);

  // Cleanup camera & SSE subscription on unmount
  useEffect(() => {
    return () => {
      stopCamera();
      unsubRef.current?.();
    };
  }, [stopCamera]);

  // Run MediaPipe framing loop while camera preview is live
  useEffect(() => {
    if (!cameraActive || !mpLoaded) return;
    let lastTs = -1;
    const loop = () => {
      const vid = videoElRef.current;
      if (vid && vid.readyState >= 2) {
        const ts = performance.now();
        if (ts > lastTs) {
          lastTs = ts;
          processVideoFrame(vid, ts);
        }
      }
      rafRef.current = requestAnimationFrame(loop);
    };
    rafRef.current = requestAnimationFrame(loop);
    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, [cameraActive, mpLoaded, processVideoFrame]);

  const startCamera = async () => {
    setError(null);
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      setError("Camera recording is not supported in this browser.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: true,
      });
      mediaStreamRef.current = stream;
      setCameraActive(true);
      requestAnimationFrame(() => {
        if (videoElRef.current) {
          videoElRef.current.srcObject = stream;
          videoElRef.current.play().catch(() => undefined);
        }
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Camera permission denied.");
    }
  };

  const startRecording = () => {
    const stream = mediaStreamRef.current;
    if (!stream) return;
    chunksRef.current = [];
    const mimeType = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
      ? "video/webm;codecs=vp9"
      : "video/webm";
    const rec = new MediaRecorder(stream, { mimeType });
    rec.ondataavailable = (ev) => {
      if (ev.data.size > 0) chunksRef.current.push(ev.data);
    };
    rec.onstop = () => {
      const blob = new Blob(chunksRef.current, { type: "video/webm" });
      if (blob.size > 0) {
        setStudentFile(blob);
        setStudentPreviewUrl(URL.createObjectURL(blob));
      }
      stopCamera();
    };
    rec.start(250);
    recorderRef.current = rec;
    setIsRecording(true);
  };

  const stopRecording = () => {
    if (recorderRef.current && recorderRef.current.state !== "inactive") {
      recorderRef.current.stop();
    }
  };

  const handleUploadNewReference = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!refFile) return;
    setError(null);
    setRefBusy(true);
    setRefUploadPct(0);
    try {
      const key = await uploadVideoDirect("reference_videos", refFile, setRefUploadPct);
      const job = await createReferenceJob({
        videoObjectKey: key,
        dancerName: dancerName.trim() || "Instructor",
        genre,
      });
      setActiveJob(job);
      setPhase(3);
      unsubRef.current?.();
      unsubRef.current = subscribeJobEvents(
        job.job_id,
        (snap) => {
          setActiveJob(snap);
          if (snap.status === "completed") {
            setSelectedProfileId(snap.profile_id);
            onReferencesChanged();
            setRefBusy(false);
          } else if (snap.status === "failed" || snap.status === "cancelled") {
            setRefBusy(false);
          }
        },
        (err) => setError(err.message)
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to upload reference video.");
      setRefBusy(false);
    }
  };

  const handleStartComparison = async () => {
    if (!selectedProfileId || !studentFile) return;
    setError(null);
    setStuBusy(true);
    setStuUploadPct(0);
    stopCamera();
    try {
      const key = await uploadVideoDirect("student_videos", studentFile, setStuUploadPct);
      const idemKey = `cmp_${Date.now().toString(36)}`;
      const job = await createComparisonJob({
        profileId: selectedProfileId,
        studentVideoObjectKey: key,
        renderVideo: true,
        renderProfile,
        audioMode,
        idempotencyKey: idemKey,
      });
      setActiveJob(job);
      setPhase(3);
      unsubRef.current?.();
      unsubRef.current = subscribeJobEvents(
        job.job_id,
        (snap) => {
          setActiveJob(snap);
          if (snap.status === "completed") {
            setStuBusy(false);
            onJobCompleted(snap);
          } else if (snap.status === "failed" || snap.status === "cancelled") {
            setStuBusy(false);
          }
        },
        (err) => setError(err.message)
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to submit comparison.");
      setStuBusy(false);
    }
  };

  const handleCancelActive = async () => {
    if (!activeJob) return;
    try {
      await cancelJob(activeJob.job_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Cancel failed.");
    }
  };

  const handleRetryActive = async () => {
    if (!activeJob) return;
    try {
      await retryJob(activeJob.job_id);
      unsubRef.current?.();
      unsubRef.current = subscribeJobEvents(activeJob.job_id, (snap) => {
        setActiveJob(snap);
        if (snap.status === "completed") onJobCompleted(snap);
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Retry failed.");
    }
  };

  return (
    <div className="space-y-6">
      <header className="pb-6 border-b border-[#E5E4DF]">
        <p className="text-xs font-medium uppercase tracking-wider text-[#5A5E66] mb-1">
          Unified 3-Phase Workflow
        </p>
        <h1 className="text-2xl font-semibold tracking-tight text-[#141619]">Practice Studio</h1>

        {/* Clean editorial stepper */}
        <ol className="flex flex-wrap items-center gap-3 mt-5" aria-label="Studio phases">
          {[
            { n: 1 as const, label: "1. Reference" },
            { n: 2 as const, label: "2. Student Attempt" },
            { n: 3 as const, label: "3. Pipeline Tracker" },
          ].map((step) => {
            const active = phase === step.n;
            const done = phase > step.n;
            return (
              <li key={step.n}>
                <button
                  type="button"
                  onClick={() => setPhase(step.n)}
                  className={`px-3.5 py-1.5 rounded-full text-xs font-medium border transition-colors ${
                    active
                      ? "bg-[#141619] text-white border-[#141619]"
                      : done
                      ? "bg-[#E6F1F0] text-[#2D6A68] border-[#2D6A68]/30"
                      : "bg-white text-[#5A5E66] border-[#E5E4DF]"
                  }`}
                >
                  {step.label}
                </button>
              </li>
            );
          })}
        </ol>
      </header>

      {error && (
        <div
          role="alert"
          className="rounded-lg border border-[#C53030]/30 bg-[#FBE9E9] px-4 py-3 text-xs text-[#C53030] flex items-center gap-2"
        >
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Phase 1: Reference */}
      {phase === 1 && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <section className="studio-card p-6 space-y-4">
            <h2 className="text-sm font-semibold text-[#141619]">Pick Saved Reference</h2>
            {references.length === 0 ? (
              <p className="text-xs text-[#5A5E66]">
                No saved references yet. Upload an instructor routine on the right.
              </p>
            ) : (
              <ul className="space-y-2 max-h-80 overflow-y-auto">
                {references.map((r) => {
                  const selected = selectedProfileId === r.profile_id;
                  return (
                    <li key={r.profile_id}>
                      <button
                        type="button"
                        onClick={() => {
                          setSelectedProfileId(r.profile_id);
                          setPhase(2);
                        }}
                        className={`w-full text-left p-3 rounded-lg border transition-colors ${
                          selected
                            ? "border-[#B85038] bg-[#F7EBE7]"
                            : "border-[#E5E4DF] bg-white hover:bg-[#F7F6F3]"
                        }`}
                      >
                        <div className="flex items-center justify-between">
                          <span className="text-sm font-medium text-[#141619]">{r.dancer_name}</span>
                          <span className="font-mono text-xs tabular-nums text-[#5A5E66]">
                            {r.duration_sec.toFixed(1)}s
                          </span>
                        </div>
                        <p className="text-xs text-[#5A5E66] mt-0.5 capitalize">
                          {r.genre} · {r.segments_count} segments
                        </p>
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </section>

          <form onSubmit={handleUploadNewReference} className="studio-card p-6 space-y-4">
            <h2 className="text-sm font-semibold text-[#141619]">Upload New Reference Video</h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label htmlFor="ref-dancer" className="block text-xs font-medium text-[#141619] mb-1">
                  Instructor name
                </label>
                <input
                  id="ref-dancer"
                  type="text"
                  value={dancerName}
                  onChange={(e) => setDancerName(e.target.value)}
                  className="w-full rounded-lg border border-[#E5E4DF] bg-white px-3 py-2 text-sm text-[#141619]"
                />
              </div>
              <div>
                <label htmlFor="ref-genre" className="block text-xs font-medium text-[#141619] mb-1">
                  Genre
                </label>
                <select
                  id="ref-genre"
                  value={genre}
                  onChange={(e) => setGenre(e.target.value)}
                  className="w-full rounded-lg border border-[#E5E4DF] bg-white px-3 py-2 text-sm text-[#141619]"
                >
                  <option value="kathak">Kathak</option>
                  <option value="indian_classical">Indian Classical / Bharatanatyam</option>
                  <option value="western_freestyle">Western / Freestyle</option>
                  <option value="ballet">Ballet</option>
                  <option value="hip_hop">Hip Hop</option>
                </select>
              </div>
            </div>

            <label
              htmlFor="ref-file"
              className="block rounded-lg border border-dashed border-[#D0CEC7] bg-[#F7F6F3] p-6 text-center cursor-pointer hover:border-[#B85038] transition-colors"
            >
              <Upload className="w-5 h-5 text-[#5A5E66] mx-auto mb-2" />
              <p className="text-xs font-medium text-[#141619]">
                {refFile ? refFile.name : "Choose instructor video (.mp4, .mov, .webm)"}
              </p>
              <p className="text-[11px] text-[#5A5E66] mt-1">
                Direct presigned upload · max 30s recommended
              </p>
              <input
                id="ref-file"
                type="file"
                accept="video/*"
                className="sr-only"
                onChange={(e) => {
                  const f = e.target.files?.[0] || null;
                  setRefFile(f);
                  if (f) setRefPreviewUrl(URL.createObjectURL(f));
                  else setRefPreviewUrl(null);
                }}
              />
            </label>

            {refPreviewUrl && (
              <video
                src={refPreviewUrl}
                controls
                muted
                className="w-full max-h-44 rounded-lg bg-[#0E1013] object-contain"
              />
            )}

            {refBusy && (
              <div className="space-y-1">
                <div className="flex justify-between text-xs font-mono text-[#5A5E66]">
                  <span>Uploading reference...</span>
                  <span className="tabular-nums">{refUploadPct}%</span>
                </div>
                <div className="h-1.5 rounded-full bg-[#E5E4DF] overflow-hidden">
                  <div
                    className="h-full bg-[#B85038] transition-all"
                    style={{ width: `${refUploadPct}%` }}
                  />
                </div>
              </div>
            )}

            <button
              type="submit"
              disabled={!refFile || refBusy}
              className="studio-btn-primary w-full py-2.5 text-sm inline-flex items-center justify-center gap-2"
            >
              {refBusy ? <Loader2 className="w-4 h-4 animate-spin" /> : "Upload & Index Reference"}
            </button>
          </form>
        </div>
      )}

      {/* Phase 2: Student Attempt */}
      {phase === 2 && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="lg:col-span-2 studio-card p-6 space-y-5">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-[#141619]">Student Attempt</h2>
              <div className="inline-flex rounded-lg border border-[#E5E4DF] p-0.5 bg-[#F7F6F3]">
                <button
                  type="button"
                  onClick={() => {
                    stopCamera();
                    setAttemptMode("upload");
                  }}
                  className={`px-3 py-1 rounded-md text-xs font-medium ${
                    attemptMode === "upload" ? "bg-white text-[#141619]" : "text-[#5A5E66]"
                  }`}
                >
                  Upload Video
                </button>
                <button
                  type="button"
                  onClick={() => setAttemptMode("record")}
                  className={`px-3 py-1 rounded-md text-xs font-medium ${
                    attemptMode === "record" ? "bg-white text-[#141619]" : "text-[#5A5E66]"
                  }`}
                >
                  Record Live
                </button>
              </div>
            </div>

            {attemptMode === "upload" ? (
              <label
                htmlFor="stu-file"
                className="block rounded-lg border border-dashed border-[#D0CEC7] bg-[#F7F6F3] p-8 text-center cursor-pointer hover:border-[#B85038] transition-colors"
              >
                <Upload className="w-6 h-6 text-[#5A5E66] mx-auto mb-2" />
                <p className="text-sm font-medium text-[#141619]">
                  {studentFile instanceof File
                    ? studentFile.name
                    : studentFile
                    ? "Recorded take ready"
                    : "Select your practice video"}
                </p>
                <p className="text-xs text-[#5A5E66] mt-1">
                  MP4, MOV, or WebM · original extension preserved
                </p>
                <input
                  id="stu-file"
                  type="file"
                  accept="video/*"
                  className="sr-only"
                  onChange={(e) => {
                    const f = e.target.files?.[0] || null;
                    setStudentFile(f);
                    if (f) setStudentPreviewUrl(URL.createObjectURL(f));
                    else setStudentPreviewUrl(null);
                  }}
                />
              </label>
            ) : (
              <div className="space-y-3">
                <div className="relative rounded-lg bg-[#0E1013] aspect-video overflow-hidden flex items-center justify-center">
                  {cameraActive ? (
                    <>
                      <video
                        ref={videoElRef}
                        muted
                        playsInline
                        className="w-full h-full object-cover scale-x-[-1]"
                      />
                      <div className="absolute bottom-3 left-3 right-3 flex items-center justify-between gap-2 bg-[#0E1013]/85 border border-[#262A31] rounded-md px-3 py-2 text-xs text-white">
                        <span className="truncate">
                          {mpLoaded
                            ? detectionResult.framingMessage
                            : "Loading MediaPipe framing guide..."}
                        </span>
                        <span
                          className={`font-mono text-[11px] px-2 py-0.5 rounded shrink-0 ${
                            detectionResult.framingStatus === "READY"
                              ? "bg-[#2D6A68] text-white"
                              : "bg-[#B85038] text-white"
                          }`}
                        >
                          {detectionResult.framingStatus}
                        </span>
                      </div>
                    </>
                  ) : (
                    <div className="text-center p-6">
                      <Camera className="w-7 h-7 text-[#9CA3AF] mx-auto mb-2" />
                      <p className="text-xs text-[#9CA3AF] mb-4">
                        Camera stays off until you click Start Camera.
                      </p>
                      <button
                        type="button"
                        onClick={startCamera}
                        className="studio-btn-primary px-4 py-2 text-xs"
                      >
                        Start Camera
                      </button>
                    </div>
                  )}
                </div>

                {cameraActive && (
                  <div className="flex items-center gap-2">
                    {!isRecording ? (
                      <button
                        type="button"
                        onClick={startRecording}
                        className="studio-btn-primary px-4 py-2 text-xs inline-flex items-center gap-1.5"
                      >
                        <Camera className="w-3.5 h-3.5" />
                        Start Recording
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={stopRecording}
                        className="px-4 py-2 rounded-lg bg-[#C53030] text-white text-xs font-medium inline-flex items-center gap-1.5"
                      >
                        <Square className="w-3.5 h-3.5" />
                        Stop Recording
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={stopCamera}
                      className="studio-btn-secondary px-3 py-2 text-xs"
                    >
                      Close Camera
                    </button>
                  </div>
                )}
              </div>
            )}

            {studentPreviewUrl && (
              <video
                src={studentPreviewUrl}
                controls
                className="w-full max-h-56 rounded-lg bg-[#0E1013] object-contain"
              />
            )}
          </div>

          <aside className="studio-card p-6 space-y-4 h-fit">
            <h2 className="text-sm font-semibold text-[#141619]">Analysis Options</h2>

            <div>
              <label htmlFor="sel-ref" className="block text-xs font-medium text-[#141619] mb-1">
                Target Reference
              </label>
              <select
                id="sel-ref"
                value={selectedProfileId}
                onChange={(e) => setSelectedProfileId(e.target.value)}
                className="w-full rounded-lg border border-[#E5E4DF] bg-white px-3 py-2 text-sm text-[#141619]"
              >
                <option value="">Select reference...</option>
                {references.map((r) => (
                  <option key={r.profile_id} value={r.profile_id}>
                    {r.dancer_name} ({r.genre})
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="sel-render" className="block text-xs font-medium text-[#141619] mb-1">
                Video Overlay Mode
              </label>
              <select
                id="sel-render"
                value={renderProfile}
                onChange={(e) => setRenderProfile(e.target.value as RenderProfile)}
                className="w-full rounded-lg border border-[#E5E4DF] bg-white px-3 py-2 text-sm text-[#141619]"
              >
                <option value="detailed_analysis">Detailed Analysis (Skeleton + HUD)</option>
                <option value="overlay">Skeleton Overlay Only</option>
                <option value="side_by_side">Clean Side-by-Side</option>
              </select>
            </div>

            <div>
              <label htmlFor="sel-audio" className="block text-xs font-medium text-[#141619] mb-1">
                Audio Track
              </label>
              <select
                id="sel-audio"
                value={audioMode}
                onChange={(e) => setAudioMode(e.target.value as AudioMode)}
                className="w-full rounded-lg border border-[#E5E4DF] bg-white px-3 py-2 text-sm text-[#141619]"
              >
                <option value="auto">Auto (Reference Master Clock)</option>
                <option value="instructor">Instructor Audio</option>
                <option value="student">Student Audio</option>
                <option value="none">Muted</option>
              </select>
            </div>

            {stuBusy && (
              <div className="space-y-1">
                <div className="flex justify-between text-xs font-mono text-[#5A5E66]">
                  <span>Uploading take...</span>
                  <span className="tabular-nums">{stuUploadPct}%</span>
                </div>
                <div className="h-1.5 rounded-full bg-[#E5E4DF] overflow-hidden">
                  <div
                    className="h-full bg-[#B85038] transition-all"
                    style={{ width: `${stuUploadPct}%` }}
                  />
                </div>
              </div>
            )}

            <button
              type="button"
              onClick={handleStartComparison}
              disabled={!selectedProfileId || !studentFile || stuBusy}
              className="studio-btn-primary w-full py-2.5 text-sm inline-flex items-center justify-center gap-2"
            >
              {stuBusy ? <Loader2 className="w-4 h-4 animate-spin" /> : "Run Comparison"}
            </button>
          </aside>
        </div>
      )}

      {/* Phase 3: Live Pipeline Tracker (SSE) */}
      {phase === 3 && (
        <section className="studio-card p-6 space-y-6">
          {!activeJob ? (
            <div className="text-center py-8">
              <p className="text-sm text-[#5A5E66]">
                Submit a reference upload or student comparison to track live progress here.
              </p>
            </div>
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <p className="font-mono text-xs text-[#5A5E66]">{activeJob.job_id}</p>
                  <h2 className="text-lg font-semibold text-[#141619] capitalize mt-0.5">
                    {activeJob.status} — {activeJob.stage.replaceAll("_", " ")}
                  </h2>
                </div>
                <div className="flex items-center gap-2">
                  {(activeJob.status === "queued" || activeJob.status === "processing") && (
                    <button
                      type="button"
                      onClick={handleCancelActive}
                      className="studio-btn-secondary px-3 py-1.5 text-xs inline-flex items-center gap-1.5"
                    >
                      <XCircle className="w-3.5 h-3.5" />
                      Cancel
                    </button>
                  )}
                  {(activeJob.status === "failed" || activeJob.status === "cancelled") && (
                    <button
                      type="button"
                      onClick={handleRetryActive}
                      className="studio-btn-primary px-3 py-1.5 text-xs"
                    >
                      Retry Job
                    </button>
                  )}
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="flex justify-between text-xs font-mono text-[#5A5E66]">
                  <span>Pipeline progress (SSE)</span>
                  <span className="tabular-nums">{activeJob.pct}%</span>
                </div>
                <div className="h-2 rounded-full bg-[#E5E4DF] overflow-hidden">
                  <div
                    className={`h-full transition-all duration-300 ${
                      activeJob.status === "completed"
                        ? "bg-[#2D6A68]"
                        : activeJob.status === "failed"
                        ? "bg-[#C53030]"
                        : "bg-[#B85038]"
                    }`}
                    style={{ width: `${Math.max(4, activeJob.pct)}%` }}
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                {PIPELINE_STAGES.map((st, idx) => {
                  const activeIdx = PIPELINE_STAGES.findIndex((s) => s.key === activeJob.stage);
                  const reached = activeJob.status === "completed" || idx < activeIdx;
                  const current = idx === activeIdx && activeJob.status === "processing";
                  return (
                    <div
                      key={st.key}
                      className={`px-3 py-2 rounded-lg border text-xs flex items-center gap-2 ${
                        reached
                          ? "bg-[#E6F1F0] border-[#2D6A68]/30 text-[#2D6A68]"
                          : current
                          ? "bg-[#F7EBE7] border-[#B85038]/40 text-[#B85038] font-medium"
                          : "bg-[#F7F6F3] border-[#E5E4DF] text-[#5A5E66]"
                      }`}
                    >
                      {reached ? (
                        <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                      ) : current ? (
                        <Loader2 className="w-3.5 h-3.5 shrink-0 animate-spin" />
                      ) : (
                        <span className="w-2 h-2 rounded-full bg-[#D0CEC7] shrink-0" />
                      )}
                      <span className="truncate">{st.label}</span>
                    </div>
                  );
                })}
              </div>

              {activeJob.error_message && (
                <div className="rounded-lg bg-[#FBE9E9] border border-[#C53030]/30 p-3 text-xs text-[#C53030]">
                  {activeJob.error_message}
                </div>
              )}

              {activeJob.status === "completed" && activeJob.job_type !== "reference_ingest" && (
                <button
                  type="button"
                  onClick={() => onJobCompleted(activeJob)}
                  className="studio-btn-primary px-5 py-2.5 text-sm"
                >
                  Open Performance Review
                </button>
              )}
              {activeJob.status === "completed" && activeJob.job_type === "reference_ingest" && (
                <button
                  type="button"
                  onClick={() => setPhase(2)}
                  className="studio-btn-primary px-5 py-2.5 text-sm"
                >
                  Continue to Student Attempt
                </button>
              )}
            </>
          )}
        </section>
      )}
    </div>
  );
}
