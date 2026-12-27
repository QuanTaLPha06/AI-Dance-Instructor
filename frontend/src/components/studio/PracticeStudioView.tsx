"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Camera,
  CheckCircle2,
  Clock,
  FileVideo,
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
  RenderMode,
  RenderProfile,
  SecureJobSummary,
} from "../../types/twoStage";

interface PracticeStudioViewProps {
  references: ReferenceSummaryItem[];
  existingJobs?: SecureJobSummary[];
  initialProfileId?: string;
  demoMode?: boolean;
  onRequireAuth?: () => void;
  onJobCompleted: (job: SecureJobSummary) => void;
  onReferencesChanged: () => void;
}

const PIPELINE_STAGES = [
  { key: "queued", label: "Queued", desc: "Scheduled on Celery broker" },
  { key: "loading_reference", label: "Load Ref", desc: "Fetching cached 3D pose tensor" },
  { key: "pose_extraction", label: "3D Pose", desc: "MediaPipe landmark tracking" },
  { key: "dtw_alignment", label: "DTW Align", desc: "Elastic tempo synchronization" },
  { key: "biomechanics", label: "Biomechanics", desc: "Calibrated 7-joint deviations" },
  { key: "coaching", label: "Coaching", desc: "Grounded LLM cue generation" },
  { key: "rendering", label: "Render MP4", desc: "FFmpeg + atempo audio mux" },
  { key: "finalized", label: "Complete", desc: "Ready for cinema review" },
];

function formatBytes(bytes: number): string {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function makeIdempotencyKey(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `cmp_${crypto.randomUUID().replaceAll("-", "").slice(0, 12)}`;
  }
  return `cmp_${Date.now().toString(36)}`;
}

function parseMmSsToSeconds(raw: string): number | null {
  const cleaned = raw.trim();
  if (!cleaned) return null;
  if (/^\d+(\.\d+)?$/.test(cleaned)) return Math.max(0, Number(cleaned));
  const m = cleaned.match(/^(\d{1,2}):(\d{2})$/);
  if (!m) return null;
  return Number(m[1]) * 60 + Number(m[2]);
}

export function PracticeStudioView({
  references,
  existingJobs = [],
  initialProfileId,
  demoMode = false,
  onRequireAuth,
  onJobCompleted,
  onReferencesChanged,
}: PracticeStudioViewProps) {
  const [phase, setPhase] = useState<1 | 2 | 3>(initialProfileId ? 2 : 1);

  const [selectedProfileId, setSelectedProfileId] = useState<string>(initialProfileId || "");
  const [songName, setSongName] = useState<string>("");
  const [songStartInput, setSongStartInput] = useState<string>("");
  const [songEndInput, setSongEndInput] = useState<string>("");
  const [refFile, setRefFile] = useState<File | null>(null);
  const [refPreviewUrl, setRefPreviewUrl] = useState<string | null>(null);
  const [refDuration, setRefDuration] = useState<number | null>(null);
  const [refDragOver, setRefDragOver] = useState(false);
  const [dancerName, setDancerName] = useState("Choreographer");
  const [genre, setGenre] = useState("hip_hop");
  const [refUploadPct, setRefUploadPct] = useState<number>(0);
  const [refBusy, setRefBusy] = useState(false);

  const [attemptMode, setAttemptMode] = useState<"upload" | "record">("upload");
  const [studentFile, setStudentFile] = useState<File | Blob | null>(null);
  const [studentPreviewUrl, setStudentPreviewUrl] = useState<string | null>(null);
  const [stuDuration, setStuDuration] = useState<number | null>(null);
  const [stuDragOver, setStuDragOver] = useState(false);
  const [renderProfile, setRenderProfile] = useState<RenderProfile>("detailed_analysis");
  const [renderMode, setRenderMode] = useState<RenderMode>("both");
  const [audioMode, setAudioMode] = useState<AudioMode>("auto");
  const [stuUploadPct, setStuUploadPct] = useState<number>(0);
  const [stuBusy, setStuBusy] = useState(false);

  const [cameraActive, setCameraActive] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [camStable, setCamStable] = useState(false);
  const [camJitter, setCamJitter] = useState<number>(0);
  const [fovStepDone, setFovStepDone] = useState(false);
  const [gateOverride, setGateOverride] = useState(false);
  const videoElRef = useRef<HTMLVideoElement | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const rafRef = useRef<number | null>(null);
  const prevLumaRef = useRef<Uint8Array | null>(null);
  const stableSinceRef = useRef<number | null>(null);
  const hipMinRef = useRef<number>(1);
  const hipMaxRef = useRef<number>(0);
  const armsSeenRef = useRef<boolean>(false);

  const { isLoaded: mpLoaded, detectionResult, processVideoFrame } = useMediaPipe(cameraActive);

  const [activeJob, setActiveJob] = useState<SecureJobSummary | null>(null);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const unsubRef = useRef<(() => void) | null>(null);

  // Elapsed timer during active pipeline job
  useEffect(() => {
    if (!activeJob || ["completed", "failed", "cancelled"].includes(activeJob.status)) return;
    const started = Date.now();
    const id = setInterval(() => {
      setElapsedSec(Math.floor((Date.now() - started) / 1000));
    }, 1000);
    return () => clearInterval(id);
  }, [activeJob]);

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
    prevLumaRef.current = null;
    stableSinceRef.current = null;
    hipMinRef.current = 1;
    hipMaxRef.current = 0;
    armsSeenRef.current = false;
    setCamStable(false);
    setCamJitter(0);
    setFovStepDone(false);
  }, []);

  useEffect(() => {
    return () => {
      stopCamera();
      unsubRef.current?.();
    };
  }, [stopCamera]);

  useEffect(() => {
    if (!cameraActive) return;
    const probeCanvas = document.createElement("canvas");
    probeCanvas.width = 48;
    probeCanvas.height = 27;
    const probeCtx = probeCanvas.getContext("2d", { willReadFrequently: true });
    let lastTs = -1;
    let lastSample = 0;

    const loop = () => {
      const vid = videoElRef.current;
      if (vid && vid.readyState >= 2) {
        const ts = performance.now();
        // 1. Camera Stability Check (mean absolute luminance shift over 1.5s)
        if (probeCtx && ts - lastSample >= 150) {
          lastSample = ts;
          probeCtx.drawImage(vid, 0, 0, 48, 27);
          const data = probeCtx.getImageData(0, 0, 48, 27).data;
          const luma = new Uint8Array(48 * 27);
          for (let i = 0; i < 48 * 27; i++) {
            luma[i] = Math.round(
              data[i * 4] * 0.299 + data[i * 4 + 1] * 0.587 + data[i * 4 + 2] * 0.114
            );
          }
          if (prevLumaRef.current) {
            let sum = 0;
            // Measure outer border background rows/cols to avoid dancer motion triggering shake
            let count = 0;
            for (let y = 0; y < 27; y++) {
              for (let x = 0; x < 48; x++) {
                if (x < 7 || x >= 41 || y < 5) {
                  const idx = y * 48 + x;
                  sum += Math.abs(luma[idx] - prevLumaRef.current[idx]);
                  count++;
                }
              }
            }
            const shift = count > 0 ? sum / count : 0;
            setCamJitter(Number(shift.toFixed(1)));
            if (shift <= 8.5) {
              if (stableSinceRef.current === null) stableSinceRef.current = ts;
              if (ts - stableSinceRef.current >= 1500) setCamStable(true);
            } else {
              stableSinceRef.current = null;
              setCamStable(false);
            }
          }
          prevLumaRef.current = luma;
        }

        // 2. Step-Back & FOV Test Steps (head-to-ankle + left/right test steps + arms raised)
        if (mpLoaded && ts > lastTs) {
          lastTs = ts;
          const res = processVideoFrame(vid, ts);
          if (res.framingStatus === "READY" && typeof res.hipCenterX === "number") {
            hipMinRef.current = Math.min(hipMinRef.current, res.hipCenterX);
            hipMaxRef.current = Math.max(hipMaxRef.current, res.hipCenterX);
            if (res.armsRaised) armsSeenRef.current = true;
            if (hipMaxRef.current - hipMinRef.current >= 0.14 && armsSeenRef.current) {
              setFovStepDone(true);
            }
          }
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

  const selectRefFile = (f: File | null) => {
    setRefFile(f);
    setRefDuration(null);
    setRefPreviewUrl(f ? URL.createObjectURL(f) : null);
  };

  const selectStudentFile = (f: File | Blob | null) => {
    setStudentFile(f);
    setStuDuration(null);
    setStudentPreviewUrl(f ? URL.createObjectURL(f) : null);
  };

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
      if (blob.size > 0) selectStudentFile(blob);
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
    if (demoMode) {
      onRequireAuth?.();
      return;
    }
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
    if (demoMode) {
      onRequireAuth?.();
      return;
    }
    if (!selectedProfileId || !studentFile) return;
    setError(null);
    setStuBusy(true);
    setStuUploadPct(0);
    stopCamera();
    try {
      const key = await uploadVideoDirect("student_videos", studentFile, setStuUploadPct);
      const idemKey = makeIdempotencyKey();
      const matchedRef = references.find((r) => r.profile_id === selectedProfileId);
      const job = await createComparisonJob({
        profileId: selectedProfileId,
        studentVideoObjectKey: key,
        songName: songName.trim() || matchedRef?.dancer_name || "Routine",
        songStartS: parseMmSsToSeconds(songStartInput),
        songEndS: parseMmSsToSeconds(songEndInput),
        renderVideo: true,
        renderProfile,
        renderMode,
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
    await cancelJob(activeJob.job_id).catch((err) => setError(String(err)));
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

  const activeStageIndex = activeJob ? PIPELINE_STAGES.findIndex((s) => s.key === activeJob.stage) : -1;
  const selectedRef = references.find((r) => r.profile_id === selectedProfileId);
  const effectiveSongName = songName.trim() || selectedRef?.dancer_name || "";
  const matchingPriorTakes = effectiveSongName
    ? existingJobs.filter(
        (j) =>
          j.job_type !== "reference_ingest" &&
          (j.song_name || "").trim().toLowerCase() === effectiveSongName.toLowerCase() &&
          (!selectedProfileId || j.profile_id === selectedProfileId)
      )
    : [];
  const nextTakeNumber =
    matchingPriorTakes.length > 0
      ? Math.max(...matchingPriorTakes.map((j) => j.take_number || 1)) + 1
      : 1;
  const knownSongs = Array.from(
    new Set(
      existingJobs
        .map((j) => (j.song_name || "").trim())
        .filter((s) => s.length > 0)
    )
  );

  return (
    <div className="space-y-6 animate-stage-in">
      <header className="pb-6 border-b border-[#E5E4DF]">
        <p className="font-mono text-[11px] uppercase tracking-wider text-[#5A5E66] mb-1">
          3-Phase Practice Pipeline
        </p>
        <div className="flex flex-wrap items-end justify-between gap-3">
          <h1 className="text-3xl font-semibold tracking-[-0.025em] text-[#141619]">Practice Studio</h1>
          {demoMode && (
            <button
              type="button"
              onClick={onRequireAuth}
              className="studio-btn-secondary px-3.5 py-1.5 text-xs text-[#B85038]"
            >
              Sign in to upload live videos
            </button>
          )}
        </div>

        <ol className="flex flex-wrap items-center gap-2.5 mt-5" aria-label="Studio phases">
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
                  className={`px-3.5 py-1.5 rounded-full text-xs font-medium transition-all ${
                    active
                      ? "bg-[#141619] text-white"
                      : done
                      ? "bg-[#E6F1F0] text-[#2D6A68]"
                      : "bg-white text-[#5A5E66] shadow-[0_0_0_1px_rgba(20,22,25,0.08)]"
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
          className="rounded-lg bg-[#FBE9E9] px-4 py-3 text-xs text-[#C53030] flex items-center gap-2"
        >
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Phase 1: Reference */}
      {phase === 1 && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <section className="studio-card p-6 space-y-4">
            <h2 className="text-sm font-semibold text-[#141619]">Select Saved Reference</h2>
            {references.length === 0 ? (
              <p className="text-xs text-[#5A5E66]">
                No saved references yet. Upload an instructor video on the right.
              </p>
            ) : (
              <ul className="space-y-2.5 max-h-96 overflow-y-auto pr-1">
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
                        className={`w-full text-left p-3.5 rounded-xl border transition-all ${
                          selected
                            ? "border-[#B85038] bg-[#F7EBE7]"
                            : "border-[#E5E4DF] bg-white hover:bg-[#F7F6F3]"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-sm font-medium text-[#141619] truncate">
                            {r.dancer_name}
                          </span>
                          <span className="font-mono text-xs tabular-nums text-[#5A5E66] shrink-0">
                            {r.duration_sec.toFixed(1)}s
                          </span>
                        </div>
                        <p className="text-xs text-[#5A5E66] mt-0.5 capitalize font-mono">
                          {r.genre.replaceAll("_", " ")} · {r.segments_count} phrases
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
                  Routine / Instructor
                </label>
                <input
                  id="ref-dancer"
                  type="text"
                  value={dancerName}
                  onChange={(e) => setDancerName(e.target.value)}
                  className="w-full rounded-lg border border-[#E5E4DF] bg-white px-3 py-2 text-sm text-[#141619] focus:border-[#B85038] focus:outline-none"
                />
              </div>
              <div>
                <label htmlFor="ref-genre" className="block text-xs font-medium text-[#141619] mb-1">
                  Style
                </label>
                <select
                  id="ref-genre"
                  value={genre}
                  onChange={(e) => setGenre(e.target.value)}
                  className="w-full rounded-lg border border-[#E5E4DF] bg-white px-3 py-2 text-sm text-[#141619] focus:border-[#B85038] focus:outline-none"
                >
                  <option value="hip_hop">Hip-Hop / Urban</option>
                  <option value="contemporary">Contemporary / Pop</option>
                  <option value="western_freestyle">Freestyle / Commercial</option>
                  <option value="ballet">Ballet</option>
                  <option value="indian_classical">Indian Classical</option>
                </select>
              </div>
            </div>

            <label
              htmlFor="ref-file"
              onDragOver={(e) => {
                e.preventDefault();
                setRefDragOver(true);
              }}
              onDragLeave={() => setRefDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setRefDragOver(false);
                const dropped = e.dataTransfer.files?.[0];
                if (dropped) selectRefFile(dropped);
              }}
              className={`block rounded-xl border-2 border-dashed p-6 text-center cursor-pointer transition-all ${
                refDragOver
                  ? "border-[#B85038] bg-[#F7EBE7]/60"
                  : "border-[#D0CEC7] bg-[#F7F6F3] hover:border-[#B85038]"
              }`}
            >
              <Upload className="w-5 h-5 text-[#5A5E66] mx-auto mb-2" />
              <p className="text-xs font-medium text-[#141619]">
                {refFile ? refFile.name : "Drag & drop instructor video, or click to browse"}
              </p>
              <p className="text-[11px] text-[#5A5E66] mt-1 font-mono">
                Direct S3 PUT · MP4, MOV, WebM · max 30s
              </p>
              <input
                id="ref-file"
                type="file"
                accept="video/*"
                className="sr-only"
                onChange={(e) => selectRefFile(e.target.files?.[0] || null)}
              />
            </label>

            {refPreviewUrl && refFile && (
              <div className="rounded-xl overflow-hidden bg-[#0E1013] border border-[#262A31]">
                <video
                  src={refPreviewUrl}
                  controls
                  muted
                  onLoadedMetadata={(e) => setRefDuration(e.currentTarget.duration)}
                  className="w-full max-h-48 object-contain"
                />
                <div className="px-3 py-2 bg-[#14171C] flex items-center justify-between text-[11px] font-mono text-[#9CA3AF]">
                  <span className="inline-flex items-center gap-1.5 truncate">
                    <FileVideo className="w-3.5 h-3.5 text-[#5EEAD4]" />
                    {refFile.type || "video/mp4"}
                  </span>
                  <span className="tabular-nums shrink-0">
                    {formatBytes(refFile.size)}
                    {refDuration ? ` · ${refDuration.toFixed(1)}s` : ""}
                  </span>
                </div>
              </div>
            )}

            {refBusy && (
              <div className="space-y-1.5">
                <div className="flex justify-between text-xs font-mono text-[#5A5E66]">
                  <span>Uploading to private S3...</span>
                  <span className="tabular-nums">{refUploadPct}%</span>
                </div>
                <div className="h-1.5 rounded-full bg-[#E5E4DF] overflow-hidden">
                  <div className="h-full bg-[#B85038] transition-all" style={{ width: `${refUploadPct}%` }} />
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
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-[#141619]">Student Attempt</h2>
              <div className="inline-flex rounded-lg bg-[#F1F0EB] p-0.5">
                <button
                  type="button"
                  onClick={() => {
                    stopCamera();
                    setAttemptMode("upload");
                  }}
                  className={`px-3 py-1 rounded-md text-xs font-medium transition-colors ${
                    attemptMode === "upload" ? "bg-white text-[#141619] shadow-sm" : "text-[#5A5E66]"
                  }`}
                >
                  Upload Video
                </button>
                <button
                  type="button"
                  onClick={() => setAttemptMode("record")}
                  className={`px-3 py-1 rounded-md text-xs font-medium transition-colors ${
                    attemptMode === "record" ? "bg-white text-[#141619] shadow-sm" : "text-[#5A5E66]"
                  }`}
                >
                  Record Live
                </button>
              </div>
            </div>

            {attemptMode === "upload" ? (
              <label
                htmlFor="stu-file"
                onDragOver={(e) => {
                  e.preventDefault();
                  setStuDragOver(true);
                }}
                onDragLeave={() => setStuDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setStuDragOver(false);
                  const dropped = e.dataTransfer.files?.[0];
                  if (dropped) selectStudentFile(dropped);
                }}
                className={`block rounded-xl border-2 border-dashed p-10 text-center cursor-pointer transition-all ${
                  stuDragOver
                    ? "border-[#B85038] bg-[#F7EBE7]/60"
                    : "border-[#D0CEC7] bg-[#F7F6F3] hover:border-[#B85038]"
                }`}
              >
                <Upload className="w-6 h-6 text-[#5A5E66] mx-auto mb-2" />
                <p className="text-sm font-medium text-[#141619]">
                  {studentFile instanceof File
                    ? studentFile.name
                    : studentFile
                    ? "Recorded take ready"
                    : "Drag & drop your practice take, or click to browse"}
                </p>
                <p className="text-xs text-[#5A5E66] mt-1 font-mono">
                  MP4, MOV, or WebM · original extension preserved
                </p>
                <input
                  id="stu-file"
                  type="file"
                  accept="video/*"
                  className="sr-only"
                  onChange={(e) => selectStudentFile(e.target.files?.[0] || null)}
                />
              </label>
            ) : (
              <div className="space-y-3">
                <div className="relative rounded-xl bg-[#0E1013] aspect-video overflow-hidden flex items-center justify-center border border-[#262A31]">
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
                          {mpLoaded ? detectionResult.framingMessage : "Loading MediaPipe framing guide..."}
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
                        Camera stays off until you explicitly click Start Camera.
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
                  <div className="space-y-3">
                    {/* 3-Step Camera Readiness Gate */}
                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 text-[11px]">
                      <div
                        className={`rounded-lg border px-3 py-2 ${
                          camStable
                            ? "border-[#22C55E]/40 bg-[#ECFDF5] text-[#15803D]"
                            : "border-[#F97316]/40 bg-[#FFF7ED] text-[#C2410C]"
                        }`}
                      >
                        <p className="font-mono font-semibold uppercase text-[10px]">
                          1. Stability {camStable ? "✓" : "…"}
                        </p>
                        <p className="mt-0.5 leading-snug">
                          {camStable
                            ? `Locked (jitter ${camJitter})`
                            : `Stabilize camera on flat surface (${camJitter})`}
                        </p>
                      </div>
                      <div
                        className={`rounded-lg border px-3 py-2 ${
                          fovStepDone
                            ? "border-[#22C55E]/40 bg-[#ECFDF5] text-[#15803D]"
                            : "border-[#E5E4DF] bg-[#F7F6F3] text-[#5A5E66]"
                        }`}
                      >
                        <p className="font-mono font-semibold uppercase text-[10px]">
                          2. Step-Back FOV {fovStepDone ? "✓" : "…"}
                        </p>
                        <p className="mt-0.5 leading-snug">
                          {fovStepDone
                            ? "Head-to-ankle + arms calibrated"
                            : "Step back, raise arms & take 2 steps left/right"}
                        </p>
                      </div>
                      <div
                        className={`rounded-lg border px-3 py-2 ${
                          (camStable && fovStepDone) || gateOverride
                            ? "border-[#22C55E]/40 bg-[#ECFDF5] text-[#15803D]"
                            : "border-[#E5E4DF] bg-[#F7F6F3] text-[#5A5E66]"
                        }`}
                      >
                        <p className="font-mono font-semibold uppercase text-[10px]">
                          3. Record Gate {(camStable && fovStepDone) || gateOverride ? "READY" : "LOCKED"}
                        </p>
                        <label className="mt-1 inline-flex items-center gap-1.5 cursor-pointer text-[10px]">
                          <input
                            type="checkbox"
                            checked={gateOverride}
                            onChange={(e) => setGateOverride(e.target.checked)}
                            className="accent-[#B85038]"
                          />
                          <span>Override gate (testing)</span>
                        </label>
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      {!isRecording ? (
                        <button
                          type="button"
                          onClick={startRecording}
                          disabled={!((camStable && fovStepDone) || gateOverride)}
                          className="studio-btn-primary px-4 py-2 text-xs inline-flex items-center gap-1.5 disabled:opacity-45 disabled:cursor-not-allowed"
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
                  </div>
                )}
              </div>
            )}

            {studentPreviewUrl && studentFile && (
              <div className="rounded-xl overflow-hidden bg-[#0E1013] border border-[#262A31]">
                <video
                  src={studentPreviewUrl}
                  controls
                  onLoadedMetadata={(e) => setStuDuration(e.currentTarget.duration)}
                  className="w-full max-h-60 object-contain"
                />
                <div className="px-3.5 py-2 bg-[#14171C] flex items-center justify-between text-[11px] font-mono text-[#9CA3AF]">
                  <span className="inline-flex items-center gap-1.5 truncate">
                    <FileVideo className="w-3.5 h-3.5 text-[#5EEAD4]" />
                    {studentFile.type || "video/mp4"}
                  </span>
                  <span className="tabular-nums shrink-0">
                    {formatBytes(studentFile.size)}
                    {stuDuration ? ` · ${stuDuration.toFixed(1)}s` : ""}
                  </span>
                </div>
              </div>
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
              <label htmlFor="inp-song" className="block text-xs font-medium text-[#141619] mb-1">
                Song Name (links Routine Memory)
              </label>
              <input
                id="inp-song"
                list="known-songs-list"
                type="text"
                value={songName}
                onChange={(e) => setSongName(e.target.value)}
                placeholder={selectedRef?.dancer_name || "e.g. Levitating — Chorus 30s"}
                className="w-full rounded-lg border border-[#E5E4DF] bg-white px-3 py-2 text-sm text-[#141619] placeholder:text-[#686D76] focus:border-[#B85038] focus:outline-none"
              />
              <datalist id="known-songs-list">
                {knownSongs.map((s) => (
                  <option key={s} value={s} />
                ))}
              </datalist>
              {effectiveSongName && (
                <p className="mt-1.5 text-[11px] font-mono text-[#2D6A68]">
                  {nextTakeNumber >= 2
                    ? `Matched existing routine · This will be Take #${nextTakeNumber}`
                    : `New routine · Starting at Take #1`}
                </p>
              )}
            </div>

            <div className="grid grid-cols-2 gap-2.5">
              <div>
                <label htmlFor="inp-song-start" className="block text-[11px] font-medium text-[#5A5E66] mb-1">
                  Song Start (optional)
                </label>
                <input
                  id="inp-song-start"
                  type="text"
                  value={songStartInput}
                  onChange={(e) => setSongStartInput(e.target.value)}
                  placeholder="0:42"
                  className="w-full rounded-lg border border-[#E5E4DF] bg-white px-2.5 py-1.5 font-mono text-xs text-[#141619] placeholder:text-[#686D76] focus:border-[#B85038] focus:outline-none"
                />
              </div>
              <div>
                <label htmlFor="inp-song-end" className="block text-[11px] font-medium text-[#5A5E66] mb-1">
                  Song End (optional)
                </label>
                <input
                  id="inp-song-end"
                  type="text"
                  value={songEndInput}
                  onChange={(e) => setSongEndInput(e.target.value)}
                  placeholder="1:12"
                  className="w-full rounded-lg border border-[#E5E4DF] bg-white px-2.5 py-1.5 font-mono text-xs text-[#141619] placeholder:text-[#686D76] focus:border-[#B85038] focus:outline-none"
                />
              </div>
              <p className="col-span-2 text-[10px] text-[#686D76] -mt-1">
                Used automatically to lock the beat grid if audio is missing or noisy.
              </p>
            </div>

            <div>
              <label htmlFor="sel-render-mode" className="block text-xs font-medium text-[#141619] mb-1">
                Comparison Output
              </label>
              <select
                id="sel-render-mode"
                value={renderMode}
                onChange={(e) => setRenderMode(e.target.value as RenderMode)}
                className="w-full rounded-lg border border-[#E5E4DF] bg-white px-3 py-2 text-sm text-[#141619]"
              >
                <option value="both">Both (Side-by-Side + Overlap Ghost)</option>
                <option value="side_by_side">Side-by-Side Only</option>
                <option value="overlap">Overlap Ghost Only</option>
              </select>
            </div>

            <div>
              <label htmlFor="sel-render" className="block text-xs font-medium text-[#141619] mb-1">
                Checkpoint Overlay
              </label>
              <select
                id="sel-render"
                value={renderProfile}
                onChange={(e) => setRenderProfile(e.target.value as RenderProfile)}
                className="w-full rounded-lg border border-[#E5E4DF] bg-white px-3 py-2 text-sm text-[#141619]"
              >
                <option value="detailed_analysis">4-Color Checkpoints + HUD</option>
                <option value="overlay">4-Color Checkpoints Only</option>
                <option value="side_by_side">Clean Video</option>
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
              <div className="space-y-1.5">
                <div className="flex justify-between text-xs font-mono text-[#5A5E66]">
                  <span>Uploading take...</span>
                  <span className="tabular-nums">{stuUploadPct}%</span>
                </div>
                <div className="h-1.5 rounded-full bg-[#E5E4DF] overflow-hidden">
                  <div className="h-full bg-[#B85038] transition-all" style={{ width: `${stuUploadPct}%` }} />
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

      {/* Phase 3: Upgraded SSE Horizontal Pipeline Stepper */}
      {phase === 3 && (
        <section className="studio-card p-6 sm:p-8 space-y-6">
          {!activeJob ? (
            <div className="text-center py-10 space-y-2">
              <p className="text-sm font-medium text-[#141619]">No active pipeline job</p>
              <p className="text-xs text-[#5A5E66]">
                Submit a reference upload or student comparison to stream live SSE progress here.
              </p>
            </div>
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <div className="flex items-center gap-2.5 font-mono text-xs text-[#5A5E66]">
                    <span>{activeJob.job_id}</span>
                    <span className="inline-flex items-center gap-1">
                      <Clock className="w-3.5 h-3.5" />
                      {elapsedSec}s elapsed
                    </span>
                  </div>
                  <h2 className="text-xl font-semibold text-[#141619] capitalize mt-1">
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
                  <span>Redis Pub/Sub SSE progress</span>
                  <span className="tabular-nums font-semibold text-[#141619]">{activeJob.pct}%</span>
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

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                {PIPELINE_STAGES.map((st, idx) => {
                  const reached = activeJob.status === "completed" || (activeStageIndex >= 0 && idx < activeStageIndex);
                  const current = idx === activeStageIndex && activeJob.status === "processing";
                  return (
                    <div
                      key={st.key}
                      className={`p-3.5 rounded-xl border transition-all ${
                        reached
                          ? "bg-[#E6F1F0]/60 border-[#2D6A68]/30"
                          : current
                          ? "bg-[#F7EBE7] border-[#B85038]/50"
                          : "bg-[#F7F6F3] border-[#E5E4DF]"
                      }`}
                    >
                      <div className="flex items-center gap-2 text-xs font-medium text-[#141619]">
                        {reached ? (
                          <CheckCircle2 className="w-4 h-4 text-[#2D6A68] shrink-0" />
                        ) : current ? (
                          <span className="relative flex h-3 w-3 shrink-0">
                            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-[#B85038] opacity-75" />
                            <span className="relative inline-flex rounded-full h-3 w-3 bg-[#B85038]" />
                          </span>
                        ) : (
                          <span className="w-2.5 h-2.5 rounded-full bg-[#D0CEC7] shrink-0" />
                        )}
                        <span className="truncate">{st.label}</span>
                      </div>
                      <p className="text-[11px] text-[#5A5E66] mt-1 pl-6">{st.desc}</p>
                    </div>
                  );
                })}
              </div>

              {activeJob.error_message && (
                <div className="rounded-lg bg-[#FBE9E9] p-3.5 text-xs text-[#C53030]">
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
