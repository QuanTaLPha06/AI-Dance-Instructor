"use client";

import React, { useEffect, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, Play, RefreshCw, Upload, Video, XCircle } from "lucide-react";
import type { AudioMode, RenderProfile } from "../../types/twoStage";

interface Screen3StudentPerformanceProps {
  referenceProfileId: string;
  isSubmitting: boolean;
  uploadPercent: number;
  error: string | null;
  onSubmitComparison: (params: {
    video: File | Blob;
    renderProfile: RenderProfile;
    audioMode: AudioMode;
  }) => void;
  onCancelUpload: () => void;
}

export function Screen3StudentPerformance({
  referenceProfileId,
  isSubmitting,
  uploadPercent,
  error,
  onSubmitComparison,
  onCancelUpload,
}: Screen3StudentPerformanceProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const liveVideoRef = useRef<HTMLVideoElement | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  const [studentFile, setStudentFile] = useState<File | Blob | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isRecording, setIsRecording] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);

  const [durationSec, setDurationSec] = useState<number | null>(null);
  const [dimensions, setDimensions] = useState<string | null>(null);
  const [qualityMessage, setQualityMessage] = useState<string | null>(null);
  const [qualityError, setQualityError] = useState<string | null>(null);

  const [renderProfile, setRenderProfile] = useState<RenderProfile>("detailed_analysis");
  const [audioMode, setAudioMode] = useState<AudioMode>("auto");

  useEffect(() => {
    let stream: MediaStream | null = null;
    async function setupCam() {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: 1280, height: 720, facingMode: "user" },
          audio: true,
        });
        if (liveVideoRef.current) {
          liveVideoRef.current.srcObject = stream;
        }
      } catch {
        // Camera optional if user uploads a file
      }
    }
    if (!previewUrl) {
      setupCam();
    }
    return () => {
      stream?.getTracks().forEach((t) => t.stop());
    };
  }, [previewUrl]);

  useEffect(() => {
    if (!isRecording) {
      return;
    }
    const started = Date.now();
    const id = setInterval(() => {
      setRecordSeconds(Math.floor((Date.now() - started) / 1000));
    }, 1000);
    return () => {
      clearInterval(id);
      setRecordSeconds(0);
    };
  }, [isRecording]);

  const startRecording = () => {
    if (!liveVideoRef.current?.srcObject) {
      setQualityError("Camera stream unavailable. Please upload a video file instead.");
      return;
    }
    chunksRef.current = [];
    const rec = new MediaRecorder(liveVideoRef.current.srcObject as MediaStream);
    rec.ondataavailable = (ev) => {
      if (ev.data.size > 0) chunksRef.current.push(ev.data);
    };
    rec.onstop = () => {
      const blob = new Blob(chunksRef.current, { type: "video/webm" });
      setStudentFile(blob);
      setPreviewUrl(URL.createObjectURL(blob));
    };
    mediaRecorderRef.current = rec;
    rec.start();
    setIsRecording(true);
  };

  const stopRecording = () => {
    mediaRecorderRef.current?.stop();
    setIsRecording(false);
  };

  const handleUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setQualityError(null);
    setQualityMessage(null);
    setDurationSec(null);
    setDimensions(null);
    setStudentFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleVideoLoaded = (e: React.SyntheticEvent<HTMLVideoElement>) => {
    const v = e.currentTarget;
    const dur = v.duration;
    const w = v.videoWidth;
    const h = v.videoHeight;
    setDimensions(`${w}x${h}`);
    if (Number.isFinite(dur)) {
      setDurationSec(dur);
      if (dur > 30.0) {
        setQualityError(`Recording is ${dur.toFixed(1)}s (exceeds 30.0s limit).`);
        setQualityMessage(null);
      } else if (w < 64 || h < 64) {
        setQualityError(`Video resolution ${w}x${h} is too low (minimum 64x64).`);
        setQualityMessage(null);
      } else {
        setQualityError(null);
        setQualityMessage(`Quality validated: ${w}x${h}, ${dur.toFixed(1)}s — ready for comparison.`);
      }
    }
  };

  const canSubmit = studentFile !== null && !qualityError && !isSubmitting && !isRecording;

  return (
    <section className="kathak-glass p-6 md:p-8 rounded-3xl border border-amber-500/30 flex flex-col lg:flex-row gap-8">
      {/* Left: Camera / Student Preview */}
      <div className="w-full lg:w-1/2 aspect-video rounded-2xl overflow-hidden bg-[#120207] border-2 border-amber-500/35 relative flex items-center justify-center">
        {previewUrl ? (
          <video
            src={previewUrl}
            controls
            playsInline
            onLoadedMetadata={handleVideoLoaded}
            className="w-full h-full object-contain bg-black"
          />
        ) : (
          <>
            <video
              ref={liveVideoRef}
              autoPlay
              playsInline
              muted
              className="w-full h-full object-cover transform -scale-x-100"
            />
            {isRecording && (
              <div className="absolute top-3 right-3 px-3 py-1 rounded-full bg-red-600 text-white text-xs font-mono font-bold animate-pulse">
                REC {recordSeconds}s / 30s
              </div>
            )}
          </>
        )}
      </div>

      {/* Right: Controls & Validation */}
      <div className="w-full lg:w-1/2 flex flex-col justify-between gap-5">
        <div className="flex flex-col gap-4">
          <div>
            <span className="text-[11px] font-mono uppercase tracking-widest text-amber-400">
              Screen 3 • Student Performance ({referenceProfileId})
            </span>
            <h2 className="text-xl md:text-2xl font-bold font-cinzel text-gold-gradient mt-1">
              Upload or Record Your Dance Attempt
            </h2>
          </div>

          <div className="flex flex-wrap gap-3">
            {!isRecording ? (
              <button
                type="button"
                disabled={isSubmitting}
                onClick={() => {
                  setPreviewUrl(null);
                  setStudentFile(null);
                  startRecording();
                }}
                className="flex-1 kathak-card hover:bg-amber-950/40 text-amber-200 font-semibold px-4 py-2.5 rounded-xl text-xs flex items-center justify-center gap-2 border border-amber-500/40 cursor-pointer"
              >
                <Video className="w-4 h-4 text-red-400" />
                Record via Camera
              </button>
            ) : (
              <button
                type="button"
                onClick={stopRecording}
                className="flex-1 bg-red-600 hover:bg-red-700 text-white font-bold px-4 py-2.5 rounded-xl text-xs flex items-center justify-center gap-2 cursor-pointer animate-pulse"
              >
                <Video className="w-4 h-4" />
                Stop Recording ({recordSeconds}s)
              </button>
            )}

            <input ref={fileInputRef} type="file" accept="video/*" onChange={handleUpload} className="hidden" />
            <button
              type="button"
              disabled={isSubmitting || isRecording}
              onClick={() => fileInputRef.current?.click()}
              className="flex-1 kathak-card hover:bg-amber-950/40 text-amber-200 font-semibold px-4 py-2.5 rounded-xl text-xs flex items-center justify-center gap-2 border border-amber-500/40 cursor-pointer"
            >
              <Upload className="w-4 h-4 text-amber-400" />
              Upload Video File
            </button>
          </div>

          {/* Render Profile & Audio Config */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <label className="flex flex-col gap-1 text-xs text-amber-200/80 font-cinzel">
              <span>Output Rendering Profile</span>
              <select
                value={renderProfile}
                onChange={(e) => setRenderProfile(e.target.value as RenderProfile)}
                disabled={isSubmitting}
                className="bg-[#160309] border border-amber-500/35 rounded-xl px-3 py-2 text-xs text-amber-100 outline-none"
              >
                <option value="detailed_analysis">Detailed Analysis (Recommended)</option>
                <option value="overlay">Skeletal &amp; Severity Overlay</option>
                <option value="side_by_side">Clean Side-by-Side</option>
              </select>
            </label>

            <label className="flex flex-col gap-1 text-xs text-amber-200/80 font-cinzel">
              <span>Comparison Video Audio</span>
              <select
                value={audioMode}
                onChange={(e) => setAudioMode(e.target.value as AudioMode)}
                disabled={isSubmitting}
                className="bg-[#160309] border border-amber-500/35 rounded-xl px-3 py-2 text-xs text-amber-100 outline-none"
              >
                <option value="auto">Auto (Student → Instructor)</option>
                <option value="student">Student Audio</option>
                <option value="instructor">Instructor Audio</option>
                <option value="none">Silent (No Audio)</option>
              </select>
            </label>
          </div>

          {qualityMessage && (
            <div className="p-3 rounded-xl bg-emerald-950/50 border border-emerald-500/40 text-emerald-200 text-xs flex items-center gap-2">
              <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
              <span>{qualityMessage} {dimensions && durationSec ? `(${dimensions})` : ""}</span>
            </div>
          )}

          {(qualityError || error) && (
            <div className="p-3 rounded-xl bg-red-950/60 border border-red-500/50 text-red-200 text-xs flex items-center gap-2">
              <AlertCircle className="w-4 h-4 text-red-400 shrink-0" />
              <span>{qualityError || error}</span>
            </div>
          )}

          {isSubmitting && (
            <div className="p-3 rounded-xl bg-amber-950/35 border border-amber-500/35 flex flex-col gap-2">
              <div className="flex items-center justify-between text-xs font-mono text-amber-300">
                <span className="flex items-center gap-2">
                  <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                  Uploading Student Video...
                </span>
                <span>{uploadPercent}%</span>
              </div>
              <div className="w-full h-2 bg-[#140207] rounded-full overflow-hidden">
                <div className="h-full bg-amber-400 transition-all duration-150" style={{ width: `${uploadPercent}%` }} />
              </div>
            </div>
          )}
        </div>

        <div className="flex items-center gap-3">
          <button
            type="button"
            disabled={!canSubmit}
            onClick={() => studentFile && onSubmitComparison({ video: studentFile, renderProfile, audioMode })}
            className="kathak-btn-gold flex-1 py-3.5 rounded-xl font-cinzel font-bold text-sm flex items-center justify-center gap-2 cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed"
          >
            <Play className="w-4 h-4" />
            Submit for Comparison
          </button>

          {isSubmitting && (
            <button
              type="button"
              onClick={onCancelUpload}
              className="px-4 py-3.5 rounded-xl bg-red-950/70 border border-red-500/50 text-red-200 text-xs font-bold flex items-center gap-1.5 cursor-pointer"
            >
              <XCircle className="w-4 h-4" />
              Cancel
            </button>
          )}
        </div>
      </div>
    </section>
  );
}
