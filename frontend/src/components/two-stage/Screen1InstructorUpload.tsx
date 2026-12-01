"use client";

import React, { useRef, useState } from "react";
import { AlertCircle, Film, Play, RefreshCw, Upload, XCircle } from "lucide-react";

interface Screen1InstructorUploadProps {
  genre: string;
  onGenreChange: (g: string) => void;
  dancerName: string;
  onDancerNameChange: (name: string) => void;
  isUploading: boolean;
  uploadPercent: number;
  error: string | null;
  onStartIngestion: (file: File) => void;
  onCancelUpload: () => void;
}

export function Screen1InstructorUpload({
  genre,
  onGenreChange,
  dancerName,
  onDancerNameChange,
  isUploading,
  uploadPercent,
  error,
  onStartIngestion,
  onCancelUpload,
}: Screen1InstructorUploadProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [durationSec, setDurationSec] = useState<number | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setValidationError(null);
    setDurationSec(null);

    if (!file.type.startsWith("video/")) {
      setValidationError("Please select a valid video file (MP4, MOV, WebM).");
      setSelectedFile(null);
      setPreviewUrl(null);
      return;
    }

    const objUrl = URL.createObjectURL(file);
    setSelectedFile(file);
    setPreviewUrl(objUrl);
  };

  const handleMetadataLoaded = (e: React.SyntheticEvent<HTMLVideoElement>) => {
    const dur = e.currentTarget.duration;
    if (Number.isFinite(dur)) {
      setDurationSec(dur);
      if (dur > 30.0) {
        setValidationError(
          `Video duration is ${dur.toFixed(1)}s, which exceeds the 30.0-second maximum for instructor reference clips.`
        );
      } else if (dur < 0.3) {
        setValidationError("Video duration is too short (minimum 0.3s).");
      } else {
        setValidationError(null);
      }
    }
  };

  const canSubmit =
    selectedFile !== null &&
    durationSec !== null &&
    durationSec <= 30.0 &&
    durationSec >= 0.3 &&
    !validationError &&
    !isUploading;

  return (
    <section className="kathak-glass p-6 md:p-8 rounded-3xl border border-amber-500/30 flex flex-col lg:flex-row gap-8">
      {/* Left: Video Preview */}
      <div className="w-full lg:w-1/2 aspect-video rounded-2xl overflow-hidden bg-[#120207] border-2 border-amber-500/35 flex items-center justify-center relative">
        {previewUrl ? (
          <video
            src={previewUrl}
            controls
            playsInline
            onLoadedMetadata={handleMetadataLoaded}
            className="w-full h-full object-contain bg-black"
          />
        ) : (
          <div className="flex flex-col items-center gap-3 p-6 text-center text-amber-200/70">
            <div className="w-14 h-14 rounded-2xl bg-amber-500/10 border border-amber-500/30 flex items-center justify-center">
              <Film className="w-7 h-7 text-amber-400/75" />
            </div>
            <p className="text-sm font-cinzel font-bold text-amber-200">
              Screen 1 • Select Instructor Video or Reel
            </p>
            <p className="text-xs text-amber-300/60 max-w-xs">
              Upload an instructor choreography clip or Reel (maximum 30 seconds) to build a reusable Reference Dance Profile.
            </p>
          </div>
        )}

        {durationSec !== null && (
          <span
            className={`absolute top-3 right-3 px-2.5 py-1 rounded-full text-[11px] font-mono font-bold border ${
              durationSec <= 30.0
                ? "bg-emerald-950/80 border-emerald-400 text-emerald-300"
                : "bg-red-950/90 border-red-400 text-red-200"
            }`}
          >
            {durationSec.toFixed(1)}s / 30.0s max
          </span>
        )}
      </div>

      {/* Right: Metadata & Upload Controls */}
      <div className="w-full lg:w-1/2 flex flex-col justify-between gap-5">
        <div className="flex flex-col gap-4">
          <div>
            <span className="text-[11px] font-mono uppercase tracking-widest text-amber-400">
              Stage 1 • Instructor Reference Ingestion
            </span>
            <h2 className="text-xl md:text-2xl font-bold font-cinzel text-gold-gradient mt-1">
              Upload Instructor Choreography (≤ 30s)
            </h2>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <label className="flex flex-col gap-1 text-xs text-amber-200/80 font-cinzel">
              <span>Instructor / Routine Name</span>
              <input
                type="text"
                value={dancerName}
                onChange={(e) => onDancerNameChange(e.target.value)}
                disabled={isUploading}
                placeholder="e.g. Kathak Hastak Lesson"
                className="bg-[#160309] border border-amber-500/35 rounded-xl px-3 py-2 text-xs text-amber-100 outline-none focus:border-amber-400"
              />
            </label>

            <label className="flex flex-col gap-1 text-xs text-amber-200/80 font-cinzel">
              <span>Dance Genre Profile</span>
              <select
                value={genre}
                onChange={(e) => onGenreChange(e.target.value)}
                disabled={isUploading}
                className="bg-[#160309] border border-amber-500/35 rounded-xl px-3 py-2 text-xs text-amber-100 outline-none focus:border-amber-400"
              >
                <option value="kathak">Kathak Classical</option>
                <option value="indian_classical">Indian Classical (Bharatanatyam / Kathak)</option>
                <option value="western_freestyle">Western Freestyle / Hip-Hop</option>
              </select>
            </label>
          </div>

          <input
            ref={inputRef}
            type="file"
            accept="video/*"
            onChange={handleFileChange}
            className="hidden"
          />

          <button
            type="button"
            disabled={isUploading}
            onClick={() => inputRef.current?.click()}
            className="kathak-card hover:bg-amber-950/40 text-amber-200 font-semibold px-4 py-3 rounded-xl text-xs flex items-center justify-center gap-2 border border-amber-500/40 transition-all cursor-pointer disabled:opacity-50"
          >
            <Upload className="w-4 h-4 text-amber-400" />
            {selectedFile ? `Selected: ${selectedFile.name}` : "Choose Instructor Video / Reel"}
          </button>

          {/* Real Upload Progress */}
          {isUploading && (
            <div className="p-3.5 rounded-2xl bg-amber-950/30 border border-amber-500/35 flex flex-col gap-2">
              <div className="flex items-center justify-between text-xs font-mono text-amber-300">
                <span className="flex items-center gap-2">
                  <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                  Uploading Instructor Video...
                </span>
                <span>{uploadPercent}%</span>
              </div>
              <div className="w-full h-2 bg-[#140207] rounded-full overflow-hidden border border-amber-500/30">
                <div
                  className="h-full bg-gradient-to-r from-amber-500 to-amber-300 transition-all duration-150"
                  style={{ width: `${uploadPercent}%` }}
                />
              </div>
            </div>
          )}

          {(validationError || error) && (
            <div className="p-3 rounded-xl bg-red-950/60 border border-red-500/50 text-red-200 text-xs flex items-center gap-2">
              <AlertCircle className="w-4 h-4 text-red-400 shrink-0" />
              <span>{validationError || error}</span>
            </div>
          )}
        </div>

        <div className="flex items-center gap-3">
          <button
            type="button"
            disabled={!canSubmit}
            onClick={() => selectedFile && onStartIngestion(selectedFile)}
            className="kathak-btn-gold flex-1 py-3.5 rounded-xl font-cinzel font-bold text-sm flex items-center justify-center gap-2 cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed"
          >
            <Play className="w-4 h-4" />
            Start Reference Analysis
          </button>

          {isUploading && (
            <button
              type="button"
              onClick={onCancelUpload}
              className="px-4 py-3.5 rounded-xl bg-red-950/70 hover:bg-red-900 border border-red-500/50 text-red-200 text-xs font-bold flex items-center gap-1.5 cursor-pointer"
            >
              <XCircle className="w-4 h-4" />
              Cancel Upload
            </button>
          )}
        </div>
      </div>
    </section>
  );
}
