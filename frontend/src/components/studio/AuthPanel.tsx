"use client";

import React, { useState } from "react";
import { ArrowRight, Eye, EyeOff, Loader2, Play, ShieldCheck } from "lucide-react";
import type { AuthUser } from "../../types/twoStage";
import { loginUser, registerUser } from "../../lib/secureApi";
import { ChoreoStagePreview } from "./ChoreoStagePreview";

interface AuthPanelProps {
  onAuthenticated: (user: AuthUser) => void;
  onEnterDemo: () => void;
}

export function AuthPanel({ onAuthenticated, onEnterDemo }: AuthPanelProps) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    if (!email.includes("@")) {
      setError("Please enter a valid email address.");
      return;
    }
    if (mode === "register" && password.length < 8) {
      setError("Password must be at least 8 characters long.");
      return;
    }
    setLoading(true);
    try {
      const res =
        mode === "register"
          ? await registerUser(email.trim(), password, fullName.trim())
          : await loginUser(email.trim(), password);
      onAuthenticated(res.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen grid grid-cols-1 lg:grid-cols-12 bg-[#F7F6F3]">
      {/* Left: Dark Studio Showcase (#0E1013) */}
      <section
        aria-label="AiDance Studio preview"
        className="lg:col-span-7 bg-[#0E1013] text-[#F3F4F6] flex flex-col justify-between p-6 sm:p-10 lg:p-12 border-b lg:border-b-0 lg:border-r border-[#262A31]"
      >
        <div className="flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <div className="h-8 w-8 rounded-md bg-white text-[#141619] flex items-center justify-center font-mono text-xs font-bold">
              AD
            </div>
            <div>
              <p className="text-sm font-semibold tracking-tight text-white">AiDance Studio</p>
              <p className="font-mono text-[10px] uppercase tracking-widest text-[#9CA3AF]">
                Biomechanical Coaching
              </p>
            </div>
          </div>
          <span className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border border-[#262A31] bg-[#171A1F] font-mono text-[10px] text-[#9CA3AF]">
            <span className="w-1.5 h-1.5 rounded-full bg-[#22C55E]" />
            4-Color Checkpoints · Qwen Fix
          </span>
        </div>

        <div className="my-8 lg:my-6 space-y-6">
          <div className="space-y-3 max-w-xl">
            <h1 className="text-3xl sm:text-4xl font-semibold tracking-[-0.03em] leading-[1.12] text-white">
              Master any 30-second choreography, beat by beat.
            </h1>
            <p className="text-sm sm:text-[15px] text-[#9CA3AF] leading-relaxed">
              Upload any choreographer clip and your own take. Get Side-by-Side and Overlap videos
              with Red/Orange/Yellow/Green checkpoints, Qwen AI pose corrections, and song-by-song
              progress memory.
            </p>
          </div>

          {/* Live real-frame choreography stage */}
          <div className="rounded-xl border border-[#262A31] overflow-hidden bg-[#0E1013] shadow-[0_24px_60px_rgba(0,0,0,0.45)]">
            <div className="px-3.5 py-2 border-b border-[#262A31] bg-[#171A1F] flex items-center justify-between text-[10px] font-mono text-[#9CA3AF]">
              <span className="truncate">Midnight Pulse — 30s Hip-Hop Chorus · Take #3</span>
              <div className="flex items-center gap-2.5 shrink-0">
                <span className="text-[#22C55E]">● &lt;8°</span>
                <span className="text-[#EAB308]">● 8-15°</span>
                <span className="text-[#F97316]">● 15-25°</span>
                <span className="text-[#EF4444]">● &gt;25°</span>
              </div>
            </div>
            <div className="aspect-[16/9] max-h-[340px] w-full">
              <ChoreoStagePreview mode="side_by_side" showCheckpoints compact />
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3 pt-1">
            <button
              type="button"
              onClick={onEnterDemo}
              className="studio-btn-primary inline-flex items-center gap-2 px-5 py-2.5 text-sm"
            >
              <Play className="w-4 h-4 fill-current" />
              Explore Live 30s Demo
            </button>
            <span className="text-xs text-[#9CA3AF]">No account required · Side-by-Side, Overlap &amp; Qwen Fix</span>
          </div>
        </div>

        <dl className="grid grid-cols-3 gap-4 pt-6 border-t border-[#262A31] max-w-lg">
          <div>
            <dt className="font-mono text-[10px] uppercase tracking-wider text-[#9CA3AF]">Checkpoints</dt>
            <dd className="font-mono text-sm font-semibold text-white mt-0.5 tabular-nums">4-Color HUD</dd>
          </div>
          <div>
            <dt className="font-mono text-[10px] uppercase tracking-wider text-[#9CA3AF]">Visual Fix</dt>
            <dd className="font-mono text-sm font-semibold text-white mt-0.5 tabular-nums">Qwen Edit</dd>
          </div>
          <div>
            <dt className="font-mono text-[10px] uppercase tracking-wider text-[#9CA3AF]">Progress</dt>
            <dd className="font-mono text-sm font-semibold text-white mt-0.5 tabular-nums">Song Memory</dd>
          </div>
        </dl>
      </section>

      {/* Right: Warm Alabaster Auth Surface */}
      <section
        aria-label="Account access"
        className="lg:col-span-5 flex items-center justify-center p-6 sm:p-10 lg:p-12"
      >
        <div className="w-full max-w-sm animate-stage-in">
          <div className="studio-card p-7 sm:p-8">
            {/* Segmented Mode Switch */}
            <div
              role="tablist"
              aria-label="Authentication mode"
              className="grid grid-cols-2 p-1 rounded-lg bg-[#F1F0EB] mb-6"
            >
              {(["login", "register"] as const).map((m) => (
                <button
                  key={m}
                  role="tab"
                  aria-selected={mode === m}
                  type="button"
                  onClick={() => {
                    setError(null);
                    setMode(m);
                  }}
                  className={`py-1.5 rounded-md text-xs font-medium transition-all ${
                    mode === m
                      ? "bg-white text-[#141619] shadow-[0_1px_2px_rgba(0,0,0,0.08)]"
                      : "text-[#5A5E66] hover:text-[#141619]"
                  }`}
                >
                  {m === "login" ? "Sign in" : "Create account"}
                </button>
              ))}
            </div>

            <h2 className="text-xl font-semibold tracking-[-0.025em] text-[#141619]">
              {mode === "login" ? "Welcome back" : "Start your studio"}
            </h2>
            <p className="text-xs text-[#5A5E66] mt-1 mb-6">
              {mode === "login"
                ? "Sign in to access your saved references and private practice takes."
                : "Upload instructor routines and run synchronized AI coaching reviews."}
            </p>

            <form onSubmit={handleSubmit} className="space-y-4" noValidate>
              {mode === "register" && (
                <div>
                  <label htmlFor="auth-name" className="block text-xs font-medium text-[#141619] mb-1.5">
                    Full name
                  </label>
                  <input
                    id="auth-name"
                    type="text"
                    autoComplete="name"
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    placeholder="Aarav Mehta"
                    className="w-full rounded-lg border border-[#E5E4DF] bg-white px-3 py-2 text-sm text-[#141619] placeholder:text-[#686D76] focus:border-[#B85038] focus:outline-none transition-colors"
                  />
                </div>
              )}

              <div>
                <label htmlFor="auth-email" className="block text-xs font-medium text-[#141619] mb-1.5">
                  Email address
                </label>
                <input
                  id="auth-email"
                  type="email"
                  required
                  autoComplete="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="dancer@studio.com"
                  className="w-full rounded-lg border border-[#E5E4DF] bg-white px-3 py-2 text-sm text-[#141619] placeholder:text-[#686D76] focus:border-[#B85038] focus:outline-none transition-colors"
                />
              </div>

              <div>
                <label htmlFor="auth-password" className="block text-xs font-medium text-[#141619] mb-1.5">
                  Password
                </label>
                <div className="relative">
                  <input
                    id="auth-password"
                    type={showPassword ? "text" : "password"}
                    required
                    minLength={mode === "register" ? 8 : 1}
                    autoComplete={mode === "register" ? "new-password" : "current-password"}
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder={mode === "register" ? "Minimum 8 characters" : "Enter your password"}
                    className="w-full rounded-lg border border-[#E5E4DF] bg-white pl-3 pr-10 py-2 text-sm text-[#141619] placeholder:text-[#686D76] focus:border-[#B85038] focus:outline-none transition-colors"
                  />
                  <button
                    type="button"
                    onClick={() => setShowPassword((v) => !v)}
                    aria-label={showPassword ? "Hide password" : "Show password"}
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[#5A5E66] hover:text-[#141619] p-1"
                  >
                    {showPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                  </button>
                </div>
              </div>

              {error && (
                <div
                  role="alert"
                  className="rounded-lg border border-[#C53030]/25 bg-[#FBE9E9] px-3 py-2 text-xs text-[#C53030]"
                >
                  {error}
                </div>
              )}

              <button
                type="submit"
                disabled={loading}
                className="w-full studio-btn-primary py-2.5 px-4 text-sm flex items-center justify-center gap-2"
              >
                {loading ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <>
                    {mode === "login" ? "Sign in to Studio" : "Create Studio Account"}
                    <ArrowRight className="w-4 h-4" />
                  </>
                )}
              </button>
            </form>

            <div className="mt-5 pt-4 border-t border-[#E5E4DF] flex items-center gap-2 text-[11px] text-[#5A5E66]">
              <ShieldCheck className="w-3.5 h-3.5 text-[#2D6A68] shrink-0" />
              <span>First-party HttpOnly sessions · Private S3 media</span>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
