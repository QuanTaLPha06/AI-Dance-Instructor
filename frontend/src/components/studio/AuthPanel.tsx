"use client";

import React, { useState } from "react";
import { ArrowRight, Loader2, ShieldCheck } from "lucide-react";
import type { AuthUser } from "../../types/twoStage";
import { loginUser, registerUser } from "../../lib/secureApi";

interface AuthPanelProps {
  onAuthenticated: (user: AuthUser) => void;
}

export function AuthPanel({ onAuthenticated }: AuthPanelProps) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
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
    <div className="min-h-screen bg-[#F7F6F3] flex items-center justify-center p-4">
      <div className="w-full max-w-md studio-card p-8">
        <div className="flex items-center gap-2.5 mb-6">
          <div className="h-8 w-8 rounded-md bg-[#141619] text-white flex items-center justify-center font-mono text-xs font-semibold">
            AD
          </div>
          <div>
            <p className="text-sm font-semibold text-[#141619] tracking-tight">AiDance Studio</p>
            <p className="text-xs text-[#5A5E66]">Biomechanical Coaching Platform</p>
          </div>
        </div>

        <h1 className="text-xl font-semibold tracking-tight text-[#141619] mb-1">
          {mode === "login" ? "Sign in to your studio" : "Create your studio account"}
        </h1>
        <p className="text-sm text-[#5A5E66] mb-6">
          {mode === "login"
            ? "Access your reference library, practice runs, and synchronized review videos."
            : "Every account gets isolated storage, short-lived JWT sessions, and encrypted media links."}
        </p>

        <form onSubmit={handleSubmit} className="space-y-4">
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
                className="w-full rounded-lg border border-[#E5E4DF] bg-white px-3 py-2 text-sm text-[#141619] placeholder:text-[#686D76] focus:border-[#B85038] focus:outline-none"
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
              className="w-full rounded-lg border border-[#E5E4DF] bg-white px-3 py-2 text-sm text-[#141619] placeholder:text-[#686D76] focus:border-[#B85038] focus:outline-none"
            />
          </div>

          <div>
            <label htmlFor="auth-password" className="block text-xs font-medium text-[#141619] mb-1.5">
              Password
            </label>
            <input
              id="auth-password"
              type="password"
              required
              minLength={mode === "register" ? 8 : 1}
              autoComplete={mode === "register" ? "new-password" : "current-password"}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder={mode === "register" ? "Minimum 8 characters" : "Enter your password"}
              className="w-full rounded-lg border border-[#E5E4DF] bg-white px-3 py-2 text-sm text-[#141619] placeholder:text-[#686D76] focus:border-[#B85038] focus:outline-none"
            />
          </div>

          {error && (
            <div
              role="alert"
              className="rounded-lg border border-[#C53030]/30 bg-[#FBE9E9] px-3 py-2 text-xs text-[#C53030]"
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
                {mode === "login" ? "Sign in" : "Create account"}
                <ArrowRight className="w-4 h-4" />
              </>
            )}
          </button>
        </form>

        <div className="mt-6 pt-5 border-t border-[#E5E4DF] flex items-center justify-between text-xs">
          <span className="text-[#5A5E66]">
            {mode === "login" ? "New to AiDance?" : "Already have an account?"}
          </span>
          <button
            type="button"
            onClick={() => {
              setError(null);
              setMode(mode === "login" ? "register" : "login");
            }}
            className="font-medium text-[#B85038] hover:text-[#9E422C]"
          >
            {mode === "login" ? "Create account" : "Sign in"}
          </button>
        </div>

        <div className="mt-4 flex items-center gap-2 text-[11px] text-[#5A5E66]">
          <ShieldCheck className="w-3.5 h-3.5 text-[#2D6A68] shrink-0" />
          <span>Argon2id hashing · rotating HttpOnly refresh cookies · per-user media isolation</span>
        </div>
      </div>
    </div>
  );
}
