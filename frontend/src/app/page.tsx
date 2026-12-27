"use client";

import React, { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";
import type { AuthUser } from "../types/twoStage";
import { fetchCurrentUser } from "../lib/secureApi";
import { DEMO_USER } from "../lib/demoData";
import { AuthPanel } from "../components/studio/AuthPanel";
import { StudioShell } from "../components/studio/StudioShell";

export default function Home() {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [demoMode, setDemoMode] = useState(false);
  const [booting, setBooting] = useState(true);

  useEffect(() => {
    let active = true;
    fetchCurrentUser()
      .then((u) => {
        if (active) setUser(u);
      })
      .finally(() => {
        if (active) setBooting(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (booting) {
    return (
      <div className="min-h-screen bg-[#F7F6F3] flex items-center justify-center">
        <Loader2 className="w-5 h-5 animate-spin text-[#5A5E66]" aria-label="Loading studio" />
      </div>
    );
  }

  if (demoMode && !user) {
    return (
      <StudioShell
        user={DEMO_USER}
        demoMode
        onSignedOut={() => setDemoMode(false)}
        onRequestAuth={() => setDemoMode(false)}
      />
    );
  }

  if (!user) {
    return (
      <AuthPanel
        onAuthenticated={(u) => {
          setDemoMode(false);
          setUser(u);
        }}
        onEnterDemo={() => setDemoMode(true)}
      />
    );
  }

  return (
    <StudioShell
      user={user}
      onSignedOut={() => {
        setUser(null);
        setDemoMode(false);
      }}
    />
  );
}
