"use client";

import React, { useMemo, useState } from "react";
import { Play, Plus, Search } from "lucide-react";
import type { ReferenceSummaryItem } from "../../types/twoStage";
import type { DemoReferenceEnriched } from "../../lib/demoData";

interface ReferenceLibraryViewProps {
  references: Array<ReferenceSummaryItem | DemoReferenceEnriched>;
  onPracticeReference: (profileId: string) => void;
  onNewReference: () => void;
}

const DEFAULT_WAVE = [24, 38, 64, 48, 84, 56, 72, 42, 90, 62, 50, 76, 88, 52, 68, 44, 78, 58, 36, 62];

function hasDemoExtras(r: ReferenceSummaryItem | DemoReferenceEnriched): r is DemoReferenceEnriched {
  return "waveform" in r && Array.isArray(r.waveform);
}

export function ReferenceLibraryView({
  references,
  onPracticeReference,
  onNewReference,
}: ReferenceLibraryViewProps) {
  const [query, setQuery] = useState("");
  const [genreFilter, setGenreFilter] = useState("all");

  const genres = useMemo(() => {
    const s = new Set<string>(references.map((r) => r.genre.toLowerCase()));
    return ["all", ...Array.from(s).sort()];
  }, [references]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return references.filter((r) => {
      const matchGenre = genreFilter === "all" || r.genre.toLowerCase() === genreFilter;
      const matchQuery =
        !q ||
        r.dancer_name.toLowerCase().includes(q) ||
        r.genre.toLowerCase().includes(q) ||
        r.profile_id.toLowerCase().includes(q);
      return matchGenre && matchQuery;
    });
  }, [references, query, genreFilter]);

  return (
    <div className="space-y-6 animate-stage-in">
      <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 pb-6 border-b border-[#E5E4DF]">
        <div>
          <p className="font-mono text-[11px] uppercase tracking-wider text-[#5A5E66] mb-1">
            Instructor Choreography
          </p>
          <h1 className="text-3xl font-semibold tracking-[-0.025em] text-[#141619]">
            Reference Library
          </h1>
        </div>
        <button
          type="button"
          onClick={onNewReference}
          className="studio-btn-primary inline-flex items-center gap-1.5 px-4 py-2.5 text-sm"
        >
          <Plus className="w-4 h-4" />
          Upload Reference
        </button>
      </header>

      <div className="flex flex-col sm:flex-row gap-3">
        <div className="relative flex-1">
          <Search className="w-4 h-4 text-[#5A5E66] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
          <label htmlFor="lib-search" className="sr-only">
            Search references
          </label>
          <input
            id="lib-search"
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search by routine, genre, or ID..."
            className="w-full rounded-lg border border-[#E5E4DF] bg-white pl-9 pr-3 py-2 text-sm text-[#141619] placeholder:text-[#686D76] focus:border-[#B85038] focus:outline-none"
          />
        </div>
        <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
          {genres.map((g) => (
            <button
              key={g}
              type="button"
              onClick={() => setGenreFilter(g)}
              className={`px-3 py-1.5 rounded-full text-xs font-medium capitalize whitespace-nowrap transition-colors ${
                genreFilter === g
                  ? "bg-[#141619] text-white"
                  : "bg-white text-[#5A5E66] shadow-[0_0_0_1px_rgba(20,22,25,0.08)] hover:text-[#141619]"
              }`}
            >
              {g.replaceAll("_", " ")}
            </button>
          ))}
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="studio-card p-12 text-center">
          <p className="text-sm font-semibold text-[#141619]">No matching reference routines</p>
          <p className="text-xs text-[#5A5E66] mt-1 mb-4">
            Upload an instructor routine in Practice Studio or clear your search filter.
          </p>
          <button type="button" onClick={onNewReference} className="studio-btn-secondary px-4 py-2 text-xs">
            Upload Reference
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-5">
          {filtered.map((ref) => {
            const wave = hasDemoExtras(ref) ? ref.waveform : DEFAULT_WAVE;
            const focusJoints = hasDemoExtras(ref) ? ref.focus_joints : ["Elbows", "Knees", "Torso"];
            const thumbUrl = hasDemoExtras(ref) ? ref.thumbnail_url : null;
            return (
              <article
                key={ref.profile_id}
                className="studio-card studio-card-interactive overflow-hidden flex flex-col"
              >
                {/* 16:9 Editorial Studio Thumbnail */}
                <div className="aspect-[16/9] bg-[#0E1013] p-4 flex flex-col justify-between relative overflow-hidden">
                  {thumbUrl && (
                    <img
                      src={thumbUrl}
                      alt={ref.dancer_name}
                      className="absolute inset-0 w-full h-full object-cover object-center opacity-75"
                    />
                  )}
                  <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-[#0E1013]/90 via-[#0E1013]/25 to-[#0E1013]/65" />

                  <div className="relative z-10 flex items-center justify-between gap-2">
                    <span className="inline-flex items-center px-2 py-0.5 rounded-full bg-[#0E1013]/85 border border-white/15 text-[#86EFAC] text-[10px] font-mono uppercase tracking-wider">
                      {ref.genre.replaceAll("_", " ")}
                    </span>
                    <span className="font-mono text-[11px] tabular-nums text-white bg-[#0E1013]/85 border border-white/15 px-2 py-0.5 rounded">
                      {ref.tempo_bpm ? `${Math.round(ref.tempo_bpm)} BPM` : `${ref.duration_sec.toFixed(1)}s`}
                    </span>
                  </div>

                  {/* Subtle beat / motion-energy strip when no photo */}
                  {!thumbUrl && (
                    <div className="relative z-10 flex items-end gap-[3px] h-16 my-auto" aria-hidden="true">
                      {wave.map((v, i) => (
                        <span
                          key={i}
                          className="flex-1 rounded-t-[2px]"
                          style={{
                            height: `${Math.max(12, v)}%`,
                            backgroundColor: v > 80 ? "#B85038" : "rgba(45,155,152,0.75)",
                          }}
                        />
                      ))}
                    </div>
                  )}

                  <div className="relative z-10 flex items-center justify-between text-[10px] font-mono text-[#E5E7EB]">
                    <span>{ref.segments_count} beat phrases</span>
                    <span className="tabular-nums">{ref.duration_sec.toFixed(1)}s</span>
                  </div>
                </div>

                <div className="p-5 flex flex-col justify-between flex-1 gap-4">
                  <div className="space-y-2.5">
                    <h2 className="text-base font-semibold tracking-[-0.015em] text-[#141619] line-clamp-1">
                      {ref.dancer_name}
                    </h2>
                    <div className="flex flex-wrap gap-1.5">
                      {focusJoints.map((j) => (
                        <span
                          key={j}
                          className="px-2 py-0.5 rounded bg-[#F1F0EB] text-[#5A5E66] text-[11px] font-medium"
                        >
                          {j}
                        </span>
                      ))}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => onPracticeReference(ref.profile_id)}
                    className="studio-btn-primary w-full py-2 text-xs inline-flex items-center justify-center gap-1.5"
                  >
                    <Play className="w-3.5 h-3.5 fill-current" />
                    Practice Routine
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
