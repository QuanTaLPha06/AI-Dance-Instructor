"use client";

import React, { useMemo, useState } from "react";
import { Play, Search } from "lucide-react";
import type { ReferenceSummaryItem } from "../../types/twoStage";

interface ReferenceLibraryViewProps {
  references: ReferenceSummaryItem[];
  onPracticeReference: (profileId: string) => void;
  onNewReference: () => void;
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
    <div className="space-y-6">
      <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 pb-6 border-b border-[#E5E4DF]">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-[#5A5E66] mb-1">
            Instructor Choreography
          </p>
          <h1 className="text-2xl font-semibold tracking-tight text-[#141619]">Reference Library</h1>
        </div>
        <button type="button" onClick={onNewReference} className="studio-btn-primary px-4 py-2 text-sm">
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
            placeholder="Search by instructor, genre, or ID..."
            className="w-full rounded-lg border border-[#E5E4DF] bg-white pl-9 pr-3 py-2 text-sm text-[#141619] placeholder:text-[#686D76] focus:border-[#B85038] focus:outline-none"
          />
        </div>
        <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
          {genres.map((g) => (
            <button
              key={g}
              type="button"
              onClick={() => setGenreFilter(g)}
              className={`px-3 py-1.5 rounded-full text-xs font-medium capitalize whitespace-nowrap border transition-colors ${
                genreFilter === g
                  ? "bg-[#141619] text-white border-[#141619]"
                  : "bg-white text-[#5A5E66] border-[#E5E4DF] hover:border-[#D0CEC7]"
              }`}
            >
              {g}
            </button>
          ))}
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="studio-card p-10 text-center">
          <p className="text-sm font-medium text-[#141619]">No matching reference routines</p>
          <p className="text-xs text-[#5A5E66] mt-1">
            Upload an instructor video in Practice Studio or adjust your search filter.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
          {filtered.map((ref) => (
            <article key={ref.profile_id} className="studio-card p-5 flex flex-col justify-between gap-4">
              <div>
                <div className="flex items-center justify-between gap-2 mb-2">
                  <span className="inline-flex items-center px-2 py-0.5 rounded-full bg-[#E6F1F0] text-[#2D6A68] text-[11px] font-medium capitalize">
                    {ref.genre}
                  </span>
                  <span className="font-mono text-xs tabular-nums text-[#5A5E66]">
                    {ref.duration_sec.toFixed(1)}s
                  </span>
                </div>
                <h2 className="text-base font-semibold text-[#141619] truncate">{ref.dancer_name}</h2>
                <p className="font-mono text-[11px] text-[#5A5E66] mt-1">{ref.profile_id}</p>
                <dl className="grid grid-cols-2 gap-2 mt-4 pt-3 border-t border-[#E5E4DF] text-xs">
                  <div>
                    <dt className="text-[#5A5E66]">Segments</dt>
                    <dd className="font-mono tabular-nums font-medium text-[#141619]">
                      {ref.segments_count}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[#5A5E66]">Tempo</dt>
                    <dd className="font-mono tabular-nums font-medium text-[#141619]">
                      {ref.tempo_bpm ? `${Math.round(ref.tempo_bpm)} BPM` : "—"}
                    </dd>
                  </div>
                </dl>
              </div>
              <button
                type="button"
                onClick={() => onPracticeReference(ref.profile_id)}
                className="studio-btn-primary w-full py-2 text-xs inline-flex items-center justify-center gap-1.5"
              >
                <Play className="w-3.5 h-3.5" />
                Practice Routine
              </button>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
