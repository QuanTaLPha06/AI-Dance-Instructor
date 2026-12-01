import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  cancelComparisonJob,
  pollComparisonJob,
  pollReferenceJob,
  resolveVideoUrl,
  retryComparisonJob,
} from "../src/lib/twoStageApi.ts";
import { FIVE_LEVEL_SEVERITY_PALETTE } from "../src/types/twoStage.ts";

describe("Two-Stage Frontend API Client & Contracts", () => {
  it("exposes all 5 severity levels in canonical order", () => {
    assert.equal(FIVE_LEVEL_SEVERITY_PALETTE.length, 5);
    assert.deepEqual(
      FIVE_LEVEL_SEVERITY_PALETTE.map((x) => x.label),
      ["EXCELLENT", "MINOR", "MODERATE", "SEVERE", "CRITICAL"]
    );
  });

  it("resolves relative and absolute video URLs accurately", () => {
    assert.equal(
      resolveVideoUrl("/api/v1/two-stage/jobs/cmp1/video", "http://localhost:8000"),
      "http://localhost:8000/api/v1/two-stage/jobs/cmp1/video"
    );
    assert.equal(
      resolveVideoUrl("https://cdn.example.com/out.mp4", "http://localhost:8000"),
      "https://cdn.example.com/out.mp4"
    );
  });

  it("polls real reference job state without fabricating progress", async () => {
    const origFetch = globalThis.fetch;
    globalThis.fetch = (async () =>
      new Response(
        JSON.stringify({
          job_id: "refjob_1",
          status: "processing",
          stage: "pose_extraction",
          completed_stages: ["uploading", "preprocessing", "audio_beat_analysis", "pose_extraction"],
          error: null,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      )) as typeof fetch;

    try {
      const res = await pollReferenceJob("refjob_1", "http://localhost:8000");
      assert.equal(res.status, "processing");
      assert.equal(res.stage, "pose_extraction");
      assert.equal(res.completed_stages.includes("audio_beat_analysis"), true);
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it("surfaces real backend errors instead of falling back to demo results", async () => {
    const origFetch = globalThis.fetch;
    globalThis.fetch = (async () =>
      new Response(JSON.stringify({ detail: "Reference profile not found." }), {
        status: 404,
        headers: { "Content-Type": "application/json" },
      })) as typeof fetch;

    try {
      await assert.rejects(
        () => pollComparisonJob("cmp_missing", "http://localhost:8000"),
        /Reference profile not found/
      );
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it("supports job cancellation and retry calls", async () => {
    const origFetch = globalThis.fetch;
    const calls: string[] = [];
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      calls.push(`${init?.method || "GET"} ${String(input)}`);
      return new Response(JSON.stringify({ job_id: "cmp_1", status: "ok" }), { status: 200 });
    }) as typeof fetch;

    try {
      await cancelComparisonJob("cmp_1", "http://localhost:8000");
      await retryComparisonJob("cmp_1", "http://localhost:8000");
      assert.equal(calls[0], "POST http://localhost:8000/api/v1/two-stage/jobs/cmp_1/cancel");
      assert.equal(calls[1], "POST http://localhost:8000/api/v1/two-stage/jobs/cmp_1/retry");
    } finally {
      globalThis.fetch = origFetch;
    }
  });
});
