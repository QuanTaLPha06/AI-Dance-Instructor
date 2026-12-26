import http from "k6/http";
import { check, sleep } from "k6";

/**
 * AiDance 1,000 Concurrent Virtual User Load Test
 *
 * Traffic mix (matching Directive Section 5 / Wave 7):
 * - 70% browsing references, jobs, and metadata
 * - 20% job status / SSE polling
 * - 10% presigned upload negotiation (zero bytes through API tier)
 *
 * Usage:
 *   BASE_URL=https://staging.aidance.example.com k6 run loadtests/k6_1000vu.js
 */
export const options = {
  stages: [
    { duration: "1m", target: 200 },
    { duration: "2m", target: 1000 },
    { duration: "3m", target: 1000 },
    { duration: "1m", target: 0 },
  ],
  thresholds: {
    http_req_duration: ["p(95)<150", "p(99)<400"],
    http_req_failed: ["rate<0.005"],
  },
};

const BASE_URL = __ENV.BASE_URL || "http://localhost:8000";
const AUTH_TOKEN = __ENV.AUTH_TOKEN || "";

export default function () {
  const headers = AUTH_TOKEN
    ? { Authorization: `Bearer ${AUTH_TOKEN}`, "Content-Type": "application/json" }
    : { "Content-Type": "application/json" };

  const roll = Math.random();

  if (roll < 0.7) {
    // 70% browsing
    const rHealth = http.get(`${BASE_URL}/health`);
    check(rHealth, { "health 200": (r) => r.status === 200 });

    const rGenres = http.get(`${BASE_URL}/api/v1/genres`);
    check(rGenres, { "genres 200": (r) => r.status === 200 });

    if (AUTH_TOKEN) {
      const rRefs = http.get(`${BASE_URL}/api/v1/secure/references`, { headers });
      check(rRefs, { "refs 200": (r) => r.status === 200 });
    }
  } else if (roll < 0.9) {
    // 20% job status polling
    if (AUTH_TOKEN) {
      const rJobs = http.get(`${BASE_URL}/api/v1/secure/jobs`, { headers });
      check(rJobs, { "jobs 200": (r) => r.status === 200 });
    } else {
      const rHealth = http.get(`${BASE_URL}/health`);
      check(rHealth, { "health ok": (r) => r.status === 200 });
    }
  } else {
    // 10% presigned upload negotiation
    if (AUTH_TOKEN) {
      const payload = JSON.stringify({
        category: "student_videos",
        filename: `load_${__VU}_${__ITER}.mp4`,
        content_type: "video/mp4",
      });
      const rPre = http.post(`${BASE_URL}/api/v1/secure/uploads/presign`, payload, { headers });
      check(rPre, { "presign 200 or 429": (r) => r.status === 200 || r.status === 429 });
    }
  }

  sleep(0.5 + Math.random());
}
