import type {
  AudioMode,
  AuthSessionResponse,
  AuthUser,
  ComparisonMediaPayload,
  ReferenceSummaryItem,
  RenderMode,
  RenderProfile,
  RoutineHistoryResponse,
  SecureJobSummary,
} from "../types/twoStage";

// Empty string = same-origin first-party proxy via Next.js rewrites (/api/v1/:path*) on Vercel.
// Falls back to localhost:8000 only in local development when unset.
export const DEFAULT_API_BASE =
  typeof process !== "undefined" && process.env.NEXT_PUBLIC_API_URL !== undefined
    ? process.env.NEXT_PUBLIC_API_URL.replace(/\/+$/, "")
    : typeof process !== "undefined" && process.env.NODE_ENV === "production"
    ? ""
    : "http://localhost:8000";

const TOKEN_STORAGE_KEY = "aidance_access_token";

let inMemoryToken: string | null = null;
let inflightRefresh: Promise<string | null> | null = null;

export function getAccessToken(): string | null {
  if (inMemoryToken) return inMemoryToken;
  if (typeof window !== "undefined") {
    try {
      inMemoryToken = window.sessionStorage.getItem(TOKEN_STORAGE_KEY);
    } catch {
      inMemoryToken = null;
    }
  }
  return inMemoryToken;
}

export function setAccessToken(token: string | null): void {
  inMemoryToken = token;
  if (typeof window !== "undefined") {
    try {
      if (token) {
        window.sessionStorage.setItem(TOKEN_STORAGE_KEY, token);
      } else {
        window.sessionStorage.removeItem(TOKEN_STORAGE_KEY);
      }
    } catch {
      // ignore storage errors
    }
  }
}

export function resolveApiUrl(pathOrUrl: string, apiBase: string = DEFAULT_API_BASE): string {
  if (!pathOrUrl) return "";
  if (pathOrUrl.startsWith("http://") || pathOrUrl.startsWith("https://")) {
    return pathOrUrl;
  }
  return `${apiBase}${pathOrUrl}`;
}

export function guessVideoExtensionAndMime(file: File | Blob): { ext: string; mime: string } {
  const mime = (file.type || "").toLowerCase();
  if (mime.includes("webm")) return { ext: ".webm", mime: "video/webm" };
  if (mime.includes("quicktime")) return { ext: ".mov", mime: "video/quicktime" };
  if (mime.includes("matroska")) return { ext: ".mkv", mime: "video/x-matroska" };
  if (mime.includes("avi")) return { ext: ".avi", mime: "video/x-msvideo" };

  const name = file instanceof File ? file.name.toLowerCase() : "";
  if (name.endsWith(".webm")) return { ext: ".webm", mime: "video/webm" };
  if (name.endsWith(".mov")) return { ext: ".mov", mime: "video/quicktime" };
  if (name.endsWith(".mkv")) return { ext: ".mkv", mime: "video/x-matroska" };
  if (name.endsWith(".avi")) return { ext: ".avi", mime: "video/x-msvideo" };
  return { ext: ".mp4", mime: "video/mp4" };
}

async function tryRefreshToken(apiBase: string = DEFAULT_API_BASE): Promise<string | null> {
  if (inflightRefresh) return inflightRefresh;
  inflightRefresh = (async () => {
    try {
      const res = await fetch(`${apiBase}/api/v1/auth/refresh`, {
        method: "POST",
        credentials: "include",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      if (!res.ok) {
        setAccessToken(null);
        return null;
      }
      const data = (await res.json()) as AuthSessionResponse;
      setAccessToken(data.access_token);
      return data.access_token;
    } catch {
      return null;
    } finally {
      inflightRefresh = null;
    }
  })();
  return inflightRefresh;
}

export async function apiFetch<T>(
  path: string,
  init: RequestInit = {},
  apiBase: string = DEFAULT_API_BASE
): Promise<T> {
  const token = getAccessToken();
  const headers = new Headers(init.headers || {});
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  const url = resolveApiUrl(path, apiBase);
  let res = await fetch(url, { ...init, headers, credentials: "include" });

  if (res.status === 401 && !path.startsWith("/api/v1/auth/")) {
    const newToken = await tryRefreshToken(apiBase);
    if (newToken) {
      headers.set("Authorization", `Bearer ${newToken}`);
      res = await fetch(url, { ...init, headers, credentials: "include" });
    }
  }

  if (!res.ok) {
    const errBody = await res.json().catch(() => ({}));
    throw new Error(errBody?.detail || `Request failed (${res.status})`);
  }
  return (await res.json()) as T;
}

// ── Auth Endpoints ──────────────────────────────────────────────────────────

export async function registerUser(
  email: string,
  password: string,
  fullName: string
): Promise<AuthSessionResponse> {
  const data = await apiFetch<AuthSessionResponse>("/api/v1/auth/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password, full_name: fullName }),
  });
  setAccessToken(data.access_token);
  return data;
}

export async function loginUser(email: string, password: string): Promise<AuthSessionResponse> {
  const data = await apiFetch<AuthSessionResponse>("/api/v1/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  setAccessToken(data.access_token);
  return data;
}

export interface AuthConfig {
  google_enabled: boolean;
  google_client_id: string | null;
}

export async function fetchAuthConfig(): Promise<AuthConfig> {
  try {
    return await apiFetch<AuthConfig>("/api/v1/auth/config");
  } catch {
    return { google_enabled: false, google_client_id: null };
  }
}

export async function googleLoginUser(credential: string): Promise<AuthSessionResponse> {
  const data = await apiFetch<AuthSessionResponse>("/api/v1/auth/google", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ credential }),
  });
  setAccessToken(data.access_token);
  return data;
}

export async function logoutUser(): Promise<void> {
  await apiFetch("/api/v1/auth/logout", { method: "POST" }).catch(() => undefined);
  setAccessToken(null);
}

export async function fetchCurrentUser(): Promise<AuthUser | null> {
  const token = getAccessToken();
  if (!token) {
    const refreshed = await tryRefreshToken();
    if (!refreshed) return null;
  }
  try {
    return await apiFetch<AuthUser>("/api/v1/auth/me");
  } catch {
    setAccessToken(null);
    return null;
  }
}

// ── Direct Presigned Upload (S3 / R2 / Local HMAC) ──────────────────────────

export interface PresignResponse {
  backend?: string;
  method?: string;
  upload_url?: string;
  object_key?: string;
  content_type?: string;
  expires_in?: number;
  headers?: Record<string, string>;
  duplicate?: boolean;
  existing_job_id?: string;
}

export function putBinaryWithProgress(
  url: string,
  file: File | Blob,
  contentType: string,
  onProgress?: (percent: number) => void,
  signal?: AbortSignal,
  extraHeaders?: Record<string, string>
): Promise<void> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", resolveApiUrl(url));
    const headersToSend: Record<string, string> = {
      "Content-Type": contentType,
      ...(extraHeaders || {}),
    };
    for (const [key, value] of Object.entries(headersToSend)) {
      xhr.setRequestHeader(key, value);
    }
    if (signal) {
      if (signal.aborted) {
        reject(new DOMException("Upload cancelled.", "AbortError"));
        return;
      }
      signal.addEventListener("abort", () => xhr.abort(), { once: true });
    }
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && onProgress) {
        onProgress(Math.round((ev.loaded / ev.total) * 100));
      }
    };
    xhr.onabort = () => reject(new DOMException("Upload cancelled.", "AbortError"));
    xhr.onerror = () => reject(new Error("Network error during direct upload."));
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve();
      else reject(new Error(`Direct upload failed (${xhr.status}).`));
    };
    xhr.send(file);
  });
}

export async function uploadVideoDirect(
  category: "reference_videos" | "student_videos",
  file: File | Blob,
  onProgress?: (percent: number) => void,
  signal?: AbortSignal
): Promise<string> {
  const { ext, mime } = guessVideoExtensionAndMime(file);
  const filename = file instanceof File && file.name ? file.name : `recording${ext}`;
  const pre = await apiFetch<PresignResponse>("/api/v1/secure/uploads/presign", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ category, filename, content_type: mime }),
  });
  if (!pre.upload_url || !pre.object_key) {
    throw new Error("Server did not return a presigned upload URL.");
  }
  await putBinaryWithProgress(pre.upload_url, file, mime, onProgress, signal, pre.headers);
  return pre.object_key;
}

// ── Secure Pipeline Endpoints ───────────────────────────────────────────────

export async function listReferences(): Promise<ReferenceSummaryItem[]> {
  const res = await apiFetch<{ items: ReferenceSummaryItem[] }>("/api/v1/secure/references");
  return res.items || [];
}

export async function createReferenceJob(params: {
  videoObjectKey: string;
  dancerName: string;
  genre: string;
  notes?: string;
}): Promise<SecureJobSummary> {
  return apiFetch<SecureJobSummary>("/api/v1/secure/references", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      video_object_key: params.videoObjectKey,
      dancer_name: params.dancerName,
      genre: params.genre,
      notes: params.notes || "",
    }),
  });
}

export async function createComparisonJob(params: {
  profileId: string;
  studentVideoObjectKey: string;
  songName?: string;
  songStartS?: number | null;
  songEndS?: number | null;
  renderVideo?: boolean;
  renderProfile?: RenderProfile;
  renderMode?: RenderMode;
  audioMode?: AudioMode;
  idempotencyKey?: string;
}): Promise<SecureJobSummary> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (params.idempotencyKey) headers["Idempotency-Key"] = params.idempotencyKey;
  return apiFetch<SecureJobSummary>("/api/v1/secure/comparisons", {
    method: "POST",
    headers,
    body: JSON.stringify({
      profile_id: params.profileId,
      student_video_object_key: params.studentVideoObjectKey,
      song_name: params.songName || undefined,
      song_start_s: params.songStartS ?? undefined,
      song_end_s: params.songEndS ?? undefined,
      render_video: params.renderVideo ?? true,
      render_profile: params.renderProfile || "detailed_analysis",
      render_mode: params.renderMode || "side_by_side",
      audio_mode: params.audioMode || "auto",
    }),
  });
}

export async function getRoutineHistory(routineKey: string): Promise<RoutineHistoryResponse> {
  return apiFetch<RoutineHistoryResponse>(
    `/api/v1/secure/routines/${encodeURIComponent(routineKey)}/history`
  );
}

export async function listJobs(): Promise<SecureJobSummary[]> {
  const res = await apiFetch<{ items: SecureJobSummary[] }>("/api/v1/secure/jobs");
  return res.items || [];
}

export async function getJob(jobId: string): Promise<SecureJobSummary> {
  return apiFetch<SecureJobSummary>(`/api/v1/secure/jobs/${encodeURIComponent(jobId)}`);
}

export async function cancelJob(jobId: string): Promise<{ job_id: string; status: string }> {
  return apiFetch(`/api/v1/secure/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
}

export async function retryJob(jobId: string): Promise<{ job_id: string; status: string }> {
  return apiFetch(`/api/v1/secure/jobs/${encodeURIComponent(jobId)}/retry`, { method: "POST" });
}

export async function getComparisonMedia(jobId: string): Promise<ComparisonMediaPayload> {
  return apiFetch<ComparisonMediaPayload>(
    `/api/v1/secure/comparisons/${encodeURIComponent(jobId)}/media`
  );
}

/**
 * Streams job progress via SSE (`fetch` streaming so Bearer JWT header is included)
 * with automatic exponential-backoff polling fallback.
 */
export function subscribeJobEvents(
  jobId: string,
  onUpdate: (job: SecureJobSummary) => void,
  onError?: (err: Error) => void,
  apiBase: string = DEFAULT_API_BASE
): () => void {
  const controller = new AbortController();
  let stopped = false;

  const fallbackPoll = async () => {
    let delay = 1000;
    while (!stopped && !controller.signal.aborted) {
      try {
        const snap = await getJob(jobId);
        onUpdate(snap);
        if (["completed", "failed", "cancelled"].includes(snap.status)) return;
        delay = 1500;
      } catch (e) {
        if (stopped) return;
        onError?.(e instanceof Error ? e : new Error("Polling error"));
        delay = Math.min(delay * 1.8, 10000);
      }
      await new Promise((r) => setTimeout(r, delay));
    }
  };

  (async () => {
    try {
      const token = getAccessToken();
      const res = await fetch(`${apiBase}/api/v1/secure/jobs/${encodeURIComponent(jobId)}/events`, {
        headers: token ? { Authorization: `Bearer ${token}` } : {},
        credentials: "include",
        signal: controller.signal,
      });
      if (!res.ok || !res.body) {
        await fallbackPoll();
        return;
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (!stopped) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const blocks = buffer.split("\n\n");
        buffer = blocks.pop() || "";
        for (const block of blocks) {
          const dataLine = block.split("\n").find((l) => l.startsWith("data: "));
          if (!dataLine) continue;
          try {
            const parsed = JSON.parse(dataLine.slice(6)) as SecureJobSummary;
            onUpdate(parsed);
            if (["completed", "failed", "cancelled"].includes(parsed.status)) {
              stopped = true;
              return;
            }
          } catch {
            // ignore malformed frame
          }
        }
      }
    } catch {
      if (!stopped && !controller.signal.aborted) {
        await fallbackPoll();
      }
    }
  })();

  return () => {
    stopped = true;
    controller.abort();
  };
}
