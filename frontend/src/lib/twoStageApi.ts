import type {
  AudioMode,
  ComparisonJobStatusResponse,
  ReferenceJobStatusResponse,
  RenderProfile,
} from "../types/twoStage";

export const DEFAULT_API_BASE =
  (typeof process !== "undefined" && process.env.NEXT_PUBLIC_API_URL) || "http://localhost:8000";

export interface UploadProgressInfo {
  loaded: number;
  total: number;
  percent: number;
}

/**
 * Uploads FormData via XMLHttpRequest to provide real byte-level upload progress
 * and cooperative AbortSignal cancellation.
 */
export function uploadWithProgress<T>(
  url: string,
  formData: FormData,
  onProgress?: (info: UploadProgressInfo) => void,
  signal?: AbortSignal
): Promise<T> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);

    if (signal) {
      if (signal.aborted) {
        reject(new DOMException("Upload cancelled by user.", "AbortError"));
        return;
      }
      signal.addEventListener("abort", () => xhr.abort(), { once: true });
    }

    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && onProgress) {
        const percent = Math.round((ev.loaded / ev.total) * 100);
        onProgress({ loaded: ev.loaded, total: ev.total, percent });
      }
    };

    xhr.onabort = () => {
      reject(new DOMException("Upload cancelled by user.", "AbortError"));
    };

    xhr.onerror = () => {
      reject(new Error("Network error while uploading video to backend."));
    };

    xhr.onload = () => {
      let body: { detail?: string } | null = null;
      try {
        body = JSON.parse(xhr.responseText) as { detail?: string };
      } catch {
        // non-json response
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(body as T);
      } else {
        const detail = body?.detail || `Server error (${xhr.status})`;
        reject(new Error(detail));
      }
    };

    xhr.send(formData);
  });
}

export async function startReferenceIngestion(
  params: {
    video: File | Blob;
    dancerName: string;
    genre: string;
    notes?: string;
  },
  onProgress?: (info: UploadProgressInfo) => void,
  signal?: AbortSignal,
  apiBase: string = DEFAULT_API_BASE
): Promise<{ job_id: string; status: string; stage: string }> {
  const fd = new FormData();
  fd.append("video", params.video, "instructor_video.mp4");
  fd.append("dancer_name", params.dancerName);
  fd.append("genre", params.genre);
  fd.append("notes", params.notes || "");
  return uploadWithProgress(`${apiBase}/api/v1/two-stage/reference/ingest`, fd, onProgress, signal);
}

export async function pollReferenceJob(
  jobId: string,
  apiBase: string = DEFAULT_API_BASE
): Promise<ReferenceJobStatusResponse> {
  const res = await fetch(`${apiBase}/api/v1/two-stage/reference/jobs/${encodeURIComponent(jobId)}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err?.detail || `Failed polling reference job (${res.status})`);
  }
  return res.json();
}

export async function startStudentComparison(
  params: {
    profileId: string;
    video: File | Blob;
    renderProfile: RenderProfile;
    audioMode: AudioMode;
  },
  onProgress?: (info: UploadProgressInfo) => void,
  signal?: AbortSignal,
  apiBase: string = DEFAULT_API_BASE
): Promise<{ job_id: string; status: string; stage: string }> {
  const fd = new FormData();
  fd.append("profile_id", params.profileId);
  fd.append("video", params.video, "student_video.mp4");
  fd.append("render_profile", params.renderProfile);
  fd.append("audio_mode", params.audioMode);
  return uploadWithProgress(`${apiBase}/api/v1/two-stage/compare`, fd, onProgress, signal);
}

export async function pollComparisonJob(
  jobId: string,
  apiBase: string = DEFAULT_API_BASE
): Promise<ComparisonJobStatusResponse> {
  const res = await fetch(`${apiBase}/api/v1/two-stage/jobs/${encodeURIComponent(jobId)}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err?.detail || `Failed polling comparison job (${res.status})`);
  }
  return res.json();
}

export async function cancelComparisonJob(
  jobId: string,
  apiBase: string = DEFAULT_API_BASE
): Promise<{ job_id: string; status: string }> {
  const res = await fetch(`${apiBase}/api/v1/two-stage/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: "POST",
  });
  if (!res.ok) {
    throw new Error(`Failed to cancel job (${res.status})`);
  }
  return res.json();
}

export async function retryComparisonJob(
  jobId: string,
  apiBase: string = DEFAULT_API_BASE
): Promise<{ job_id: string; status: string }> {
  const res = await fetch(`${apiBase}/api/v1/two-stage/jobs/${encodeURIComponent(jobId)}/retry`, {
    method: "POST",
  });
  if (!res.ok) {
    throw new Error(`Failed to retry job (${res.status})`);
  }
  return res.json();
}

export function resolveVideoUrl(relativeOrAbsolute: string, apiBase: string = DEFAULT_API_BASE): string {
  if (relativeOrAbsolute.startsWith("http://") || relativeOrAbsolute.startsWith("https://")) {
    return relativeOrAbsolute;
  }
  return `${apiBase}${relativeOrAbsolute}`;
}
