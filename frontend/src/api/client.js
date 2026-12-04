/**
 * API and static benchmark data client for NeuroRoute.
 * Uses VITE_API_BASE (defaulting to http://127.0.0.1:8000) and supports
 * AbortSignal for user-triggered client cancellation.
 */

export const API_BASE = (
  import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

/** Custom error carrying HTTP status or network connectivity classification. */
export class ApiError extends Error {
  constructor(message, { status = null, isNetworkError = false, detail = null } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.isNetworkError = isNetworkError;
    this.detail = detail;
  }
}

async function requestJson(url, options = {}) {
  let response;
  try {
    response = await fetch(url, {
      ...options,
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
    });
  } catch (err) {
    if (err && err.name === "AbortError") {
      throw err;
    }
    throw new ApiError(
      `Cannot reach NeuroRoute backend at ${API_BASE}. Check if the server is running.`,
      { isNetworkError: true }
    );
  }

  if (!response.ok) {
    let detail = null;
    try {
      const errBody = await response.json();
      detail = errBody?.detail || JSON.stringify(errBody);
    } catch {
      detail = response.statusText || "Request failed";
    }
    throw new ApiError(`HTTP ${response.status}: ${detail}`, {
      status: response.status,
      detail,
    });
  }

  return response.json();
}

/** GET /health -> { status: "ok" } */
export function fetchHealth(signal) {
  return requestJson(`${API_BASE}/health`, { method: "GET", signal });
}

/** GET /pipelines -> list of pipeline names */
export function fetchPipelines(signal) {
  return requestJson(`${API_BASE}/pipelines`, { method: "GET", signal });
}

/** POST /query -> QueryResponse */
export function postQuery({ text, pipeline }, signal) {
  return requestJson(`${API_BASE}/query`, {
    method: "POST",
    body: JSON.stringify({ text, pipeline }),
    signal,
  });
}

/** GET /traces?pipeline_name=...&limit=... -> TraceSummary[] */
export function fetchTraces({ pipelineName = "", limit = 100 } = {}, signal) {
  const params = new URLSearchParams();
  if (pipelineName) {
    params.set("pipeline_name", pipelineName);
  }
  if (limit != null) {
    params.set("limit", String(limit));
  }
  const qs = params.toString();
  const suffix = qs ? `?${qs}` : "";
  return requestJson(`${API_BASE}/traces${suffix}`, {
    method: "GET",
    signal,
  });
}

/** GET /traces/{query_id}?pipeline_name=... -> full Trace */
export function fetchTrace(queryId, pipelineName, signal) {
  const params = new URLSearchParams();
  if (pipelineName) {
    params.set("pipeline_name", pipelineName);
  }
  const qs = params.toString();
  const suffix = qs ? `?${qs}` : "";
  return requestJson(`${API_BASE}/traces/${encodeURIComponent(queryId)}${suffix}`, {
    method: "GET",
    signal,
  });
}

/** Load exported frontend/public/data/index.json */
export async function fetchDashboardIndex(signal) {
  const res = await fetch("/data/index.json", { signal });
  if (!res.ok) {
    throw new Error(`Unable to load /data/index.json (HTTP ${res.status})`);
  }
  return res.json();
}

/** Load a specific exported run JSON from frontend/public/data/ */
export async function fetchDashboardRun(fileName, signal) {
  const cleanName = String(fileName).replace(/^\/+/, "");
  const res = await fetch(`/data/${cleanName}`, { signal });
  if (!res.ok) {
    throw new Error(`Unable to load /data/${cleanName} (HTTP ${res.status})`);
  }
  return res.json();
}
