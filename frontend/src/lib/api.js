import axios from "axios";

const RAW_BASE = (process.env.REACT_APP_BACKEND_URL || "").trim().replace(/\/+$/, "");
export const backendConfigured = Boolean(RAW_BASE);
export const apiBase = backendConfigured ? `${RAW_BASE}/api` : "/api";
export const api = axios.create({ baseURL: apiBase, timeout: 60000 });

const SID_KEY = "bharat_estate_sid";
export function sessionId() {
  let s = localStorage.getItem(SID_KEY);
  if (!s) {
    s =
      "sid_" +
      Math.random().toString(36).slice(2, 10) +
      Date.now().toString(36);
    localStorage.setItem(SID_KEY, s);
  }
  return s;
}

export function inr(v, opts = {}) {
  if (v == null || isNaN(v)) return "--";
  if (v >= 1e7) return `Rs ${Number(v / 1e7).toFixed(opts.dp ?? 2)} Cr`;
  if (v >= 1e5) return `Rs ${Number(v / 1e5).toFixed(opts.dp ?? 2)} L`;
  return `Rs ${Math.round(v).toLocaleString("en-IN")}`;
}

export function inrCompact(v) {
  if (v == null || isNaN(v)) return "--";
  if (v >= 1e7) return `${(v / 1e7).toFixed(2)} Cr`;
  if (v >= 1e5) return `${(v / 1e5).toFixed(2)} L`;
  return Math.round(v).toLocaleString("en-IN");
}

function isTimeoutError(error) {
  return (
    error?.code === "ECONNABORTED" ||
    error?.code === "ETIMEDOUT" ||
    /timeout/i.test(error?.message || "")
  );
}

function isRetryableWarmupError(error) {
  if (isTimeoutError(error)) return true;
  if (!error?.response) return true;
  const st = error.response.status;
  return st === 502 || st === 503 || st === 504;
}

export async function waitForBackend({
  onProgress,
  isAlive = () => true,
  maxWaitMs = 240000,
} = {}) {
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const startedAt = Date.now();
  let attempt = 0;

  while (isAlive()) {
    attempt += 1;
    try {
      const { data } = await api.get("/status", { timeout: 35000 });
      if (!isAlive()) return null;

      if (data?.error && !data?.trained && !data?.training) {
        const err = new Error(`Backend ML pipeline error: ${data.error}`);
        err.isBackendWarmupError = true;
        throw err;
      }

      onProgress?.({
        status: data,
        waking: false,
        elapsedMs: Date.now() - startedAt,
        attempt,
      });

      if (data?.trained) {
        return data;
      }
    } catch (err) {
      if (!isAlive()) return null;
      if (!backendConfigured && process.env.NODE_ENV === "production") {
        throw err;
      }
      if (err?.isBackendWarmupError) {
        throw err;
      }
      const elapsedMs = Date.now() - startedAt;
      if (!isRetryableWarmupError(err) || elapsedMs >= maxWaitMs) {
        throw err;
      }
      onProgress?.({
        status: null,
        waking: true,
        elapsedMs,
        attempt,
      });
    }

    if (Date.now() - startedAt >= maxWaitMs) {
      const err = new Error("Backend warmup timed out");
      err.code = "ECONNABORTED";
      throw err;
    }
    await sleep(3000);
  }
  return null;
}

export function warmupLabel({ status, waking, elapsedMs } = {}, readyLabel = "Loading analytics") {
  if (status?.trained) return readyLabel;
  if (status?.current_model) {
    if (status.models_total > 0 && status.models_done > 0) {
      return `Training ${status.current_model} (${status.models_done}/${status.models_total})`;
    }
    return status.current_model;
  }
  const secs = Math.floor((elapsedMs || 0) / 1000);
  if (waking || secs >= 12) {
    return `Waking up Render backend & warming ML pipeline (${secs}s)`;
  }
  return "Warming ML pipeline on first boot";
}

export function formatApiError(error) {
  if (error?.isBackendWarmupError) {
    return error.message;
  }
  if (!backendConfigured && process.env.NODE_ENV === "production") {
    return "Frontend deployment is missing REACT_APP_BACKEND_URL. Point it to your Render backend service and rebuild.";
  }
  if (isTimeoutError(error)) {
    return "The backend took too long to respond. On first boot, Render may need 1-2 minutes to wake up and warm the ML pipeline. Please click Retry.";
  }
  if (error?.response?.status) {
    const detail = error.response.data?.detail;
    return detail
      ? `Backend request failed (${error.response.status}): ${detail}`
      : `Backend request failed with status ${error.response.status}. Check the Render backend logs for the failing endpoint.`;
  }
  return "Could not reach the backend service. Verify the backend URL, CORS, and whether the Render API service is healthy.";
}
