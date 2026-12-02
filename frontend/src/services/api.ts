import type {
  ChartInterval,
  HistoricalEvent,
  SignalItem,
  TimeSeriesResponse,
  ValidationMetricsResponse,
  WatchlistResponse,
} from "../types";

export function resolveApiBase(): string {
  const fallback = "http://localhost:8000";
  const envBase = (import.meta.env.VITE_API_BASE as string | undefined)?.trim();
  const params = new URLSearchParams(window.location.search);
  const raw = params.get("api") || envBase;
  if (!raw) return fallback;
  if (raw === "/") return "";
  try {
    const parsed = new URL(raw, window.location.href);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return parsed.href.replace(/\/$/, "");
    }
  } catch {
    return fallback;
  }
  return fallback;
}

export const API_BASE = resolveApiBase();
export const WS_URL =
  (API_BASE || window.location.origin).replace(/^http/, "ws") + "/ws/live";

export async function fetchSignals(): Promise<SignalItem[]> {
  const res = await fetch(`${API_BASE}/api/signals`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchHistory(): Promise<HistoricalEvent[]> {
  const res = await fetch(`${API_BASE}/api/history`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchValidationMetrics(): Promise<ValidationMetricsResponse> {
  const res = await fetch(`${API_BASE}/api/metrics/validation`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchTimeSeries(
  symbol: string,
  limit = 120,
  interval: ChartInterval = "15m"
): Promise<TimeSeriesResponse> {
  const res = await fetch(
    `${API_BASE}/api/timeseries/${encodeURIComponent(symbol)}?limit=${limit}&interval=${encodeURIComponent(interval)}`
  );
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchWatchlist(): Promise<WatchlistResponse> {
  const res = await fetch(`${API_BASE}/api/watchlist`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function addWatchlistSymbol(
  symbol: string
): Promise<{ added: boolean; symbol: string; symbols: string[] }> {
  const res = await fetch(`${API_BASE}/api/watchlist`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ symbol }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function removeWatchlistSymbol(
  symbol: string
): Promise<{ removed: string; symbols: string[] }> {
  const res = await fetch(
    `${API_BASE}/api/watchlist/${encodeURIComponent(symbol)}`,
    { method: "DELETE" }
  );
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function updateAlertThreshold(
  scoreThreshold: number
): Promise<{ alert_threshold: number }> {
  const res = await fetch(`${API_BASE}/api/settings/alerts`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ score_threshold: scoreThreshold }),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}
