import type {
  GridQueryResponse,
  HealthInfo,
  ManualOperationPayload,
  ProcessingStageInfo,
  SessionOverview,
  SessionSummary,
  SystemMetrics,
  WorkbookInspectResponse,
} from "../types";

const RAW_BASE = (import.meta.env.VITE_API_BASE_URL || '').trim().replace(/\/+$/, '');
export const API_BASE = RAW_BASE ? `${RAW_BASE}/api` : '/api';

const METRICS_URL = `${API_BASE}/metrics`;
// Keep the endpoint label compact in History and About, even with a remote backend.
export const METRICS_PATH = METRICS_URL.slice(RAW_BASE.length);

const inflightOverviewMap = new Map<string, Promise<SessionOverview>>();
const inflightGridMap = new Map<string, Promise<GridQueryResponse>>();

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      if (data?.detail) detail = data.detail;
    } catch {
      // ignore non-json
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health(): Promise<HealthInfo> {
    return fetchJson<HealthInfo>(`${API_BASE}/health`);
  },

  metrics(): Promise<SystemMetrics> {
    return fetchJson<SystemMetrics>(METRICS_URL);
  },

  inspectWorkbook(file: File): Promise<WorkbookInspectResponse> {
    const form = new FormData();
    form.append("file", file);
    return fetchJson<WorkbookInspectResponse>(`${API_BASE}/inspect-workbook`, {
      method: "POST",
      body: form,
    });
  },

  uploadFile(
    file: File,
    opts?: { sheets?: string[]; recipeFile?: File | null }
  ): Promise<{ session_id: string; status: string }> {
    const form = new FormData();
    form.append("file", file);
    if (opts?.sheets && opts.sheets.length > 0) {
      form.append("sheets", JSON.stringify(opts.sheets));
    }
    if (opts?.recipeFile) {
      form.append("recipe_file", opts.recipeFile);
    }
    return fetchJson<{ session_id: string; status: string }>(`${API_BASE}/sessions/upload`, {
      method: "POST",
      body: form,
    });
  },

  streamUrl(sessionId: string): string {
    return `${API_BASE}/sessions/${sessionId}/stream`;
  },

  getStatus(sessionId: string): Promise<ProcessingStageInfo> {
    return fetchJson<ProcessingStageInfo>(`${API_BASE}/sessions/${sessionId}/status`);
  },

  listSessions(): Promise<SessionSummary[]> {
    return fetchJson<SessionSummary[]>(`${API_BASE}/sessions`);
  },

  getOverview(sessionId: string, sheet?: string | null): Promise<SessionOverview> {
    const qs = sheet ? `?sheet=${encodeURIComponent(sheet)}` : "";
    const cacheKey = `${sessionId}::${sheet || ""}`;
    const existing = inflightOverviewMap.get(cacheKey);
    if (existing) return existing;
    const req = fetchJson<SessionOverview>(`${API_BASE}/sessions/${sessionId}${qs}`).finally(() => {
      inflightOverviewMap.delete(cacheKey);
    });
    inflightOverviewMap.set(cacheKey, req);
    return req;
  },

  deleteSession(sessionId: string): Promise<{ status: string }> {
    return fetchJson<{ status: string }>(`${API_BASE}/sessions/${sessionId}`, {
      method: "DELETE",
    });
  },

  queryGrid(
    sessionId: string,
    params: {
      page?: number;
      page_size?: number;
      search?: string;
      sort_by?: string | null;
      sort_dir?: "asc" | "desc";
      filter_mode?: "all" | "missing" | "flagged" | "changed" | "imputed";
      filter_col?: string | null;
      sheet?: string | null;
    },
    signal?: AbortSignal
  ): Promise<GridQueryResponse> {
    const sp = new URLSearchParams();
    if (params.page) sp.set("page", String(params.page));
    if (params.page_size) sp.set("page_size", String(params.page_size));
    if (params.search) sp.set("search", params.search);
    if (params.sort_by) sp.set("sort_by", params.sort_by);
    if (params.sort_dir) sp.set("sort_dir", params.sort_dir);
    if (params.filter_mode) sp.set("filter_mode", params.filter_mode);
    if (params.filter_col) sp.set("filter_col", params.filter_col);
    if (params.sheet) sp.set("sheet", params.sheet);
    const url = `${API_BASE}/sessions/${sessionId}/grid?${sp.toString()}`;
    if (!signal) {
      const existing = inflightGridMap.get(url);
      if (existing) return existing;
      const req = fetchJson<GridQueryResponse>(url).finally(() => {
        inflightGridMap.delete(url);
      });
      inflightGridMap.set(url, req);
      return req;
    }
    return fetchJson<GridQueryResponse>(url, { signal });
  },

  askChat(
    sessionId: string,
    question: string,
    sheet?: string | null
  ): Promise<{
    answer: string;
    metric: string;
    stats_result: Record<string, unknown>;
    ai_mode: "ai" | "fallback";
    ai_notice: string;
  }> {
    const qs = sheet ? `?sheet=${encodeURIComponent(sheet)}` : "";
    return fetchJson(`${API_BASE}/sessions/${sessionId}/chat${qs}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
  },

  applyManualOperation(
    sessionId: string,
    payload: ManualOperationPayload,
    sheet?: string | null
  ): Promise<SessionOverview> {
    const qs = sheet ? `?sheet=${encodeURIComponent(sheet)}` : "";
    return fetchJson<SessionOverview>(`${API_BASE}/sessions/${sessionId}/operations${qs}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  undoOperation(sessionId: string, sheet?: string | null): Promise<SessionOverview> {
    const qs = sheet ? `?sheet=${encodeURIComponent(sheet)}` : "";
    return fetchJson<SessionOverview>(`${API_BASE}/sessions/${sessionId}/undo${qs}`, {
      method: "POST",
    });
  },

  redoOperation(sessionId: string, sheet?: string | null): Promise<SessionOverview> {
    const qs = sheet ? `?sheet=${encodeURIComponent(sheet)}` : "";
    return fetchJson<SessionOverview>(`${API_BASE}/sessions/${sessionId}/redo${qs}`, {
      method: "POST",
    });
  },

  dismissFlag(sessionId: string, flagId: string, sheet?: string | null): Promise<SessionOverview> {
    const qs = sheet ? `?sheet=${encodeURIComponent(sheet)}` : "";
    return fetchJson<SessionOverview>(
      `${API_BASE}/sessions/${sessionId}/flags/${encodeURIComponent(flagId)}/dismiss${qs}`,
      { method: "POST" }
    );
  },

  dismissAbbreviation(
    sessionId: string,
    suggestionId: string,
    sheet?: string | null
  ): Promise<SessionOverview> {
    const qs = sheet ? `?sheet=${encodeURIComponent(sheet)}` : "";
    return fetchJson<SessionOverview>(`${API_BASE}/sessions/${sessionId}/abbreviations/dismiss${qs}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ suggestion_id: suggestionId }),
    });
  },

  exportUrl(
    sessionId: string,
    format?: "csv" | "xlsx" | "parquet" | "json",
    sheet?: string | null
  ): string {
    const sp = new URLSearchParams();
    if (format) sp.set("format", format);
    if (sheet) sp.set("sheet", sheet);
    const qs = sp.toString();
    return `${API_BASE}/sessions/${sessionId}/export${qs ? `?${qs}` : ""}`;
  },

  reportUrl(
    sessionId: string,
    format: "md" | "json" = "md",
    sheet?: string | null
  ): string {
    const sp = new URLSearchParams({ format });
    if (sheet) sp.set("sheet", sheet);
    return `${API_BASE}/sessions/${sessionId}/report?${sp.toString()}`;
  },

  recipeUrl(sessionId: string, sheet?: string | null): string {
    const qs = sheet ? `?sheet=${encodeURIComponent(sheet)}` : "";
    return `${API_BASE}/sessions/${sessionId}/recipe${qs}`;
  },

  async getRandomSample(): Promise<File> {
    const { filename, content, encoding } = await fetchJson<{
      filename: string;
      content: string;
      encoding?: "base64";
    }>(`${API_BASE}/sample-datasets/random`, { cache: "no-store" });
    if (encoding === "base64") {
      const bytes = Uint8Array.from(atob(content), (ch) => ch.charCodeAt(0));
      return new File([bytes], filename, {
        type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
      });
    }
    return new File([content], filename, { type: "text/csv" });
  },
};
