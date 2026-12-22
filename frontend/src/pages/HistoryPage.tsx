import React, { useEffect, useMemo, useState } from "react";
import {
  Activity,
  ChevronDown,
  ChevronRight,
  Download,
  ExternalLink,
  FileSpreadsheet,
  Search,
  Trash2,
} from "lucide-react";
import { api, METRICS_PATH } from "../api/client";
import { BrandLogo } from "../components/BrandLogo";
import type { SessionOverview, SessionSummary, SystemMetrics } from "../types";

interface HistoryPageProps {
  sessions: SessionSummary[];
  error: string | null;
  onRefresh: () => void;
  onOpenSession: (sessionId: string) => void;
  onDeleteSession: (sessionId: string) => Promise<void>;
}

function formatSessionResultLabel(s: SessionSummary): { label: string; cls: string } {
  if (s.status === "failed" || s.cleaning_status === "action_needed" || s.cleaning_status === "processing_failed") {
    return { label: "Action Needed", cls: "dj-badge-attention" };
  }
  if (s.cleaning_status === "ready_to_export") {
    if (s.detailed_status === "requires_review" || s.detailed_status === "cleaned_with_unresolved_issues") {
      return { label: "Ready · Items Noted", cls: "dj-badge-taupe" };
    }
    return { label: "Ready to Export", cls: "dj-badge-indigo" };
  }
  if (s.cleaning_status === "requires_review") {
    return { label: "Needs Review", cls: "dj-badge-taupe" };
  }
  if (s.cleaning_status === "cleaned_with_unresolved_issues") {
    return { label: "Ready · Items Noted", cls: "dj-badge-neutral" };
  }
  if (s.status === "completed") {
    return { label: "Ready to Export", cls: "dj-badge-indigo" };
  }
  return { label: s.status, cls: "dj-badge-neutral" };
}

export const HistoryPage: React.FC<HistoryPageProps> = ({
  sessions,
  error,
  onRefresh,
  onOpenSession,
  onDeleteSession,
}) => {
  const [query, setQuery] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(sessions[0]?.session_id ?? null);
  const [overview, setOverview] = useState<SessionOverview | null>(null);
  const [loadingOverview, setLoadingOverview] = useState(false);
  const [metrics, setMetrics] = useState<SystemMetrics | null>(null);
  const [showProviders, setShowProviders] = useState(false);

  useEffect(() => {
    let cancelled = false;
    api
      .metrics()
      .then((m) => {
        if (!cancelled) setMetrics(m);
      })
      .catch(() => { if (!cancelled) setMetrics(null); });
    return () => {
      cancelled = true;
    };
  }, [sessions]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return sessions;
    return sessions.filter(
      (s) =>
        s.dataset_name.toLowerCase().includes(q) ||
        s.original_format.toLowerCase().includes(q) ||
        s.status.toLowerCase().includes(q)
    );
  }, [sessions, query]);

  const activeDetail =
    filtered.find((s) => s.session_id === selectedId) ?? filtered[0] ?? null;

  useEffect(() => {
    const id = activeDetail?.session_id;
    setOverview(null);
    if (!id || activeDetail?.status !== "completed") {
      setLoadingOverview(false);
      return;
    }

    let cancelled = false;
    setLoadingOverview(true);
    api
      .getOverview(id)
      .then((ov) => {
        if (!cancelled) {
          setOverview(ov);
        }
      })
      .catch(() => {
        // Fallback gracefully to SessionSummary fields
      })
      .finally(() => {
        if (!cancelled) setLoadingOverview(false);
      });

    return () => {
      cancelled = true;
    };
  }, [activeDetail?.session_id, activeDetail?.status, sessions]);

  const completed = sessions.filter((s) => s.status === "completed");
  const avgGain =
    completed.length > 0
      ? (
          completed.reduce(
            (acc, s) => acc + (s.quality_score_after - s.quality_score_before),
            0
          ) / completed.length
        ).toFixed(1)
      : "0.0";
  const totalRows = completed.reduce((acc, s) => acc + s.cleaned_rows, 0);

  const activeOverview = overview?.summary.session_id === activeDetail?.session_id ? overview : null;
  const activeExport = activeOverview?.export_summary;
  const activeDelta = activeDetail
    ? Number((activeDetail.quality_score_after - activeDetail.quality_score_before).toFixed(1))
    : 0;

  const providerEntries = Object.entries(metrics?.provider_breakdown || {});

  return (
    <div
      style={{
        minHeight: "calc(100vh - 54px)",
        display: "flex",
        flexDirection: "column",
      }}
    >
      {/* Band 1: Header & Telemetry Bar */}
      <div className="dj-page-band dj-dot-canvas">
        <div
          className="dj-band-inner"
          style={{
            paddingTop: 22,
            paddingBottom: 20,
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            flexWrap: "wrap",
            gap: 18,
          }}
        >
          <div>
            <div className="dj-eyebrow" style={{ marginBottom: 4 }}>
              SESSION ARCHIVE
            </div>
            <h1 style={{ margin: 0, fontSize: "1.75rem", fontWeight: 700, color: "var(--ink-primary)", letterSpacing: "-0.02em" }}>
              Cleaning History
            </h1>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 22, flexWrap: "wrap" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
              <div>
                <div style={{ fontSize: "0.74rem", color: "var(--ink-secondary)", fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.04em" }}>
                  Sessions
                </div>
                <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: "1.22rem", color: "var(--ink-primary)" }}>
                  {sessions.length}
                </div>
              </div>
              <div style={{ width: 1, height: 30, background: "var(--border-strong)" }} />
              <div>
                <div style={{ fontSize: "0.74rem", color: "var(--ink-secondary)", fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.04em" }}>
                  Cleaned Rows
                </div>
                <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: "1.22rem", color: "var(--ink-primary)" }}>
                  {totalRows.toLocaleString()}
                </div>
              </div>
              <div style={{ width: 1, height: 30, background: "var(--border-strong)" }} />
              <div>
                <div style={{ fontSize: "0.74rem", color: "var(--ink-secondary)", fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.04em" }}>
                  Avg Score Gain
                </div>
                <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: "1.22rem", color: "var(--slate-700)" }}>
                  {Number(avgGain) >= 0 ? "+" : ""}{avgGain}
                </div>
              </div>
            </div>

            <div style={{ position: "relative" }}>
              <Search
                size={15}
                style={{
                  position: "absolute",
                  left: 11,
                  top: "50%",
                  transform: "translateY(-50%)",
                  color: "var(--ink-secondary)",
                }}
              />
              <input
                id="history-search-input"
                type="text"
                autoComplete="off"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search datasets..."
                style={{
                  height: 38,
                  padding: "7px 12px 7px 34px",
                  borderRadius: 6,
                  border: "1.5px solid var(--border-strong)",
                  background: "var(--surface-elevated)",
                  color: "var(--ink-primary)",
                  fontSize: "0.88rem",
                  width: 240,
                }}
              />
            </div>
          </div>
        </div>
      </div>

      {/* Band 2: Session List + Simple Plain-English Selected Session Summary */}
      <div
        className="dj-band-inner"
        style={{
          flex: 1,
          display: "flex",
          flexDirection: "column",
          gap: 18,
          paddingTop: 22,
          paddingBottom: 28,
        }}
      >
        {/* Platform Telemetry Summary Bar */}
        {metrics && (
          <div className="dj-surface-paper" style={{ padding: "14px 18px", display: "flex", flexDirection: "column", gap: 12 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <Activity size={16} color="var(--indigo-900)" />
                <span style={{ fontSize: "0.94rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                  Platform Telemetry
                </span>
                <span className="dj-badge dj-badge-neutral" style={{ fontFamily: "var(--font-mono)", fontSize: "0.72rem" }}>
                  GET {METRICS_PATH}
                </span>
              </div>
              <button
                type="button"
                className="dj-btn"
                onClick={() => setShowProviders((prev) => !prev)}
                style={{ minHeight: 30, padding: "4px 10px", fontSize: "0.78rem", fontWeight: 600 }}
              >
                {showProviders ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                <span>Planning Modes ({providerEntries.length})</span>
              </button>
            </div>

            <div className="dj-kpi-ledger dj-kpi-ledger-5">
              <div className="dj-kpi-segment" style={{ padding: "12px 15px", gap: 6 }}>
                <div style={{ fontSize: "0.72rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.04em", color: "var(--ink-muted)" }}>
                  Datasets Cleaned
                </div>
                <div style={{ fontFamily: "var(--font-mono)", fontSize: "1.22rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                  {metrics.total_datasets_cleaned.toLocaleString()}
                </div>
                <div style={{ fontSize: "0.76rem", color: "var(--ink-secondary)" }}>
                  of {metrics.total_sessions.toLocaleString()} saved runs
                </div>
              </div>

              <div className="dj-kpi-segment" style={{ padding: "12px 15px", gap: 6 }}>
                <div style={{ fontSize: "0.72rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.04em", color: "var(--ink-muted)" }}>
                  Avg Quality Lift
                </div>
                <div style={{ fontFamily: "var(--font-mono)", fontSize: "1.22rem", fontWeight: 700, color: "var(--indigo-900)" }}>
                  {metrics.average_quality_score_lift >= 0 ? "+" : ""}{metrics.average_quality_score_lift.toFixed(1)} pts
                </div>
                <div style={{ fontSize: "0.76rem", color: "var(--ink-secondary)" }}>
                  mean quality score gain
                </div>
              </div>

              <div className="dj-kpi-segment" style={{ padding: "12px 15px", gap: 6 }}>
                <div style={{ fontSize: "0.72rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.04em", color: "var(--ink-muted)" }}>
                  Avg Pipeline Latency
                </div>
                <div style={{ fontFamily: "var(--font-mono)", fontSize: "1.22rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                  {Math.round(metrics.average_pipeline_latency_ms).toLocaleString()} ms
                </div>
                <div style={{ fontSize: "0.76rem", color: "var(--ink-secondary)" }}>
                  {metrics.total_llm_calls.toLocaleString()} total LLM calls
                </div>
              </div>

              <div className="dj-kpi-segment" style={{ padding: "12px 15px", gap: 6 }}>
                <div style={{ fontSize: "0.72rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.04em", color: "var(--ink-muted)" }}>
                  LLM Tokens &amp; Fallback
                </div>
                <div style={{ fontFamily: "var(--font-mono)", fontSize: "1.22rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                  {metrics.total_llm_tokens.toLocaleString()}
                </div>
                <div style={{ fontSize: "0.76rem", color: "var(--ink-secondary)" }}>
                  {metrics.provider_fallback_rate_pct}% fallback rate
                </div>
              </div>

              <div className="dj-kpi-segment" style={{ padding: "12px 15px", gap: 6 }}>
                <div style={{ fontSize: "0.72rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.04em", color: "var(--ink-muted)" }}>
                  Safety Gate Blocks
                </div>
                <div style={{ fontFamily: "var(--font-mono)", fontSize: "1.22rem", fontWeight: 700, color: "var(--espresso-accent)" }}>
                  {metrics.safety_gate_block_count.toLocaleString()}
                </div>
                <div style={{ fontSize: "0.76rem", color: "var(--ink-secondary)" }}>
                  blocked unsafe operations
                </div>
              </div>
            </div>

            {showProviders && (
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  flexWrap: "wrap",
                  gap: 8,
                  padding: "10px 12px",
                  borderRadius: 6,
                  background: "var(--surface-elevated)",
                  border: "1px solid var(--border)",
                }}
              >
                <span style={{ fontSize: "0.77rem", fontWeight: 700, color: "var(--ink-secondary)", marginRight: 4 }}>
                  Planning Modes
                </span>
                {providerEntries.length === 0 ? (
                  <span style={{ fontSize: "0.78rem", color: "var(--ink-muted)" }}>
                    No completed pipeline runs recorded yet.
                  </span>
                ) : (
                  providerEntries.map(([provider, count]) => (
                    <span
                      key={provider}
                      className="dj-badge dj-badge-neutral"
                      style={{ fontFamily: "var(--font-mono)", fontSize: "0.75rem" }}
                    >
                      {provider === "fallback" ? "Local or saved rules" : provider === "ai" ? "AI" : provider}{" "}
                      <strong>{count.toLocaleString()}</strong>
                    </span>
                  ))
                )}
              </div>
            )}
          </div>
        )}

        {error && (
          <div role="alert">
            {error} <button type="button" className="dj-btn" onClick={onRefresh}>Refresh History</button>
          </div>
        )}
        {error && !sessions.length ? null : filtered.length === 0 ? (
          <div className="dj-surface-paper" style={{ padding: "56px 24px", textAlign: "center" }}>
            <BrandLogo size={40} />
            <h3 style={{ margin: "14px 0 6px", fontSize: "1.12rem", color: "var(--ink-primary)" }}>
              {sessions.length === 0 ? "No cleaning sessions yet" : "No matching datasets"}
            </h3>
            <p style={{ margin: 0, color: "var(--ink-secondary)", fontSize: "0.94rem" }}>
              {sessions.length === 0
                ? "Upload a CSV or Excel file on the Dashboard to start cleaning."
                : "Try a different search term."}
            </p>
          </div>
        ) : (
          <>
            {/* Compact Full-Width Session Ledger */}
            <div className="dj-history-scroll">
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.88rem" }}>
                <thead>
                  <tr
                    style={{
                      textAlign: "left",
                      color: "var(--ink-secondary)",
                      fontSize: "0.8rem",
                    }}
                  >
                    <th style={{ padding: "11px 16px" }}>Dataset</th>
                    <th style={{ padding: "11px 12px" }}>Format</th>
                    <th style={{ padding: "11px 12px" }}>Rows</th>
                    <th style={{ padding: "11px 12px" }}>Columns</th>
                    <th style={{ padding: "11px 12px" }}>Status</th>
                    <th style={{ padding: "11px 12px" }}>Quality Score</th>
                    <th style={{ padding: "11px 16px", textAlign: "right" }}>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {filtered.map((s, idx) => {
                    const delta = Number((s.quality_score_after - s.quality_score_before).toFixed(1));
                    const badge = formatSessionResultLabel(s);
                    const isSel = activeDetail?.session_id === s.session_id;
                    const isLast = idx === filtered.length - 1;
                    return (
                      <tr
                        key={s.session_id}
                        onClick={() => setSelectedId(s.session_id)}
                        style={{
                          borderBottom: isLast ? "none" : "1px solid var(--border)",
                          cursor: "pointer",
                          background: isSel ? "var(--surface-tint)" : "transparent",
                          boxShadow: isSel ? "inset 3px 0 0 var(--indigo-900)" : undefined,
                        }}
                      >
                        <td style={{ padding: "13px 16px", fontWeight: 700, fontSize: "0.94rem", color: "var(--ink-primary)" }}>
                          <span style={{ display: "inline-flex", alignItems: "center", gap: 9 }}>
                            <FileSpreadsheet size={16} color="var(--indigo-900)" />
                            {s.dataset_name}
                          </span>
                          {(s.sheets?.length ?? 0) > 1 && (
                            <div style={{ fontSize: "0.78rem", fontWeight: 500 }}>Summary for {s.sheet_name}</div>
                          )}
                        </td>
                        <td style={{ padding: "13px 12px" }}>
                          <span className="dj-badge dj-badge-slate" style={{ fontFamily: "var(--font-mono)" }}>
                            {s.original_format.toUpperCase()}
                          </span>
                        </td>
                        <td style={{ padding: "13px 12px", fontFamily: "var(--font-mono)", fontWeight: 600, color: "var(--ink-primary)" }}>
                          {s.original_rows.toLocaleString()} → {s.cleaned_rows.toLocaleString()}
                        </td>
                        <td style={{ padding: "13px 12px", fontFamily: "var(--font-mono)", color: "var(--ink-secondary)" }}>
                          {s.cleaned_cols}
                        </td>
                        <td style={{ padding: "13px 12px" }}>
                          <span className={`dj-badge ${badge.cls}`}>{badge.label}</span>
                        </td>
                        <td style={{ padding: "13px 12px", fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: "0.92rem" }}>
                          {s.quality_score_after}{" "}
                          <span style={{ fontSize: "0.82rem", color: "var(--slate-700)", fontWeight: 600 }}>
                            ({delta >= 0 ? "+" : ""}
                            {delta})
                          </span>
                        </td>
                        <td style={{ padding: "13px 16px", textAlign: "right" }}>
                          <div style={{ display: "inline-flex", gap: 7 }} onClick={(e) => e.stopPropagation()}>
                            <button
                              type="button"
                              className="dj-btn dj-btn-primary"
                              style={{ minHeight: 32, padding: "5px 12px", fontSize: "0.82rem" }}
                              onClick={() => onOpenSession(s.session_id)}
                              disabled={s.status !== "completed"}
                            >
                              <ExternalLink size={13} />
                              Open
                            </button>
                            {s.status === "completed" && (
                              <a
                                href={api.exportUrl(s.session_id)}
                                download
                                className="dj-btn"
                                style={{ minHeight: 32, padding: "5px 11px", fontSize: "0.82rem" }}
                              >
                                <Download size={13} />
                                Export
                              </a>
                            )}
                            <button
                              type="button"
                              className="dj-btn"
                              style={{ minHeight: 32, padding: "5px 9px", color: "var(--ink-secondary)" }}
                              onClick={() => onDeleteSession(s.session_id)}
                              disabled={s.status === "processing" || s.status === "queued"}
                              title="Delete session"
                            >
                              <Trash2 size={14} />
                            </button>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Clean, Plain-English Selected Session Summary */}
            {activeDetail?.status === "completed" && (
              <section
                aria-label="Selected dataset summary"
                style={{
                  background: "var(--surface-paper)",
                  border: "1px solid var(--border-strong)",
                  borderRadius: 8,
                  padding: "24px 26px",
                  overflowWrap: "anywhere",
                  display: "flex",
                  flexDirection: "column",
                  gap: 20,
                }}
              >
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    flexWrap: "wrap",
                    gap: 14,
                    paddingBottom: 16,
                    borderBottom: "1px solid var(--border)",
                  }}
                >
                  <div>
                    <div className="dj-eyebrow" style={{ marginBottom: 4 }}>
                      Selected Dataset Summary
                    </div>
                    <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                      <h2 style={{ margin: 0, fontSize: "1.28rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                        {activeDetail.dataset_name}
                      </h2>
                      <span className="dj-badge dj-badge-slate" style={{ fontFamily: "var(--font-mono)" }}>
                        {activeDetail.original_format.toUpperCase()}
                      </span>
                      <span className={`dj-badge ${formatSessionResultLabel(activeDetail).cls}`}>
                        {formatSessionResultLabel(activeDetail).label}
                      </span>
                    </div>
                    <div style={{ fontSize: "0.86rem", color: "var(--ink-secondary)", marginTop: 4 }}>
                      Uploaded on {new Date(activeDetail.upload_date).toLocaleString()}
                      {(activeDetail.sheets?.length ?? 0) > 1 && ` · Summary for ${activeDetail.sheet_name}`}
                    </div>
                  </div>

                  <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
                    <button
                      type="button"
                      className="dj-btn dj-btn-primary"
                      onClick={() => onOpenSession(activeDetail.session_id)}
                      style={{ minHeight: 38, padding: "8px 16px", fontSize: "0.88rem" }}
                    >
                      <ExternalLink size={15} />
                      Open Workspace
                    </button>
                    {activeDetail.status === "completed" && (
                      <a
                        href={api.exportUrl(activeDetail.session_id)}
                        download
                        className="dj-btn"
                        style={{ minHeight: 38, padding: "8px 16px", fontSize: "0.88rem" }}
                      >
                        <Download size={15} />
                        Download Cleaned File
                      </a>
                    )}
                  </div>
                </div>

                {/* Four Friendly High-Level Takeaways */}
                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 220px), 1fr))",
                    gap: 14,
                  }}
                >
                  <div
                    style={{
                      padding: "16px 18px",
                      borderRadius: 6,
                      background: "var(--surface-elevated)",
                      border: "1px solid var(--border)",
                    }}
                  >
                    <div style={{ fontSize: "0.8rem", fontWeight: 600, color: "var(--ink-secondary)" }}>
                      Quality Score
                    </div>
                    <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: "1.24rem", marginTop: 5, color: "var(--ink-primary)" }}>
                      {activeDetail.quality_score_after} / 100
                    </div>
                    <div style={{ fontSize: "0.84rem", color: "var(--ink-secondary)", marginTop: 4 }}>
                      {activeDelta >= 0 ? `Up +${activeDelta}` : `Changed ${activeDelta}`} from {activeDetail.quality_score_before}
                    </div>
                  </div>

                  <div
                    style={{
                      padding: "16px 18px",
                      borderRadius: 6,
                      background: "var(--surface-elevated)",
                      border: "1px solid var(--border)",
                    }}
                  >
                    <div style={{ fontSize: "0.8rem", fontWeight: 600, color: "var(--ink-secondary)" }}>
                      Rows &amp; Columns
                    </div>
                    <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: "1.24rem", marginTop: 5, color: "var(--ink-primary)" }}>
                      {activeDetail.cleaned_rows.toLocaleString()} {activeDetail.cleaned_rows === 1 ? "row" : "rows"}
                    </div>
                    <div style={{ fontSize: "0.84rem", color: "var(--ink-secondary)", marginTop: 4 }}>
                      {activeExport && activeExport.exact_duplicates_removed > 0
                        ? `${activeExport.exact_duplicates_removed.toLocaleString()} duplicate ${activeExport.exact_duplicates_removed === 1 ? "row" : "rows"} removed · ${activeDetail.cleaned_cols} cols`
                        : `${activeDetail.cleaned_cols} ${activeDetail.cleaned_cols === 1 ? "column" : "columns"}`}
                    </div>
                  </div>

                  <div
                    style={{
                      padding: "16px 18px",
                      borderRadius: 6,
                      background: "var(--surface-elevated)",
                      border: "1px solid var(--border)",
                    }}
                  >
                    <div style={{ fontSize: "0.8rem", fontWeight: 600, color: "var(--ink-secondary)" }}>
                      Cleaned &amp; Filled
                    </div>
                    <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: "1.24rem", marginTop: 5, color: "var(--ink-primary)" }}>
                      {activeExport
                        ? `${activeExport.values_corrected.toLocaleString()} fixed`
                        : `${activeDetail.transformations_count} ${activeDetail.transformations_count === 1 ? "step" : "steps"}`}
                    </div>
                    <div style={{ fontSize: "0.84rem", color: "var(--ink-secondary)", marginTop: 4 }}>
                      {activeExport
                        ? activeExport.values_imputed > 0
                          ? `Plus ${activeExport.values_imputed.toLocaleString()} blank ${activeExport.values_imputed === 1 ? "cell" : "cells"} estimated`
                          : "Formats, types, and spacing cleaned"
                        : loadingOverview
                        ? "Loading summary..."
                        : "Ready to inspect"}
                    </div>
                  </div>

                  <div
                    style={{
                      padding: "16px 18px",
                      borderRadius: 6,
                      background: "var(--surface-elevated)",
                      border: "1px solid var(--border)",
                    }}
                  >
                    <div style={{ fontSize: "0.8rem", fontWeight: 600, color: "var(--ink-secondary)" }}>
                      Active Flags
                    </div>
                    <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: "1.24rem", marginTop: 5, color: "var(--ink-primary)" }}>
                      {activeExport ? activeExport.issues_flagged.toLocaleString() : "—"}
                    </div>
                    <div style={{ fontSize: "0.84rem", color: "var(--ink-secondary)", marginTop: 4 }}>
                      {activeExport
                        ? `${activeExport.remaining_missing.toLocaleString()} blank ${activeExport.remaining_missing === 1 ? "cell" : "cells"} kept empty safely`
                        : loadingOverview
                        ? "Loading summary..."
                        : "Open workspace to review"}
                    </div>
                  </div>
                </div>

                {/* Single Plain-English Summary Note */}
                <div
                  style={{
                    padding: "13px 16px",
                    borderRadius: 6,
                    background: "var(--surface-elevated)",
                    border: "1px solid var(--border)",
                    fontSize: "0.9rem",
                    color: "var(--ink-secondary)",
                    lineHeight: 1.55,
                  }}
                >
                  {activeExport ? (
                    <>
                      <strong style={{ color: "var(--ink-primary)" }}>Summary:</strong>{" "}
                      Moved from{" "}
                      <strong>{activeExport.original_rows.toLocaleString()}</strong> to{" "}
                      <strong>{activeExport.exported_rows.toLocaleString()}</strong> rows
                      {activeExport.exact_duplicates_removed > 0
                        ? ` (${activeExport.exact_duplicates_removed.toLocaleString()} duplicate ${activeExport.exact_duplicates_removed === 1 ? "row" : "rows"} removed)`
                        : ""}
                      , with <strong>{activeExport.values_corrected.toLocaleString()}</strong> {activeExport.values_corrected === 1 ? "fix" : "fixes"}
                      {activeExport.values_imputed > 0
                        ? ` and ${activeExport.values_imputed.toLocaleString()} estimated ${activeExport.values_imputed === 1 ? "value" : "values"}`
                        : ""}
                      . Open Workspace to inspect the grid or column notes.
                    </>
                  ) : (
                    <>
                      <strong style={{ color: "var(--ink-primary)" }}>Summary:</strong>{" "}
                      Open Workspace to inspect the cleaned spreadsheet and download your file.
                    </>
                  )}
                </div>
              </section>
            )}
          </>
        )}
      </div>
    </div>
  );
};
