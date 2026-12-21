import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  BarChart2,
  CheckCircle2,
  Download,
  FileSpreadsheet,
  MessageSquare,
  PanelRightClose,
  PanelRightOpen,
  Table2,
} from "lucide-react";
import { api } from "../api/client";
import { AiAssistant } from "../components/AiAssistant";
import { BrandLogo } from "../components/BrandLogo";
import { DataGrid, type SelectionTarget } from "../components/DataGrid";
import { QualityDashboard } from "../components/QualityDashboard";
import type {
  ChatMessage,
  GridQueryResponse,
  ManualOperationPayload,
  SessionOverview,
  SessionSummary,
} from "../types";

interface WorkspacePageProps {
  sessionId: string;
  onBackToDashboard?: () => void;
  onSessionUpdated?: (summary: SessionSummary) => void;
}

function formatWorkspaceStatus(status?: string, detailedStatus?: string | null): {
  label: string;
  badgeClass: string;
} {
  if (status === "action_needed" || status === "processing_failed" || status === "failed") {
    return { label: "Action Needed", badgeClass: "dj-badge-attention" };
  }
  if (status === "ready_to_export") {
    return detailedStatus === "cleaned_with_unresolved_issues" || detailedStatus === "requires_review"
      ? { label: "Ready · Items Noted", badgeClass: "dj-badge-taupe" }
      : { label: "Ready to Export", badgeClass: "dj-badge-slate" };
  }
  switch (status) {
    case "cleaned_successfully":
      return { label: "Ready to Export", badgeClass: "dj-badge-slate" };
    case "requires_review":
      return { label: "Review Recommended", badgeClass: "dj-badge-attention" };
    case "cleaned_with_unresolved_issues":
      return { label: "Ready · Items Noted", badgeClass: "dj-badge-taupe" };
    default:
      return { label: "Completed", badgeClass: "dj-badge-neutral" };
  }
}

export const WorkspacePage: React.FC<WorkspacePageProps> = ({
  sessionId,
  onBackToDashboard,
  onSessionUpdated,
}) => {
  const [overview, setOverview] = useState<SessionOverview | null>(null);
  const [overviewError, setOverviewError] = useState<string | null>(null);
  const [grid, setGrid] = useState<GridQueryResponse | null>(null);
  const [gridLoading, setGridLoading] = useState(false);
  const [gridError, setGridError] = useState<string | null>(null);
  const [refreshNonce, setRefreshNonce] = useState(0);
  const [mutationBusy, setMutationBusy] = useState(false);
  const [mutationError, setMutationError] = useState<string | null>(null);
  const [selectedSheet, setSelectedSheet] = useState<string | null>(null);
  const [exportFormat, setExportFormat] = useState<"csv" | "xlsx" | "parquet" | "json" | null>(null);

  const [tab, setTab] = useState<"grid" | "insights">("grid");
  const [assistantOpen, setAssistantOpen] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.innerWidth > 1120 : true
  );

  const [search, setSearch] = useState("");
  const [debouncedSearch, setDebouncedSearch] = useState("");
  const [sortBy, setSortBy] = useState<string | null>(null);
  const [sortDir, setSortDir] = useState<"asc" | "desc">("asc");
  const [filterMode, setFilterMode] = useState<
    "all" | "missing" | "flagged" | "changed" | "imputed"
  >("all");
  const [filterCol, setFilterCol] = useState<string | null>(null);
  const [page, setPage] = useState(1);
  const [showDiff, setShowDiff] = useState(true);
  const [selection, setSelection] = useState<SelectionTarget>({ type: "dataset" });

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [chatBusy, setChatBusy] = useState(false);
  const gridReqSeqRef = useRef(0);

  useEffect(() => {
    const timer = window.setTimeout(() => setDebouncedSearch(search), 180);
    return () => window.clearTimeout(timer);
  }, [search]);

  useEffect(() => {
    let cancelled = false;
    setOverviewError(null);
    api
      .getOverview(sessionId, selectedSheet)
      .then((ov) => {
        if (cancelled) return;
        setOverview(ov);
        if (!selectedSheet) {
          setMessages(ov.chat_messages || []);
        }
      })
      .catch((err) => {
        if (cancelled) return;
        setOverviewError(err instanceof Error ? err.message : "Failed to load session.");
      });
    return () => {
      cancelled = true;
    };
  }, [sessionId, selectedSheet]);

  useEffect(() => {
    let cancelled = false;
    const reqSeq = ++gridReqSeqRef.current;

    setGridLoading(true);
    setGridError(null);
    api
      .queryGrid(sessionId, {
        page,
        page_size: 100,
        search: debouncedSearch,
        sort_by: sortBy,
        sort_dir: sortDir,
        filter_mode: filterMode,
        filter_col: filterCol,
        sheet: selectedSheet,
      })
      .then((g) => {
        if (cancelled || reqSeq !== gridReqSeqRef.current) return;
        setGrid(g);
        // An edit can remove the last match on a filtered page. Follow the server's clamped page.
        if (g.page !== page) setPage(g.page);
      })
      .catch((err) => {
        if (cancelled || reqSeq !== gridReqSeqRef.current) return;
        setGridError(err instanceof Error ? err.message : "Failed to load spreadsheet rows.");
      })
      .finally(() => {
        if (!cancelled && reqSeq === gridReqSeqRef.current) {
          setGridLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [sessionId, selectedSheet, page, debouncedSearch, sortBy, sortDir, filterMode, filterCol, refreshNonce]);

  const handleSelectSheet = (sheetName: string) => {
    if (sheetName === (selectedSheet ?? overview?.active_sheet ?? overview?.summary.sheet_name)) {
      return;
    }
    setSelectedSheet(sheetName);
    setMutationError(null);
    setPage(1);
    setFilterCol(null);
    setFilterMode("all");
    setSearch("");
    setSortBy(null);
    setSelection({ type: "dataset" });
  };

  const runSessionMutation = async (fn: () => Promise<SessionOverview>) => {
    setMutationBusy(true);
    setMutationError(null);
    try {
      const updated = await fn();
      setOverview(updated);
      onSessionUpdated?.(updated.summary);
      setRefreshNonce((n) => n + 1);
    } catch (err) {
      setMutationError(err instanceof Error ? err.message : "Operation failed.");
    } finally {
      setMutationBusy(false);
    }
  };

  const handleApplyOperation = (payload: ManualOperationPayload) =>
    runSessionMutation(() => api.applyManualOperation(sessionId, payload, selectedSheet));

  const handleUndo = () => runSessionMutation(() => api.undoOperation(sessionId, selectedSheet));

  const handleRedo = () => runSessionMutation(() => api.redoOperation(sessionId, selectedSheet));

  const handleDismissFlag = (flagId: string) =>
    runSessionMutation(() => api.dismissFlag(sessionId, flagId, selectedSheet));

  const handleDismissAllFlags = () =>
    runSessionMutation(() => api.dismissAllFlags(sessionId, selectedSheet));

  const handleDismissAbbreviation = (suggestionId: string) =>
    runSessionMutation(() => api.dismissAbbreviation(sessionId, suggestionId, selectedSheet));

  const handleSort = (col: string) => {
    if (sortBy === col) {
      setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    } else {
      setSortBy(col);
      setSortDir("asc");
    }
  };

  const handleAsk = async (question: string) => {
    setMessages((prev) => [...prev, { role: "user", content: question }]);
    setChatBusy(true);
    try {
      const resp = await api.askChat(sessionId, question, selectedSheet);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: resp.answer,
          meta: {
            metric: resp.metric,
            stats_result: resp.stats_result,
            ai_mode: resp.ai_mode,
          },
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: `Error: ${err instanceof Error ? err.message : "Unable to answer question."}`,
        },
      ]);
    } finally {
      setChatBusy(false);
    }
  };

  if (overviewError) {
    return (
      <div style={{ textAlign: "center", paddingTop: 64, paddingInline: 20 }}>
        <BrandLogo size={38} />
        <p style={{ color: "var(--ink-primary)", fontSize: "1rem", fontWeight: 600, marginTop: 14 }}>
          {overviewError}
        </p>
        {onBackToDashboard && (
          <button
            type="button"
            className="dj-btn dj-btn-primary"
            onClick={onBackToDashboard}
            style={{ marginTop: 12 }}
          >
            Back to Dashboard
          </button>
        )}
      </div>
    );
  }

  if (!overview) {
    return (
      <div style={{ textAlign: "center", paddingTop: 64 }}>
        <BrandLogo size={38} />
        <p style={{ color: "var(--ink-secondary)", fontSize: "0.95rem", marginTop: 14 }}>
          Opening workspace...
        </p>
      </div>
    );
  }

  const { summary } = overview;
  const cleanedSheets = overview.cleaned_sheets || summary.sheets || [];
  const displayedSheet = selectedSheet ?? overview.active_sheet ?? summary.sheet_name ?? null;
  const resolvedExportFormat: "csv" | "xlsx" | "parquet" | "json" =
    exportFormat ?? (summary.original_format.toLowerCase() === "xlsx" ? "xlsx" : "csv");
  const exp = overview.export_summary;
  const originalRows = exp?.original_rows ?? summary.original_rows;
  const currentRows = exp?.exported_rows ?? summary.cleaned_rows;
  const statusInfo = formatWorkspaceStatus(
    exp?.cleaning_status ?? summary.cleaning_status,
    exp?.detailed_status ?? summary.detailed_status
  );

  return (
    <div className="dj-ide-shell">
      {/* Workspace Header Ribbon */}
      <div className="dj-ide-topbar">
        <div style={{ display: "flex", alignItems: "center", gap: 12, minWidth: 0, flexWrap: "wrap" }}>
          <FileSpreadsheet size={18} color="var(--indigo-900)" style={{ flexShrink: 0 }} />
          <strong
            style={{
              fontSize: "1.05rem",
              fontWeight: 700,
              color: "var(--ink-primary)",
              overflow: "hidden",
              textOverflow: "ellipsis",
              whiteSpace: "nowrap",
              maxWidth: 280,
            }}
            title={summary.dataset_name}
          >
            {summary.dataset_name}
          </strong>
          <span className="dj-badge dj-badge-slate" style={{ fontFamily: "var(--font-mono)" }}>
            {summary.original_format.toUpperCase()}
            {displayedSheet ? ` · ${displayedSheet}` : ""}
          </span>
          <span className={`dj-badge ${statusInfo.badgeClass}`}>
            {statusInfo.badgeClass === "dj-badge-slate" ? (
              <CheckCircle2 size={12} />
            ) : (
              <AlertTriangle size={12} />
            )}
            {statusInfo.label}
          </span>
          <span
            className="dj-badge dj-badge-neutral"
            style={{
              fontFamily: "var(--font-mono)",
              background: "var(--surface-elevated)",
              color: "var(--ink-primary)",
            }}
            title="Original rows → current rows across dataset columns"
          >
            {originalRows !== currentRows
              ? `${originalRows.toLocaleString()} → ${currentRows.toLocaleString()} rows · ${summary.cleaned_cols} cols`
              : `${currentRows.toLocaleString()} rows · ${summary.cleaned_cols} cols`}
          </span>
        </div>

        {/* Right Controls: Tab Switcher + Assistant Drawer Toggle + Prominent Download Action */}
        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <div className="dj-ide-tabs">
            <button
              type="button"
              className={`dj-ide-tab-btn ${tab === "grid" ? "active" : ""}`}
              onClick={() => setTab("grid")}
            >
              <Table2 size={15} />
              Spreadsheet
            </button>
            <button
              type="button"
              className={`dj-ide-tab-btn ${tab === "insights" ? "active" : ""}`}
              onClick={() => setTab("insights")}
            >
              <BarChart2 size={15} />
              Quality &amp; Audit
            </button>
          </div>

          <button
            type="button"
            className="dj-btn"
            onClick={() => setAssistantOpen((o) => !o)}
            title="Toggle Verification Assistant"
            style={{ minHeight: 34, padding: "6px 12px", fontSize: "0.82rem" }}
          >
            {assistantOpen ? <PanelRightClose size={15} /> : <PanelRightOpen size={15} />}
            <MessageSquare size={14} />
            <span>{assistantOpen ? "Hide Assistant" : "Assistant"}</span>
          </button>

          <div
            style={{
              display: "inline-flex",
              alignItems: "stretch",
              borderRadius: 6,
              overflow: "hidden",
              border: "1px solid var(--indigo-950)",
            }}
          >
            <select
              id="export-format-select"
              name="export_format"
              aria-label="Export format"
              value={resolvedExportFormat}
              onChange={(e) =>
                setExportFormat(e.target.value as "csv" | "xlsx" | "parquet" | "json")
              }
              style={{
                background: "var(--surface-elevated)",
                color: "var(--ink-primary)",
                border: "none",
                borderRight: "1px solid var(--border-strong)",
                padding: "0 10px",
                fontFamily: "var(--font-mono)",
                fontSize: "0.78rem",
                fontWeight: 700,
                cursor: "pointer",
              }}
            >
              <option value="csv">CSV</option>
              <option value="xlsx">XLSX</option>
              <option value="parquet">PARQUET</option>
              <option value="json">JSON</option>
            </select>
            <a
              href={api.exportUrl(sessionId, resolvedExportFormat, displayedSheet)}
              download
              className="dj-btn dj-btn-primary"
              style={{
                minHeight: 36,
                padding: "7px 14px",
                fontSize: "0.85rem",
                fontWeight: 700,
                borderRadius: 0,
                border: "none",
              }}
            >
              <Download size={15} />
              Download Cleaned ({resolvedExportFormat.toUpperCase()})
            </a>
          </div>
        </div>
      </div>

      {/* Main Seamless Split IDE Area */}
      <div className={`dj-ide-body ${assistantOpen ? "" : "assistant-collapsed"}`}>
        <div className="dj-ide-main">
          {cleanedSheets.length > 1 && (
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: 8,
                padding: "8px 14px",
                background: "var(--surface-paper)",
                borderBottom: "1px solid var(--border)",
                flexWrap: "wrap",
              }}
            >
              <span
                style={{
                  fontSize: "0.75rem",
                  fontWeight: 700,
                  textTransform: "uppercase",
                  letterSpacing: "0.05em",
                  color: "var(--ink-muted)",
                  marginRight: 4,
                }}
              >
                Worksheets ({cleanedSheets.length})
              </span>
              {cleanedSheets.map((sName) => {
                const isSheetActive = sName === displayedSheet;
                return (
                  <button
                    key={sName}
                    type="button"
                    disabled={mutationBusy}
                    onClick={() => handleSelectSheet(sName)}
                    style={{
                      padding: "4px 11px",
                      borderRadius: 5,
                      border: isSheetActive
                        ? "1px solid var(--indigo-950)"
                        : "1px solid var(--border-strong)",
                      background: isSheetActive ? "var(--indigo-900)" : "var(--surface-elevated)",
                      color: isSheetActive ? "var(--surface-canvas)" : "var(--ink-primary)",
                      fontSize: "0.8rem",
                      fontWeight: isSheetActive ? 700 : 600,
                      cursor: "pointer",
                    }}
                  >
                    {sName}
                  </button>
                );
              })}
            </div>
          )}
          {tab === "grid" ? (
            <DataGrid
              key={sessionId}
              grid={grid}
              flaggedIssues={overview.flagged_issues}
              loading={gridLoading}
              gridError={gridError}
              search={search}
              onSearchChange={(v) => {
                setSearch(v);
                setPage(1);
              }}
              sortBy={sortBy}
              sortDir={sortDir}
              onSort={handleSort}
              filterMode={filterMode}
              onFilterModeChange={(m) => {
                setFilterMode(m);
                setFilterCol(null);
                setPage(1);
              }}
              filterCol={filterCol}
              onFilterColChange={(c) => {
                setFilterCol(c);
                setPage(1);
              }}
              page={page}
              onPageChange={setPage}
              selection={selection}
              onSelect={setSelection}
              showDiff={showDiff}
              onToggleDiff={() => setShowDiff((d) => !d)}
              undoCount={overview.undo_count || 0}
              redoCount={overview.redo_count || 0}
              mutationBusy={mutationBusy}
              mutationError={mutationError}
              onClearMutationError={() => setMutationError(null)}
              onApplyOperation={handleApplyOperation}
              onUndo={handleUndo}
              onRedo={handleRedo}
            />
          ) : (
            <div className="dj-ide-main-scroll">
              {mutationError && (
                <div role="alert" className="dj-badge-attention" style={{ padding: "8px 16px" }}>
                  {mutationError}
                </div>
              )}
              <QualityDashboard
                overview={overview}
                mutationBusy={mutationBusy || (selectedSheet !== null && selectedSheet !== overview.active_sheet)}
                onApplyOperation={handleApplyOperation}
                onDismissFlag={handleDismissFlag}
                onDismissAllFlags={handleDismissAllFlags}
                onDismissAbbreviation={handleDismissAbbreviation}
                onNavigateGrid={(mode, opts) => {
                  const nextMode = mode || "all";
                  setFilterMode(nextMode);
                  setFilterCol(nextMode !== "all" && opts?.column ? opts.column : null);
                  setSearch(opts?.search ?? "");
                  if (opts?.column) {
                    setSelection({
                      type: opts.row !== undefined && opts.row !== null ? "cell" : "column",
                      column: opts.column,
                      row: opts.row ?? null,
                    });
                  }
                  setPage(1);
                  setTab("grid");
                }}
              />
            </div>
          )}
        </div>

        {assistantOpen && (
          <>
            <div
              className="dj-drawer-backdrop"
              onClick={() => setAssistantOpen(false)}
              aria-hidden="true"
            />
            <div className="dj-ide-rail">
              <AiAssistant
                messages={messages}
                suggestedQuestions={overview.suggested_questions || []}
                onAsk={handleAsk}
                busy={chatBusy}
                onClose={() => setAssistantOpen(false)}
              />
            </div>
          </>
        )}
      </div>
    </div>
  );
};
