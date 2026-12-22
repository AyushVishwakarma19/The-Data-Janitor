import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  Check,
  ChevronLeft,
  ChevronRight,
  GitCompare,
  Redo2,
  Search,
  Shield,
  Undo2,
  X,
} from "lucide-react";
import type {
  ColumnProfile,
  FlaggedIssue,
  GridQueryResponse,
  GridRow,
  ManualOperationPayload,
} from "../types";

function getColumnBounds(col: ColumnProfile): { minWidth: number; maxWidth: number } {
  const lowName = col.name.toLowerCase();
  if (col.dtype === "boolean") return { minWidth: 88, maxWidth: 112 };
  if (col.dtype === "number") return { minWidth: 96, maxWidth: 134 };
  if (col.dtype === "date") return { minWidth: 112, maxWidth: 142 };
  if (col.dtype === "id") return { minWidth: 102, maxWidth: 142 };
  if (col.dtype === "category") return { minWidth: 124, maxWidth: 176 };
  if (/one-line|plot|stars|description|notes|summary|comment|address/.test(lowName)) {
    return { minWidth: 172, maxWidth: 230 };
  }
  return { minWidth: 138, maxWidth: 204 };
}

export interface SelectionTarget {
  type: "dataset" | "column" | "row" | "cell";
  column?: string | null;
  row?: number | null;
  previewValue?: unknown;
}

interface DataGridProps {
  grid: GridQueryResponse | null;
  flaggedIssues?: FlaggedIssue[];
  loading: boolean;
  gridError?: string | null;
  search: string;
  onSearchChange: (v: string) => void;
  sortBy: string | null;
  sortDir: "asc" | "desc";
  onSort: (col: string) => void;
  filterMode: "all" | "missing" | "flagged" | "changed" | "imputed";
  onFilterModeChange: (m: "all" | "missing" | "flagged" | "changed" | "imputed") => void;
  filterCol?: string | null;
  onFilterColChange?: (col: string | null) => void;
  page: number;
  onPageChange: React.Dispatch<React.SetStateAction<number>>;
  selection: SelectionTarget;
  onSelect: (sel: SelectionTarget) => void;
  showDiff: boolean;
  onToggleDiff: () => void;
  undoCount?: number;
  redoCount?: number;
  mutationBusy?: boolean;
  mutationError?: string | null;
  onClearMutationError?: () => void;
  onApplyOperation?: (payload: ManualOperationPayload) => Promise<void> | void;
  onUndo?: () => Promise<void> | void;
  onRedo?: () => Promise<void> | void;
}

const TYPE_COLOR: Record<string, string> = {
  number: "#22223B",
  date: "#4A4E69",
  boolean: "#4A4E69",
  id: "#22223B",
  category: "#5E627D",
  text: "#5F5C66",
  empty: "#8E8782",
};

const FILTER_LABELS: Record<"all" | "changed" | "imputed" | "missing" | "flagged", string> = {
  all: "All",
  changed: "Modified",
  imputed: "Estimated",
  missing: "Missing",
  flagged: "Flagged",
};

const FILTER_HINTS: Record<"missing" | "flagged" | "imputed" | "changed", string> = {
  missing: "Rows with empty cells",
  flagged: "Rows with values flagged for review",
  imputed: "Rows with statistically estimated values",
  changed: "Rows with edits or fixes, excluding estimates",
};

function estimateMethod(row: GridRow, column: string) {
  const method = row.imputed_columns?.[column];
  const value = row.values[column];
  return typeof method === "string" && value != null && value !== "" ? method : undefined;
}

function cellDiff(row: GridRow, column: string) {
  const method = estimateMethod(row, column);
  if (!method && !row.changed_columns.includes(column)) return undefined;

  // Quotes distinguish text from numbers, booleans and null, and preserve edge spaces.
  const before = Object.prototype.hasOwnProperty.call(row.original_values, column)
    ? JSON.stringify(row.original_values[column])
    : "No original";
  const after = JSON.stringify(row.values[column]);
  const label = method ? `Estimated (${method})` : "Modified";
  return { method, text: `${label} · ${before} → ${after}` };
}

export const DataGrid: React.FC<DataGridProps> = ({
  grid,
  flaggedIssues,
  loading,
  gridError,
  search,
  onSearchChange,
  sortBy,
  sortDir,
  onSort,
  filterMode,
  onFilterModeChange,
  filterCol = null,
  onFilterColChange,
  page,
  onPageChange,
  selection,
  onSelect,
  showDiff,
  onToggleDiff,
  undoCount = 0,
  redoCount = 0,
  mutationBusy = false,
  mutationError = null,
  onClearMutationError,
  onApplyOperation,
  onUndo,
  onRedo,
}) => {
  const thRefs = useRef<Record<string, HTMLTableCellElement | null>>(Object.create(null));
  const selectedCellRef = useRef<HTMLTableCellElement | null>(null);
  const formulaInputRef = useRef<HTMLInputElement | null>(null);
  const [draftValue, setDraftValue] = useState("");
  const selectedHeader = selection.type === "column" ? selection.column : null;
  const [draftName, setDraftName] = useState("");
  useEffect(() => setDraftName(selectedHeader ?? ""), [selectedHeader]);

  const scrollToColumn = (colName: string) => {
    const el = thRefs.current[colName];
    if (el) {
      el.scrollIntoView({ behavior: "smooth", inline: "center", block: "nearest" });
    }
  };

  useEffect(() => {
    const column = filterCol ?? selectedHeader;
    if (column && !loading) scrollToColumn(column);
  }, [filterCol, selectedHeader, loading, grid?.page]);

  const selectedRowObj =
    selection.type === "cell" && selection.row !== null && selection.row !== undefined
      ? grid?.rows.find((r) => r.row_index === selection.row)
      : undefined;
  const selectedCellCol = selection.type === "cell" ? selection.column ?? undefined : undefined;
  const selectedCellValue =
    selectedRowObj && selectedCellCol ? selectedRowObj.values[selectedCellCol] : undefined;
  const selectedCellImputed =
    showDiff && selectedRowObj && selectedCellCol ? estimateMethod(selectedRowObj, selectedCellCol) : undefined;
  const selectedDiff =
    showDiff && selectedRowObj && selectedCellCol ? cellDiff(selectedRowObj, selectedCellCol) : undefined;
  // Use the same cell flags for the icon and selected-cell note. The server counts search matches.
  const flagsByRow = React.useMemo(() => {
    if (!flaggedIssues) return null;
    const columns = new Set(grid?.columns.map((col) => col.name));
    const byRow = new Map<number, Map<string, FlaggedIssue>>();
    for (const flag of flaggedIssues) {
      if (flag.row_index === null || !columns.has(flag.column)) continue;
      let cells = byRow.get(flag.row_index);
      if (!cells) {
        cells = new Map();
        byRow.set(flag.row_index, cells);
      }
      if (!cells.has(flag.column)) cells.set(flag.column, flag);
    }
    return byRow;
  }, [flaggedIssues, grid?.columns]);
  const selectedFlag = selectedRowObj && selectedCellCol
    ? flagsByRow?.get(selectedRowObj.row_index)?.get(selectedCellCol)
    : undefined;
  const primaryFlagNote = selectedFlag?.plain_english?.trim() || selectedFlag?.message;

  const initialCellText =
    selectedCellValue === null || selectedCellValue === undefined ? "" : String(selectedCellValue);
  const hasDraftChanges = draftValue !== initialCellText;
  const canSaveCell = Boolean(
    selectedRowObj && selectedCellCol && onApplyOperation && (hasDraftChanges || selectedCellImputed)
  );
  const canReplaceAll = Boolean(
    selectedRowObj &&
      selectedCellCol &&
      onApplyOperation &&
      initialCellText.trim() !== "" &&
      hasDraftChanges
  );

  useEffect(() => {
    setDraftValue(initialCellText);
  }, [selectedRowObj?.row_index, selectedCellCol, initialCellText]);

  useEffect(() => {
    if (!loading && selection.type === "cell" && selectedCellRef.current) {
      selectedCellRef.current.scrollIntoView({
        block: "center",
        inline: "center",
      });
    }
  }, [selection.type, selection.row, selection.column, grid, loading]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (mutationBusy) return;
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target?.isContentEditable) {
        return;
      }
      if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
      const key = e.key.toLowerCase();
      if (key === "z" && !e.shiftKey && undoCount > 0 && onUndo) {
        e.preventDefault();
        void onUndo();
      } else if ((key === "y" || (key === "z" && e.shiftKey)) && redoCount > 0 && onRedo) {
        e.preventDefault();
        void onRedo();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mutationBusy, undoCount, redoCount, onUndo, onRedo]);

  const handleSaveCell = async () => {
    if (!selectedRowObj || !selectedCellCol || !onApplyOperation || mutationBusy || !canSaveCell) {
      return;
    }
    await onApplyOperation({
      op: "set_cell_value",
      column: selectedCellCol,
      row_index: selectedRowObj.row_index,
      value: draftValue,
    });
  };

  const handleReplaceAllMatching = async () => {
    if (!selectedRowObj || !selectedCellCol || !onApplyOperation || mutationBusy || !canReplaceAll) {
      return;
    }
    await onApplyOperation({
      op: "replace_values",
      column: selectedCellCol,
      old_value: selectedCellValue,
      new_value: draftValue === "" ? null : draftValue,
    });
  };

  const startRow = grid && grid.rows.length > 0 ? (grid.page - 1) * grid.page_size + 1 : 0;
  const endRow = grid ? (grid.page - 1) * grid.page_size + grid.rows.length : 0;
  const matchedColEntries = Object.entries(grid?.matched_columns || {});
  if (filterCol && !matchedColEntries.some(([name]) => name === filterCol)) {
    matchedColEntries.push([filterCol, 0]);
  }
  const filterCounts = grid?.filter_counts ?? {};

  return (
    <div className="dj-sheet-container">
      {/* Primary Search, Inspection Filters & Diff Toggle Toolbar */}
      <div className="dj-filter-ribbon">
        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <div style={{ position: "relative" }}>
            <Search
              size={14}
              style={{
                position: "absolute",
                left: 10,
                top: "50%",
                transform: "translateY(-50%)",
                color: "var(--ink-secondary)",
              }}
            />
            <input
              id="grid-search-input"
              type="text"
              autoComplete="off"
              value={search}
              onChange={(e) => onSearchChange(e.target.value)}
              placeholder="Search cells..."
              style={{
                height: 36,
                padding: "6px 28px 6px 31px",
                borderRadius: 6,
                border: "1px solid var(--border-strong)",
                background: "var(--surface-elevated)",
                color: "var(--ink-primary)",
                fontSize: "0.84rem",
                width: 220,
              }}
            />
            {search && (
              <button
                type="button"
                onClick={() => onSearchChange("")}
                aria-label="Clear search"
                style={{
                  position: "absolute",
                  right: 6,
                  top: "50%",
                  transform: "translateY(-50%)",
                  background: "transparent",
                  border: "none",
                  color: "var(--ink-secondary)",
                  padding: 3,
                  display: "inline-flex",
                }}
              >
                <X size={13} />
              </button>
            )}
          </div>

          <div
            style={{
              display: "inline-flex",
              background: "var(--surface-elevated)",
              padding: 3,
              borderRadius: 6,
              border: "1px solid var(--border-strong)",
              gap: 3,
              flexWrap: "wrap",
            }}
          >
            {(["all", "changed", "imputed", "missing", "flagged"] as const).map((m) => {
              const count = filterCounts[m];
              const isActive = filterMode === m;
              const isEmptyFilter = m !== "all" && count === 0;
              return (
                <button
                  key={m}
                  type="button"
                  disabled={isEmptyFilter}
                  onClick={() => {
                    if (isActive && m !== "all") {
                      onFilterModeChange("all");
                    } else {
                      onFilterModeChange(m);
                    }
                  }}
                  title={
                    isEmptyFilter
                      ? `No rows matching ${FILTER_LABELS[m]}`
                      : `Filter rows: ${FILTER_LABELS[m]}`
                  }
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 6,
                    padding: "5px 11px",
                    fontSize: "0.81rem",
                    fontWeight: isActive ? 700 : 600,
                    borderRadius: 4,
                    border: "none",
                    background: isActive ? "var(--indigo-900)" : "transparent",
                    color: isActive ? "var(--surface-canvas)" : "var(--ink-secondary)",
                    opacity: isEmptyFilter ? 0.45 : 1,
                    cursor: isEmptyFilter ? "not-allowed" : "pointer",
                  }}
                >
                  <span>{FILTER_LABELS[m]}</span>
                  {typeof count === "number" && (
                    <span
                      style={{
                        fontFamily: "var(--font-mono)",
                        fontSize: "0.72rem",
                        fontWeight: 700,
                        padding: "1px 5px",
                        borderRadius: 4,
                        background: isActive ? "var(--indigo-800)" : "var(--surface-subtle)",
                        color: isActive ? "var(--surface-canvas)" : "var(--ink-primary)",
                      }}
                    >
                      {count.toLocaleString()}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          {onUndo && (
            <button
              type="button"
              className="dj-btn"
              onClick={() => void onUndo()}
              disabled={mutationBusy || undoCount === 0}
              title={undoCount > 0 ? `Undo manual edit (Ctrl+Z) · ${undoCount} available` : "Nothing to undo"}
              style={{
                minHeight: 36,
                padding: "6px 11px",
                fontSize: "0.81rem",
                fontWeight: 600,
                opacity: mutationBusy || undoCount === 0 ? 0.45 : 1,
                cursor: mutationBusy || undoCount === 0 ? "not-allowed" : "pointer",
              }}
            >
              <Undo2 size={14} />
              <span>Undo</span>
              {undoCount > 0 && (
                <span
                  style={{
                    fontFamily: "var(--font-mono)",
                    fontSize: "0.72rem",
                    padding: "0 5px",
                    borderRadius: 4,
                    background: "var(--surface-subtle)",
                    color: "var(--ink-primary)",
                  }}
                >
                  {undoCount}
                </span>
              )}
            </button>
          )}
          {onRedo && (
            <button
              type="button"
              className="dj-btn"
              onClick={() => void onRedo()}
              disabled={mutationBusy || redoCount === 0}
              title={redoCount > 0 ? `Redo manual edit (Ctrl+Y) · ${redoCount} available` : "Nothing to redo"}
              style={{
                minHeight: 36,
                padding: "6px 11px",
                fontSize: "0.81rem",
                fontWeight: 600,
                opacity: mutationBusy || redoCount === 0 ? 0.45 : 1,
                cursor: mutationBusy || redoCount === 0 ? "not-allowed" : "pointer",
              }}
            >
              <Redo2 size={14} />
              <span>Redo</span>
              {redoCount > 0 && (
                <span
                  style={{
                    fontFamily: "var(--font-mono)",
                    fontSize: "0.72rem",
                    padding: "0 5px",
                    borderRadius: 4,
                    background: "var(--surface-subtle)",
                    color: "var(--ink-primary)",
                  }}
                >
                  {redoCount}
                </span>
              )}
            </button>
          )}
          <button
            type="button"
            className="dj-btn"
            onClick={onToggleDiff}
            aria-label="Show differences from original"
            aria-pressed={showDiff}
            title={
              showDiff
                ? "Hover over or select a highlighted cell to compare original → cleaned. Click to hide changes."
                : "Diff highlights are OFF. Click to highlight Modified and Estimated cells."
            }
            style={{
              minHeight: 36,
              padding: "6px 13px",
              fontSize: "0.82rem",
              fontWeight: 700,
              background: showDiff ? "var(--indigo-900)" : "var(--surface-elevated)",
              borderColor: showDiff ? "var(--indigo-950)" : "var(--border-strong)",
              color: showDiff ? "var(--surface-canvas)" : "var(--ink-primary)",
            }}
          >
            <GitCompare size={15} />
            {showDiff ? "Diff: On" : "Diff: Off"}
          </button>
        </div>
      </div>

      {/* Contextual Column Quick-Jump & Focus Strip */}
      {filterMode !== "all" && (
        <div className="dj-filter-focus-bar">
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap", minWidth: 0 }}>
            <span style={{ fontSize: "0.81rem", fontWeight: 700, color: "var(--ink-primary)" }}>
              {FILTER_HINTS[filterMode]}:
            </span>
            {onFilterColChange && matchedColEntries.length > 0 && (
              <>
                <button
                  type="button"
                  onClick={() => onFilterColChange(null)}
                  style={{
                    padding: "3px 9px",
                    borderRadius: 4,
                    fontSize: "0.76rem",
                    fontWeight: 700,
                    border: "1px solid var(--border-strong)",
                    background: !filterCol ? "var(--indigo-900)" : "var(--surface-elevated)",
                    color: !filterCol ? "var(--surface-canvas)" : "var(--ink-primary)",
                  }}
                >
                  All Columns ({(filterCounts[filterMode] ?? grid?.filtered_rows ?? 0).toLocaleString()})
                </button>
                {matchedColEntries.map(([colName, cnt]) => {
                  const isColFocus = filterCol === colName;
                  return (
                    <button
                      key={colName}
                      type="button"
                      onClick={() => {
                        onFilterColChange(isColFocus ? null : colName);
                        scrollToColumn(colName);
                      }}
                      title={`Filter & jump directly to '${colName}' (${cnt.toLocaleString()} matching)`}
                      style={{
                        padding: "3px 9px",
                        borderRadius: 4,
                        fontSize: "0.76rem",
                        fontWeight: 600,
                        border: "1px solid var(--border-strong)",
                        background: isColFocus ? "var(--indigo-900)" : "var(--surface-elevated)",
                        color: isColFocus ? "var(--surface-canvas)" : "var(--ink-primary)",
                      }}
                    >
                      {colName} · <span style={{ fontFamily: "var(--font-mono)" }}>{cnt.toLocaleString()}</span>
                    </button>
                  );
                })}
              </>
            )}
          </div>

          <button
            type="button"
            className="dj-btn"
            onClick={() => onFilterModeChange("all")}
            style={{ minHeight: 28, padding: "3px 10px", fontSize: "0.76rem" }}
          >
            <X size={13} />
            Show All Rows
          </button>
        </div>
      )}

      {loading && <div className="dj-grid-loading-bar" aria-label="Updating spreadsheet rows" />}

      {gridError && (
        <div className="dj-badge-attention" style={{ padding: "8px 18px", fontSize: "0.84rem", fontWeight: 600 }}>
          Unable to load grid: {gridError}
        </div>
      )}

      {/* Read-Only Inspection Spreadsheet Grid */}
      <div className="dj-grid-scroll">
        {!grid ? (
          <div style={{ padding: 52, textAlign: "center", fontSize: "0.92rem", color: "var(--ink-secondary)" }}>
            {gridError ? "Try changing the search or reload this workspace." : "Loading dataset grid..."}
          </div>
        ) : grid.rows.length === 0 ? (
          <div style={{ padding: 52, textAlign: "center", fontSize: "0.92rem", color: "var(--ink-secondary)" }}>
            No rows match the current filter or search.
          </div>
        ) : (
          <table className="dj-table">
            <thead>
              <tr>
                <th className="row-num-head">#</th>
                {grid.columns.map((col) => {
                  const previousName = grid.renamed_columns?.[col.name];
                  const originalName = showDiff && typeof previousName === "string" ? previousName : undefined;
                  const isColSelected =
                    filterCol === col.name ||
                    ((selection.type === "column" || selection.type === "cell") &&
                      selection.column === col.name);
                  const bounds = getColumnBounds(col);
                  return (
                    <th
                      key={col.name}
                      ref={(el) => {
                        thRefs.current[col.name] = el;
                      }}
                      className={isColSelected ? "selected-col" : ""}
                      onClick={() => onSelect({ type: "column", column: col.name })}
                      style={{ minWidth: bounds.minWidth, maxWidth: bounds.maxWidth }}
                      title={originalName ? `Renamed · ${originalName} → ${col.name}` : `Column '${col.name}' (${col.dtype}) · Select to rename`}
                    >
                      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                        <div style={{ display: "flex", alignItems: "center", gap: 5, minWidth: 0 }}>
                          {col.is_protected_id && (
                            <span title="Protected Identifier" style={{ display: "inline-flex", flexShrink: 0 }}>
                              <Shield size={12} color="var(--indigo-900)" />
                            </span>
                          )}
                          <span style={{ fontWeight: 700, fontSize: "0.86rem", color: "var(--ink-primary)", overflow: "hidden", textOverflow: "ellipsis" }}>
                            {col.name}
                          </span>
                        </div>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onSort(col.name);
                          }}
                          style={{
                            border: "none",
                            background: "transparent",
                            padding: 3,
                            color: sortBy === col.name ? "var(--indigo-900)" : "var(--ink-muted)",
                            display: "inline-flex",
                            flexShrink: 0,
                          }}
                          title={`Sort by ${col.name}`}
                        >
                          {sortBy === col.name && sortDir === "desc" ? (
                            <ArrowDown size={13} />
                          ) : (
                            <ArrowUp size={13} />
                          )}
                        </button>
                      </div>
                      <div style={{ display: "flex", alignItems: "center", gap: 6, marginTop: 3 }}>
                        <span
                          style={{
                            fontSize: "0.7rem",
                            fontWeight: 700,
                            textTransform: "uppercase",
                            letterSpacing: "0.04em",
                            color: TYPE_COLOR[col.dtype] || "var(--ink-secondary)",
                          }}
                        >
                          {col.dtype}
                        </span>
                        {originalName && (
                          <span style={{ fontSize: "0.74rem", color: "var(--ink-secondary)", overflow: "hidden", textOverflow: "ellipsis" }}>
                            was {originalName}
                          </span>
                        )}
                        {col.missing_count > 0 && (
                          <span
                            style={{
                              fontSize: "0.69rem",
                              padding: "1px 5px",
                              borderRadius: 3,
                              background: "var(--surface-subtle)",
                              color: "var(--ink-secondary)",
                              fontWeight: 600,
                            }}
                          >
                            {col.missing_count.toLocaleString()} null
                          </span>
                        )}
                      </div>
                    </th>
                  );
                })}
              </tr>
            </thead>
            <tbody>
              {grid.rows.map((row) => {
                const isRowSelected = selection.type === "row" && selection.row === row.row_index;
                return (
                  <tr key={row.row_index}>
                    <td
                      className="row-num"
                      onClick={() => onSelect({ type: "row", row: row.row_index })}
                      style={
                        isRowSelected
                          ? { background: "var(--surface-tint)", color: "var(--indigo-900)" }
                          : undefined
                      }
                      title={`Row ${row.row_index + 1}`}
                    >
                      {row.row_index + 1}
                    </td>
                    {grid.columns.map((col) => {
                      const val = row.values[col.name];
                      const diff = showDiff ? cellDiff(row, col.name) : undefined;
                      const isNull = val === null || val === undefined || val === "";
                      const isImputed = Boolean(diff?.method);
                      const isChanged = Boolean(diff) && !isImputed;
                      const isFlagged = flagsByRow
                        ? flagsByRow.get(row.row_index)?.has(col.name) ?? false
                        : row.flagged_columns.includes(col.name);
                      const isSelected =
                        selection.type === "cell" &&
                        selection.row === row.row_index &&
                        selection.column === col.name;
                      const bounds = getColumnBounds(col);

                      const matchesActiveMode =
                        (filterMode === "missing" && isNull) ||
                        (filterMode === "flagged" && isFlagged) ||
                        (filterMode === "imputed" && isImputed) ||
                        (filterMode === "changed" && isChanged);

                      const colMatchActive = !filterCol || filterCol === col.name;

                      const cls = [
                        isSelected ? "cell-selected" : "",
                        isImputed ? "cell-imputed" : isChanged ? "cell-changed" : "",
                        isFlagged ? "cell-flagged" : "",
                        isNull ? "cell-null" : "",
                        filterMode === "missing" && isNull && colMatchActive ? "cell-null-focus" : "",
                        matchesActiveMode && colMatchActive ? "cell-focus-highlight" : "",
                      ]
                        .filter(Boolean)
                        .join(" ");

                      return (
                        <td
                          key={col.name}
                          ref={isSelected ? selectedCellRef : undefined}
                          className={cls}
                          style={{ minWidth: bounds.minWidth, maxWidth: bounds.maxWidth }}
                          onClick={() =>
                            onSelect({
                              type: "cell",
                              column: col.name,
                              row: row.row_index,
                              previewValue: val,
                            })
                          }
                          title={`${diff?.text ?? String(val ?? "null")}${isFlagged ? " — Flagged for review" : ""}`}
                        >
                          {isNull ? (
                            <span
                              className={`dj-null-pill ${
                                filterMode === "missing" && colMatchActive ? "active" : ""
                              }`}
                            >
                              null
                              {isFlagged && <AlertTriangle size={13} color="var(--taupe-accent)" />}
                            </span>
                          ) : (
                            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
                              <span style={{ overflow: "hidden", textOverflow: "ellipsis" }}>
                                {String(val)}
                              </span>
                              <span style={{ display: "inline-flex", alignItems: "center", gap: 4, flexShrink: 0 }}>
                                {isImputed && (
                                  <span
                                    style={{
                                      fontSize: "0.68rem",
                                      padding: "1px 5px",
                                      borderRadius: 3,
                                      border: "1px dashed #6D5B4D",
                                      background:
                                        filterMode === "imputed"
                                          ? "#6D5B4D"
                                          : "rgba(109, 91, 77, 0.14)",
                                      color:
                                        filterMode === "imputed"
                                          ? "#F2E9E4"
                                          : "#3D3236",
                                      fontWeight: 700,
                                    }}
                                  >
                                    ~ est
                                  </span>
                                )}
                                {filterMode === "changed" && isChanged && (
                                  <span
                                    style={{
                                      fontSize: "0.68rem",
                                      padding: "1px 5px",
                                      borderRadius: 3,
                                      background: "var(--indigo-900)",
                                      color: "var(--surface-canvas)",
                                      fontWeight: 700,
                                    }}
                                  >
                                    mod
                                  </span>
                                )}
                                {isFlagged && (
                                  <AlertTriangle
                                    size={13}
                                    color={
                                      filterMode === "flagged"
                                        ? "var(--indigo-900)"
                                        : "var(--taupe-accent)"
                                    }
                                  />
                                )}
                              </span>
                            </div>
                          )}
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>

      {/* Flush Footer: Selected Cell Formula Editor & Provenance + Legend & Pagination */}
      <div className="dj-sheet-footer">
        {mutationError && (
          <div
            role="alert"
            style={{
              padding: "6px 10px",
              borderRadius: 5,
              background: "var(--taupe-soft)",
              border: "1px solid var(--border-strong)",
              color: "var(--espresso-accent)",
              fontSize: "0.8rem",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 10,
            }}
          >
            <span>{mutationError}</span>
            {onClearMutationError && (
              <button
                type="button"
                onClick={onClearMutationError}
                style={{
                  border: "none",
                  background: "transparent",
                  color: "var(--espresso-accent)",
                  cursor: "pointer",
                  display: "inline-flex",
                  padding: 2,
                }}
                aria-label="Dismiss edit error"
              >
                <X size={14} />
              </button>
            )}
          </div>
        )}
        {selectedHeader && onApplyOperation && grid?.columns.some((col) => col.name === selectedHeader) && (
          <form
            style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}
            onSubmit={(event) => {
              event.preventDefault();
              if (mutationBusy || !draftName.trim() || draftName.trim() === selectedHeader) return;
              void onApplyOperation({ op: "rename_column", column: selectedHeader, new_name: draftName.trim() });
            }}
          >
            <label htmlFor="grid-column-name">Column name</label>
            <input
              id="grid-column-name"
              value={draftName}
              disabled={mutationBusy}
              onChange={(event) => setDraftName(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Escape") onSelect({ type: "dataset" });
              }}
              style={{ padding: "6px 10px", border: "1px solid var(--border-strong)", borderRadius: 5, minWidth: 0 }}
            />
            <button type="submit" className="dj-btn dj-btn-primary"
              disabled={mutationBusy || !draftName.trim() || draftName.trim() === selectedHeader}>
              Rename column
            </button>
            <button type="button" className="dj-btn" onClick={() => onSelect({ type: "dataset" })}>Close</button>
          </form>
        )}
        {selectedRowObj && selectedCellCol && Object.prototype.hasOwnProperty.call(selectedRowObj.values, selectedCellCol) && (
          <div
            style={{
              padding: "6px 10px",
              borderRadius: 5,
              background: "var(--surface-elevated)",
              border: "1px solid var(--border)",
              fontSize: "0.82rem",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 10,
              flexWrap: "wrap",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0, flex: 1, flexWrap: "wrap" }}>
              <span style={{ fontFamily: "var(--font-mono)", fontWeight: 700, color: "var(--indigo-900)", flexShrink: 0 }}>
                Row {selectedRowObj.row_index + 1} · {selectedCellCol}
              </span>
              {onApplyOperation ? (
                <div style={{ display: "flex", alignItems: "center", gap: 6, flex: 1, minWidth: 220, flexWrap: "wrap" }}>
                  <input
                    ref={formulaInputRef}
                    type="text"
                    value={draftValue}
                    onChange={(e) => setDraftValue(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        void handleSaveCell();
                      } else if (e.key === "Escape") {
                        e.preventDefault();
                        setDraftValue(initialCellText);
                        formulaInputRef.current?.blur();
                      }
                    }}
                    placeholder="null (empty)"
                    aria-label="Edit selected cell value"
                    disabled={mutationBusy}
                    style={{
                      flex: "1 1 180px",
                      minWidth: 140,
                      maxWidth: 320,
                      height: 30,
                      padding: "4px 9px",
                      borderRadius: 4,
                      border: "1px solid var(--border-strong)",
                      background: "var(--surface-paper)",
                      fontFamily: "var(--font-mono)",
                      fontSize: "0.8rem",
                      color: "var(--ink-primary)",
                    }}
                  />
                  <button
                    type="button"
                    className="dj-btn dj-btn-primary"
                    disabled={mutationBusy || !canSaveCell}
                    onClick={() => void handleSaveCell()}
                    title={
                      selectedCellImputed && !hasDraftChanges
                        ? "Confirm estimated value as verified"
                        : "Apply edit to this cell (Enter)"
                    }
                    style={{
                      minHeight: 30,
                      padding: "4px 10px",
                      fontSize: "0.78rem",
                      opacity: mutationBusy || !canSaveCell ? 0.5 : 1,
                      cursor: mutationBusy || !canSaveCell ? "not-allowed" : "pointer",
                    }}
                  >
                    <Check size={13} />
                    <span>{selectedCellImputed && !hasDraftChanges ? "Confirm" : "Save"}</span>
                  </button>
                  {canReplaceAll && (
                    <button
                      type="button"
                      className="dj-btn"
                      disabled={mutationBusy}
                      onClick={() => void handleReplaceAllMatching()}
                      title={`Replace every '${initialCellText}' in '${selectedCellCol}' with '${draftValue || "null"}'`}
                      style={{
                        minHeight: 30,
                        padding: "4px 10px",
                        fontSize: "0.78rem",
                        fontWeight: 600,
                      }}
                    >
                      Replace all matching in column
                    </button>
                  )}
                </div>
              ) : (
                <span style={{ fontFamily: "var(--font-mono)", color: "var(--ink-primary)", wordBreak: "break-word" }}>
                  {selectedCellValue === null || selectedCellValue === undefined || selectedCellValue === ""
                    ? "null"
                    : String(selectedCellValue)}
                </span>
              )}
            </div>
            {selectedDiff && (
              <span className={`dj-cell-comparison${selectedDiff.method ? " estimated" : ""}`}>
                {selectedDiff.text}
              </span>
            )}
            {primaryFlagNote && (
              <div
                style={{
                  flexBasis: "100%",
                  display: "flex",
                  alignItems: "center",
                  gap: 6,
                  padding: "4px 8px",
                  borderRadius: 4,
                  background: "var(--taupe-soft)",
                  border: "1px solid var(--border-strong)",
                  color: "var(--espresso-accent)",
                  fontSize: "0.78rem",
                  lineHeight: 1.35,
                }}
              >
                <AlertTriangle size={13} color="var(--taupe-accent)" style={{ flexShrink: 0 }} />
                <span>{primaryFlagNote}</span>
              </div>
            )}
          </div>
        )}

        {grid && (
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              flexWrap: "wrap",
              gap: 10,
              fontSize: "0.81rem",
              color: "var(--ink-secondary)",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 16, flexWrap: "wrap" }}>
              <span>
                Rows <strong style={{ color: "var(--ink-primary)" }}>{startRow.toLocaleString()}–{endRow.toLocaleString()}</strong> of{" "}
                <strong style={{ color: "var(--ink-primary)" }}>{grid.filtered_rows.toLocaleString()}</strong>
                {grid.filtered_rows !== grid.total_rows && ` (${grid.total_rows.toLocaleString()} total)`}
                {loading && " · Updating..."}
              </span>
              <span style={{ display: "inline-flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
                {showDiff && <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                  <span
                    style={{
                      width: 11,
                      height: 11,
                      borderRadius: 2,
                      background: "rgba(34, 34, 59, 0.08)",
                      border: "1px solid rgba(34, 34, 59, 0.25)",
                      borderLeft: "3px solid #22223B",
                      display: "inline-block",
                    }}
                  />
                  Modified
                </span>}
                {showDiff && <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                  <span
                    style={{
                      width: 11,
                      height: 11,
                      borderRadius: 2,
                      backgroundColor: "rgba(109, 91, 77, 0.12)",
                      backgroundImage: "radial-gradient(rgba(109, 91, 77, 0.35) 0.75px, transparent 0.75px)",
                      backgroundSize: "4px 4px",
                      border: "1px dashed #6D5B4D",
                      borderLeft: "3px dashed #6D5B4D",
                      display: "inline-block",
                    }}
                  />
                  Estimated (~)
                </span>}
                <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                  <AlertTriangle size={12} color="var(--taupe-accent)" />
                  Flagged
                </span>
                <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                  <span className="dj-null-pill" style={{ padding: "0 4px", fontSize: "0.69rem" }}>null</span> Missing
                </span>
              </span>
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <button
                type="button"
                className="dj-btn"
                onClick={() => onPageChange((p) => Math.max(1, p - 1))}
                disabled={page <= 1}
                style={{ minHeight: 34, padding: "5px 12px", fontSize: "0.82rem" }}
              >
                <ChevronLeft size={14} />
                Prev
              </button>
              <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.82rem", fontWeight: 700, color: "var(--ink-primary)", padding: "0 6px" }}>
                {page} / {grid.total_pages}
              </span>
              <button
                type="button"
                className="dj-btn"
                onClick={() => onPageChange((p) => Math.min(grid.total_pages, p + 1))}
                disabled={page >= grid.total_pages}
                style={{ minHeight: 34, padding: "5px 12px", fontSize: "0.82rem" }}
              >
                Next
                <ChevronRight size={14} />
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
