import React, { useRef, useState } from "react";
import {
  Check,
  FileJson,
  FileSpreadsheet,
  Lock,
  Shuffle,
  UploadCloud,
  X,
} from "lucide-react";
import { api } from "../api/client";
import type { HealthInfo, WorksheetInfo } from "../types";

interface DashboardPageProps {
  health: HealthInfo | null;
  onUploadStart: (
    file: File,
    opts?: { sheets?: string[]; recipeFile?: File | null }
  ) => Promise<void>;
}

const STEP_GAP = 18;
const TIMELINE = [
  {
    step: "01",
    title: "Scan & Profile",
    desc: "Finds blanks, duplicates, mixed dates, currency text, and protected IDs automatically.",
  },
  {
    step: "02",
    title: "Clean Safely",
    desc: "Standardizes formats on a working copy while keeping your original file untouched.",
  },
  {
    step: "03",
    title: "Review & Export",
    desc: "Review fixes, estimates, and warnings before downloading CSV, XLSX, Parquet, or JSON.",
  },
];

export const DashboardPage: React.FC<DashboardPageProps> = ({
  health,
  onUploadStart,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const recipeInputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [recipeFile, setRecipeFile] = useState<File | null>(null);
  const [pendingXlsxFile, setPendingXlsxFile] = useState<File | null>(null);
  const [workbookSheets, setWorkbookSheets] = useState<WorksheetInfo[]>([]);
  const [selectedSheets, setSelectedSheets] = useState<string[]>([]);

  const handleFile = async (file: File | undefined, rules = recipeFile) => {
    if (!file) return;
    setError(null);
    setUploading(true);
    try {
      const maxMB = health?.max_upload_mb ?? health?.max_file_size_mb;
      if (!file.size) throw new Error("Uploaded file is empty.");
      if (maxMB && file.size > maxMB * 1024 * 1024) {
        throw new Error(`File size exceeds the ${maxMB} MB limit.`);
      }
      if (file.name.toLowerCase().endsWith(".xlsx")) {
        const info = await api.inspectWorkbook(file);
        if (info.is_xlsx && info.sheets.length > 1) {
          const defaultChecked = info.sheets
            .filter((s) => s.is_recommended)
            .map((s) => s.sheet_name);
          setPendingXlsxFile(file);
          setWorkbookSheets(info.sheets);
          setSelectedSheets(
            defaultChecked.length > 0 ? defaultChecked : [info.sheets[0].sheet_name]
          );
          return;
        }
      }
      await onUploadStart(file, { recipeFile: rules });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  };

  const handleConfirmSheetsUpload = async () => {
    if (!pendingXlsxFile || selectedSheets.length === 0) return;
    setError(null);
    setUploading(true);
    try {
      await onUploadStart(pendingXlsxFile, { sheets: selectedSheets, recipeFile });
      setPendingXlsxFile(null);
      setWorkbookSheets([]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
      setPendingXlsxFile(null);
    } finally {
      setUploading(false);
    }
  };

  const toggleSheet = (name: string) => {
    setSelectedSheets((prev) =>
      prev.includes(name) ? prev.filter((s) => s !== name) : [...prev, name]
    );
  };

  const handleSample = async () => {
    setError(null);
    setRecipeFile(null);
    setUploading(true);
    try {
      const file = await api.getRandomSample();
      await handleFile(file, null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load sample dataset.");
      setUploading(false);
    }
  };

  return (
    <div className="dj-studio-split">
      {/* Left Pane: Enlarged Editorial Overview + Connected 3-Step Workflow */}
      <section className="dj-studio-left dj-dot-canvas">
        <div style={{ display: "flex", flexDirection: "column", gap: 26 }}>
          <div>
            <div
              className="dj-eyebrow"
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: 8,
                padding: "4px 10px",
                borderRadius: 4,
                background: "var(--surface-paper)",
                border: "1px solid var(--border-strong)",
                color: "var(--indigo-900)",
                fontSize: "0.8rem",
                marginBottom: 14,
              }}
            >
              AUTOMATED DATA CLEANING
            </div>
            <h1
              style={{
                margin: 0,
                fontSize: "clamp(2rem, 3.1vw, 2.7rem)",
                fontWeight: 700,
                lineHeight: 1.1,
                letterSpacing: "-0.03em",
                color: "var(--ink-primary)",
                maxWidth: 620,
              }}
            >
              Clean spreadsheets, verified before export.
            </h1>
            <p
              style={{
                margin: "14px 0 0",
                color: "var(--ink-secondary)",
                fontSize: "1.02rem",
                lineHeight: 1.6,
                maxWidth: 590,
              }}
            >
              Upload a messy CSV or Excel file, review every fix and flagged row in a live grid, and
              download a verified clean copy.
            </p>
          </div>

          {/* Connected Vertical Sequence */}
          <div style={{ position: "relative", paddingLeft: 42, display: "flex", flexDirection: "column", gap: STEP_GAP }}>
            {TIMELINE.map((item, index) => (
              <div key={item.step} style={{ position: "relative" }}>
                {index < TIMELINE.length - 1 && (
                  <div
                    aria-hidden="true"
                    style={{
                      position: "absolute",
                      left: -28,
                      top: 15,
                      height: `calc(100% + ${STEP_GAP}px)`,
                      width: 1.5,
                      background: "var(--border-strong)",
                    }}
                  />
                )}
                <span
                  style={{
                    position: "absolute",
                    left: -42,
                    top: 1,
                    width: 28,
                    height: 28,
                    borderRadius: "50%",
                    background: "var(--indigo-900)",
                    color: "var(--surface-canvas)",
                    fontFamily: "var(--font-mono)",
                    fontSize: "0.76rem",
                    fontWeight: 700,
                    display: "inline-flex",
                    alignItems: "center",
                    justifyContent: "center",
                  }}
                >
                  {item.step}
                </span>
                <div style={{ fontSize: "1.02rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                  {item.title}
                </div>
                <div style={{ fontSize: "0.9rem", color: "var(--ink-secondary)", lineHeight: 1.5, maxWidth: 560, marginTop: 2 }}>
                  {item.desc}
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Right Pane: Architectural Drop Vault */}
      <section className="dj-studio-right">
        <div
          className={`dj-drop-vault ${dragging ? "dragging" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            if (!uploading && !pendingXlsxFile) void handleFile(e.dataTransfer.files?.[0]);
          }}
        >
          {/* Corner reticles */}
          <span
            aria-hidden="true"
            style={{
              position: "absolute",
              top: 10,
              left: 10,
              width: 14,
              height: 14,
              borderTop: "2px solid var(--indigo-900)",
              borderLeft: "2px solid var(--indigo-900)",
            }}
          />
          <span
            aria-hidden="true"
            style={{
              position: "absolute",
              top: 10,
              right: 10,
              width: 14,
              height: 14,
              borderTop: "2px solid var(--indigo-900)",
              borderRight: "2px solid var(--indigo-900)",
            }}
          />
          <span
            aria-hidden="true"
            style={{
              position: "absolute",
              bottom: 10,
              left: 10,
              width: 14,
              height: 14,
              borderBottom: "2px solid var(--indigo-900)",
              borderLeft: "2px solid var(--indigo-900)",
            }}
          />
          <span
            aria-hidden="true"
            style={{
              position: "absolute",
              bottom: 10,
              right: 10,
              width: 14,
              height: 14,
              borderBottom: "2px solid var(--indigo-900)",
              borderRight: "2px solid var(--indigo-900)",
            }}
          />

          <input
            id="dataset-upload-input"
            name="dataset_file"
            ref={inputRef}
            type="file"
            accept=".csv,.xlsx"
            style={{ display: "none" }}
            onChange={(e) => {
              void handleFile(e.target.files?.[0]);
              e.target.value = "";
            }}
          />

          <div
            style={{
              width: 56,
              height: 56,
              borderRadius: 10,
              background: "var(--indigo-900)",
              color: "var(--surface-canvas)",
              display: "inline-flex",
              alignItems: "center",
              justifyContent: "center",
              marginBottom: 16,
            }}
          >
            <UploadCloud size={26} />
          </div>

          <h2 style={{ margin: "0 0 8px", fontSize: "1.3rem", fontWeight: 700, color: "var(--ink-primary)" }}>
            {uploading ? "Uploading file..." : "Drop your CSV or Excel file"}
          </h2>

          <p
            style={{
              margin: "0 0 24px",
              fontSize: "0.84rem",
              fontWeight: 500,
              fontFamily: "var(--font-mono)",
              color: "var(--ink-secondary)",
            }}
          >
            MAX {health?.max_upload_mb ?? health?.max_file_size_mb ?? 100} MB · {(health?.max_rows ?? 500000).toLocaleString()} ROWS · CSV / XLSX
          </p>

          <input
            id="recipe-upload-input"
            name="recipe_file"
            ref={recipeInputRef}
            type="file"
            accept=".json,application/json"
            style={{ display: "none" }}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) {
                setError(null);
                setRecipeFile(f);
              }
              e.target.value = "";
            }}
          />

          <div style={{ display: "flex", flexDirection: "column", gap: 10, maxWidth: 300, margin: "0 auto" }}>
            <button
              type="button"
              disabled={uploading}
              className="dj-btn dj-btn-primary"
              onClick={() => inputRef.current?.click()}
              style={{ width: "100%", padding: "11px 18px", fontSize: "0.92rem" }}
            >
              <FileSpreadsheet size={16} />
              Browse File
            </button>
            <button
              type="button"
              disabled={uploading}
              className="dj-btn"
              onClick={handleSample}
              title="Start a fresh sample without attached cleaning rules"
              style={{ width: "100%", padding: "10px 16px", fontSize: "0.88rem", containerType: "inline-size" }}
            >
              <Shuffle size={15} color="var(--slate-700)" style={{ flexShrink: 0 }} />
              {/* Reserve the icon and gap on narrow screens without wrapping the label. */}
              <span style={{ fontSize: "min(1em, calc((100cqi - 22px) / 16.5))", lineHeight: "16px" }}>
                Try Random Sample (CSV / XLSX)
              </span>
            </button>
            {recipeFile ? (
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 8,
                  padding: "6px 11px",
                  borderRadius: 6,
                  background: "var(--surface-elevated)",
                  border: "1px solid var(--border-strong)",
                  fontSize: "0.8rem",
                  color: "var(--ink-primary)",
                }}
              >
                <span style={{ display: "inline-flex", alignItems: "center", gap: 6, minWidth: 0 }}>
                  <FileJson size={14} color="var(--indigo-900)" style={{ flexShrink: 0 }} />
                  <span style={{ fontFamily: "var(--font-mono)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                    {recipeFile.name}
                  </span>
                </span>
                <button
                  type="button"
                  disabled={uploading}
                  onClick={() => { setRecipeFile(null); setError(null); }}
                  aria-label="Remove cleaning rules"
                  style={{ border: "none", background: "transparent", color: "var(--ink-secondary)", cursor: "pointer", padding: 2, display: "inline-flex" }}
                >
                  <X size={14} />
                </button>
              </div>
            ) : (
              <button
                type="button"
                disabled={uploading}
                className="dj-btn"
                onClick={() => recipeInputRef.current?.click()}
                title="Apply saved cleaning rules to matching columns in your next upload"
                style={{
                  width: "100%",
                  padding: "7px 14px",
                  fontSize: "0.8rem",
                  color: "var(--ink-secondary)",
                }}
              >
                <FileJson size={14} color="var(--slate-700)" />
                Attach Cleaning Rules (.json)
              </button>
            )}
          </div>

          {error && (
            <div
              role="alert"
              className="dj-badge-attention"
              style={{
                marginTop: 18,
                padding: "9px 14px",
                borderRadius: 6,
                fontSize: "0.85rem",
                fontWeight: 600,
              }}
            >
              {error}
            </div>
          )}

          <div
            style={{
              marginTop: 26,
              paddingTop: 16,
              borderTop: "1px solid var(--border)",
              display: "inline-flex",
              alignItems: "center",
              gap: 7,
              fontSize: "0.82rem",
              color: "var(--ink-secondary)",
            }}
          >
            <Lock size={14} color="var(--slate-700)" />
            Your original file stays untouched
          </div>
        </div>
      </section>

      {/* Multi-Sheet Excel Worksheet Selector Modal */}
      {pendingXlsxFile && workbookSheets.length > 1 && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="worksheet-picker-title"
          style={{
            position: "fixed",
            inset: 0,
            zIndex: 70,
            background: "rgba(24, 24, 44, 0.48)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            padding: 20,
          }}
        >
          <div
            className="dj-surface-paper"
            style={{
              width: "100%",
              maxWidth: 560,
              maxHeight: "100%",
              overflowY: "auto",
              overflowWrap: "anywhere",
              padding: "22px 24px",
              display: "flex",
              flexDirection: "column",
              gap: 16,
              background: "var(--surface-paper)",
              border: "1.5px solid var(--indigo-900)",
              boxShadow: "0 18px 42px rgba(24, 24, 44, 0.22)",
            }}
          >
            <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: 12 }}>
              <div>
                <div className="dj-eyebrow" style={{ marginBottom: 4 }}>MULTI-SHEET WORKBOOK</div>
                <h3 id="worksheet-picker-title" style={{ margin: 0, fontSize: "1.18rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                  Select Worksheets to Clean
                </h3>
                <div style={{ fontSize: "0.84rem", color: "var(--ink-secondary)", marginTop: 3 }}>
                  {pendingXlsxFile.name} · {workbookSheets.length} tabular sheets detected
                </div>
              </div>
              <button
                type="button"
                onClick={() => {
                  setPendingXlsxFile(null);
                  setWorkbookSheets([]);
                }}
                aria-label="Close worksheet picker"
                disabled={uploading}
                style={{ border: "none", background: "transparent", color: "var(--ink-secondary)", cursor: "pointer", padding: 4 }}
              >
                <X size={18} />
              </button>
            </div>

            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10, flexWrap: "wrap" }}>
              <span style={{ fontSize: "0.82rem", color: "var(--ink-secondary)" }}>
                Unselected tabs are preserved in XLSX exports.
              </span>
              <div style={{ display: "flex", gap: 8 }}>
                <button
                  type="button"
                  className="dj-btn"
                  style={{ minHeight: 28, padding: "3px 10px", fontSize: "0.78rem" }}
                  onClick={() => setSelectedSheets(workbookSheets.map((s) => s.sheet_name))}
                  disabled={uploading}
                >
                  Select All
                </button>
                <button
                  type="button"
                  className="dj-btn"
                  style={{ minHeight: 28, padding: "3px 10px", fontSize: "0.78rem" }}
                  onClick={() => {
                    const rec = workbookSheets.filter((s) => s.is_recommended).map((s) => s.sheet_name);
                    setSelectedSheets(rec.length > 0 ? rec : [workbookSheets[0].sheet_name]);
                  }}
                  disabled={uploading}
                >
                  Recommended
                </button>
              </div>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 8, maxHeight: 290, overflowY: "auto" }}>
              {workbookSheets.map((ws) => {
                const checked = selectedSheets.includes(ws.sheet_name);
                return (
                  <label
                    key={ws.sheet_name}
                    style={{
                      display: "flex",
                      alignItems: "flex-start",
                      gap: 12,
                      padding: "11px 13px",
                      borderRadius: 6,
                      background: checked ? "var(--surface-elevated)" : "var(--surface-canvas)",
                      border: checked ? "1.5px solid var(--indigo-900)" : "1px solid var(--border)",
                      cursor: "pointer",
                    }}
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      disabled={uploading}
                      onChange={() => toggleSheet(ws.sheet_name)}
                      style={{ marginTop: 3, accentColor: "var(--indigo-900)", width: 15, height: 15, cursor: "pointer" }}
                    />
                    <div style={{ minWidth: 0, flex: 1 }}>
                      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
                        <div style={{ display: "flex", alignItems: "center", gap: 7, flexWrap: "wrap" }}>
                          <span style={{ fontWeight: 700, fontSize: "0.92rem", color: "var(--ink-primary)" }}>
                            {ws.sheet_name}
                          </span>
                          {ws.is_recommended && (
                            <span className="dj-badge dj-badge-indigo" style={{ fontSize: "0.7rem" }}>
                              Recommended
                            </span>
                          )}
                        </div>
                        <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.78rem", color: "var(--ink-secondary)" }}>
                          {ws.row_count.toLocaleString()} rows · {ws.col_count} cols
                        </span>
                      </div>
                      {ws.preview_columns.length > 0 && (
                        <div
                          style={{
                            marginTop: 4,
                            fontFamily: "var(--font-mono)",
                            fontSize: "0.74rem",
                            color: "var(--ink-muted)",
                            overflow: "hidden",
                            textOverflow: "ellipsis",
                            whiteSpace: "nowrap",
                          }}
                        >
                          Columns: {ws.preview_columns.join(", ")}
                        </div>
                      )}
                    </div>
                  </label>
                );
              })}
            </div>

            <div style={{ display: "flex", alignItems: "center", justifyContent: "flex-end", gap: 10, paddingTop: 6, flexWrap: "wrap" }}>
              <button
                type="button"
                className="dj-btn"
                disabled={uploading}
                onClick={() => {
                  setPendingXlsxFile(null);
                  setWorkbookSheets([]);
                }}
              >
                Cancel
              </button>
              <button
                type="button"
                className="dj-btn dj-btn-primary"
                disabled={selectedSheets.length === 0 || uploading}
                onClick={() => void handleConfirmSheetsUpload()}
              >
                <Check size={15} />
                <span>
                  {uploading
                    ? "Starting..."
                    : `Clean Selected (${selectedSheets.length})`}
                </span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
