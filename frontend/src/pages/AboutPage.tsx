import React, { useState } from "react";
import {
  Activity,
  ArrowRight,
  ChevronDown,
  ChevronRight,
  Cpu,
  Layers,
  ShieldCheck,
  UploadCloud,
} from "lucide-react";
import { METRICS_PATH } from "../api/client";
import { BrandLogo } from "../components/BrandLogo";
import type { HealthInfo } from "../types";

interface AboutPageProps {
  health: HealthInfo | null;
  onGoToDashboard?: () => void;
}

const CodeTag: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <code
    style={{
      fontFamily: "var(--font-mono)",
      fontSize: "0.86em",
      background: "var(--surface-subtle)",
      color: "var(--ink-primary)",
      padding: "1px 5px",
      borderRadius: 4,
    }}
  >
    {children}
  </code>
);

const SAFETY_GUARANTEES = [
  {
    code: "GUARD 01",
    title: "What AI Providers Receive",
    desc: "Cleaning plans omit sample rows and sample values. Profiles can include up to five frequent values per column. Assistant requests can include your question, computed results and examples of changes.",
  },
  {
    code: "GUARD 02",
    title: "Number and Date Checks",
    desc: "By default, conversion stops if more than 5% of observed values fail to parse. The cleaner flags mixed currencies and keeps their original units.",
  },
  {
    code: "GUARD 03",
    title: "Category Review",
    desc: "Fuzzy matching keeps labels such as Warehouse 1 and Warehouse 2 distinct. You can approve a suggested abbreviation like eng → Engineering or keep both labels.",
  },
  {
    code: "GUARD 04",
    title: "Estimates You Can Inspect",
    desc: "The grid marks estimated cells and shows the method recorded in imputed_cells.json. Automatic imputation skips protected identifiers. Estimates still carry a penalty in the quality score.",
  },
];

const PIPELINE_STAGES = [
  {
    step: "01",
    title: "Read the File",
    module: "profiler.py",
    desc: "Detect CSV encoding and delimiters or choose worksheets from an Excel file. The reader checks for title rows, multi-level headers and summary footers.",
  },
  {
    step: "02",
    title: "Profile Columns",
    module: "profiler.py",
    desc: "Identify data types, missing tokens, protected IDs and correlations. Boolean detection recognizes trailing punctuation in values such as “True.” and “False.”",
  },
  {
    step: "03",
    title: "Plan the Cleanup",
    module: "ai_provider.py",
    desc: "Use a configured AI provider or local rules. Residual issues can trigger a second pass. Attach Cleaning Rules (.json) to reuse saved steps with the same safety checks.",
  },
  {
    step: "04",
    title: "Apply Checked Steps",
    module: "orchestrator.py · operations.py",
    desc: "Five safety tiers govern planned changes. The registry runs Python handlers on a working copy. A positive count can recover a missing flag when at least 99% of observed flags for positive counts are true.",
  },
  {
    step: "05",
    title: "Verify the Result",
    module: "operations.py · stats_engine.py",
    desc: "Pandera checks the output schema, including types, nullability and protected ID formatting. The Verification Assistant uses Python calculations and operation logs to answer questions.",
  },
];

const BENCHMARK_RESULTS = [
  {
    name: "1. HR Workforce Table",
    score: "86.8 → 97.4",
    checks: "24/24 Pandera",
    highlight: "Parsed written numbers, kept HR and IT, and flagged dummy contacts",
  },
  {
    name: "2. Financial & Accounting Ledger",
    score: "82.7 → 95.0",
    checks: "22/22 Pandera",
    highlight: "Parsed accounting negatives and $2.5M, estimated a formula error and preserved mixed currencies",
  },
  {
    name: "3. E-Commerce & CRM Export",
    score: "87.7 → 97.9",
    checks: "26/26 Pandera",
    highlight: "Unified vendor names, removed two duplicates and preserved ZIP codes",
  },
  {
    name: "4. Warehouse & Inventory Ops",
    score: "90.0 → 100.0",
    checks: "16/16 Pandera",
    highlight: "Kept numbered warehouses and lettered suppliers distinct and parsed day-first dates",
  },
  {
    name: "5. BI Multi-Sheet Excel Workbook",
    score: "75.5 → 100.0",
    checks: "19/19 Pandera",
    highlight: "Selected Raw_Data and removed the title banner and Grand Total footer",
  },
  {
    name: "6. 15%-Masked Imputation Benchmark",
    score: "80.9 → 98.6",
    checks: "13/13 Pandera",
    highlight: "Linear fitting estimated all 15 hidden values. All 385 observed cells stayed unchanged.",
  },
];

const TECH_STACK_GROUPS = [
  {
    code: "01",
    title: "Backend API & Persistence",
    items: [
      "Python + FastAPI + Uvicorn",
      "Pydantic & Pydantic Settings",
      "httpx (optional Groq, Gemini and OpenRouter requests)",
      "python-multipart & python-dotenv",
      "SQLite (sessions, logs, flags, chat, undo and redo)",
      "PyArrow (Parquet storage) and DuckDB (grid queries)",
    ],
  },
  {
    code: "02",
    title: "Data, ML & Schema Contracts",
    items: [
      "pandas and NumPy (profiling and linear fits)",
      "scikit-learn (IsolationForest, KNNImputer, Ridge, IterativeImputer)",
      "Pandera (dynamic DataFrameSchema verification)",
      "OpenPyXL (multi-sheet .xlsx parsing & export)",
      "pyjanitor (collapse_levels & clean_names)",
    ],
  },
  {
    code: "03",
    title: "Text, Dates, Entities & Frontend",
    items: [
      "ftfy & charset-normalizer",
      "RapidFuzz & cleanco",
      "dateparser, phonenumbers, pycountry, email-validator, word2number",
      "React 18, TypeScript, Vite & Lucide React",
      "pytest (93 tests across 8 test files)",
    ],
  },
];

const REGISTRY_OPS = [
  "standardize_missing_tokens",
  "trim_whitespace",
  "normalize_case",
  "drop_empty_rows",
  "drop_empty_columns",
  "drop_unnamed_index_columns",
  "remove_exact_duplicates",
  "deduplicate_by_id",
  "cast_numeric",
  "standardize_dates",
  "standardize_booleans",
  "standardize_categories",
  "canonicalize_fuzzy_categories",
  "standardize_entities",
  "validate_cross_column_rules",
  "impute_missing",
  "extract_year_range",
  "flag_near_duplicates",
  "flag_outliers",
  "flag_multivariate_anomalies",
  "cap_outliers",
  "set_cell_value",
  "replace_values",
  "rename_column",
  "delete_rows",
];

export const AboutPage: React.FC<AboutPageProps> = ({ health, onGoToDashboard }) => {
  const [showOps, setShowOps] = useState(false);
  const maxMb = health?.max_upload_mb ?? health?.max_file_size_mb ?? 100;
  const maxRows = (health?.max_rows ?? 500000).toLocaleString();

  return (
    <div>
      {/* Band 1: Plain-English Overview & CTA */}
      <section className="dj-page-band dj-dot-canvas">
        <div
          className="dj-band-inner"
          style={{
            paddingTop: 38,
            paddingBottom: 38,
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))",
            gap: 36,
            alignItems: "center",
          }}
        >
          <div>
            <div style={{ display: "inline-flex", alignItems: "center", gap: 10, marginBottom: 14 }}>
              <BrandLogo size={34} />
              <span className="dj-eyebrow" style={{ fontSize: "0.82rem" }}>
                HOW THE DATA JANITOR WORKS
              </span>
            </div>
            <h1
              style={{
                margin: "0 0 12px",
                fontSize: "clamp(1.95rem, 2.9vw, 2.55rem)",
                letterSpacing: "-0.028em",
                lineHeight: 1.12,
                color: "var(--ink-primary)",
              }}
            >
              See what changed in your spreadsheet.
            </h1>
            <p
              style={{
                margin: 0,
                color: "var(--ink-secondary)",
                fontSize: "1.02rem",
                lineHeight: 1.65,
                maxWidth: 640,
              }}
            >
              Upload a CSV or XLSX file up to {maxMb} MB with up to {maxRows} rows per sheet.
              The Data Janitor saves the original file and cleans a separate copy of each selected
              worksheet. Compare modified, estimated and flagged cells in the grid.
            </p>
          </div>

          <div
            style={{
              background: "var(--surface-paper)",
              border: "1px solid var(--border-strong)",
              borderLeft: "3px solid var(--indigo-900)",
              borderRadius: 8,
              padding: "22px 24px",
              display: "flex",
              flexDirection: "column",
              alignItems: "flex-start",
              gap: 14,
            }}
          >
            <div style={{ fontSize: "0.95rem", color: "var(--ink-secondary)", lineHeight: 1.6 }}>
              Edit a cell, replace matching values or select a header to rename a column. Undo or redo edits before
              exporting CSV, XLSX, Parquet or JSON. Download a Markdown or JSON proof report
              and use Export Rules (.json) to save cleaning rules for future files.
            </div>
            {onGoToDashboard && (
              <button
                type="button"
                className="dj-btn dj-btn-primary"
                onClick={onGoToDashboard}
                style={{ minHeight: 42, padding: "10px 20px", fontSize: "0.94rem" }}
              >
                <UploadCloud size={17} />
                Upload a Dataset
                <ArrowRight size={16} />
              </button>
            )}
          </div>
        </div>
      </section>

      {/* Band 2: Core Safety Guarantees */}
      <section className="dj-page-band" style={{ background: "var(--surface-paper)" }}>
        <div className="dj-band-inner" style={{ paddingTop: 30, paddingBottom: 32 }}>
          <div className="dj-eyebrow" style={{ marginBottom: 6 }}>DATA SAFEGUARDS</div>
          <h2 style={{ margin: "0 0 20px", fontSize: "1.34rem", fontWeight: 700, color: "var(--ink-primary)" }}>
            How the cleaner handles uncertain values
          </h2>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))",
              gap: 18,
            }}
          >
            {SAFETY_GUARANTEES.map((g) => (
              <div
                key={g.code}
                style={{
                  background: "var(--surface-elevated)",
                  border: "1px solid var(--border)",
                  borderTop: "3px solid var(--indigo-900)",
                  borderRadius: 8,
                  padding: "20px 22px",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
                  <span
                    className="dj-badge dj-badge-indigo"
                    style={{ fontFamily: "var(--font-mono)", fontSize: "0.75rem", padding: "3px 8px" }}
                  >
                    {g.code}
                  </span>
                </div>
                <h3 style={{ margin: "0 0 6px", fontSize: "1.05rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                  {g.title}
                </h3>
                <p style={{ margin: 0, fontSize: "0.9rem", color: "var(--ink-secondary)", lineHeight: 1.56 }}>
                  {g.desc}
                </p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Band 3: Five-Stage Neuro-Symbolic Pipeline + 25-Operation Registry */}
      <section className="dj-page-band" style={{ background: "var(--surface-canvas)" }}>
        <div className="dj-band-inner" style={{ paddingTop: 32, paddingBottom: 34 }}>
          <div className="dj-eyebrow" style={{ marginBottom: 6 }}>HOW THE PIPELINE WORKS</div>
          <h2 style={{ margin: "0 0 20px", fontSize: "1.34rem", fontWeight: 700, color: "var(--ink-primary)" }}>
            From upload to verification
          </h2>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
              gap: 16,
              background: "var(--surface-paper)",
              border: "1px solid var(--border-strong)",
              borderRadius: 8,
              padding: "22px 20px",
            }}
          >
            {PIPELINE_STAGES.map((item) => (
              <div
                key={item.step}
                style={{
                  display: "flex",
                  flexDirection: "column",
                  gap: 7,
                  paddingRight: 6,
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <span
                    style={{
                      width: 30,
                      height: 30,
                      borderRadius: 6,
                      background: "var(--indigo-900)",
                      color: "var(--surface-canvas)",
                      fontFamily: "var(--font-mono)",
                      fontSize: "0.82rem",
                      fontWeight: 700,
                      display: "inline-flex",
                      alignItems: "center",
                      justifyContent: "center",
                      flexShrink: 0,
                    }}
                  >
                    {item.step}
                  </span>
                  <div style={{ flex: 1, height: 1, background: "var(--border-strong)" }} />
                </div>
                <strong style={{ fontSize: "1.02rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                  {item.title}
                </strong>
                <span
                  style={{
                    fontFamily: "var(--font-mono)",
                    fontSize: "0.74rem",
                    color: "var(--slate-700)",
                    fontWeight: 600,
                  }}
                >
                  {item.module}
                </span>
                <span style={{ fontSize: "0.87rem", color: "var(--ink-secondary)", lineHeight: 1.5 }}>
                  {item.desc}
                </span>
              </div>
            ))}
          </div>

          <div style={{ marginTop: 16 }}>
            <button
              type="button"
              className="dj-btn"
              onClick={() => setShowOps((v) => !v)}
              style={{ minHeight: 36, padding: "6px 14px", fontSize: "0.88rem" }}
            >
              {showOps ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
              Approved Operation Registry ({REGISTRY_OPS.length})
            </button>
            {showOps && (
              <div style={{ display: "flex", flexWrap: "wrap", gap: 7, marginTop: 12 }}>
                {REGISTRY_OPS.map((op) => (
                  <span
                    key={op}
                    className="dj-badge dj-badge-slate"
                    style={{ fontFamily: "var(--font-mono)", fontSize: "0.78rem", padding: "4px 9px" }}
                  >
                    {op}
                  </span>
                ))}
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Band 4: Observability & Verified Benchmark Results */}
      <section className="dj-page-band" style={{ background: "var(--surface-paper)" }}>
        <div className="dj-band-inner" style={{ paddingTop: 32, paddingBottom: 34 }}>
          <div className="dj-eyebrow" style={{ marginBottom: 6 }}>OBSERVABILITY &amp; VERIFIED BENCHMARKS</div>
          <h2 style={{ margin: "0 0 20px", fontSize: "1.34rem", fontWeight: 700, color: "var(--ink-primary)" }}>
            Six benchmark datasets
          </h2>

          {/* Verified Benchmark Aggregate KPIs */}
          <div className="dj-kpi-ledger" style={{ marginBottom: 24 }}>
            {[
              {
                label: "Mean Quality Score",
                value: "83.93 → 98.15",
                sub: "+14.22 points on average",
              },
              {
                label: "Observed Value Checks",
                value: "100.0%",
                sub: "No unintended changes detected by the benchmark",
              },
              {
                label: "Pandera Contract Pass",
                value: "100.0%",
                sub: "6 of 6 datasets · 353.03 ms mean runtime",
              },
              {
                label: "Masked Imputation",
                value: "MAE 2.0240",
                sub: "RMSE 2.6101 · linear fit on observed pairs",
              },
            ].map((kpi) => (
              <div key={kpi.label} className="dj-kpi-segment">
                <div className="dj-eyebrow" style={{ color: "var(--ink-primary)", fontSize: "0.78rem" }}>
                  {kpi.label}
                </div>
                <div
                  style={{
                    fontSize: "1.45rem",
                    fontWeight: 700,
                    fontFamily: "var(--font-mono)",
                    color: "var(--ink-primary)",
                    letterSpacing: "-0.02em",
                  }}
                >
                  {kpi.value}
                </div>
                <div style={{ fontSize: "0.83rem", color: "var(--ink-secondary)", lineHeight: 1.45 }}>
                  {kpi.sub}
                </div>
              </div>
            ))}
          </div>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 290px), 1fr))",
              gap: 28,
            }}
          >
            {/* Runtime Telemetry & API Endpoints */}
            <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <Activity size={18} color="var(--indigo-900)" />
                <h3 style={{ margin: 0, fontSize: "1.08rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                  Progress, History &amp; Audit Reports
                </h3>
              </div>

              <div
                style={{
                  background: "var(--surface-elevated)",
                  border: "1px solid var(--border)",
                  borderRadius: 8,
                  padding: "16px 18px",
                  display: "flex",
                  flexDirection: "column",
                  gap: 12,
                  fontSize: "0.9rem",
                  color: "var(--ink-secondary)",
                  lineHeight: 1.55,
                }}
              >
                <div>
                  <strong style={{ color: "var(--ink-primary)" }}>Live progress</strong>{" "}
                  uses Server-Sent Events (SSE) to stream cleaning stages. If the stream fails, the
                  browser polls for status. SQLite stores run times, provider attempts, token
                  counts, safety checks and Pandera results.
                </div>
                <div>
                  The <strong style={{ color: "var(--ink-primary)" }}>History</strong>{" "}
                  telemetry bar reads <CodeTag>{METRICS_PATH}</CodeTag> for dataset counts,
                  average quality gain, latency, token usage, fallback rate and safety blocks.
                  Expand Planning Modes to compare AI runs with local and saved-rule runs.
                </div>
                <div>
                  <strong style={{ color: "var(--ink-primary)" }}>Linear imputation</strong>{" "}
                  requires at least 30 observed pairs, |r| ≥ 0.99 and a predictor with at least
                  90% coverage. Predictions use the target’s observed decimal precision. The audit
                  records <CodeTag>linear_relation</CodeTag> for these estimates and{" "}
                  <CodeTag>cross_column_rule</CodeTag> for flags recovered from counts.
                </div>
              </div>
            </div>

            {/* 6-Domain Benchmark Table */}
            <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <ShieldCheck size={18} color="var(--indigo-900)" />
                <h3 style={{ margin: 0, fontSize: "1.08rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                  Benchmark results (<CodeTag>benchmark_report.json</CodeTag>)
                </h3>
              </div>

              <div
                style={{
                  background: "var(--surface-elevated)",
                  border: "1px solid var(--border)",
                  borderRadius: 8,
                  overflowX: "auto",
                }}
              >
                <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.84rem" }}>
                  <thead>
                    <tr
                      style={{
                        borderBottom: "1.5px solid var(--border-strong)",
                        background: "var(--surface-row-alt)",
                        textAlign: "left",
                        color: "var(--ink-secondary)",
                        fontSize: "0.77rem",
                      }}
                    >
                      <th style={{ padding: "9px 12px" }}>Benchmark</th>
                      <th style={{ padding: "9px 10px" }}>Score</th>
                      <th style={{ padding: "9px 10px" }}>Contract</th>
                    </tr>
                  </thead>
                  <tbody>
                    {BENCHMARK_RESULTS.map((b, idx) => (
                      <tr
                        key={b.name}
                        style={{
                          borderBottom:
                            idx === BENCHMARK_RESULTS.length - 1 ? "none" : "1px solid var(--border)",
                        }}
                      >
                        <td style={{ padding: "9px 12px" }}>
                          <div style={{ fontWeight: 700, color: "var(--ink-primary)" }}>{b.name}</div>
                          <div style={{ fontSize: "0.78rem", color: "var(--ink-secondary)", marginTop: 2 }}>
                            {b.highlight}
                          </div>
                        </td>
                        <td
                          style={{
                            padding: "9px 10px",
                            fontFamily: "var(--font-mono)",
                            fontWeight: 700,
                            whiteSpace: "nowrap",
                            color: "var(--ink-primary)",
                          }}
                        >
                          {b.score}
                        </td>
                        <td style={{ padding: "9px 10px", whiteSpace: "nowrap" }}>
                          <span className="dj-badge dj-badge-slate" style={{ fontFamily: "var(--font-mono)" }}>
                            {b.checks}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Band 5: Verified Tech Stack & CTA */}
      <section style={{ background: "var(--surface-canvas)" }}>
        <div className="dj-band-inner" style={{ paddingTop: 32, paddingBottom: 38 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 6 }}>
            <Cpu size={15} color="var(--slate-700)" />
            <div className="dj-eyebrow">VERIFIED TECH STACK</div>
          </div>
          <h2 style={{ margin: "0 0 20px", fontSize: "1.34rem", fontWeight: 700, color: "var(--ink-primary)" }}>
            Libraries and runtimes
          </h2>

          <div className="dj-cap-grid" style={{ marginBottom: 24 }}>
            {TECH_STACK_GROUPS.map((grp) => (
              <div
                key={grp.code}
                style={{
                  padding: "22px 24px",
                  background: "var(--surface-elevated)",
                }}
              >
                <div style={{ display: "flex", alignItems: "baseline", gap: 9, marginBottom: 12 }}>
                  <span
                    style={{
                      fontFamily: "var(--font-mono)",
                      fontSize: "0.84rem",
                      fontWeight: 700,
                      color: "var(--slate-700)",
                    }}
                  >
                    {grp.code}
                  </span>
                  <strong style={{ fontSize: "1.04rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                    {grp.title}
                  </strong>
                </div>
                <ul
                  style={{
                    margin: 0,
                    paddingLeft: 18,
                    display: "flex",
                    flexDirection: "column",
                    gap: 6,
                    fontSize: "0.89rem",
                    color: "var(--ink-secondary)",
                    lineHeight: 1.5,
                  }}
                >
                  {grp.items.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </div>
            ))}
          </div>

          {onGoToDashboard && (
            <div
              style={{
                padding: "16px 20px",
                borderRadius: 8,
                background: "var(--surface-paper)",
                border: "1px solid var(--border-strong)",
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                flexWrap: "wrap",
                gap: 12,
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <Layers size={18} color="var(--indigo-900)" />
                <span style={{ fontSize: "0.96rem", fontWeight: 600, color: "var(--ink-primary)" }}>
                  Try the sample employee CSV or upload your own file.
                </span>
              </div>
              <button
                type="button"
                className="dj-btn dj-btn-primary"
                onClick={onGoToDashboard}
                style={{ minHeight: 40, padding: "8px 18px", fontSize: "0.9rem" }}
              >
                Go to Dashboard
                <ArrowRight size={15} />
              </button>
            </div>
          )}
        </div>
      </section>
    </div>
  );
};
