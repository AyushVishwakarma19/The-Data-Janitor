import React, { useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  FileText,
  HelpCircle,
  Info,
  Shield,
  Sparkles,
  Wrench,
  X,
} from "lucide-react";
import { api } from "../api/client";
import type {
  FlagCategory,
  FlaggedIssue,
  ManualOperationPayload,
  OperationLogEntry,
  SessionOverview,
} from "../types";

const FLAG_CATEGORY_META: Record<
  FlagCategory,
  { label: string; badgeClass: string; borderColor: string }
> = {
  needs_review: {
    label: "Needs Your Review",
    badgeClass: "dj-badge-attention",
    borderColor: "var(--espresso-accent)",
  },
  kept_as_is: {
    label: "Unusual Values Kept Safe",
    badgeClass: "dj-badge-taupe",
    borderColor: "var(--taupe-accent)",
  },
  protected_skip: {
    label: "Skipped to Protect Accuracy",
    badgeClass: "dj-badge-slate",
    borderColor: "var(--slate-700)",
  },
};

function resolveFlagCategory(fl: FlaggedIssue): FlagCategory {
  if (fl.category && fl.category in FLAG_CATEGORY_META) {
    return fl.category;
  }
  if (
    fl.issue_type === "statistical_outlier" ||
    fl.issue_type === "multivariate_anomaly" ||
    fl.issue_type === "near_duplicate"
  ) {
    return "kept_as_is";
  }
  if (
    fl.issue_type.startsWith("safety_") ||
    fl.issue_type === "protected_column" ||
    fl.issue_type === "mixed_currencies" ||
    fl.issue_type === "lossy_numeric_cast_refused" ||
    fl.issue_type === "lossy_date_cast_refused" ||
    fl.issue_type === "protected_imputation_skipped" ||
    fl.issue_type === "high_missingness"
  ) {
    return "protected_skip";
  }
  return "needs_review";
}

interface QualityDashboardProps {
  overview: SessionOverview;
  mutationBusy?: boolean;
  onApplyOperation?: (payload: ManualOperationPayload) => Promise<void> | void;
  onDismissFlag?: (flagId: string) => Promise<void> | void;
  onDismissAllFlags?: () => Promise<void> | void;
  onDismissAbbreviation?: (suggestionId: string) => Promise<void> | void;
  onNavigateGrid?: (
    filterMode?: "all" | "missing" | "flagged" | "changed" | "imputed",
    opts?: { column?: string; row?: number; search?: string }
  ) => void;
}

function describeCleaningStatus(
  status?: string,
  detailedStatus?: string | null,
  needsReviewCount = 0
): {
  title: string;
  subtitle: string;
  badgeLabel: string;
} {
  if (status === "action_needed" || status === "processing_failed") {
    return {
      title: "Needs Attention — Check Issues Before Export",
      subtitle:
        "Review the audit log and schema checks below before downloading.",
      badgeLabel: "Action Needed",
    };
  }
  if (needsReviewCount === 0 && (detailedStatus === "cleaned_with_unresolved_issues" || detailedStatus === "requires_review")) {
    return {
      title: "Ready to export with notes",
      subtitle: "Check the remaining blanks, estimates and review notes below before using this sheet.",
      badgeLabel: "Ready · Items Noted",
    };
  }
  if (needsReviewCount === 0) {
    return {
      title: "Clean & Ready to Export",
      subtitle:
        "No active flags, missing cells or estimates remain on this sheet.",
      badgeLabel: "Ready to Export",
    };
  }
  const plural = needsReviewCount === 1 ? "" : "s";
  return {
    title: `Clean & Ready — ${needsReviewCount} Item${plural} to Check`,
    subtitle: `Safe to export now. ${needsReviewCount} flagged item${plural} below may need a quick look.`,
    badgeLabel: `Ready · ${needsReviewCount} to Check`,
  };
}

function formatUserDomainLabel(domain?: string): string {
  if (!domain) return "";
  return domain.replace(/\s*\(Deterministic Analysis\)/i, "").trim();
}

function classifyOperationOutcome(log: OperationLogEntry): {
  label: string;
  badgeClass: string;
} {
  if (log.status === "failed") return { label: "Failed", badgeClass: "dj-badge-attention" };
  if (log.status === "skipped") return { label: "Left Untouched", badgeClass: "dj-badge-neutral" };
  if (
    log.status === "flagged" ||
    log.operation === "flag_outliers" ||
    log.operation === "flag_near_duplicates"
  ) {
    return { label: "Flagged Only", badgeClass: "dj-badge-taupe" };
  }
  if (log.operation === "impute_missing") {
    return { label: "Estimated", badgeClass: "dj-badge-slate" };
  }
  if (
    log.operation === "remove_exact_duplicates" ||
    log.operation === "deduplicate_by_id" ||
    log.operation === "drop_empty_rows" ||
    log.operation === "drop_empty_columns" ||
    log.operation === "drop_unnamed_index_columns" ||
    log.operation === "delete_rows"
  ) {
    return { label: "Rows/Cols Removed", badgeClass: "dj-badge-indigo" };
  }
  return { label: "Modified", badgeClass: "dj-badge-indigo" };
}

function formatOperationLabel(op: string): string {
  return op
    .split("_")
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

function explainColumnDisposition(
  cd: NonNullable<SessionOverview["column_disposition"]>[number]
): string {
  if (cd.remaining_missing === 0 && cd.imputed_count === 0 && cd.flagged_count === 0) {
    return `All ${cd.observed_count.toLocaleString()} cells are populated. No estimates or active flags remain.`;
  }
  const parts: string[] = [];
  if (cd.observed_count > 0) {
    parts.push(`${cd.observed_count.toLocaleString()} non-estimated value${cd.observed_count === 1 ? "" : "s"}`);
  }
  if (cd.imputed_count > 0) {
    const methods =
      cd.imputed_methods.length > 0 ? cd.imputed_methods.join(", ") : "statistical";
    parts.push(
      `${cd.imputed_count.toLocaleString()} estimated (${methods})`
    );
  }
  if (cd.remaining_missing > 0) {
    if (cd.missing_pct >= 45.0) {
      parts.push(
        `${cd.remaining_missing.toLocaleString()} left blank (${cd.missing_pct}%) because too few values were present`
      );
    } else {
      parts.push(
        `${cd.remaining_missing.toLocaleString()} left blank (${cd.missing_pct}%) rather than guessing`
      );
    }
  }
  if (cd.flagged_count > 0) {
    parts.push(`${cd.flagged_count.toLocaleString()} flagged for review`);
  }
  return parts.join("; ") + ".";
}

function formatTechnicalExecutionNote(summary: SessionOverview["summary"]): string {
  if (summary.ai_mode === "ai") {
    return "Cleaning plan generated with context-aware planning assistance and validated deterministically in Python.";
  }
  return "Executed via rule-based deterministic engine with full schema, identifier, and missingness safeguards.";
}

export const QualityDashboard: React.FC<QualityDashboardProps> = ({
  overview,
  mutationBusy = false,
  onApplyOperation,
  onDismissFlag,
  onDismissAllFlags,
  onDismissAbbreviation,
  onNavigateGrid,
}) => {
  const {
    before_quality: beforeQ,
    after_quality: afterQ,
    summary,
    operation_logs,
    flagged_issues,
  } = overview;
  const columnDisposition = overview.column_disposition || [];
  const abbreviationSuggestions = overview.abbreviation_suggestions || [];
  const exp = overview.export_summary;

  const defaultSelected =
    columnDisposition.find((c) => c.flagged_count > 0 || c.remaining_missing > 0 || c.imputed_count > 0)
      ?.column ?? columnDisposition[0]?.column ?? null;
  const [selectedColumn, setSelectedColumn] = useState<string | null>(defaultSelected);
  const [lowerTab, setLowerTab] = useState<"audit" | "flagged" | "technical">("audit");
  const [showAuditTech, setShowAuditTech] = useState(false);

  const originalRows = exp?.original_rows ?? beforeQ.row_count;
  const exportedRows = exp?.exported_rows ?? afterQ.row_count;
  const exactDupsRemoved = exp?.exact_duplicates_removed ?? 0;
  const remainingDups = exp?.remaining_duplicates ?? afterQ.duplicate_rows;
  const valuesCorrected = exp?.values_corrected ?? 0;
  const valuesEstimated =
    exp?.values_imputed ?? columnDisposition.reduce((acc, c) => acc + c.imputed_count, 0);
  const remainingMissing = exp?.remaining_missing ?? afterQ.missing_cells;
  const issuesFlagged = exp?.issues_flagged ?? flagged_issues.length;
  const cleaningStatus = exp?.cleaning_status ?? summary.cleaning_status;
  const detailedStatus = exp?.detailed_status ?? summary.detailed_status;
  const vproof = overview.verification_proof ?? exp?.verification_proof;
  const telemetry = overview.telemetry;
  const computedNeedsReviewCount = flagged_issues.filter(
    (f) => resolveFlagCategory(f) === "needs_review"
  ).length;
  const needsReviewCount = exp?.needs_review_count ?? computedNeedsReviewCount;
  const columnNames = new Set(columnDisposition.map((col) => col.column));
  const cellFlags = flagged_issues.filter((flag) => flag.row_index !== null && columnNames.has(flag.column));

  const statusMeta = describeCleaningStatus(cleaningStatus, detailedStatus, needsReviewCount);
  const cleanDomain = formatUserDomainLabel(overview.domain);
  const scoreDelta = Number((afterQ.data_quality_score - beforeQ.data_quality_score).toFixed(1));

  const estimationMethods = Array.from(
    new Set(columnDisposition.flatMap((c) => c.imputed_methods))
  );
  const highMissingCols = columnDisposition
    .filter((c) => c.missing_pct >= 45.0)
    .map((c) => c.column);
  const outlierFlagCount = flagged_issues.filter(
    (f) => f.issue_type === "statistical_outlier" || f.issue_type === "impossible_value"
  ).length;
  const otherFlagCount = Math.max(0, issuesFlagged - outlierFlagCount);

  const selectedColObj = selectedColumn
    ? columnDisposition.find((c) => c.column === selectedColumn) ?? columnDisposition[0] ?? null
    : columnDisposition[0] ?? null;
  const selectedFlaggedRows = new Set(cellFlags.filter((f) => f.column === selectedColObj?.column).map((f) => f.row_index)).size;

  const missingResolvedCount = Math.max(0, beforeQ.missing_cells - remainingMissing);
  const missingReductionPct =
    beforeQ.missing_cells > 0
      ? ((missingResolvedCount / beforeQ.missing_cells) * 100).toFixed(1)
      : "0.0";

  const segments = [
    {
      key: "fixed",
      title: "Fixed",
      icon: CheckCircle2,
      metric:
        valuesCorrected > 0
          ? `${valuesCorrected.toLocaleString()} ${valuesCorrected === 1 ? "fix" : "fixes"}`
          : `${exactDupsRemoved.toLocaleString()} ${exactDupsRemoved === 1 ? "row" : "rows"}`,
      subMetric:
        exactDupsRemoved > 0 && valuesCorrected > 0
          ? `+ ${exactDupsRemoved.toLocaleString()} duplicate ${exactDupsRemoved === 1 ? "row" : "rows"} removed`
          : `${summary.transformations_count} ${summary.transformations_count === 1 ? "step" : "steps"} applied`,
      desc:
        exactDupsRemoved > 0 && valuesCorrected > 0
          ? "Includes duplicate removal and value corrections across steps. A cell can change more than once."
          : exactDupsRemoved > 0
          ? `Removed ${exactDupsRemoved.toLocaleString()} exact duplicate ${exactDupsRemoved === 1 ? "row" : "rows"}.`
          : valuesCorrected > 0
          ? "Counts value corrections across steps. A cell can change more than once."
          : "No value corrections or exact duplicate removals recorded.",
      actionLabel: "View modified rows",
      filterMode: "changed" as const,
      enabled: valuesCorrected > 0,
    },
    {
      key: "estimated",
      title: "Estimated",
      icon: Sparkles,
      metric: `${valuesEstimated.toLocaleString()} ${valuesEstimated === 1 ? "cell" : "cells"}`,
      subMetric:
        estimationMethods.length > 0 ? `Method: ${estimationMethods.join(", ")}` : "0 cells filled in",
      desc:
        valuesEstimated > 0
          ? `Filled ${valuesEstimated.toLocaleString()} blank ${valuesEstimated === 1 ? "cell" : "cells"} (${
              estimationMethods.join(", ") || "statistical"
            }) and marked as estimates.`
          : "No cells are currently marked as estimates.",
      actionLabel: "Inspect estimated cells",
      filterMode: "imputed" as const,
      enabled: valuesEstimated > 0,
    },
    {
      key: "review",
      title: "Flagged Items",
      icon: AlertTriangle,
      metric: `${issuesFlagged.toLocaleString()} ${issuesFlagged === 1 ? "item" : "items"}`,
      subMetric:
        needsReviewCount > 0 && issuesFlagged > needsReviewCount
          ? `${needsReviewCount.toLocaleString()} to check · ${(issuesFlagged - needsReviewCount).toLocaleString()} kept safe`
          : issuesFlagged > 0
          ? `${outlierFlagCount.toLocaleString()} ${outlierFlagCount === 1 ? "outlier" : "outliers"} · ${otherFlagCount.toLocaleString()} other`
          : "No items flagged",
      desc:
        issuesFlagged > 0
          ? "Review cell and column warnings under Flagged Records."
          : "No active flags remain.",
      actionLabel: "Review flagged rows",
      filterMode: "flagged" as const,
      enabled: cellFlags.length > 0,
    },
    {
      key: "missing",
      title: "Still Missing",
      icon: HelpCircle,
      metric: `${remainingMissing.toLocaleString()} ${remainingMissing === 1 ? "cell" : "cells"}`,
      subMetric: `${afterQ.missing_pct}% of table cells`,
      desc:
        remainingMissing > 0
          ? `Left empty${
              highMissingCols.length > 0 ? ` in ${highMissingCols.join(", ")}` : ""
            } rather than guessing uncertain values.`
          : "Every cell in the cleaned table has a value.",
      actionLabel: "View missing rows",
      filterMode: "missing" as const,
      enabled: remainingMissing > 0,
    },
  ];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {/* 1. Executive Outcome Banner + Quality Index */}
      <div
        style={{
          background: "var(--indigo-900)",
          color: "var(--surface-canvas)",
          borderRadius: 8,
          padding: "20px 24px",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          flexWrap: "wrap",
          gap: 20,
        }}
      >
        <div style={{ minWidth: 0, flex: "1 1 420px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap", marginBottom: 8 }}>
            <span
              style={{
                fontFamily: "var(--font-mono)",
                fontSize: "0.75rem",
                fontWeight: 700,
                padding: "3px 9px",
                borderRadius: 4,
                background: "rgba(242, 233, 228, 0.14)",
                border: "1px solid rgba(242, 233, 228, 0.24)",
              }}
            >
              {statusMeta.badgeLabel.toUpperCase()}
            </span>
            {vproof && vproof.checks_total > 0 && (
              <span
                style={{
                  fontFamily: "var(--font-mono)",
                  fontSize: "0.74rem",
                  padding: "3px 8px",
                  borderRadius: 4,
                  background: "rgba(242, 233, 228, 0.08)",
                  border: "1px solid rgba(242, 233, 228, 0.18)",
                }}
              >
                CONTRACT: {vproof.checks_passed}/{vproof.checks_total} CHECKS{" "}
                {vproof.schema_valid ? "PASSED" : "FLAGGED"}
              </span>
            )}
            {cleanDomain && (
              <span style={{ fontSize: "0.82rem", opacity: 0.8 }}>{cleanDomain}</span>
            )}
          </div>
          <h2 style={{ margin: "0 0 5px", fontSize: "1.22rem", fontWeight: 700, color: "var(--surface-canvas)" }}>
            {statusMeta.title}
          </h2>
          <p style={{ margin: 0, fontSize: "0.9rem", opacity: 0.84, lineHeight: 1.5 }}>
            {statusMeta.subtitle}
          </p>
        </div>

        <div
          style={{
            minWidth: 235,
            paddingLeft: 22,
            borderLeft: "1px solid rgba(242, 233, 228, 0.2)",
          }}
        >
          <div style={{ fontFamily: "var(--font-mono)", fontSize: "0.74rem", opacity: 0.72, letterSpacing: "0.08em", fontWeight: 600 }}>
            QUALITY INDEX
          </div>
          <div style={{ display: "flex", alignItems: "baseline", gap: 10, marginTop: 4 }}>
            <span style={{ fontFamily: "var(--font-mono)", fontSize: "1.75rem", fontWeight: 700 }}>
              {afterQ.data_quality_score}
            </span>
            <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.86rem", opacity: 0.8 }}>
              /100 ({scoreDelta >= 0 ? "+" : ""}
              {scoreDelta} from {beforeQ.data_quality_score})
            </span>
          </div>
          <div
            style={{
              marginTop: 8,
              height: 5,
              borderRadius: 999,
              background: "rgba(242, 233, 228, 0.2)",
              overflow: "hidden",
            }}
          >
            <div
              style={{
                width: `${Math.min(100, Math.max(4, afterQ.data_quality_score))}%`,
                height: "100%",
                background: "var(--surface-canvas)",
              }}
            />
          </div>
        </div>
      </div>

      {/* 2. Four Balanced Quality Cards */}
      <div className="dj-kpi-ledger">
        {segments.map((seg) => {
          const Icon = seg.icon;
          return (
            <div key={seg.key} className="dj-kpi-segment">
              <div>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                  <span className="dj-eyebrow" style={{ color: "var(--ink-primary)", fontSize: "0.8rem" }}>
                    {seg.title}
                  </span>
                  <Icon size={17} color="var(--slate-700)" />
                </div>
                <div
                  style={{
                    fontSize: "1.65rem",
                    fontWeight: 700,
                    fontFamily: "var(--font-mono)",
                    marginTop: 7,
                    color: "var(--ink-primary)",
                    letterSpacing: "-0.02em",
                  }}
                >
                  {seg.metric}
                </div>
                <div style={{ fontSize: "0.81rem", fontWeight: 600, color: "var(--slate-700)", marginTop: 2, marginBottom: 8 }}>
                  {seg.subMetric}
                </div>
                <p style={{ margin: 0, fontSize: "0.86rem", color: "var(--ink-secondary)", lineHeight: 1.5 }}>
                  {seg.desc}
                </p>
              </div>

              {onNavigateGrid && seg.enabled && (
                <button
                  type="button"
                  onClick={() => onNavigateGrid(seg.filterMode)}
                  style={{
                    alignSelf: "flex-start",
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 5,
                    border: "none",
                    background: "transparent",
                    padding: 0,
                    fontSize: "0.84rem",
                    fontWeight: 700,
                    color: "var(--indigo-900)",
                  }}
                >
                  {seg.actionLabel}
                  <ArrowRight size={14} />
                </button>
              )}
            </div>
          );
        })}
      </div>

      {/* 3. Non-Redundant Before-vs-After Progression Bar */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))",
          borderTop: "1px solid var(--border-strong)",
          borderBottom: "1px solid var(--border-strong)",
          background: "var(--surface-paper)",
          borderRadius: 6,
          padding: "13px 18px",
          gap: 16,
        }}
      >
        {[
          [
            "Rows & Columns",
            `${originalRows.toLocaleString()} → ${exportedRows.toLocaleString()} rows · ${summary.cleaned_cols} cols`,
          ],
          [
            "Duplicates Removed",
            `${beforeQ.duplicate_rows.toLocaleString()} → ${remainingDups.toLocaleString()}`,
          ],
          [
            "Blanks Resolved",
            `${beforeQ.missing_cells.toLocaleString()} → ${remainingMissing.toLocaleString()} (${missingReductionPct}% resolved)`,
          ],
          [
            "Cleaning Steps",
            `${summary.transformations_count} ${summary.transformations_count === 1 ? "step" : "steps"} applied`,
          ],
        ].map(([label, val]) => (
          <div key={label}>
            <div style={{ fontSize: "0.75rem", color: "var(--ink-muted)", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em" }}>
              {label}
            </div>
            <div
              style={{
                fontFamily: "var(--font-mono)",
                fontSize: "0.94rem",
                fontWeight: 700,
                color: "var(--ink-primary)",
                marginTop: 4,
              }}
            >
              {val}
            </div>
          </div>
        ))}
      </div>

      {/* 3b. Context-Aware Abbreviation Review Queue */}
      {abbreviationSuggestions.length > 0 && (
        <div
          className="dj-surface-paper"
          style={{ padding: "16px 20px", display: "flex", flexDirection: "column", gap: 12 }}
        >
          <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
            <div>
              <h3 style={{ margin: 0, fontSize: "1.02rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                Suggested Category Standardizations ({abbreviationSuggestions.length})
              </h3>
              <div style={{ fontSize: "0.84rem", color: "var(--ink-secondary)", marginTop: 2 }}>
                Short shorthand tokens detected alongside longer category labels in the same column. Nothing is merged without approval.
              </div>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {abbreviationSuggestions.map((sug) => (
              <div
                key={sug.id}
                style={{
                  padding: "11px 14px",
                  borderRadius: 6,
                  background: "var(--surface-elevated)",
                  border: "1px solid var(--border)",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 12,
                  flexWrap: "wrap",
                }}
              >
                <div style={{ display: "flex", flexDirection: "column", gap: 3, minWidth: 0, flex: "1 1 280px" }}>
                  <div style={{ fontSize: "0.88rem", color: "var(--ink-primary)", lineHeight: 1.4 }}>
                    <span style={{ fontWeight: 700 }}>Column: {sug.column}</span>
                    <span style={{ color: "var(--ink-muted)", marginInline: 6 }}>·</span>
                    <span style={{ fontFamily: "var(--font-mono)", fontWeight: 600 }}>
                      "{sug.short_value}" → "{sug.canonical_value}"
                    </span>
                    <span
                      style={{
                        fontFamily: "var(--font-mono)",
                        fontSize: "0.79rem",
                        color: "var(--ink-secondary)",
                        marginLeft: 8,
                      }}
                    >
                      ({sug.affected_rows} {sug.affected_rows === 1 ? "row" : "rows"})
                    </span>
                  </div>
                  {sug.sample_rows.length > 0 && (
                    <div style={{ fontFamily: "var(--font-mono)", fontSize: "0.75rem", color: "var(--ink-muted)" }}>
                      Sample rows: {sug.sample_rows.join(", ")}
                    </div>
                  )}
                </div>

                <div style={{ display: "flex", alignItems: "center", gap: 8, flexShrink: 0 }}>
                  {onApplyOperation && (
                    <button
                      type="button"
                      className="dj-btn dj-btn-primary"
                      disabled={mutationBusy}
                      onClick={() =>
                        void onApplyOperation({
                          op: "replace_values",
                          column: sug.column,
                          old_value: sug.short_value,
                          new_value: sug.canonical_value,
                        })
                      }
                      style={{ minHeight: 32, padding: "5px 12px", fontSize: "0.8rem" }}
                    >
                      <Check size={13} />
                      <span>Approve &amp; Merge</span>
                    </button>
                  )}
                  {onDismissAbbreviation && (
                    <button
                      type="button"
                      className="dj-btn"
                      disabled={mutationBusy}
                      onClick={() => void onDismissAbbreviation(sug.id)}
                      style={{ minHeight: 32, padding: "5px 11px", fontSize: "0.8rem" }}
                    >
                      <X size={13} />
                      <span>Keep As-Is</span>
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* 4. Master-Detail Column Summary & Inspector */}
      {columnDisposition.length > 0 && (
        <div>
          <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", flexWrap: "wrap", gap: 8, marginBottom: 10 }}>
            <div>
              <h3 style={{ margin: 0, fontSize: "1.06rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                Column Summary ({columnDisposition.length})
              </h3>
              <div style={{ fontSize: "0.84rem", color: "var(--ink-secondary)", marginTop: 2 }}>
                Click any column to see what was kept, estimated, or flagged.
              </div>
            </div>
          </div>

          <div className="dj-master-detail">
            <div className="dj-master-pane" style={{ maxHeight: 400, overflowY: "auto" }}>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.85rem" }}>
                <thead>
                  <tr
                    style={{
                      position: "sticky",
                      top: 0,
                      background: "var(--surface-paper)",
                      borderBottom: "1.5px solid var(--border-strong)",
                      color: "var(--ink-secondary)",
                      textAlign: "left",
                      fontSize: "0.79rem",
                    }}
                  >
                    <th style={{ padding: "10px 12px" }}>Column</th>
                    <th style={{ padding: "10px 10px", textAlign: "right" }}>Observed</th>
                    <th style={{ padding: "10px 10px", textAlign: "right" }}>Estimated</th>
                    <th style={{ padding: "10px 10px", textAlign: "right" }}>Still Missing</th>
                    <th style={{ padding: "10px 10px", textAlign: "right" }}>Flagged</th>
                    <th style={{ padding: "10px 12px" }}>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {columnDisposition.map((cd) => {
                    const isSel = selectedColObj?.column === cd.column;
                    return (
                      <tr
                        key={cd.column}
                        onClick={() => setSelectedColumn(cd.column)}
                        style={{
                          borderBottom: "1px solid var(--border)",
                          cursor: "pointer",
                          background: isSel ? "var(--surface-tint)" : "transparent",
                        }}
                      >
                        <td style={{ padding: "10px 12px", fontWeight: 700, color: "var(--ink-primary)" }}>
                          {cd.column}
                        </td>
                        <td style={{ padding: "10px 10px", textAlign: "right", fontFamily: "var(--font-mono)" }}>
                          {cd.observed_count.toLocaleString()}
                        </td>
                        <td
                          style={{
                            padding: "10px 10px",
                            textAlign: "right",
                            fontFamily: "var(--font-mono)",
                            color: cd.imputed_count > 0 ? "var(--indigo-900)" : "var(--ink-muted)",
                            fontWeight: cd.imputed_count > 0 ? 700 : 400,
                          }}
                        >
                          {cd.imputed_count.toLocaleString()}
                        </td>
                        <td
                          style={{
                            padding: "10px 10px",
                            textAlign: "right",
                            fontFamily: "var(--font-mono)",
                            color: cd.remaining_missing > 0 ? "var(--taupe-accent)" : "var(--ink-primary)",
                            fontWeight: cd.remaining_missing > 0 ? 600 : 400,
                          }}
                        >
                          {cd.remaining_missing.toLocaleString()}
                        </td>
                        <td style={{ padding: "10px 10px", textAlign: "right", fontFamily: "var(--font-mono)" }}>
                          {cd.flagged_count.toLocaleString()}
                        </td>
                        <td style={{ padding: "10px 12px" }}>
                          <span
                            className={`dj-badge ${
                              cd.remaining_missing === 0 &&
                              cd.imputed_count === 0 &&
                              cd.flagged_count === 0
                                ? "dj-badge-indigo"
                                : cd.imputed_count > 0
                                ? "dj-badge-slate"
                                : cd.flagged_count > 0
                                ? "dj-badge-attention"
                                : "dj-badge-taupe"
                            }`}
                          >
                            {cd.disposition}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Structured Column Provenance Inspector (Proportional, zero dead space) */}
            {selectedColObj && (
              <div className="dj-detail-pane">
                <div>
                  <div className="dj-eyebrow" style={{ marginBottom: 6 }}>
                    Selected Column Inspector
                  </div>
                  <div style={{ display: "flex", alignItems: "baseline", gap: 9, flexWrap: "wrap" }}>
                    <h4 style={{ margin: 0, fontSize: "1.16rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                      {selectedColObj.column}
                    </h4>
                    <span className="dj-badge dj-badge-slate" style={{ fontFamily: "var(--font-mono)" }}>
                      {selectedColObj.dtype}
                    </span>
                  </div>
                  {overview.column_semantics?.[selectedColObj.column] && (
                    <div style={{ fontSize: "0.84rem", color: "var(--ink-secondary)", marginTop: 4 }}>
                      {overview.column_semantics[selectedColObj.column]}
                    </div>
                  )}
                </div>

                {/* Per-Column Telemetry Breakdown Grid */}
                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(2, minmax(0, 1fr))",
                    gap: 8,
                  }}
                >
                  {[
                    ["Observed", selectedColObj.observed_count.toLocaleString()],
                    ["Estimated", selectedColObj.imputed_count.toLocaleString()],
                    [
                      "Still Missing",
                      `${selectedColObj.remaining_missing.toLocaleString()} (${selectedColObj.missing_pct}%)`,
                    ],
                    ["Flagged", selectedColObj.flagged_count.toLocaleString()],
                  ].map(([k, v]) => (
                    <div
                      key={k}
                      style={{
                        padding: "9px 11px",
                        borderRadius: 6,
                        border: "1px solid var(--border)",
                        background: "var(--surface-elevated)",
                      }}
                    >
                      <div style={{ fontSize: "0.73rem", color: "var(--ink-muted)", fontWeight: 600 }}>
                        {k}
                      </div>
                      <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: "0.92rem", color: "var(--ink-primary)", marginTop: 2 }}>
                        {v}
                      </div>
                    </div>
                  ))}
                </div>

                {selectedColObj.imputed_methods.length > 0 && (
                  <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                    <span style={{ fontSize: "0.8rem", fontWeight: 600, color: "var(--ink-secondary)" }}>
                      Estimation method:
                    </span>
                    {selectedColObj.imputed_methods.map((m) => (
                      <span key={m} className="dj-badge dj-badge-slate" style={{ fontFamily: "var(--font-mono)" }}>
                        {m}
                      </span>
                    ))}
                  </div>
                )}

                <p
                  style={{
                    margin: 0,
                    fontSize: "0.87rem",
                    color: "var(--ink-secondary)",
                    lineHeight: 1.55,
                  }}
                >
                  {explainColumnDisposition(selectedColObj)}
                </p>

                {onNavigateGrid && (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 9, borderTop: "1px solid var(--border)", paddingTop: 14 }}>
                    <button
                      type="button"
                      className="dj-btn dj-btn-primary"
                      onClick={() => onNavigateGrid("all", { column: selectedColObj.column })}
                      style={{ minHeight: 34, padding: "6px 13px", fontSize: "0.82rem" }}
                    >
                      Select in Spreadsheet
                      <ArrowRight size={14} />
                    </button>
                    {selectedFlaggedRows > 0 && (
                      <button
                        type="button"
                        className="dj-btn"
                        onClick={() =>
                          onNavigateGrid("flagged", { column: selectedColObj.column })
                        }
                        style={{ minHeight: 34, padding: "6px 13px", fontSize: "0.82rem" }}
                      >
                        Filter Flagged ({selectedFlaggedRows.toLocaleString()})
                      </button>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {/* 5. Unified Tabbed Lower Audit Console */}
      <div className="dj-surface-paper" style={{ overflow: "hidden", background: "var(--surface-elevated)", borderColor: "var(--border-strong)" }}>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            flexWrap: "wrap",
            gap: 10,
            padding: "0 16px",
            background: "var(--surface-paper)",
            borderBottom: "1px solid var(--border)",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
            <button
              type="button"
              onClick={() => setLowerTab("audit")}
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: 7,
                padding: "12px 13px",
                border: "none",
                borderBottom: lowerTab === "audit" ? "2.5px solid var(--indigo-900)" : "2.5px solid transparent",
                background: "transparent",
                fontSize: "0.88rem",
                fontWeight: lowerTab === "audit" ? 700 : 500,
                color: lowerTab === "audit" ? "var(--ink-primary)" : "var(--ink-secondary)",
              }}
            >
              <Wrench size={15} />
              Operations Audit ({operation_logs.length})
            </button>

            <button
              type="button"
              onClick={() => setLowerTab("flagged")}
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: 7,
                padding: "12px 13px",
                border: "none",
                borderBottom: lowerTab === "flagged" ? "2.5px solid var(--indigo-900)" : "2.5px solid transparent",
                background: "transparent",
                fontSize: "0.88rem",
                fontWeight: lowerTab === "flagged" ? 700 : 500,
                color: lowerTab === "flagged" ? "var(--ink-primary)" : "var(--ink-secondary)",
              }}
            >
              <AlertTriangle size={15} />
              Flagged Records ({flagged_issues.length.toLocaleString()})
            </button>

            <button
              type="button"
              onClick={() => setLowerTab("technical")}
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: 7,
                padding: "12px 13px",
                border: "none",
                borderBottom: lowerTab === "technical" ? "2.5px solid var(--indigo-900)" : "2.5px solid transparent",
                background: "transparent",
                fontSize: "0.88rem",
                fontWeight: lowerTab === "technical" ? 700 : 500,
                color: lowerTab === "technical" ? "var(--ink-primary)" : "var(--ink-secondary)",
              }}
            >
              <Info size={15} />
              Technical Diagnostics &amp; Methodology
            </button>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <a
              href={mutationBusy ? undefined : api.recipeUrl(summary.session_id, overview.active_sheet)}
              aria-disabled={mutationBusy}
              download
              className="dj-btn"
              style={{ minHeight: 32, padding: "5px 11px", fontSize: "0.8rem" }}
              title="Save reusable cleaning steps for matching source columns. Manual edits and dismissals stay in this session."
            >
              <Sparkles size={13} color="var(--indigo-900)" />
              Export Rules (.json)
            </a>
            <a
              href={mutationBusy ? undefined : api.reportUrl(summary.session_id, "md", overview.active_sheet)}
              aria-disabled={mutationBusy}
              download
              className="dj-btn"
              style={{ minHeight: 32, padding: "5px 11px", fontSize: "0.8rem" }}
              title="Download Markdown Cleaning Proof & Audit Report"
            >
              <FileText size={13} />
              Proof Report (.md)
            </a>
            <a
              href={mutationBusy ? undefined : api.reportUrl(summary.session_id, "json", overview.active_sheet)}
              aria-disabled={mutationBusy}
              download
              className="dj-btn"
              style={{ minHeight: 32, padding: "5px 10px", fontSize: "0.8rem", fontFamily: "var(--font-mono)" }}
              title="Download JSON Cleaning Proof"
            >
              JSON
            </a>
            {lowerTab === "audit" && (
              <button
                type="button"
                className="dj-btn"
                onClick={() => setShowAuditTech((v) => !v)}
                style={{ minHeight: 32, padding: "5px 12px", fontSize: "0.81rem" }}
              >
                {showAuditTech ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                {showAuditTech
                  ? "Hide validation & samples"
                  : "Show validation & samples"}
              </button>
            )}
          </div>
        </div>

        {/* Tab 1: Operations Audit */}
        {lowerTab === "audit" && (
          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.86rem" }}>
              <thead>
                <tr
                  style={{
                    borderBottom: "1.5px solid var(--border-strong)",
                    textAlign: "left",
                    color: "var(--ink-secondary)",
                    background: "var(--surface-row-alt)",
                    fontSize: "0.79rem",
                  }}
                >
                  <th style={{ padding: "10px 12px" }}>#</th>
                  <th style={{ padding: "10px 10px" }}>Operation</th>
                  <th style={{ padding: "10px 10px" }}>Column(s)</th>
                  <th style={{ padding: "10px 10px", textAlign: "right" }}>Affected</th>
                  <th style={{ padding: "10px 10px" }}>Method</th>
                  <th style={{ padding: "10px 10px" }}>Outcome</th>
                  <th style={{ padding: "10px 12px" }}>Status</th>
                </tr>
              </thead>
              <tbody>
                {operation_logs.map((log) => {
                  const outcome = classifyOperationOutcome(log);
                  return (
                    <React.Fragment key={log.step_index}>
                      <tr style={{ borderBottom: showAuditTech ? "none" : "1px solid var(--border)", verticalAlign: "top" }}>
                        <td style={{ padding: "10px 12px", fontFamily: "var(--font-mono)", color: "var(--ink-muted)" }}>
                          {log.step_index}
                        </td>
                        <td style={{ padding: "10px 10px", fontWeight: 700, color: "var(--ink-primary)" }}>
                          {formatOperationLabel(log.operation)}
                        </td>
                        <td style={{ padding: "10px 10px", color: "var(--ink-secondary)" }}>
                          {log.affected_column}
                        </td>
                        <td style={{ padding: "10px 10px", textAlign: "right", fontFamily: "var(--font-mono)" }}>
                          {log.affected_count.toLocaleString()}
                        </td>
                        <td style={{ padding: "10px 10px", fontFamily: "var(--font-mono)", fontSize: "0.8rem", color: "var(--ink-secondary)" }}>
                          {log.selected_method || "standard"}
                        </td>
                        <td style={{ padding: "10px 10px" }}>
                          <span className={`dj-badge ${outcome.badgeClass}`}>{outcome.label}</span>
                        </td>
                        <td style={{ padding: "10px 12px" }}>
                          <span
                            className={`dj-badge ${
                              log.status === "applied" || log.status === "user_edit"
                                ? "dj-badge-slate"
                                : log.status === "flagged"
                                ? "dj-badge-taupe"
                                : log.status === "failed"
                                ? "dj-badge-attention"
                                : "dj-badge-neutral"
                            }`}
                          >
                            {log.status}
                          </span>
                        </td>
                      </tr>
                      {showAuditTech && (
                        <tr style={{ borderBottom: "1px solid var(--border)", background: "var(--surface-paper)" }}>
                          <td />
                          <td colSpan={6} style={{ padding: "8px 12px 10px", fontSize: "0.82rem", color: "var(--ink-secondary)" }}>
                            <div>
                              <strong>Reason:</strong> {log.reason}
                            </div>
                            <div style={{ marginTop: 3 }}>
                              <strong>Validation:</strong> {log.validation_result}
                            </div>
                            {log.before_samples.length > 0 && (
                              <div style={{ marginTop: 3, fontFamily: "var(--font-mono)", fontSize: "0.79rem" }}>
                                <strong>Sample:</strong> {String(log.before_samples[0])} → {String(log.after_samples[0] ?? "")}
                              </div>
                            )}
                          </td>
                        </tr>
                      )}
                    </React.Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        {/* Tab 2: Flagged Records */}
        {lowerTab === "flagged" && (
          <div style={{ padding: 16 }}>
            {flagged_issues.length === 0 ? (
              <div style={{ padding: "20px 10px", textAlign: "center", fontSize: "0.9rem", color: "var(--ink-secondary)" }}>
                No active flags remain on this sheet.
              </div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                <div
                  style={{
                    padding: "10px 14px",
                    borderRadius: 6,
                    background: "var(--surface-paper)",
                    border: "1px solid var(--border)",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    flexWrap: "wrap",
                    gap: 10,
                    fontSize: "0.84rem",
                    color: "var(--ink-secondary)",
                  }}
                >
                  <span>
                    {cleaningStatus === "action_needed" && <strong>Check blockers before exporting. </strong>}
                    Dismissing a flag removes the note and leaves the value unchanged.
                  </span>
                  <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                    {(["needs_review", "kept_as_is", "protected_skip"] as FlagCategory[]).map((cat) => {
                      const cnt = flagged_issues.filter((f) => resolveFlagCategory(f) === cat).length;
                      if (cnt === 0) return null;
                      const meta = FLAG_CATEGORY_META[cat];
                      return (
                        <span key={cat} className={`dj-badge ${meta.badgeClass}`}>
                          {meta.label}: {cnt.toLocaleString()}
                        </span>
                      );
                    })}
                    {onDismissAllFlags && (
                      <button
                        type="button"
                        className="dj-btn"
                        disabled={mutationBusy}
                        title="Dismiss all flags on this sheet without changing any values"
                        onClick={() => {
                          const count = flagged_issues.length;
                          if (window.confirm(`Dismiss all ${count} flags?`)) {
                            void onDismissAllFlags();
                          }
                        }}
                        style={{ minHeight: 32, padding: "5px 11px", fontSize: "0.8rem" }}
                      >
                        Dismiss All Flags
                      </button>
                    )}
                  </div>
                </div>

                <div style={{ display: "flex", flexDirection: "column", gap: 14, maxHeight: 380, overflowY: "auto" }}>
                  {(["needs_review", "kept_as_is", "protected_skip"] as FlagCategory[]).map((cat) => {
                    const items = flagged_issues.filter((f) => resolveFlagCategory(f) === cat);
                    if (items.length === 0) return null;
                    const meta = FLAG_CATEGORY_META[cat];
                    return (
                      <div key={cat} style={{ display: "flex", flexDirection: "column", gap: 7 }}>
                        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                          <span className={`dj-badge ${meta.badgeClass}`}>{meta.label}</span>
                          <span style={{ fontSize: "0.78rem", color: "var(--ink-muted)", fontFamily: "var(--font-mono)" }}>
                            {items.length.toLocaleString()} item{items.length === 1 ? "" : "s"}
                          </span>
                        </div>
                        {items.map((fl) => {
                          const plainText = (fl.plain_english || "").trim() || fl.message;
                          const showTechDetail = Boolean(fl.plain_english && fl.plain_english.trim() !== fl.message.trim());
                          return (
                            <div
                              key={fl.id}
                              style={{
                                padding: "10px 14px",
                                borderRadius: 6,
                                background: "var(--surface-paper)",
                                border: "1px solid var(--border)",
                                borderLeft: `3px solid ${meta.borderColor}`,
                                fontSize: "0.86rem",
                                display: "flex",
                                alignItems: "flex-start",
                                justifyContent: "space-between",
                                gap: 12,
                                flexWrap: "wrap",
                              }}
                            >
                              <div style={{ minWidth: 0, flex: "1 1 320px" }}>
                                <div style={{ color: "var(--ink-primary)", lineHeight: 1.48 }}>
                                  <strong>{fl.column}</strong>
                                  {fl.row_index !== null ? ` (Row ${fl.row_index + 1})` : ""}:{" "}
                                  <span style={{ color: "var(--ink-secondary)" }}>{plainText}</span>
                                </div>
                                {showTechDetail && (
                                  <div
                                    style={{
                                      marginTop: 4,
                                      fontSize: "0.78rem",
                                      fontFamily: "var(--font-mono)",
                                      color: "var(--ink-muted)",
                                      lineHeight: 1.4,
                                    }}
                                  >
                                    {fl.message}
                                  </div>
                                )}
                              </div>
                              <div style={{ display: "flex", alignItems: "center", gap: 8, maxWidth: "100%", flexWrap: "wrap" }}>
                                <span className={`dj-badge ${meta.badgeClass}`} style={{ fontFamily: "var(--font-mono)" }}>
                                  {fl.issue_type}
                                </span>
                                {onNavigateGrid && fl.row_index !== null && columnNames.has(fl.column) && (
                                  <button
                                    type="button"
                                    className="dj-btn"
                                    disabled={mutationBusy}
                                    onClick={() => {
                                      onNavigateGrid("all", {
                                        column: fl.column,
                                        row: fl.row_index ?? undefined,
                                      });
                                    }}
                                    style={{
                                      minHeight: 28,
                                      padding: "3px 9px",
                                      fontSize: "0.78rem",
                                      fontWeight: 600,
                                    }}
                                  >
                                    Jump to Cell
                                  </button>
                                )}
                                {onDismissFlag && (
                                  <button
                                    type="button"
                                    className="dj-btn"
                                    disabled={mutationBusy}
                                    onClick={() => void onDismissFlag(fl.id)}
                                    style={{
                                      minHeight: 28,
                                      padding: "3px 9px",
                                      fontSize: "0.78rem",
                                      fontWeight: 600,
                                      opacity: mutationBusy ? 0.5 : 1,
                                    }}
                                  >
                                    Dismiss Flag
                                  </button>
                                )}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Tab 3: Technical Diagnostics & Score Methodology */}
        {lowerTab === "technical" && (
          <div
            style={{
              padding: 20,
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 290px), 1fr))",
              gap: 22,
            }}
          >
            <div>
              <h4 style={{ margin: "0 0 10px", fontSize: "0.94rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                Detailed Profile Metrics
              </h4>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.85rem" }}>
                <thead>
                  <tr style={{ borderBottom: "1px solid var(--border-strong)", color: "var(--ink-secondary)", textAlign: "left" }}>
                    <th style={{ padding: "6px 0" }}>Metric</th>
                    <th style={{ padding: "6px 0", textAlign: "right" }}>Before</th>
                    <th style={{ padding: "6px 0", textAlign: "right" }}>After</th>
                  </tr>
                </thead>
                <tbody>
                  {[
                    ["Whitespace Issues", beforeQ.whitespace_issues, afterQ.whitespace_issues],
                    ["String Missing Tokens", beforeQ.inconsistent_missing_tokens, afterQ.inconsistent_missing_tokens],
                    ["Type Mismatch Columns", beforeQ.type_mismatch_columns, afterQ.type_mismatch_columns],
                    ["Observed Outlier Cells", beforeQ.outlier_cells, afterQ.outlier_cells],
                    ["Empty Rows", beforeQ.empty_rows, afterQ.empty_rows],
                    ["Empty Columns", beforeQ.empty_columns, afterQ.empty_columns],
                  ].map(([name, b, a]) => (
                    <tr key={String(name)} style={{ borderBottom: "1px solid var(--border)" }}>
                      <td style={{ padding: "7px 0", color: "var(--ink-secondary)" }}>{name}</td>
                      <td style={{ padding: "7px 0", textAlign: "right", fontFamily: "var(--font-mono)", color: "var(--ink-muted)" }}>
                        {Number(b).toLocaleString()}
                      </td>
                      <td style={{ padding: "7px 0", textAlign: "right", fontFamily: "var(--font-mono)", fontWeight: 700, color: "var(--ink-primary)" }}>
                        {Number(a).toLocaleString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 14, fontSize: "0.86rem" }}>
              {vproof && (
                <div>
                  <h4 style={{ margin: "0 0 5px", fontSize: "0.94rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                    Pandera Schema Verification Contract
                  </h4>
                  <div style={{ color: "var(--ink-secondary)", lineHeight: 1.5 }}>
                    {vproof.contract_summary || `${vproof.checks_passed}/${vproof.checks_total} schema checks passed.`}
                  </div>
                </div>
              )}

              <div>
                <h4 style={{ margin: "0 0 5px", fontSize: "0.94rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                  Execution Provenance
                </h4>
                <div style={{ color: "var(--ink-secondary)", lineHeight: 1.5 }}>
                  {formatTechnicalExecutionNote(summary)}
                </div>
              </div>

              {telemetry && (
                <div>
                  <h4 style={{ margin: "0 0 8px", fontSize: "0.94rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                    Pipeline Telemetry
                  </h4>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 7, marginBottom: 8 }}>
                    <span className="dj-badge dj-badge-slate" style={{ fontFamily: "var(--font-mono)" }}>
                      Execution Time: <strong>{telemetry.total_duration_ms.toFixed(0)} ms</strong>
                    </span>
                    <span className="dj-badge dj-badge-slate" style={{ fontFamily: "var(--font-mono)" }}>
                      Tokens Used: <strong>{(telemetry.prompt_tokens + telemetry.completion_tokens).toLocaleString()}</strong>
                      {telemetry.llm_calls_count > 0
                        ? ` (${telemetry.prompt_tokens.toLocaleString()} in / ${telemetry.completion_tokens.toLocaleString()} out)`
                        : ""}
                    </span>
                    <span className="dj-badge dj-badge-taupe" style={{ fontFamily: "var(--font-mono)" }}>
                      Safety Gate Interventions: <strong>{telemetry.safety_gate_blocked_count}</strong>
                    </span>
                    <span className="dj-badge dj-badge-indigo" style={{ fontFamily: "var(--font-mono)" }}>
                      Pandera Contract Checks: <strong>{telemetry.pandera_checks_passed}/{telemetry.pandera_checks_total}</strong>
                    </span>
                  </div>
                  {telemetry.provider_attempts.length > 0 && (
                    <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: 6, color: "var(--ink-secondary)" }}>
                      <span style={{ fontSize: "0.82rem", fontWeight: 600 }}>Provider Route:</span>
                      {telemetry.provider_attempts.map((attempt, index) => (
                        <span
                          key={`${index}-${attempt}`}
                          className={`dj-badge ${attempt.endsWith(":success") ? "dj-badge-slate" : "dj-badge-neutral"}`}
                          style={{ fontFamily: "var(--font-mono)" }}
                        >
                          {attempt}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              )}

              <div>
                <h4 style={{ margin: "0 0 8px", fontSize: "0.94rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                  Detected Column Types
                </h4>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 7 }}>
                  {Object.entries(afterQ.type_distribution || {}).map(([dtype, count]) => (
                    <span key={dtype} className="dj-badge dj-badge-slate">
                      {dtype}: <strong>{count}</strong>
                    </span>
                  ))}
                </div>
              </div>

              {overview.protected_columns.length > 0 && (
                <div>
                  <h4 style={{ margin: "0 0 8px", fontSize: "0.94rem", fontWeight: 700, color: "var(--ink-primary)" }}>
                    Protected Identifier Columns
                  </h4>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 7 }}>
                    {overview.protected_columns.map((c) => (
                      <span key={c} className="dj-badge dj-badge-indigo">
                        <Shield size={12} />
                        {c}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              <div style={{ color: "var(--ink-secondary)", lineHeight: 1.55 }}>
                <strong style={{ color: "var(--ink-primary)" }}>Quality Score Formula:</strong>{" "}
                Starts at 100 and subtracts deterministic penalties for missing cells, estimated cells
                (weighted at 0.35× residual uncertainty), exact duplicates, whitespace issues,
                unstandardized missing tokens, type mismatches, empty rows/columns, and statistical outliers.
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
