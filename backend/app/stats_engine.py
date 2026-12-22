"""Safe Python statistical & audit-aware Q&A executor for the Verification Assistant."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .models import DatasetProfile, StatQueryPlan
from .profiler import infer_column_type, parse_numeric_series, profile_dataframe, to_json_safe

_OP_PLAIN_LABELS: Dict[str, str] = {
    "detect_header_offset": "Skipped report banner/metadata rows above the table header",
    "strip_summary_footer": "Removed trailing Total/Subtotal summary rows to prevent double-counting",
    "repair_mojibake_ftfy": "Fixed garbled character encoding (mojibake) to clean UTF-8 text",
    "flatten_multilevel_headers": "Combined multi-level spreadsheet headers into single column names",
    "drop_empty_rows": "Removed completely empty rows",
    "drop_empty_columns": "Removed completely empty columns",
    "drop_unnamed_index_columns": "Removed redundant sequential row-index columns",
    "remove_exact_duplicates": "Removed exact duplicate rows",
    "deduplicate_by_id": "Checked duplicate IDs (kept conflicting rows safely for review)",
    "standardize_missing_tokens": "Converted text placeholders (like N/A, null, -, #DIV/0!) to blank cells",
    "trim_whitespace": "Trimmed extra spaces and collapsed embedded line breaks",
    "cast_numeric": "Converted currency symbols, commas, percentages, and number words into real numbers",
    "standardize_dates": "Standardized mixed date formats to ISO YYYY-MM-DD",
    "standardize_booleans": "Standardized Yes/No, Y/N, and 1/0 flags to True/False",
    "standardize_categories": "Unified inconsistent capitalization and spacing in categories",
    "canonicalize_fuzzy_categories": "Merged high-confidence spelling/suffix variants into canonical labels",
    "standardize_entities": "Validated emails, standardized country names, and formatted phone numbers",
    "normalize_case": "Normalized uniform lowercase/uppercase text to Title Case (preserving acronyms)",
    "extract_year_range": "Normalized release years and year spans without forcing calendar dates",
    "impute_missing": "Filled moderate missing numeric cells with statistical estimates",
    "set_cell_value": "Updated specific cell value via manual edit",
    "replace_values": "Replaced matching cell values",
    "rename_column": "Renamed column",
    "delete_rows": "Deleted selected rows",
}

_FLAG_CATEGORY_LABELS: Dict[str, str] = {
    "needs_review": "Needs Your Review",
    "kept_as_is": "Unusual Values Kept Safe",
    "protected_skip": "Skipped to Protect Accuracy",
}


def _match_column(df: pd.DataFrame, col_name: Optional[str]) -> Optional[str]:
    if not col_name:
        return None
    if col_name in df.columns:
        return col_name
    low = col_name.strip().lower()
    for c in df.columns:
        if str(c).lower() == low:
            return str(c)
    for c in df.columns:
        if low in str(c).lower():
            return str(c)
    return None


def _numeric_series(df: pd.DataFrame, col: str) -> pd.Series:
    return parse_numeric_series(df[col], allow_compact_suffix=True).dropna()


def _infer_flag_category(flag: Dict[str, Any]) -> str:
    cat = str(flag.get("category") or "").strip()
    if cat in _FLAG_CATEGORY_LABELS:
        return cat
    itype = str(flag.get("issue_type") or "")
    if itype in {"statistical_outlier", "multivariate_anomaly", "near_duplicate"}:
        return "kept_as_is"
    if itype.startswith("safety_") or itype in {
        "protected_column",
        "mixed_currencies",
        "lossy_numeric_cast_refused",
        "lossy_date_cast_refused",
        "protected_imputation_skipped",
        "high_missingness",
    }:
        return "protected_skip"
    return "needs_review"


def _split_col_field(raw_col: Any) -> List[str]:
    return [part.strip().lower() for part in str(raw_col or "").split(",") if part.strip()]


def _flag_matches_column(flag: Dict[str, Any], col_name: str) -> bool:
    low = col_name.strip().lower()
    field = str(flag.get("column") or "").strip().lower()
    # Only a held operation can list multiple targets. Cell flags have one exact header.
    return low == field or (
        str(flag.get("issue_type", "")).startswith("safety_") and low in _split_col_field(field)
    )


def _logs_by_column(
    logs: List[Dict[str, Any]], columns: List[str]
) -> Dict[str, List[Dict[str, Any]]]:
    """Follow active renames backwards without rewriting the historical proof log."""
    names = {name.lower(): name for name in columns}
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for entry in reversed(logs):
        field = str(entry.get("affected_column") or "").lower()
        # A single, exact header may itself contain a comma.
        targets = [field] if field in names else _split_col_field(field)
        for target in targets:
            if target in names:
                grouped.setdefault(names[target], []).append(entry)
        if (entry.get("operation") == "rename_column" and field in names
                and entry.get("status") in {"applied", "user_edit"} and entry.get("before_samples")):
            names[str(entry["before_samples"][0]).lower()] = names.pop(field)
    for entries in grouped.values():
        entries.reverse()
    return grouped


def _values_differ_for_audit(raw_v: Any, clean_v: Any) -> bool:
    if raw_v is None and clean_v is None:
        return False
    if (raw_v is None) != (clean_v is None):
        return True
    if (type(raw_v) is bool) != (type(clean_v) is bool):
        return True
    return raw_v != clean_v


def _extract_column_audit_mappings(
    df_clean: pd.DataFrame,
    df_raw: Optional[pd.DataFrame],
    col: str,
    imputed_cells: Dict[str, Dict[str, str]],
) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """Return sorted top distinct values (<=25) in cleaned column and exact raw->clean value mappings."""
    remaining_unique_values: List[Any] = []
    if col in df_clean.columns:
        non_null_clean = df_clean[col].dropna()
        if len(non_null_clean) > 0:
            vc = non_null_clean.value_counts().head(25)
            distinct_vals: List[Any] = []
            seen_keys: set = set()
            for val in vc.index:
                safe_v = to_json_safe(val)
                key = (type(safe_v).__name__, repr(safe_v))
                if key not in seen_keys:
                    seen_keys.add(key)
                    distinct_vals.append(safe_v)
            remaining_unique_values = sorted(distinct_vals, key=lambda x: str(x).lower())

    actual_value_mappings: List[Dict[str, Any]] = []
    if df_raw is not None and col in df_clean.columns and col in df_raw.columns:
        orig_series = (
            df_raw[col]
            if df_raw.index.is_unique
            else df_raw[col].loc[~df_raw.index.duplicated(keep="first")]
        )
        aligned_orig = orig_series.reindex(df_clean.index)
        orig_idx_set = set(orig_series.index)
        col_imp = imputed_cells.get(col, {})
        pair_counts: Dict[Tuple[Any, Any], Tuple[Any, Any, int]] = {}
        for lbl in df_clean.index:
            if lbl not in orig_idx_set or str(lbl) in col_imp:
                continue
            raw_v = to_json_safe(aligned_orig.at[lbl])
            clean_v = to_json_safe(df_clean.at[lbl, col])
            if _values_differ_for_audit(raw_v, clean_v):
                pkey = (
                    (type(raw_v).__name__, repr(raw_v)),
                    (type(clean_v).__name__, repr(clean_v)),
                )
                if pkey in pair_counts:
                    b_v, a_v, cnt = pair_counts[pkey]
                    pair_counts[pkey] = (b_v, a_v, cnt + 1)
                else:
                    pair_counts[pkey] = (raw_v, clean_v, 1)

        sorted_pairs = sorted(
            pair_counts.values(),
            key=lambda item: (-item[2], str(item[0]).lower(), str(item[1]).lower()),
        )
        actual_value_mappings = [
            {"before": b_v, "after": a_v, "count": cnt}
            for b_v, a_v, cnt in sorted_pairs[:25]
        ]

    return remaining_unique_values, actual_value_mappings


def _build_column_audit(
    df_clean: pd.DataFrame,
    col: str,
    df_raw: Optional[pd.DataFrame],
    operation_logs: List[Dict[str, Any]],
    flagged_issues: List[Dict[str, Any]],
    column_dispositions: List[Dict[str, Any]],
    imputed_cells: Dict[str, Dict[str, str]],
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], str]:
    """Explain everything that happened (or was intentionally skipped) for a single column."""
    in_clean = col in df_clean.columns
    in_raw = df_raw is not None and col in df_raw.columns

    if not in_clean and in_raw:
        res = {
            "metric": "column_audit",
            "column": col,
            "removed": True,
            "unchanged": False,
            "remaining_unique_values": [],
            "actual_value_mappings": [],
        }
        msg = (
            f"**Yes — `{col}` was removed during cleaning** because it contained only empty values or redundant sequential index numbers.\n"
            "- No real business data was lost; your original file remains saved unmodified."
        )
        return res, None, msg

    remaining_unique_values, actual_value_mappings = _extract_column_audit_mappings(
        df_clean, df_raw, col, imputed_cells
    )

    disp = next((d for d in column_dispositions if str(d.get("column", "")).lower() == col.lower()), None)
    if disp:
        observed_count = int(disp.get("observed_count") or 0)
        imputed_count = int(disp.get("imputed_count") or 0)
        imputed_methods = list(disp.get("imputed_methods") or [])
        remaining_missing = int(disp.get("remaining_missing") or 0)
        missing_pct = float(disp.get("missing_pct") or 0.0)
        disposition_label = str(disp.get("disposition") or "")
    else:
        col_imp = imputed_cells.get(col, {})
        imputed_count = len(col_imp)
        imputed_methods = sorted(set(col_imp.values()))
        remaining_missing = int(df_clean[col].isna().sum())
        non_null = int(df_clean[col].notna().sum())
        observed_count = max(0, non_null - imputed_count)
        missing_pct = round(remaining_missing / max(len(df_clean), 1) * 100.0, 2)
        disposition_label = "Cleaned"

    history = _logs_by_column(operation_logs, list(df_clean.columns)).get(col, [])
    col_ops = [
        l for l in history
        if l.get("status") in {"applied", "user_edit"}
        and int(l.get("affected_count") or 0) > 0
    ]
    held_ops = [
        l for l in history
        if l.get("status") == "flagged"
        and l.get("operation") not in {"flag_outliers", "flag_near_duplicates", "flag_multivariate_anomalies", "validate_cross_column_rules"}
    ]
    col_flags = [f for f in flagged_issues if _flag_matches_column(f, col)]

    non_impute_ops = [l for l in col_ops if l.get("operation") not in {"impute_missing", "rename_column"}]
    standardized_count = sum(int(l.get("affected_count") or 0) for l in non_impute_ops)
    was_modified = bool(col_ops) or imputed_count > 0

    raw_dtype = str(df_raw[col].dtype) if in_raw and df_raw is not None else None
    clean_dtype = str(df_clean[col].dtype)

    if was_modified:
        verdict = f"**Yes — `{col}` was cleaned and updated.**"
    elif held_ops or col_flags:
        verdict = f"**No edits were made to `{col}`** — your original values were kept intact with {len(col_flags):,} item(s) noted for review."
    else:
        verdict = f"**No changes were needed for `{col}`** — all {observed_count:,} values were already clean and kept untouched."

    bullets: List[str] = []
    for entry in col_ops:
        if entry.get("operation") == "rename_column" and entry.get("before_samples"):
            bullets.append(f"- Renamed `{entry['before_samples'][0]}` to `{entry['affected_column']}`.")
    if non_impute_ops:
        op_parts: List[str] = []
        for l in non_impute_ops:
            plain_desc = _OP_PLAIN_LABELS.get(str(l.get("operation") or ""), str(l.get("operation") or ""))
            cnt = int(l.get("affected_count") or 0)
            b_samp = l.get("before_samples") or []
            a_samp = l.get("after_samples") or []
            sample_txt = f" (e.g., `{b_samp[0]}` → `{a_samp[0]}`)" if b_samp and a_samp else ""
            op_parts.append(f"{plain_desc} ({cnt:,} cell(s){sample_txt})")
        bullets.append("- **Cleaned & Standardized:** " + "; ".join(op_parts) + ".")
    else:
        bullets.append(f"- **Cleaned & Standardized:** 0 formatting or type edits required (current type: `{clean_dtype}`).")

    if imputed_count > 0:
        method_str = ", ".join(imputed_methods) if imputed_methods else "statistical estimation"
        bullets.append(
            f"- **Real vs. Estimated:** {observed_count:,} populated value(s) without an estimate marker, "
            f"{imputed_count:,} missing cell(s) filled via `{method_str}`."
        )
    else:
        bullets.append(
            f"- **Real vs. Estimated:** {observed_count:,} populated value(s), 0 estimated cells."
        )

    if remaining_missing > 0:
        bullets.append(f"- **Blank Cells:** {remaining_missing:,} cell(s) ({missing_pct}%) are currently empty.")

    if col_flags:
        cat_counts: Dict[str, int] = {}
        for fl in col_flags:
            cat = _infer_flag_category(fl)
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
        row_nums = sorted({int(fl["row_index"]) + 1 for fl in col_flags if fl.get("row_index") is not None})
        row_hint = f" (rows {', '.join(str(r) for r in row_nums[:6])}{'...' if len(row_nums) > 6 else ''})" if row_nums else ""
        first_plain = str(col_flags[0].get("plain_english") or col_flags[0].get("message") or "")
        bullets.append(f"- **Flagged for Review ({len(col_flags):,}{row_hint}):** {first_plain}")
    else:
        bullets.append("- **Flagged Items:** None — zero warnings remain on this column.")

    if actual_value_mappings:
        mapping_preview = ", ".join(
            f"`{m['before']}` → `{m['after']}` ({m['count']:,}×)"
            for m in actual_value_mappings[:5]
        )
        bullets.append(f"- **Observed Value Mappings:** {mapping_preview}.")
    if remaining_unique_values and len(remaining_unique_values) <= 12:
        val_preview = ", ".join(f"`{v}`" for v in remaining_unique_values)
        bullets.append(f"- **Distinct Values Currently in `{col}` ({len(remaining_unique_values)}):** {val_preview}.")

    res = {
        "metric": "column_audit",
        "column": col,
        "unchanged": not was_modified,
        "raw_dtype": raw_dtype,
        "clean_dtype": clean_dtype,
        "standardized_count": standardized_count,
        "observed_count": observed_count,
        "imputed_count": imputed_count,
        "imputed_methods": imputed_methods,
        "remaining_missing": remaining_missing,
        "flagged_count": len(col_flags),
        "disposition": disposition_label,
        "remaining_unique_values": remaining_unique_values,
        "actual_value_mappings": actual_value_mappings,
        "operations": [
            {
                "operation": l.get("operation"),
                "affected_count": int(l.get("affected_count") or 0),
                "selected_method": l.get("selected_method"),
            }
            for l in col_ops
        ],
        "flags": col_flags[:20],
    }
    return res, None, verdict + "\n" + "\n".join(bullets)


def _build_flag_explanation(
    flagged_issues: List[Dict[str, Any]],
    col: Optional[str] = None,
    safe_to_export: bool = True,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], str]:
    """Group flagged issues into plain-English user categories with row numbers and examples."""
    scoped = [f for f in flagged_issues if not col or _flag_matches_column(f, col)]
    scope_txt = f" in `{col}`" if col else ""
    if not scoped:
        return (
            {"metric": "flag_explanation", "column": col, "total_flags": 0, "by_category": {}, "groups": []},
            None,
            f"**No active flags remain{scope_txt}.**",
        )

    by_category: Dict[str, List[Dict[str, Any]]] = {
        "needs_review": [],
        "kept_as_is": [],
        "protected_skip": [],
    }
    for fl in scoped:
        by_category[_infer_flag_category(fl)].append(fl)

    # Group items by (category, column, issue_type) for crisp readable explanation
    groups_summary: List[Dict[str, Any]] = []
    lines: List[str] = [
        f"**{len(scoped):,} active flag(s){scope_txt}.**"
    ]

    for cat_key in ("needs_review", "kept_as_is", "protected_skip"):
        items = by_category[cat_key]
        if not items:
            continue
        lines.append(f"\n**{_FLAG_CATEGORY_LABELS[cat_key]} ({len(items):,}):**")
        grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for fl in items:
            grouped.setdefault((str(fl.get("column") or "*"), str(fl.get("issue_type") or "")), []).append(fl)

        for (col_lbl, itype), grp in grouped.items():
            row_nums = sorted({int(f["row_index"]) + 1 for f in grp if f.get("row_index") is not None})
            row_str = (
                f"Rows {', '.join(str(r) for r in row_nums[:6])}" + (f" (+{len(row_nums) - 6} more)" if len(row_nums) > 6 else "")
                if row_nums
                else "Column-level"
            )
            sample_vals = [f.get("original_value") for f in grp if f.get("original_value") is not None][:3]
            sample_str = f" (e.g. {', '.join(f'`{v}`' for v in sample_vals)})" if sample_vals else ""
            plain_msg = str(grp[0].get("plain_english") or grp[0].get("message") or "")
            lines.append(f"- **`{col_lbl}`** ({len(grp):,}x · {row_str}{sample_str}): {plain_msg}")
            groups_summary.append(
                {
                    "category": cat_key,
                    "category_label": _FLAG_CATEGORY_LABELS[cat_key],
                    "column": col_lbl,
                    "issue_type": itype,
                    "count": len(grp),
                    "rows": row_nums[:20],
                    "examples": sample_vals,
                    "plain_english": plain_msg,
                }
            )

    action_cnt = len(by_category["needs_review"])
    if not safe_to_export:
        lines.append("Check the blockers in Quality & Audit before exporting.")
    elif action_cnt > 0:
        lines.append(
            f"\n*Your file is safe to export now. Review the {action_cnt:,} 'Needs Your Review' item(s) in the grid or Excel if you want to correct typos; 'Unusual Values Kept Safe' and 'Skipped to Protect Accuracy' entries were preserved intentionally.*"
        )
    else:
        lines.append("\n*No manual fixes are required — all flagged items were preserved intentionally to protect data integrity.*")

    res = {
        "metric": "flag_explanation",
        "column": col,
        "total_flags": len(scoped),
        "action_needed_count": action_cnt,
        "by_category": {k: len(v) for k, v in by_category.items()},
        "groups": groups_summary,
        "safe_to_export": safe_to_export,
    }
    return res, None, "\n".join(lines)


def _build_provenance_summary(
    df_clean: pd.DataFrame,
    column_dispositions: List[Dict[str, Any]],
    imputed_cells: Dict[str, Dict[str, str]],
    col: Optional[str] = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], str]:
    """Report observed vs. statistically estimated cells and confirm zero fabrication on protected fields."""
    if column_dispositions:
        disps = [d for d in column_dispositions if not col or str(d.get("column", "")).lower() == col.lower()]
    else:
        disps = []
        for c in df_clean.columns:
            c_str = str(c)
            if col and c_str.lower() != col.lower():
                continue
            col_imp = imputed_cells.get(c_str, {})
            imp_cnt = len(col_imp)
            rem_miss = int(df_clean[c].isna().sum())
            non_null = int(df_clean[c].notna().sum())
            disps.append(
                {
                    "column": c_str,
                    "observed_count": max(0, non_null - imp_cnt),
                    "imputed_count": imp_cnt,
                    "imputed_methods": sorted(set(col_imp.values())),
                    "remaining_missing": rem_miss,
                    "missing_pct": round(rem_miss / max(len(df_clean), 1) * 100.0, 2),
                }
            )

    total_observed = sum(int(d.get("observed_count") or 0) for d in disps)
    total_imputed = sum(int(d.get("imputed_count") or 0) for d in disps)
    total_missing = sum(int(d.get("remaining_missing") or 0) for d in disps)
    total_cells = total_observed + total_imputed + total_missing

    imputed_cols = [d for d in disps if int(d.get("imputed_count") or 0) > 0]
    preserved_blank_cols = [d for d in disps if int(d.get("remaining_missing") or 0) > 0]

    if total_imputed == 0:
        headline = (
            f"**No estimates remain among the {total_observed:,} populated cells.**"
        )
    else:
        headline = (
            f"**{total_imputed:,} cell(s) were statistically estimated across {len(imputed_cols)} column(s), "
            f"while {total_observed:,} populated cells have no estimate marker.**"
        )

    bullets: List[str] = []
    for d in imputed_cols:
        methods = ", ".join(d.get("imputed_methods") or ["statistical"])
        bullets.append(
            f"- **`{d['column']}` (Estimated):** {int(d['imputed_count']):,} missing cell(s) filled via `{methods}` "
            f"({int(d['observed_count']):,} other populated cells)."
        )
    for d in preserved_blank_cols:
        bullets.append(
            f"- **`{d['column']}` (Blank):** {int(d['remaining_missing']):,} missing cell(s) ({d.get('missing_pct', 0)}%)."
        )
    if not bullets:
        bullets.append("- Every column is complete with zero guessed or missing cells.")

    res = {
        "metric": "provenance_summary",
        "column": col,
        "total_cells": total_cells,
        "total_observed": total_observed,
        "total_imputed": total_imputed,
        "total_remaining_missing": total_missing,
        "imputed_by_column": {
            d["column"]: {"count": int(d["imputed_count"]), "methods": list(d.get("imputed_methods") or [])}
            for d in imputed_cols
        },
        "preserved_missing_by_column": {
            d["column"]: int(d["remaining_missing"]) for d in preserved_blank_cols
        },
    }
    return res, None, headline + "\n" + "\n".join(bullets)


def _build_changes_summary(
    df_clean: pd.DataFrame,
    metric_name: str,
    operation_logs: List[Dict[str, Any]],
    before_quality: Optional[Dict[str, Any]],
    after_quality: Optional[Dict[str, Any]],
    flagged_issues: List[Dict[str, Any]],
    export_summary: Optional[Dict[str, Any]],
    imputed_cells: Dict[str, Dict[str, str]],
    df_raw: Optional[pd.DataFrame],
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], str]:
    """Summarize structural cleanup, row removals, format standardization, and quality lift."""
    applied = [
        l for l in operation_logs
        if l.get("status") in {"applied", "user_edit"} and int(l.get("affected_count") or 0) > 0
    ]
    score_before = float((before_quality or {}).get("data_quality_score") or 0.0)
    score_after = float((after_quality or {}).get("data_quality_score") or 0.0)
    lift = round(score_after - score_before, 1)

    orig_rows = int(
        (export_summary or {}).get("original_rows")
        or (before_quality or {}).get("row_count")
        or (len(df_raw) if df_raw is not None else len(df_clean))
    )
    exp_rows = int(
        (export_summary or {}).get("exported_rows")
        or (after_quality or {}).get("row_count")
        or len(df_clean)
    )
    rows_removed = max(0, orig_rows - exp_rows)
    imp_total = sum(len(v) for v in imputed_cells.values())

    structural_ops = {
        "detect_header_offset", "strip_summary_footer", "repair_mojibake_ftfy",
        "flatten_multilevel_headers", "drop_empty_rows", "drop_empty_columns", "rename_column",
        "drop_unnamed_index_columns", "remove_exact_duplicates", "deduplicate_by_id", "delete_rows",
    }
    structural = [l for l in applied if l.get("operation") in structural_ops]
    standardizations = [l for l in applied if l.get("operation") not in structural_ops and l.get("operation") != "impute_missing"]

    if applied:
        lead = (
            f"**Applied {len(applied)} step(s) — Quality Score went from {score_before} to {score_after}/100 ({lift:+.1f} pts).**"
        )
    else:
        lead = (
            f"**No cleanup edits were needed — Quality Score is {score_after}/100.**"
        )

    bullets: List[str] = []
    if rows_removed > 0:
        bullets.append(
            f"- **Rows Removed ({orig_rows:,} → {exp_rows:,}):** Removed {rows_removed:,} row(s). See the operations log for details."
        )
    else:
        bullets.append(f"- **Rows Preserved:** All {exp_rows:,} rows were kept (0 rows deleted).")

    for l in structural[:5]:
        op_lbl = _OP_PLAIN_LABELS.get(str(l.get("operation") or ""), str(l.get("operation") or ""))
        bullets.append(f"- **Structure:** {op_lbl} ({int(l.get('affected_count') or 0):,} affected).")

    for l in standardizations[:6]:
        op_lbl = _OP_PLAIN_LABELS.get(str(l.get("operation") or ""), str(l.get("operation") or ""))
        col_lbl = l.get("affected_column") or "*"
        bullets.append(f"- **`{col_lbl}`:** {op_lbl} ({int(l.get('affected_count') or 0):,} cell(s)).")

    if imp_total > 0:
        bullets.append(f"- **Missing Values Filled:** {imp_total:,} cell(s) statistically estimated (marked separately from observed data).")
    if flagged_issues:
        bullets.append(f"- **Preserved for Review:** {len(flagged_issues):,} item(s) flagged safely without deleting records.")

    res = {
        "metric": metric_name,
        "applied": applied,
        "flagged": flagged_issues,
        "flagged_count": len(flagged_issues),
        "score_before": score_before,
        "score_after": score_after,
        "original_rows": orig_rows,
        "exported_rows": exp_rows,
        "rows_removed": rows_removed,
        "structural_fixes": structural,
        "standardizations": standardizations,
        "values_imputed": imp_total,
    }
    return res, None, lead + "\n" + "\n".join(bullets)


def execute_stat_query(
    df: pd.DataFrame,
    plan: StatQueryPlan,
    operation_logs: Optional[List[Dict[str, Any]]] = None,
    before_quality: Optional[Dict[str, Any]] = None,
    after_quality: Optional[Dict[str, Any]] = None,
    flagged_issues: Optional[List[Dict[str, Any]]] = None,
    verification_proof: Optional[Dict[str, Any]] = None,
    imputed_cells: Optional[Dict[str, Dict[str, str]]] = None,
    df_raw: Optional[pd.DataFrame] = None,
    column_dispositions: Optional[List[Dict[str, Any]]] = None,
    export_summary: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], str]:
    """Execute a validated StatQueryPlan for audit verification, plain-English explanations, and dataset readiness QA.

    All answers rely strictly on verified Python values and always return chart_data=None.
    """
    metric = plan.metric
    available_cols = [str(c) for c in df.columns]
    col = _match_column(df, plan.column)
    raw_matched_col = _match_column(df_raw, plan.column) if (col is None and df_raw is not None) else None
    resolved_col = col or raw_matched_col

    # Explicit column validation: never silently substitute another column
    if plan.column is not None and plan.column.strip() != "" and resolved_col is None:
        err_msg = (
            f"Column '{plan.column}' was not found in this dataset. "
            f"Available columns: {', '.join(available_cols)}."
        )
        return (
            {
                "error": f"Column '{plan.column}' not found.",
                "requested_column": plan.column,
                "available_columns": available_cols,
            },
            None,
            err_msg,
        )

    logs = operation_logs or []
    flags = flagged_issues or []
    disps = column_dispositions or []
    imp_map = imputed_cells or {}

    if metric == "column_audit" or (metric == "cleaning_summary" and resolved_col is not None):
        if not resolved_col:
            err_msg = (
                "No target column was specified to inspect. "
                f"Available columns: {', '.join(available_cols)}."
            )
            return {"error": "No target column specified.", "available_columns": available_cols}, None, err_msg
        return _build_column_audit(df, resolved_col, df_raw, logs, flags, disps, imp_map)

    if metric == "flag_explanation":
        return _build_flag_explanation(
            flags, col=col, safe_to_export=(export_summary or {}).get("cleaning_status") != "action_needed"
        )

    if metric == "provenance_summary":
        return _build_provenance_summary(df, disps, imp_map, col=col)

    if metric in {"changes_summary", "cleaning_summary"}:
        return _build_changes_summary(
            df,
            metric_name=metric,
            operation_logs=logs,
            before_quality=before_quality,
            after_quality=after_quality,
            flagged_issues=flags,
            export_summary=export_summary,
            imputed_cells=imp_map,
            df_raw=df_raw,
        )

    if metric in {"mean", "median", "min", "max", "std", "sum"}:
        if not col:
            err_msg = (
                f"No target column was specified for '{metric}'. "
                f"Available columns: {', '.join(available_cols)}."
            )
            return {"error": "No target column specified.", "available_columns": available_cols}, None, err_msg

        num_s = _numeric_series(df, col)
        if len(num_s) == 0:
            return {"column": col, "error": "Column has no valid numeric values."}, None, f"Column '{col}' does not contain valid numeric values."

        val_map = {
            "mean": float(num_s.mean()),
            "median": float(num_s.median()),
            "min": float(num_s.min()),
            "max": float(num_s.max()),
            "std": float(num_s.std(ddof=0)) if len(num_s) > 1 else 0.0,
            "sum": float(num_s.sum()),
        }
        val = round(val_map[metric], 4)
        res = {
            "metric": metric,
            "column": col,
            "value": val,
            "count": int(len(num_s)),
            "min": round(float(num_s.min()), 4),
            "max": round(float(num_s.max()), 4),
        }
        label_metric = "Average" if metric == "mean" else metric.title()
        min_v = round(float(num_s.min()), 4)
        max_v = round(float(num_s.max()), 4)
        summary = f"**{label_metric} {col}:** {val:,}\nComputed from {len(num_s):,} valid rows (range {min_v:,} – {max_v:,})."
        return res, None, summary

    if metric == "mode":
        if not col:
            err_msg = (
                "No target column was specified for 'mode'. "
                f"Available columns: {', '.join(available_cols)}."
            )
            return {"error": "No target column specified.", "available_columns": available_cols}, None, err_msg
        target_col = col
        non_null = df[target_col].dropna()
        if len(non_null) == 0:
            return {"column": target_col, "mode": None}, None, f"Column '{target_col}' has only missing values."
        modes = non_null.mode()
        mode_val = to_json_safe(modes.iloc[0]) if len(modes) > 0 else None
        vc = non_null.astype(str).value_counts().head(5)
        res = {"metric": "mode", "column": target_col, "value": mode_val, "frequency": int(vc.iloc[0]) if len(vc) else 0}
        return res, None, f"**Most frequent {target_col}:** {mode_val}\nAppears {res['frequency']:,} times across {len(non_null):,} non-null rows."

    if metric == "count":
        if col:
            non_null = int(df[col].notna().sum())
            missing = int(df[col].isna().sum())
            res = {"column": col, "non_null": non_null, "missing": missing, "total_rows": len(df)}
            return res, None, f"Column '{col}' has {non_null:,} populated values and {missing:,} missing values across {len(df):,} rows."
        return {"total_rows": len(df), "total_columns": len(df.columns)}, None, f"The cleaned dataset contains {len(df):,} rows and {len(df.columns)} columns."

    if metric == "missing_summary":
        missing_by_col = [
            {
                "label": str(c),
                "value": int(df[c].isna().sum()),
                "pct": round(float(df[c].isna().mean() * 100), 2),
                "imputed": len(imp_map.get(str(c), {})),
            }
            for c in df.columns
        ]
        missing_by_col.sort(key=lambda x: x["value"], reverse=True)
        total_missing = sum(x["value"] for x in missing_by_col)
        total_imputed = sum(x["imputed"] for x in missing_by_col)
        non_null_cols = [x for x in missing_by_col if x["value"] > 0]
        if non_null_cols:
            lines = [
                f"{idx + 1}. **{x['label']}** — {x['value']:,} missing ({x['pct']}%)"
                for idx, x in enumerate(non_null_cols[:5])
            ]
            msg = "\n".join(lines) + f"\nTotal remaining empty cells: {total_missing:,}"
            if total_imputed > 0:
                msg += f" ({total_imputed:,} moderate-missingness cells were statistically estimated)."
        else:
            msg = "**Missing values:** 0\nAll cells in the cleaned dataset are populated."
        return {"total_missing": total_missing, "total_imputed": total_imputed, "columns": missing_by_col}, None, msg

    if metric == "value_counts":
        if not col:
            err_msg = (
                "No target column was specified for value counts. "
                f"Available columns: {', '.join(available_cols)}."
            )
            return {"error": "No target column specified.", "available_columns": available_cols}, None, err_msg
        target_col = col
        vc = df[target_col].dropna().astype(str).value_counts().head(plan.top_k)
        items = [{"label": str(k), "value": int(v)} for k, v in vc.items()]
        top_desc = ", ".join(f"{it['label']} ({it['value']:,})" for it in items[:5])
        return {"column": target_col, "frequencies": items}, None, f"Most frequent values in '{target_col}': {top_desc}."

    if metric == "correlation":
        num_df = pd.DataFrame()
        candidate_cols = [c for c in (plan.columns or list(df.columns)) if _match_column(df, str(c))]
        explicit_request = bool(plan.columns)
        for raw_c in candidate_cols:
            mc = _match_column(df, str(raw_c))
            if mc:
                dt, is_prot, _ = infer_column_type(df[mc], str(mc))
                if not explicit_request and (dt != "number" or is_prot):
                    continue
                if explicit_request and dt not in {"number", "boolean"}:
                    continue
                parsed_c = parse_numeric_series(df[mc], allow_compact_suffix=True)
                if int(parsed_c.notna().sum()) >= 3:
                    num_df[mc] = parsed_c
        if num_df.shape[1] < 2:
            return {"error": "Need at least 2 numeric columns"}, None, "At least two numeric columns are required to compute correlations."
        corr = num_df.corr().round(3)
        pairs: List[Dict[str, Any]] = []
        cols_list = list(corr.columns)
        for i in range(len(cols_list)):
            for j in range(i + 1, len(cols_list)):
                v = corr.iloc[i, j]
                if pd.notna(v):
                    pairs.append({"col_a": cols_list[i], "col_b": cols_list[j], "r": float(v)})
        pairs.sort(key=lambda x: abs(x["r"]), reverse=True)
        strongest = pairs[0] if pairs else None
        if strongest:
            top_lines = [
                f"- **{p['col_a']} × {p['col_b']}** — r = {p['r']}" for p in pairs[:3]
            ]
            msg = f"**Strongest correlation:** {strongest['col_a']} & {strongest['col_b']} (r = {strongest['r']})\n" + "\n".join(top_lines)
        else:
            msg = "No valid correlation pairs could be computed."
        return {
            "matrix": {str(k): {str(ik): to_json_safe(iv) for ik, iv in v.items()} for k, v in corr.to_dict().items()},
            "top_pairs": pairs,
        }, None, msg

    if metric == "outliers":
        target_cols = [col] if col else [str(c) for c in df.columns]
        outlier_summary: List[Dict[str, Any]] = []
        for c in target_cols:
            s = _numeric_series(df, c)
            if len(s) >= 8:
                q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    mask = (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)
                    cnt = int(mask.sum())
                    if cnt > 0:
                        outlier_summary.append({
                            "column": c,
                            "count": cnt,
                            "examples": [to_json_safe(v) for v in s[mask].head(5).tolist()],
                        })
        flags_for_target = [
            fl for fl in flags if not col or _flag_matches_column(fl, col)
        ]
        flag_note = (
            f" Total audit flags registered: {len(flags_for_target):,}."
            if flags_for_target
            else ""
        )
        msg = (
            "**Flagged statistical outliers (IQR — kept safely without deleting rows):**\n"
            + "\n".join(f"- **{o['column']}** — {o['count']:,} unusual value(s) preserved for review (e.g., {', '.join(str(x) for x in o['examples'][:3])})" for o in outlier_summary)
            + flag_note
            if outlier_summary
            else ("No statistical IQR outliers were detected in the numerical columns." + flag_note)
        )
        return {"outliers": outlier_summary, "flagged_count": len(flags_for_target)}, None, msg

    if metric == "describe":
        target_cols = [col] if col else [str(c) for c in df.columns]
        stats: Dict[str, Any] = {}
        for c in target_cols:
            s = _numeric_series(df, c)
            if len(s) > 0:
                stats[c] = {
                    "count": int(len(s)),
                    "mean": round(float(s.mean()), 4),
                    "median": round(float(s.median()), 4),
                    "std": round(float(s.std(ddof=0)), 4) if len(s) > 1 else 0.0,
                    "min": round(float(s.min()), 4),
                    "max": round(float(s.max()), 4),
                }
        return {"describe": stats}, None, f"Computed descriptive statistics for {len(stats)} numeric column(s)."

    if metric == "readiness_check":
        aq = after_quality or profile_dataframe(df, max_sample_rows=0).quality.model_dump()
        vp = verification_proof or {}
        schema_ok = vp.get("schema_valid", True)
        dups_rem = int(aq.get("duplicate_rows", 0))
        mismatch_rem = int(aq.get("type_mismatch_columns", 0))
        miss_cells = int(aq.get("missing_cells", 0))
        imp_cnt = sum(len(rows) for rows in imp_map.values())
        checks_passed = int(vp.get("checks_passed") or 0)
        checks_total = int(vp.get("checks_total") or 0)

        needs_review_cnt = sum(1 for f in flags if _infer_flag_category(f) == "needs_review")
        kept_as_is_cnt = sum(1 for f in flags if _infer_flag_category(f) == "kept_as_is")
        protected_skip_cnt = sum(1 for f in flags if _infer_flag_category(f) == "protected_skip")

        blockers: List[str] = []
        if schema_ok is False:
            blockers.append("Pandera schema contract reported failed checks")
        if dups_rem > 0:
            blockers.append(f"{dups_rem:,} exact duplicate row(s) remain")
        if mismatch_rem > 0:
            blockers.append(f"{mismatch_rem} type mismatch column(s) remain")
        if any(f.get("issue_type") == "mixed_currencies" for f in flags):
            blockers.append("Mixed currencies require review")
        if df.empty:
            blockers.append("No rows remain to export")

        bi_ready = not blockers and mismatch_rem == 0
        sql_ready = not blockers and schema_ok
        ml_ready = not blockers and miss_cells == 0 and needs_review_cnt == 0

        if blockers:
            verdict = "**Resolve the blocking issues below before using this dataset.**"
        elif flags or miss_cells > 0 or imp_cnt > 0:
            verdict = "**Yes — this dataset is ready to export for Excel, Power BI, and SQL**, with minor items noted below for optional review or ML prep."
        else:
            verdict = "**Yes — this dataset is clean, verified, and ready for Excel, Power BI, SQL, and ML.**"

        contract_note = f" ({checks_passed}/{checks_total} Pandera checks passed)" if checks_total else ""
        notes = [
            f"- **Excel / Power BI / CSV Export:** {'Ready to use immediately' if bi_ready else 'Resolve blockers first'} — {dups_rem:,} exact duplicates and {mismatch_rem} type mismatch columns.",
            f"- **SQL / Schema Contract:** {'Passed' if sql_ready else 'Violations detected'}{contract_note}.",
            f"- **ML / Statistical Modeling:** {miss_cells:,} blank cell(s), {imp_cnt:,} statistically estimated cell(s), {needs_review_cnt:,} item(s) needing review.",
        ]
        if flags:
            notes.append(
                f"- **Flagged Summary ({len(flags):,} total):** {needs_review_cnt:,} needing review, {kept_as_is_cnt:,} unusual values kept safe, {protected_skip_cnt:,} skipped to protect accuracy."
            )
        if blockers:
            notes.append(f"- **Blocking Issues:** {'; '.join(blockers)}")
        return {
            "schema_valid": schema_ok,
            "checks_passed": checks_passed,
            "checks_total": checks_total,
            "bi_ready": bi_ready,
            "sql_ready": sql_ready,
            "ml_ready": ml_ready,
            "blockers": blockers,
            "remaining_missing": miss_cells,
            "imputed_count": imp_cnt,
            "flagged_count": len(flags),
            "needs_review_count": needs_review_cnt,
            "kept_as_is_count": kept_as_is_cnt,
            "protected_skip_count": protected_skip_cnt,
        }, None, verdict + "\n" + "\n".join(notes)

    # Default: dataset_summary
    prof = profile_dataframe(df, max_sample_rows=3)
    q = prof.quality
    summary = (
        f"The cleaned dataset has {q.row_count:,} rows and {q.column_count} columns "
        f"(Data Quality Score: {q.data_quality_score}/100, missing cells: {q.missing_cells:,} ({q.missing_pct}%), "
        f"duplicate rows: {q.duplicate_rows:,})."
    )
    return {"quality": q.model_dump(), "columns": [c.model_dump() for c in prof.columns]}, None, summary


def build_schema_suggestions(
    profile: DatasetProfile,
    domain: str = "",
    operation_logs: Optional[List[Dict[str, Any]]] = None,
    flagged_issues: Optional[List[Dict[str, Any]]] = None,
    imputed_cells: Optional[Dict[str, Dict[str, str]]] = None,
    column_dispositions: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    """Generate 4 tailored starter questions grounded in what actually happened in this dataset."""
    suggestions: List[str] = []

    # 1. Most-modified column from actual execution logs (or structural summary if no single-col edits)
    if operation_logs is not None:
        non_flag_ops = {
            "flag_outliers", "flag_near_duplicates", "flag_multivariate_anomalies", "validate_cross_column_rules"
        }
        col_mod_counts: Dict[str, int] = {}
        by_column = _logs_by_column(operation_logs, [c.name for c in profile.columns])
        for name, entries in by_column.items():
            count = sum(
                int(entry.get("affected_count") or 0) for entry in entries
                if entry.get("status") in {"applied", "user_edit"} and entry.get("operation") not in non_flag_ops
            )
            if count > 0:
                col_mod_counts[name] = count
        if col_mod_counts:
            most_modified_col = max(col_mod_counts.items(), key=lambda kv: kv[1])[0]
            suggestions.append(f"What changed in {most_modified_col}?")
        elif any(l.get("status") in {"applied", "user_edit"} and int(l.get("affected_count") or 0) > 0 for l in operation_logs):
            suggestions.append("What did you clean across the dataset?")

    # 2. Flagged rows / items question when flags exist
    flags = flagged_issues or []
    if flags:
        row_indices = {f.get("row_index") for f in flags if f.get("row_index") is not None}
        count = len(row_indices) if row_indices else len(flags)
        noun = "row" if row_indices else "item"
        suggestions.append(f"Why was 1 {noun} flagged?" if count == 1 else f"Why were {count} {noun}s flagged?")

    # 3. Provenance question when cells were statistically estimated
    imp_total = sum(len(rows) for rows in (imputed_cells or {}).values())
    if imp_total > 0:
        suggestions.append("Which values were estimated vs. original?")

    # 4. Readiness verdict
    suggestions.append("Is this dataset ready to export & use?")

    # Fill any remaining slots (up to 4) with schema-grounded statistical/audit questions
    num_cols = [c for c in profile.columns if c.dtype == "number" and not c.is_protected_id]
    cat_cols = [c for c in profile.columns if c.dtype == "category" and not c.is_protected_id]
    if profile.quality.missing_cells > 0:
        suggestions.append("Which columns contain the most missing values?")
    if num_cols:
        suggestions.append(f"What is the average {num_cols[0].name}?")
    if len(num_cols) >= 2:
        suggestions.append(f"What is the median {num_cols[1].name}?")
    elif cat_cols:
        suggestions.append(f"What are the most common values in {cat_cols[0].name}?")
    elif profile.correlation_hints:
        top_corr = profile.correlation_hints[0]
        suggestions.append(f"Show the correlation between {top_corr['col_a']} and {top_corr['col_b']}")
    suggestions.append("Explain what changed during cleaning")

    seen: set = set()
    final: List[str] = []
    for s in suggestions:
        if s.lower() not in seen:
            seen.add(s.lower())
            final.append(s)
        if len(final) >= 4:
            break
    return final


def filter_valid_suggestions(
    ai_suggestions: List[str],
    profile: DatasetProfile,
    domain: str = "",
    operation_logs: Optional[List[Dict[str, Any]]] = None,
    flagged_issues: Optional[List[Dict[str, Any]]] = None,
    imputed_cells: Optional[Dict[str, Dict[str, str]]] = None,
    column_dispositions: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    """Validate AI-generated suggestions against actual dataset columns and readiness focus."""
    col_names_lower = {c.name.lower() for c in profile.columns}
    offtopic_terms = {"salary", "salaries", "wage", "payroll", "employee", "employees", "patient", "diagnosis"}
    disallowed = {t for t in offtopic_terms if not any(t in cn for cn in col_names_lower)}
    general_ok = {
        "missing", "null", "changed", "clean", "outlier", "flagged", "ready", "readiness",
        "bi", "ml", "sql", "schema", "summary", "estimated", "original", "export", "use",
        "excel", "power", "happened", "explain", "rows", "guessed",
    }

    validated: List[str] = []
    for raw in ai_suggestions:
        q = str(raw).strip()
        if len(q) < 8 or len(q) > 140:
            continue
        low = q.lower()
        if any(bad in low for bad in disallowed):
            continue
        mentions_col = any(cn in low for cn in col_names_lower)
        mentions_general = any(gk in low for gk in general_ok)
        if mentions_col or mentions_general:
            validated.append(q)

    fallback_list = build_schema_suggestions(
        profile,
        domain,
        operation_logs=operation_logs,
        flagged_issues=flagged_issues,
        imputed_cells=imputed_cells,
        column_dispositions=column_dispositions,
    )
    for fb in fallback_list:
        if len(validated) >= 4:
            break
        if fb.lower() not in {v.lower() for v in validated}:
            validated.append(fb)
    return validated[:4]
