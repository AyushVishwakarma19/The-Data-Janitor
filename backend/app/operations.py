"""Centralized, schema-validated data cleaning operation registry and execution engine."""

from __future__ import annotations

import difflib
import math
import re
import uuid
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple

import cleanco
import dateparser
import numpy as np
import pandas as pd
import pandera.pandas as pa
import phonenumbers
import pycountry
from email_validator import EmailNotValidError, validate_email
from rapidfuzz import fuzz
from sklearn.ensemble import IsolationForest

from .models import FlaggedIssue, OperationLogEntry, PlannedOperation
from .profiler import (
    ADDRESS_NAME_PATTERN,
    BOOL_TOKENS,
    CORE_MISSING_TOKENS,
    COUNTRY_ALIASES,
    COUNTRY_NAME_PATTERN,
    DATE_HINT_PATTERN,
    DATE_NAME_PATTERN,
    DATE_SENTINELS,
    EMAIL_NAME_PATTERN,
    EMAIL_PATTERN,
    FREE_TEXT_NAME_PATTERN,
    ID_NAME_PATTERN,
    MISSING_TOKENS,
    NUMERIC_DATE_PARTS_RE,
    NUMERIC_SENTINELS,
    PERSON_NAME_PATTERN,
    PHONE_NAME_PATTERN,
    URL_PATTERN,
    _detect_sentinel_candidates,
    _missing_tokens_for_column,
    detect_currencies,
    infer_column_date_order,
    infer_column_type,
    is_core_missing_token,
    normalize_boolean_token,
    parse_numeric_series,
    should_preserve_semantic_none,
    to_json_safe,
)

# Map human date format tokens (e.g. DD-MM-YYYY) to strftime
DATE_FORMAT_MAP = {
    "YYYY-MM-DD": "%Y-%m-%d",
    "DD-MM-YYYY": "%d-%m-%Y",
    "MM-DD-YYYY": "%m-%d-%Y",
    "YYYY/MM/DD": "%Y/%m/%d",
    "DD/MM/YYYY": "%d/%m/%Y",
    "MM/DD/YYYY": "%m/%d/%Y",
    "YYYY-MM-DDTHH:MM:SS": "%Y-%m-%dT%H:%M:%S",
    "YYYY-MM-DD HH:MM:SS": "%Y-%m-%d %H:%M:%S",
    "ISO": "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d": "%Y-%m-%d",
    "%d-%m-%Y": "%d-%m-%Y",
    "%m-%d-%Y": "%m-%d-%Y",
}

_PRESERVED_SHORT_ACRONYMS: Set[str] = {
    "HR", "IT", "QA", "PR", "VP", "CEO", "CFO", "CTO", "COO", "CIO", "CMO", "CHRO",
    "R&D", "UK", "USA", "US", "UAE", "EU", "UN", "AI", "ML", "BI", "UI", "UX",
    "ID", "HQ", "FX", "GDP", "ROI", "KPI", "SLA", "CRM", "ERP", "SEO", "SEM",
    "HND", "OND", "MBA", "LLB", "MD", "RN", "CPA", "DIY", "B2B", "B2C", "API",
    "SQL", "ETL", "AWS", "GCP", "NYC", "DC",
}

_CAPS_LOCK_STOPWORDS: Set[str] = {
    "THE", "AND", "FOR", "OF", "IN", "ON", "AT", "TO", "BY", "OR", "FROM", "WITH",
}

_PERSON_COL_HINT_RE = re.compile(
    r"^(?:full[\s_]?name|first[\s_]?name|last[\s_]?name|employee[\s_]?name|person[\s_]?name|name|customer[\s_]?name|contact[\s_]?name)$",
    re.IGNORECASE,
)


def _smart_title_case(val: str, is_person_name: bool = False) -> str:
    """Convert text to Title Case while keeping short 2-4 char uppercase acronyms intact."""
    stripped = val.strip()
    if not stripped:
        return stripped

    alpha_words = [w for w in re.findall(r"[A-Za-z&']+", stripped) if any(ch.isalpha() for ch in w)]
    is_caps_lock_phrase = (
        len(alpha_words) >= 2
        and stripped == stripped.upper()
        and any(len(re.sub(r"[^A-Za-z]", "", w)) >= 5 for w in alpha_words)
    )

    def _cap_word(w: str) -> str:
        # Handle normal Title Case cleanly without capitalizing apostrophe suffixes (e.g. don't -> Don't)
        return w[0].upper() + w[1:].lower() if len(w) > 1 else w.upper()

    def _replace_tok(match: re.Match[str]) -> str:
        tok = match.group(0)
        letters = [ch for ch in tok if ch.isalpha()]
        if not letters:
            return tok
        upper_tok = tok.upper()
        is_all_upper = all(ch.isupper() for ch in letters)
        tok_len = len(tok)

        if not is_person_name and is_all_upper and 2 <= tok_len <= 4 and upper_tok != "NONE":
            if upper_tok in _PRESERVED_SHORT_ACRONYMS:
                return tok
            if not is_caps_lock_phrase and not (len(alpha_words) >= 2 and upper_tok in _CAPS_LOCK_STOPWORDS):
                return tok

        if "&" in tok:
            parts = tok.split("&")
            return "&".join(_cap_word(p) if p else p for p in parts)
        return _cap_word(tok)

    return re.sub(r"[A-Za-z0-9']+(?:&[A-Za-z0-9']+)?", _replace_tok, stripped)


class OperationContext:
    """Mutable execution context holding working dataframe, protected columns, logs, and flags."""

    def __init__(
        self,
        df: pd.DataFrame,
        protected_columns: Optional[Set[str]] = None,
        existing_flags: Optional[List[FlaggedIssue]] = None,
        imputed_cells: Optional[Dict[str, Dict[str, str]]] = None,
    ) -> None:
        self.df = df.copy()
        self.protected_columns: Set[str] = set(protected_columns or set())
        self.logs: List[OperationLogEntry] = []
        self.flags: List[FlaggedIssue] = list(existing_flags or [])
        if imputed_cells is None:
            imputed_cells = df.attrs.get("imputed_cells")
        self.imputed_cells: Dict[str, Dict[str, str]] = {
            k: dict(v) for k, v in (imputed_cells or {}).items()
        }
        self.preserved_semantic_none_cols: Set[str] = set(
            df.attrs.get("preserved_semantic_none_cols") or set()
        )
        self.safety_blocked_count: int = 0
        self._step_counter = 0

    def next_step(self) -> int:
        self._step_counter += 1
        return self._step_counter

    def drop_rows_by_mask(self, keep_mask: pd.Series) -> None:
        """Keep rows matching keep_mask while remapping flag row_index positions and pruning imputed_cells."""
        kept_positions = [i for i, keep in enumerate(keep_mask.tolist()) if keep]
        pos_remap = {old_pos: new_pos for new_pos, old_pos in enumerate(kept_positions)}
        updated_flags: List[FlaggedIssue] = []
        for fl in self.flags:
            if fl.row_index is None:
                updated_flags.append(fl)
            elif fl.row_index in pos_remap:
                fl.row_index = pos_remap[fl.row_index]
                updated_flags.append(fl)
        self.flags = updated_flags

        self.df = self.df.loc[keep_mask]
        kept_label_strs = {str(lbl) for lbl in self.df.index}
        for col_name in list(self.imputed_cells.keys()):
            filtered = {k: v for k, v in self.imputed_cells[col_name].items() if k in kept_label_strs}
            if filtered:
                self.imputed_cells[col_name] = filtered
            else:
                self.imputed_cells.pop(col_name, None)

    def add_flag(
        self,
        column: str,
        issue_type: str,
        message: str,
        row_index: Optional[int] = None,
        original_value: Any = None,
        severity: str = "warning",
        category: Optional[str] = None,
        plain_english: Optional[str] = None,
    ) -> None:
        inferred_cat = category
        if inferred_cat is None:
            if issue_type in {"statistical_outlier", "multivariate_anomaly", "near_duplicate"}:
                inferred_cat = "kept_as_is"
            elif issue_type in {
                "protected_column",
                "mixed_currencies",
                "lossy_numeric_cast_refused",
                "lossy_date_cast_refused",
                "protected_imputation_skipped",
                "high_missingness",
            } or issue_type.startswith("safety_"):
                inferred_cat = "protected_skip"
            else:
                inferred_cat = "needs_review"
        self.flags.append(
            FlaggedIssue(
                id=uuid.uuid4().hex[:10],
                row_index=row_index,
                column=column,
                issue_type=issue_type,
                original_value=to_json_safe(original_value),
                message=message,
                severity=severity,  # type: ignore[arg-type]
                category=inferred_cat,  # type: ignore[arg-type]
                plain_english=plain_english or message,
            )
        )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_columns(df: pd.DataFrame, targets: List[str]) -> List[str]:
    if not targets:
        return []
    col_map = {str(c).lower(): str(c) for c in df.columns}
    resolved: List[str] = []
    for t in targets:
        if t in df.columns:
            resolved.append(t)
        elif t.lower() in col_map:
            resolved.append(col_map[t.lower()])
    return resolved


def _op_standardize_missing_tokens(
    ctx: OperationContext, op: PlannedOperation
) -> OperationLogEntry:
    extra_tokens_raw = op.params.get("extra_tokens") or []
    extra_tokens = {str(t).strip().lower() for t in extra_tokens_raw if str(t).strip()}

    if extra_tokens and not op.target_columns:
        return OperationLogEntry(
            step_index=ctx.next_step(),
            detected_issue="Domain-specific placeholder tokens",
            affected_column="*",
            operation=op.operation,
            affected_count=0,
            selected_method="domain_placeholder_guard",
            reason=op.reason,
            validation_result="Rejected: domain-specific placeholder tokens require explicit target_columns",
            status="skipped",
            timestamp=_now_iso(),
        )

    cols = _resolve_columns(ctx.df, op.target_columns) or list(ctx.df.columns)
    affected_cells = 0
    before_samples: List[Any] = []
    after_samples: List[Any] = []

    for col in cols:
        if extra_tokens and col in ctx.protected_columns:
            continue
        s = ctx.df[col]
        is_na = s.isna()
        str_vals = s.astype(str).str.strip().str.lower()
        inferred_type, _, _ = infer_column_type(s, str(col))
        preserve_none = should_preserve_semantic_none(s, inferred_type, require_explicit_missing=True)
        if extra_tokens:
            tokens = set(MISSING_TOKENS) | extra_tokens
            if preserve_none and "none" not in extra_tokens:
                tokens.discard("none")
        else:
            core_non_null = [v for v in s[~is_na].astype(str).str.strip().tolist() if v.lower() not in CORE_MISSING_TOKENS]
            tokens = set(_missing_tokens_for_column(inferred_type, core_non_null, preserve_none=preserve_none))
            sentinel_cands = _detect_sentinel_candidates(s, inferred_type)
            for sc in sentinel_cands:
                tokens.add(sc.lower())
                try:
                    fv = float(sc)
                    if fv.is_integer():
                        tokens.add(str(int(fv)))
                    tokens.add(str(fv))
                except ValueError:
                    pass
            if preserve_none:
                tokens.discard("none")

        if preserve_none:
            ctx.preserved_semantic_none_cols.add(str(col))
            # Normalize semantic "NONE" -> "None" cleanly while keeping it non-null
            raw_stripped = s.astype(object).fillna("").astype(str).str.strip()
            upper_none_mask = (~is_na) & (raw_stripped == "NONE")
            ucnt = int(upper_none_mask.sum())
            if ucnt > 0:
                affected_cells += ucnt
                for v in s[upper_none_mask].head(2).tolist():
                    if len(before_samples) < 5:
                        before_samples.append(f"{col}: {to_json_safe(v)}")
                        after_samples.append(f"{col}: None")
                ctx.df.loc[upper_none_mask, col] = "None"

        mask = (~is_na) & str_vals.isin(tokens)
        cnt = int(mask.sum())
        if cnt > 0:
            affected_cells += cnt
            for v in s[mask].head(3).tolist():
                if len(before_samples) < 5:
                    before_samples.append(f"{col}: {to_json_safe(v)}")
                    after_samples.append(f"{col}: null")
            ctx.df.loc[mask, col] = np.nan

    method_label = "domain_and_standard_tokens" if extra_tokens else "standard_missing_tokens"
    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue=(
            f"Domain placeholder tokens ({', '.join(sorted(extra_tokens))})"
            if extra_tokens
            else "String-encoded missing tokens (e.g. N/A, null, -, ?)"
        ),
        affected_column=", ".join(cols) if len(cols) <= 4 else f"{len(cols)} columns",
        operation=op.operation,
        affected_count=affected_cells,
        selected_method=method_label,
        before_samples=before_samples,
        after_samples=after_samples,
        reason=op.reason,
        validation_result=f"Passed: converted recognized missing tokens ({method_label}) to null",
        status="applied" if affected_cells > 0 else "skipped",
        timestamp=_now_iso(),
    )


def _op_trim_whitespace(ctx: OperationContext, op: PlannedOperation) -> OperationLogEntry:
    cols = _resolve_columns(ctx.df, op.target_columns) or [
        c for c in ctx.df.columns if ctx.df[c].dtype == object or pd.api.types.is_string_dtype(ctx.df[c])
    ]
    collapse_internal = bool(op.params.get("collapse_internal", True))
    normalize_newlines = bool(op.params.get("normalize_newlines", True))
    affected_cells = 0
    before_samples: List[Any] = []
    after_samples: List[Any] = []

    for col in cols:
        s = ctx.df[col]
        if pd.api.types.is_string_dtype(s) and s.dtype != object:
            str_mask = s.notna()
        elif s.dtype == object:
            str_mask = s.map(type).eq(str)
        else:
            continue
        if not bool(str_mask.any()):
            continue

        orig_str = s.loc[str_mask].astype(str)
        cleaned = orig_str.str.strip()
        if normalize_newlines:
            cleaned = cleaned.str.replace(r"[\r\n]+", " ", regex=True)
        if collapse_internal:
            cleaned = cleaned.str.replace(r"[ \t]{2,}", " ", regex=True).str.strip()

        diff_mask = cleaned.ne(orig_str)
        cnt = int(diff_mask.sum())
        if cnt > 0:
            affected_cells += cnt
            if len(before_samples) < 5:
                need = 5 - len(before_samples)
                for b_v, a_v in zip(
                    orig_str.loc[diff_mask].head(need).tolist(),
                    cleaned.loc[diff_mask].head(need).tolist(),
                ):
                    before_samples.append(repr(b_v))
                    after_samples.append(repr(a_v))
            ctx.df.loc[cleaned.index[diff_mask], col] = cleaned.loc[diff_mask]

    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue="Leading/trailing whitespace, internal newlines, or redundant spaces",
        affected_column=", ".join(cols) if len(cols) <= 4 else f"{len(cols)} columns",
        operation=op.operation,
        affected_count=affected_cells,
        selected_method="whitespace_and_newline_normalization" if normalize_newlines else "whitespace_trim",
        before_samples=before_samples,
        after_samples=after_samples,
        reason=op.reason,
        validation_result="Passed: normalized whitespace and newlines while preserving meaningful punctuation",
        status="applied" if affected_cells > 0 else "skipped",
        timestamp=_now_iso(),
    )


def _op_normalize_case(ctx: OperationContext, op: PlannedOperation) -> OperationLogEntry:
    cols = _resolve_columns(ctx.df, op.target_columns)
    case_style = str(op.params.get("style", "title")).lower()
    only_uniform_case = bool(op.params.get("only_uniform_case", False))
    affected = 0
    before_samples: List[Any] = []
    after_samples: List[Any] = []

    for col in cols:
        if col in ctx.protected_columns:
            continue
        is_person_col = bool(_PERSON_COL_HINT_RE.match(col.strip()))
        s = ctx.df[col]
        if pd.api.types.is_string_dtype(s) and s.dtype != object:
            str_mask = s.notna()
        elif s.dtype == object:
            str_mask = s.map(type).eq(str)
        else:
            continue
        if not bool(str_mask.any()):
            continue

        orig_str = s.loc[str_mask].astype(str)
        stripped = orig_str.str.strip()
        elig_mask = stripped.ne("")
        if only_uniform_case and case_style == "title":
            has_alpha = stripped.str.contains(r"[A-Za-z]", regex=True)
            is_uniform = stripped.eq(stripped.str.lower()) | stripped.eq(stripped.str.upper())
            elig_mask &= has_alpha & is_uniform
        if not bool(elig_mask.any()):
            continue

        work_orig = orig_str.loc[elig_mask]
        work_strip = stripped.loc[elig_mask]
        if case_style == "lower":
            new_vals = work_orig.str.lower()
        elif case_style == "upper":
            new_vals = work_orig.str.upper()
        elif case_style == "sentence":
            new_vals = work_strip.str.capitalize()
        else:
            pure_lower = work_strip.str.fullmatch(r"[a-z ]+")
            title_fast = work_strip.str.title()
            if bool((~pure_lower).any()):
                complex_map = {
                    u: _smart_title_case(u, is_person_name=is_person_col)
                    for u in work_strip.loc[~pure_lower].unique().tolist()
                }
                mapped_complex = work_strip.map(complex_map)
                new_vals = pd.Series(
                    np.where(pure_lower, title_fast, mapped_complex),
                    index=work_strip.index,
                )
            else:
                new_vals = title_fast

        diff_mask = new_vals.ne(work_orig)
        cnt = int(diff_mask.sum())
        if cnt > 0:
            affected += cnt
            if len(before_samples) < 5:
                need = 5 - len(before_samples)
                before_samples.extend(work_orig.loc[diff_mask].head(need).tolist())
                after_samples.extend(new_vals.loc[diff_mask].head(need).tolist())
            ctx.df.loc[new_vals.index[diff_mask], col] = new_vals.loc[diff_mask]

    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue="Inconsistent text capitalization",
        affected_column=", ".join(cols) or "none",
        operation=op.operation,
        affected_count=affected,
        before_samples=before_samples,
        after_samples=after_samples,
        reason=op.reason,
        validation_result=f"Passed: normalized text to {case_style} case",
        status="applied" if affected > 0 else "skipped",
        timestamp=_now_iso(),
    )


def _op_drop_empty_rows(ctx: OperationContext, op: PlannedOperation) -> OperationLogEntry:
    before_rows = len(ctx.df)
    empty_mask = ctx.df.isna().all(axis=1)
    cnt = int(empty_mask.sum())
    if cnt > 0:
        ctx.drop_rows_by_mask(~empty_mask)
    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue="Completely empty rows",
        affected_column="*",
        operation=op.operation,
        affected_count=cnt,
        before_samples=[f"{before_rows} rows"] if cnt else [],
        after_samples=[f"{len(ctx.df)} rows"] if cnt else [],
        reason=op.reason,
        validation_result=f"Passed: removed {cnt} fully empty rows",
        status="applied" if cnt > 0 else "skipped",
        timestamp=_now_iso(),
    )


def _op_drop_empty_columns(ctx: OperationContext, op: PlannedOperation) -> OperationLogEntry:
    empty_cols = [str(c) for c in ctx.df.columns if ctx.df[c].isna().all()]
    if empty_cols:
        ctx.df = ctx.df.drop(columns=empty_cols)
        for ec in empty_cols:
            ctx.imputed_cells.pop(ec, None)
    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue="Completely empty columns",
        affected_column=", ".join(empty_cols) or "none",
        operation=op.operation,
        affected_count=len(empty_cols),
        before_samples=empty_cols[:5],
        after_samples=["removed"] * min(len(empty_cols), 5),
        reason=op.reason,
        validation_result=f"Passed: dropped {len(empty_cols)} completely empty columns",
        status="applied" if empty_cols else "skipped",
        timestamp=_now_iso(),
    )


def _op_drop_unnamed_index_columns(
    ctx: OperationContext, op: PlannedOperation
) -> OperationLogEntry:
    dropped: List[str] = []
    for col in list(ctx.df.columns):
        if str(col).startswith("Unnamed:") or str(col).lower() in {"index", "row_num"}:
            s = pd.to_numeric(ctx.df[col], errors="coerce")
            if s.notna().all() and len(s) > 0:
                expected_0 = pd.Series(range(len(s)), index=s.index, dtype=float)
                expected_1 = pd.Series(range(1, len(s) + 1), index=s.index, dtype=float)
                if (s.astype(float) == expected_0).all() or (s.astype(float) == expected_1).all():
                    dropped.append(str(col))
    if dropped:
        ctx.df = ctx.df.drop(columns=dropped)
    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue="Redundant sequential index column",
        affected_column=", ".join(dropped) or "none",
        operation=op.operation,
        affected_count=len(dropped),
        before_samples=dropped,
        after_samples=["removed"] * len(dropped),
        reason=op.reason,
        validation_result="Passed: verified column was strictly sequential 0..N-1 or 1..N",
        status="applied" if dropped else "skipped",
        timestamp=_now_iso(),
    )


def _op_remove_exact_duplicates(
    ctx: OperationContext, op: PlannedOperation
) -> OperationLogEntry:
    before_rows = len(ctx.df)
    dup_mask = ctx.df.duplicated(keep="first")
    dup_count = int(dup_mask.sum())
    sample_dups = [str(to_json_safe(r)) for r in ctx.df[dup_mask].head(3).to_dict(orient="records")]
    if dup_count > 0:
        ctx.drop_rows_by_mask(~dup_mask)
    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue="Exact duplicate rows",
        affected_column="*",
        operation=op.operation,
        affected_count=dup_count,
        before_samples=sample_dups,
        after_samples=[f"{before_rows} -> {len(ctx.df)} rows"] if dup_count else [],
        reason=op.reason,
        validation_result=f"Passed: removed {dup_count} exact duplicate rows while preserving unique/repeated distinct records",
        status="applied" if dup_count > 0 else "skipped",
        timestamp=_now_iso(),
    )


def _op_deduplicate_by_id(ctx: OperationContext, op: PlannedOperation) -> OperationLogEntry:
    cols = _resolve_columns(ctx.df, op.target_columns)
    if not cols:
        return OperationLogEntry(
            step_index=ctx.next_step(),
            detected_issue="Duplicate identifier check",
            affected_column="none",
            operation=op.operation,
            affected_count=0,
            reason=op.reason,
            validation_result="Skipped: no valid identifier column specified",
            status="skipped",
            timestamp=_now_iso(),
        )
    id_col = cols[0]
    non_null_mask = ctx.df[id_col].notna()
    dup_mask = non_null_mask & ctx.df.duplicated(subset=[id_col], keep="first")
    dup_count = int(dup_mask.sum())
    if dup_count == 0:
        return OperationLogEntry(
            step_index=ctx.next_step(),
            detected_issue=f"Duplicate records on '{id_col}'",
            affected_column=id_col,
            operation=op.operation,
            affected_count=0,
            reason=op.reason,
            validation_result="Passed: no duplicate IDs found",
            status="skipped",
            timestamp=_now_iso(),
        )

    # Check if rows with duplicate IDs actually have conflicting values
    dup_ids = set(ctx.df.loc[dup_mask, id_col].tolist())
    conflicting = False
    for did in list(dup_ids)[:20]:
        sub = ctx.df[ctx.df[id_col] == did]
        if len(sub.drop_duplicates()) > 1:
            conflicting = True
            ctx.add_flag(
                column=id_col,
                issue_type="conflicting_duplicate_id",
                original_value=did,
                message=f"Identifier '{did}' appears in {len(sub)} rows with differing attributes; preserved for review.",
                severity="high",
                category="needs_review",
                plain_english=(
                    f"ID '{did}' appears in {len(sub)} rows with differing details, so we kept all rows instead of deleting one. "
                    "Review those rows to confirm which record is authoritative."
                ),
            )

    if conflicting and not op.params.get("force", False):
        ctx.safety_blocked_count += 1
        return OperationLogEntry(
            step_index=ctx.next_step(),
            detected_issue=f"Conflicting records sharing identifier '{id_col}'",
            affected_column=id_col,
            operation=op.operation,
            affected_count=len(dup_ids),
            before_samples=[str(x) for x in list(dup_ids)[:3]],
            after_samples=["flagged for review"],
            reason=op.reason,
            validation_result="Flagged: duplicate IDs have conflicting non-ID columns; preserved to avoid data loss",
            status="flagged",
            timestamp=_now_iso(),
        )

    ctx.drop_rows_by_mask(~dup_mask)
    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue=f"Duplicate records sharing identifier '{id_col}'",
        affected_column=id_col,
        operation=op.operation,
        affected_count=dup_count,
        before_samples=[str(x) for x in list(dup_ids)[:3]],
        after_samples=["deduplicated"],
        reason=op.reason,
        validation_result=f"Passed: removed {dup_count} redundant duplicate ID rows",
        status="applied",
        timestamp=_now_iso(),
    )


def _op_cast_numeric(ctx: OperationContext, op: PlannedOperation) -> OperationLogEntry:
    cols = _resolve_columns(ctx.df, op.target_columns)
    force = bool(op.params.get("force", False))
    allow_compact = bool(op.params.get("allow_compact_currency", True))
    total_affected = 0
    before_samples: List[Any] = []
    after_samples: List[Any] = []
    skipped_notes: List[str] = []
    currency_notes: List[str] = []

    for col in cols:
        if (
            col in ctx.protected_columns
            or PHONE_NAME_PATTERN.search(col)
            or EMAIL_NAME_PATTERN.search(col)
            or ADDRESS_NAME_PATTERN.search(col)
        ) and not force:
            ctx.safety_blocked_count += 1
            ctx.add_flag(
                column=col,
                issue_type="protected_column",
                message=f"Skipped numeric conversion on protected/contact column '{col}'.",
                severity="info",
                category="protected_skip",
                plain_english=(
                    f"Column '{col}' looks like an identifier or contact field, so we kept it as text to protect leading zeros and formatting."
                ),
            )
            skipped_notes.append(f"{col} (protected ID/contact)")
            continue

        orig = ctx.df[col]
        non_null_mask = orig.notna()
        non_null_count = int(non_null_mask.sum())
        if non_null_count == 0:
            continue

        currencies = detect_currencies(orig)
        if len(currencies) > 1 and not force:
            ctx.safety_blocked_count += 1
            ctx.add_flag(
                column=col,
                issue_type="mixed_currencies",
                message=f"Column '{col}' mixes multiple currency symbols ({', '.join(currencies)}); preserved original text to avoid exchange-rate assumptions.",
                severity="high",
                category="protected_skip",
                plain_english=(
                    f"Column '{col}' mixes multiple currencies ({', '.join(currencies)}). "
                    "We kept your original values untouched because converting across currencies without exchange rates would distort totals."
                ),
            )
            skipped_notes.append(f"{col} (mixed currencies: {','.join(currencies)})")
            continue

        parsed = parse_numeric_series(orig, allow_compact_suffix=allow_compact)
        valid_parsed = int(parsed.notna().sum())

        str_orig_low = orig.astype(object).fillna("").astype(str).str.strip().str.lower()
        obs_mask = non_null_mask & (~str_orig_low.apply(lambda t: t in MISSING_TOKENS or is_core_missing_token(t)))
        obs_count = int(obs_mask.sum())
        failed_mask = obs_mask & parsed.isna()
        failed_count = int(failed_mask.sum())

        # Zero-data-loss guard: refuse lossy cast when >5% of observed non-null values would become NaN
        if obs_count > 0 and (failed_count / obs_count) > 0.05 and not force:
            ctx.safety_blocked_count += 1
            unparsed_samples = [to_json_safe(v) for v in orig[failed_mask].head(5).tolist()]
            sample_preview = ", ".join(repr(x) for x in unparsed_samples)
            skipped_notes.append(f"{col} (lossy cast refused: {failed_count}/{obs_count} > 5% unparseable)")
            ctx.add_flag(
                column=col,
                issue_type="lossy_numeric_cast_refused",
                original_value=sample_preview,
                message=(
                    f"Refused lossy numeric conversion on '{col}': {failed_count}/{obs_count} "
                    f"({failed_count / obs_count * 100:.1f}%) observed values would turn into NaN (limit 5%). "
                    f"Unparsed samples: {sample_preview}. Original values preserved untouched."
                ),
                severity="warning",
                category="protected_skip",
                plain_english=(
                    f"Column '{col}' contains {failed_count} text note(s) alongside numbers (such as {sample_preview}). "
                    "We skipped number conversion so none of your written notes are erased."
                ),
            )
            continue

        if currencies:
            currency_notes.append(f"{col}: unit '{currencies[0]}'")

        # Flag remaining minor (<=5%) unparseable entries rather than silently dropping
        if failed_mask.any():
            for idx, val in orig[failed_mask].head(10).items():
                pos_r = int(ctx.df.index.get_loc(idx))
                ctx.add_flag(
                    column=col,
                    issue_type="invalid_numeric_value",
                    row_index=pos_r,
                    original_value=val,
                    message=f"Non-numeric value '{val}' in numeric column '{col}' converted to null during casting.",
                    severity="warning",
                    category="needs_review",
                    plain_english=(
                        f"Row {pos_r + 1} in '{col}' contained '{val}', which isn't a valid number, so it was cleared to blank. "
                        "Fill in the real number in Excel or the grid if needed."
                    ),
                )

        # Preserve integer look when all non-null numbers are whole integers
        non_na_nums = parsed.dropna()
        if len(non_na_nums) > 0 and (non_na_nums % 1 == 0).all():
            new_series = parsed.astype("Int64")
        else:
            new_series = parsed.astype(float)

        # Count accurately: if column was not already of the exact target numeric dtype,
        # all valid parsed values were converted; if already numeric, count changed values.
        if pd.api.types.is_numeric_dtype(orig) and orig.dtype == new_series.dtype:
            cnt = int(((orig.astype(str) != new_series.astype(str)) & non_null_mask).sum())
        else:
            cnt = valid_parsed
        total_affected += cnt

        for idx in orig[non_null_mask].head(3).index:
            if len(before_samples) < 5:
                before_samples.append(to_json_safe(orig.at[idx]))
                after_samples.append(to_json_safe(new_series.at[idx]))

        ctx.df[col] = new_series

    status = "applied" if total_affected > 0 else ("flagged" if skipped_notes else "skipped")
    val_msg = "Passed: validated numeric conversion without data-loss threshold breach"
    if currency_notes:
        val_msg += f" (preserved currency unit metadata: {'; '.join(currency_notes)})"
    if skipped_notes:
        val_msg += f" (skipped: {', '.join(skipped_notes)})"

    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue="Numeric values stored as strings, formatted currency, or K/M/B magnitudes",
        affected_column=", ".join(cols) or "none",
        operation=op.operation,
        affected_count=total_affected,
        selected_method="compact_currency_and_numeric_cast" if allow_compact else "numeric_cast",
        before_samples=before_samples,
        after_samples=after_samples,
        reason=op.reason,
        validation_result=val_msg,
        status=status,  # type: ignore[arg-type]
        timestamp=_now_iso(),
    )


def _parse_single_date(val: Any, date_order: Optional[str] = None) -> Optional[pd.Timestamp]:
    """Parse mixed calendar date strings, international dates (via dateparser), and Excel serials."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    if isinstance(val, (pd.Timestamp, datetime, date)):
        return pd.Timestamp(val) if not pd.isna(val) else None
    s = str(val).strip()
    if not s or is_core_missing_token(s.lower()) or s.lower() in MISSING_TOKENS or s in DATE_SENTINELS:
        return None
    # Excel 1900-epoch serial date support (roughly 1954-2105)
    if re.fullmatch(r"\d{5}(?:\.0+)?", s):
        serial = int(float(s))
        if 20000 <= serial <= 75000:
            try:
                return pd.Timestamp(datetime(1899, 12, 30) + timedelta(days=serial))
            except Exception:
                pass
    dp_settings: Dict[str, Any] = {
        "STRICT_PARSING": False,
        "PREFER_DATES_FROM": "current_period",
    }
    if date_order in {"DMY", "MDY", "YMD"}:
        dp_settings["DATE_ORDER"] = date_order
    try:
        dt = dateparser.parse(s, settings=dp_settings)
        if dt is not None:
            return pd.Timestamp(dt)
    except Exception:
        pass
    return None


def _op_standardize_dates(ctx: OperationContext, op: PlannedOperation) -> OperationLogEntry:
    cols = _resolve_columns(ctx.df, op.target_columns)
    force = bool(op.params.get("force", False))
    fmt_key = str(op.params.get("output_format", "YYYY-MM-DD")).strip()
    strftime_fmt = DATE_FORMAT_MAP.get(fmt_key, fmt_key if "%" in fmt_key else "%Y-%m-%d")
    affected = 0
    refused_notes: List[str] = []
    before_samples: List[Any] = []
    after_samples: List[Any] = []

    for col in cols:
        if col in ctx.protected_columns:
            continue
        orig = ctx.df[col]
        non_null_mask = orig.notna()
        if not non_null_mask.any():
            continue

        inferred_date_order = infer_column_date_order(orig)
        parsed = pd.to_datetime(orig, errors="coerce", format="mixed")
        parsed_cache: Dict[str, Optional[pd.Timestamp]] = {}

        # Consistently re-parse ambiguous/numeric XX/YY/YYYY cells using column-level DMY/MDY order,
        # plus backfill any unparsed cells (Excel serials, ordinal/international dates) via dateparser.
        for idx in orig.index[non_null_mask]:
            raw_v = orig.at[idx]
            if isinstance(raw_v, (pd.Timestamp, datetime, date)):
                continue
            s_v = str(raw_v).strip()
            is_numeric_dmy_mdy = bool(NUMERIC_DATE_PARTS_RE.match(s_v))
            if pd.isna(parsed.at[idx]) or (inferred_date_order is not None and is_numeric_dmy_mdy):
                if s_v not in parsed_cache:
                    parsed_cache[s_v] = _parse_single_date(raw_v, date_order=inferred_date_order)
                alt_dt = parsed_cache[s_v]
                if alt_dt is not None:
                    parsed.at[idx] = alt_dt
                elif pd.notna(parsed.at[idx]) and inferred_date_order is not None and is_numeric_dmy_mdy:
                    parsed.at[idx] = pd.NaT

        str_orig = orig.astype(object).fillna("").astype(str).str.strip()
        str_low = str_orig.str.lower()
        obs_mask = non_null_mask & (~str_low.apply(lambda t: t in MISSING_TOKENS or is_core_missing_token(t))) & (~str_orig.isin(DATE_SENTINELS))
        obs_count = int(obs_mask.sum())
        failed_mask = obs_mask & parsed.isna()
        failed_count = int(failed_mask.sum())

        # Zero-data-loss guard: refuse lossy datetime conversion if >5% of observed values fail to parse
        if obs_count > 0 and (failed_count / obs_count) > 0.05 and not force:
            ctx.safety_blocked_count += 1
            unparsed_samples = [to_json_safe(v) for v in orig[failed_mask].head(5).tolist()]
            sample_preview = ", ".join(repr(x) for x in unparsed_samples)
            refused_notes.append(f"{col} (lossy date cast refused: {failed_count}/{obs_count} unparseable)")
            ctx.add_flag(
                column=col,
                issue_type="lossy_date_cast_refused",
                original_value=sample_preview,
                message=(
                    f"Refused lossy date conversion on '{col}': {failed_count}/{obs_count} "
                    f"({failed_count / obs_count * 100:.1f}%) observed values would fail parsing (limit 5%). "
                    f"Unparsed samples: {sample_preview}. Original values preserved untouched."
                ),
                severity="warning",
                category="protected_skip",
                plain_english=(
                    f"Column '{col}' has {failed_count} text entries that aren't standard calendar dates (such as {sample_preview}). "
                    "We kept the entire column unchanged so those notes aren't lost."
                ),
            )
            continue

        # Strip zero midnight time component when 100% of parsed timestamps fall at 00:00:00
        valid_dt = parsed.dropna()
        all_midnight = False
        if len(valid_dt) > 0:
            if pd.api.types.is_datetime64_any_dtype(valid_dt):
                all_midnight = bool(
                    (
                        (valid_dt.dt.hour == 0)
                        & (valid_dt.dt.minute == 0)
                        & (valid_dt.dt.second == 0)
                        & (valid_dt.dt.microsecond == 0)
                    ).all()
                )
            else:
                all_midnight = all(
                    getattr(t, "hour", 0) == 0
                    and getattr(t, "minute", 0) == 0
                    and getattr(t, "second", 0) == 0
                    and getattr(t, "microsecond", 0) == 0
                    for t in valid_dt
                )
        col_strftime_fmt = strftime_fmt
        if all_midnight and any(tok in strftime_fmt for tok in ("%H", "%I", "%M", "%S", "%f", "%p", "%T", "%X", "%c")):
            col_strftime_fmt = "%Y-%m-%d"

        new_col = orig.astype(object)
        for idx, is_non_null in non_null_mask.items():
            if not is_non_null:
                continue
            dt_val = parsed.at[idx]
            if pd.notna(dt_val):
                formatted = dt_val.strftime(col_strftime_fmt)
                raw_cmp = to_json_safe(orig.at[idx])
                if raw_cmp != formatted or isinstance(orig.at[idx], (pd.Timestamp, datetime, date)):
                    if raw_cmp != formatted:
                        affected += 1
                        if len(before_samples) < 5:
                            before_samples.append(raw_cmp)
                            after_samples.append(formatted)
                new_col.at[idx] = formatted
            else:
                if str(orig.at[idx]).strip() in DATE_SENTINELS or is_core_missing_token(str(orig.at[idx]).strip().lower()):
                    new_col.at[idx] = np.nan
                    affected += 1
                    continue
                pos_r = int(ctx.df.index.get_loc(idx))
                ctx.add_flag(
                    column=col,
                    issue_type="invalid_date_value",
                    row_index=pos_r,
                    original_value=orig.at[idx],
                    message=f"Unparseable date '{orig.at[idx]}' in '{col}'; original value preserved.",
                    severity="warning",
                    category="needs_review",
                    plain_english=(
                        f"Row {pos_r + 1} in '{col}' has '{orig.at[idx]}', which could not be read as a calendar date. "
                        "Your original text was kept intact so you can update it if needed."
                    ),
                )
        ctx.df[col] = new_col

    val_msg = f"Passed: standardized valid dates to {fmt_key} and preserved unparseable entries"
    if refused_notes:
        val_msg += f" (refused lossy cast on: {', '.join(refused_notes)})"
    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue=f"Inconsistent date formats (target: {fmt_key})",
        affected_column=", ".join(cols) or "none",
        operation=op.operation,
        affected_count=affected,
        before_samples=before_samples,
        after_samples=after_samples,
        reason=op.reason,
        validation_result=val_msg,
        status="applied" if affected > 0 else ("flagged" if refused_notes else "skipped"),
        timestamp=_now_iso(),
    )


def _op_standardize_booleans(ctx: OperationContext, op: PlannedOperation) -> OperationLogEntry:
    cols = _resolve_columns(ctx.df, op.target_columns)
    affected = 0
    before_samples: List[Any] = []
    after_samples: List[Any] = []

    for col in cols:
        if col in ctx.protected_columns:
            continue
        orig = ctx.df[col]
        new_vals: List[Any] = []
        changed_here = 0
        ambiguous_here = 0
        for idx, val in orig.items():
            if pd.isna(val):
                new_vals.append(pd.NA)
                continue
            parsed = BOOL_TOKENS.get(normalize_boolean_token(val))
            if parsed is not None:
                if not isinstance(val, (bool, np.bool_)):
                    changed_here += 1
                    if len(before_samples) < 5:
                        before_samples.append(to_json_safe(val))
                        after_samples.append(parsed)
                new_vals.append(parsed)
            else:
                ambiguous_here += 1
                new_vals.append(val)
                pos_r = int(ctx.df.index.get_loc(idx))
                ctx.add_flag(
                    column=col,
                    issue_type="invalid_boolean_value",
                    row_index=pos_r,
                    original_value=val,
                    message=f"Ambiguous boolean '{val}' in '{col}' preserved.",
                    severity="warning",
                    category="needs_review",
                    plain_english=(
                        f"Row {pos_r + 1} in '{col}' has '{val}', which isn't a clear Yes/No or True/False value. "
                        "We kept your original entry untouched for manual review."
                    ),
                )
        affected += changed_here
        if ambiguous_here == 0:
            ctx.df[col] = pd.Series(new_vals, index=orig.index, dtype="boolean")
        else:
            ctx.df[col] = pd.Series(new_vals, index=orig.index, dtype=object)

    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue="Inconsistent boolean representations (yes/no, Y/N, 1/0, true/false)",
        affected_column=", ".join(cols) or "none",
        operation=op.operation,
        affected_count=affected,
        before_samples=before_samples,
        after_samples=after_samples,
        reason=op.reason,
        validation_result="Passed: normalized boolean values to True/False",
        status="applied" if affected > 0 else "skipped",
        timestamp=_now_iso(),
    )


def _op_standardize_categories(
    ctx: OperationContext, op: PlannedOperation
) -> OperationLogEntry:
    cols = _resolve_columns(ctx.df, op.target_columns)
    explicit_mapping: Dict[str, str] = {
        str(k).strip().lower(): str(v) for k, v in (op.params.get("mapping") or {}).items()
    }
    affected = 0
    before_samples: List[Any] = []
    after_samples: List[Any] = []

    for col in cols:
        if col in ctx.protected_columns:
            continue
        is_person_col = bool(_PERSON_COL_HINT_RE.match(col.strip()))
        s = ctx.df[col]
        non_null = s.dropna().astype(str)
        # Group variants by normalized key; prefer well-formed mixed case if present,
        # otherwise apply acronym-safe Title Case to the most frequent variant.
        counts = non_null.value_counts()
        variants_by_key: Dict[str, List[Tuple[str, int]]] = {}
        for raw_val, cnt_val in counts.items():
            key = re.sub(r"[\s_\-]+", " ", raw_val.strip().lower())
            variants_by_key.setdefault(key, []).append((raw_val.strip(), int(cnt_val)))

        canonical_by_key: Dict[str, str] = {}
        for key, variants in variants_by_key.items():
            acronym_candidates = [
                (v, c) for v, c in variants
                if not is_person_col and v.isupper() and v in _PRESERVED_SHORT_ACRONYMS
            ]
            mixed_candidates = [
                (v, c) for v, c in variants
                if not v.islower() and not v.isupper() and len(v) > 0 and v[0].isupper()
            ]
            if acronym_candidates:
                canonical_by_key[key] = acronym_candidates[0][0]
            elif mixed_candidates:
                canonical_by_key[key] = mixed_candidates[0][0]
            else:
                top_val = variants[0][0]
                if top_val.islower() or top_val.isupper():
                    canonical_by_key[key] = _smart_title_case(top_val, is_person_name=is_person_col)
                else:
                    canonical_by_key[key] = top_val

        for idx, val in s.items():
            if pd.isna(val):
                continue
            raw_str = str(val)
            low = raw_str.strip().lower()
            key = re.sub(r"[\s_\-]+", " ", low)
            target_val = None
            if low in explicit_mapping:
                target_val = explicit_mapping[low]
            elif key in canonical_by_key:
                target_val = canonical_by_key[key]
            if target_val is not None and target_val != raw_str:
                affected += 1
                if len(before_samples) < 5:
                    before_samples.append(raw_str)
                    after_samples.append(target_val)
                ctx.df.at[idx, col] = target_val

    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue="Inconsistent category spelling or casing variations",
        affected_column=", ".join(cols) or "none",
        operation=op.operation,
        affected_count=affected,
        before_samples=before_samples,
        after_samples=after_samples,
        reason=op.reason,
        validation_result="Passed: unified equivalent category representations",
        status="applied" if affected > 0 else "skipped",
        timestamp=_now_iso(),
    )


def _format_imputed_value(val: float, is_int_col: bool) -> Any:
    return int(round(val)) if is_int_col else round(float(val), 4)


def _observed_series(ctx: OperationContext, col: str) -> pd.Series:
    """Exclude estimates from earlier operations and reflection passes."""
    s = ctx.df[col]
    estimated = ctx.imputed_cells.get(col)
    return s.mask(s.index.astype(str).isin(estimated)) if estimated else s


def _observed_numeric_predictors(
    ctx: OperationContext, target: str
) -> Iterator[Tuple[str, pd.Series]]:
    excluded = (ID_NAME_PATTERN, PHONE_NAME_PATTERN, EMAIL_NAME_PATTERN, ADDRESS_NAME_PATTERN, DATE_NAME_PATTERN)
    for name in ctx.df.columns:
        if name == target or name in ctx.protected_columns or any(p.search(str(name)) for p in excluded):
            continue
        s = ctx.df[name]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            values = _observed_series(ctx, name).astype(float)
            yield name, values.where(np.isfinite(values))


def _boolean_fills(
    ctx: OperationContext, col: str, missing: pd.Series, notes: List[str]
) -> Tuple[pd.Series, Optional[bool]]:
    observed = _observed_series(ctx, col)
    if not pd.api.types.is_bool_dtype(observed):
        observed = observed.map(lambda v: BOOL_TOKENS.get(normalize_boolean_token(v))).astype("boolean")
    recovered = pd.Series(False, index=missing.index)
    for name, counts in _observed_numeric_predictors(ctx, col):
        positive = counts.gt(0)
        candidates = missing & positive & ~recovered
        if not candidates.any():
            continue
        # A count has non-negative whole values and an observed zero baseline.
        if not (counts.eq(0) & observed.notna()).any() or counts.lt(0).any() or (counts.dropna() % 1 != 0).any():
            continue
        evidence = observed[positive].dropna()
        if evidence.empty or evidence.mean() < 0.99:
            continue
        recovered |= candidates
        notes.append(
            f"{col}: cross_column_rule ({name} > 0, {int(evidence.sum())}/{len(evidence)} "
            f"observed flags True, {int(candidates.sum())} recovered)"
        )
        if not (missing & ~recovered).any():
            break

    # Estimate the majority before adding any recovered flags.
    mode = None
    if (missing & ~recovered).any():
        frequencies = observed.value_counts(normalize=True)
        if observed.count() >= 3 and frequencies.iloc[0] >= 0.60:
            mode = bool(frequencies.index[0])
            notes.append(f"{col}: mode={mode} ({frequencies.iloc[0]:.1%} of observed flags)")
        else:
            notes.append(f"Skipped: {col} has no clear observed boolean mode for remaining nulls")
    return recovered, mode


def _linear_relation_fills(ctx: OperationContext, col: str, notes: List[str]) -> pd.Series:
    """Fit on observed pairs and use the strongest available predictor per missing row."""
    target = _observed_series(ctx, col).astype(float)
    missing = ctx.df[col].isna()
    finite_target = np.isfinite(target)
    observed = target[finite_target]
    if len(observed) < 30 or observed.nunique() < 2:
        return pd.Series(dtype=float)

    fits = []
    for name, predictor in _observed_numeric_predictors(ctx, col):
        if predictor.count() < 0.90 * len(target) or not predictor[missing].notna().any():
            continue
        pairs = predictor.notna() & finite_target
        n = int(pairs.sum())
        if n < 30:
            continue
        x = predictor[pairs].to_numpy()
        y = target[pairs].to_numpy()
        x_mean, y_mean = x.mean(), y.mean()
        dx, dy = x - x_mean, y - y_mean
        # Pearson r and the OLS slope share the same centered sums of products.
        xx, yy = dx @ dx, dy @ dy
        if xx == 0 or yy == 0:
            continue
        xy = dx @ dy
        r = xy / (math.sqrt(xx) * math.sqrt(yy))
        if np.isfinite(r) and abs(r) >= 0.99:
            slope = xy / xx
            fits.append((name, r, n, slope, x_mean, y_mean))

    if not fits:
        return pd.Series(dtype=float)
    # Use the finest observed decimal place, allowing only float representation noise.
    values = observed.to_numpy()
    decimals = next(
        (d for d in range(16) if np.allclose(values, values.round(d), rtol=1e-15, atol=0)),
        None,
    )
    result = pd.Series(np.nan, index=target.index[missing])
    for name, r, n, slope, x_mean, y_mean in sorted(fits, key=lambda fit: -abs(fit[1])):
        rows = result.index[result.isna()]
        x = _observed_series(ctx, name).loc[rows].astype(float)
        estimates = y_mean + slope * (x - x_mean)
        estimates = estimates[np.isfinite(estimates)]
        if estimates.empty:
            continue
        result.loc[estimates.index] = estimates.round(decimals) if decimals is not None else estimates
        notes.append(f"{col}: linear_relation ({name}, r={r:.6f}, {n} observed pairs, {len(estimates)} filled)")
        if result.notna().all():
            break
    return result.dropna()


def _select_numeric_predictors(
    df: pd.DataFrame, target_col: str, protected: Set[str], max_missing_ratio: float = 0.5
) -> List[str]:
    """Pick clean numeric predictor columns excluding target, protected IDs, constant, and sparse cols."""
    predictors: List[str] = []
    for c in df.columns:
        c_str = str(c)
        if c_str == target_col or c_str in protected:
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.isna().mean() > max_missing_ratio:
            continue
        valid = s.dropna()
        if len(valid) < 5 or float(valid.std(ddof=0)) == 0.0:
            continue
        predictors.append(c_str)
    return predictors


def _impute_column_group(
    df: pd.DataFrame,
    col: str,
    group_by: str,
    agg: str = "median",
    min_group_size: Optional[int] = None,
    fallback_to_global: bool = True,
) -> Tuple[pd.Series, int, int, str]:
    """Group-based imputation evaluating minimum group sizes to prevent small-sample noise."""
    s = df[col]
    na_mask = s.isna()
    if group_by not in df.columns or group_by == col:
        return s, 0, int(na_mask.sum()), "Skipped: invalid group_by column"

    eff_min = min_group_size if min_group_size is not None else (3 if len(df) < 50 else 5)
    is_num = pd.api.types.is_numeric_dtype(s)
    is_int = pd.api.types.is_integer_dtype(s)

    valid_df = df.loc[~na_mask & df[group_by].notna(), [group_by, col]]
    group_stats: Dict[Any, Any] = {}
    for g_val, grp in valid_df.groupby(group_by):
        if len(grp) < eff_min:
            continue
        vals = grp[col].dropna()
        if len(vals) < eff_min:
            continue
        if is_num and agg in {"median", "mean"}:
            num_vals = pd.to_numeric(vals, errors="coerce").dropna()
            if len(num_vals) > 0:
                est = float(num_vals.median()) if agg == "median" else float(num_vals.mean())
                group_stats[g_val] = _format_imputed_value(est, is_int)
        else:
            modes = vals.mode()
            if len(modes) > 0:
                group_stats[g_val] = modes.iloc[0]

    global_fallback: Any = None
    if fallback_to_global:
        obs = s.dropna()
        if len(obs) > 0:
            if is_num and agg in {"median", "mean"}:
                num_obs = pd.to_numeric(obs, errors="coerce").dropna()
                if len(num_obs) > 0:
                    est = float(num_obs.median()) if agg == "median" else float(num_obs.mean())
                    global_fallback = _format_imputed_value(est, is_int)
            else:
                modes = obs.mode()
                if len(modes) > 0:
                    global_fallback = modes.iloc[0]

    out = s.copy()
    imputed_cnt = 0
    preserved_cnt = 0
    for idx in df.index[na_mask]:
        g_val = df.at[idx, group_by]
        if pd.notna(g_val) and g_val in group_stats:
            out.at[idx] = group_stats[g_val]
            imputed_cnt += 1
        elif global_fallback is not None:
            out.at[idx] = global_fallback
            imputed_cnt += 1
        else:
            preserved_cnt += 1

    note = (
        f"Group {agg} by '{group_by}' (min_group_size={eff_min}, qualified_groups={len(group_stats)}, "
        f"imputed={imputed_cnt}, preserved_small_or_null_groups={preserved_cnt})"
    )
    return out, imputed_cnt, preserved_cnt, note


def _impute_column_knn(
    df: pd.DataFrame, col: str, protected: Set[str], n_neighbors: int = 5
) -> Tuple[pd.Series, int, str]:
    """Distance-weighted KNN imputation using scaled non-protected numeric predictors."""
    from sklearn.impute import KNNImputer
    from sklearn.preprocessing import StandardScaler

    s = pd.to_numeric(df[col], errors="coerce")
    na_mask = s.isna()
    obs = s.dropna()
    predictors = _select_numeric_predictors(df, col, protected)
    if len(predictors) < 1 or len(obs) < 10:
        return df[col], 0, f"Insufficient predictors ({len(predictors)}) or observations ({len(obs)}) for KNN"

    work_cols = [col] + predictors[:8]
    mat = df[work_cols].apply(pd.to_numeric, errors="coerce")
    # Exclude rows where all predictors are missing from imputation target
    has_pred_mask = mat[predictors[:8]].notna().any(axis=1)
    impute_mask = na_mask & has_pred_mask
    if not impute_mask.any():
        return df[col], 0, "No missing rows had predictor features available for KNN"

    fit_df = mat.loc[~na_mask & has_pred_mask]
    if len(fit_df) < 10:
        return df[col], 0, "Fewer than 10 complete/usable training rows for KNN"
    if len(fit_df) > 10000:
        fit_df = fit_df.iloc[:10000]

    k = max(2, min(int(n_neighbors), len(fit_df) - 1))
    scaler = StandardScaler()
    scaler.fit(fit_df.to_numpy(dtype=float))

    scaled_fit = scaler.transform(fit_df.to_numpy(dtype=float))
    imputer = KNNImputer(n_neighbors=k, weights="distance")
    imputer.fit(scaled_fit)

    target_rows = mat.loc[impute_mask].to_numpy(dtype=float)
    imputed_scaled = imputer.transform(scaler.transform(target_rows))
    imputed_orig = scaler.inverse_transform(imputed_scaled)[:, 0]

    obs_min, obs_max = float(obs.min()), float(obs.max())
    is_int = pd.api.types.is_integer_dtype(df[col])
    out = df[col].copy()
    applied = 0
    for idx, pred_val in zip(df.index[impute_mask], imputed_orig):
        if math.isnan(float(pred_val)):
            continue
        clipped = min(max(float(pred_val), obs_min), obs_max)
        out.at[idx] = _format_imputed_value(clipped, is_int)
        applied += 1

    return out, applied, f"KNN (k={k}, predictors={predictors[:4]}, bounds=[{obs_min}, {obs_max}])"


def _impute_column_regression(
    df: pd.DataFrame, col: str, protected: Set[str], min_r2: float = 0.05
) -> Tuple[pd.Series, int, str]:
    """Ridge regression imputation validated by in-sample R^2 and observed bounds."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    s = pd.to_numeric(df[col], errors="coerce")
    na_mask = s.isna()
    obs = s.dropna()
    predictors = _select_numeric_predictors(df, col, protected)
    if len(predictors) < 1 or len(obs) < 10:
        return df[col], 0, f"Insufficient predictors ({len(predictors)}) or observations ({len(obs)}) for regression"

    # Rank predictors by correlation with target
    corr_preds: List[str] = []
    for p in predictors:
        pair = pd.concat([s, pd.to_numeric(df[p], errors="coerce")], axis=1).dropna()
        if len(pair) >= 10:
            r = float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))
            if not math.isnan(r) and abs(r) >= 0.15:
                corr_preds.append(p)
    if not corr_preds:
        return df[col], 0, "No numeric predictors with |r| >= 0.15 for regression imputation"

    # Prefer predictors that are actually observed on the missing target rows (avoid co-missing median bias)
    obs_on_missing = [p for p in corr_preds if df.loc[na_mask, p].notna().mean() >= 0.5]
    if obs_on_missing:
        corr_preds = obs_on_missing

    X_all = df[corr_preds[:8]].apply(pd.to_numeric, errors="coerce")
    has_pred_mask = X_all.notna().any(axis=1)
    train_mask = (~na_mask) & has_pred_mask
    impute_mask = na_mask & has_pred_mask
    if int(train_mask.sum()) < 10 or not impute_mask.any():
        return df[col], 0, "Insufficient training or target rows with predictor observations"

    # Fill missing predictor cells ONLY inside temporary design matrix using training medians
    train_X = X_all.loc[train_mask].copy()
    if len(train_X) > 15000:
        train_X = train_X.iloc[:15000]
    train_y = s.loc[train_X.index].to_numpy(dtype=float)

    pred_medians = train_X.median()
    train_X_filled = train_X.fillna(pred_medians).to_numpy(dtype=float)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_X_filled)

    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, train_y)
    r2 = float(model.score(X_train_scaled, train_y))
    if math.isnan(r2) or r2 < min_r2:
        return df[col], 0, f"Regression R^2={r2:.3f} below threshold ({min_r2}); preserved nulls to avoid poor estimates"

    pred_X_filled = X_all.loc[impute_mask].fillna(pred_medians).to_numpy(dtype=float)
    preds = model.predict(scaler.transform(pred_X_filled))

    obs_min, obs_max = float(obs.min()), float(obs.max())
    is_int = pd.api.types.is_integer_dtype(df[col])
    out = df[col].copy()
    applied = 0
    for idx, p_val in zip(df.index[impute_mask], preds):
        if math.isnan(float(p_val)):
            continue
        clipped = min(max(float(p_val), obs_min), obs_max)
        out.at[idx] = _format_imputed_value(clipped, is_int)
        applied += 1

    return out, applied, f"Ridge Regression (R^2={r2:.3f}, predictors={corr_preds[:4]})"


def _impute_column_mice(
    df: pd.DataFrame, col: str, protected: Set[str], max_iter: int = 10
) -> Tuple[pd.Series, int, str]:
    """Deterministic MICE / IterativeImputer restricted to imputing missing cells in target column."""
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    s = pd.to_numeric(df[col], errors="coerce")
    na_mask = s.isna()
    obs = s.dropna()
    predictors = _select_numeric_predictors(df, col, protected)
    if len(predictors) < 1 or len(obs) < 10:
        return df[col], 0, f"Insufficient predictors ({len(predictors)}) or observations ({len(obs)}) for MICE"

    work_cols = [col] + predictors[:8]
    mat = df[work_cols].apply(pd.to_numeric, errors="coerce")
    has_pred_mask = mat[predictors[:8]].notna().any(axis=1)
    impute_mask = na_mask & has_pred_mask
    if not impute_mask.any():
        return df[col], 0, "No missing rows had auxiliary predictors available for MICE"

    fit_mat = mat.loc[has_pred_mask]
    if len(fit_mat) > 10000:
        fit_mat = fit_mat.iloc[:10000]

    imputer = IterativeImputer(max_iter=int(max_iter), random_state=42, sample_posterior=False)
    imputer.fit(fit_mat.to_numpy(dtype=float))
    transformed = imputer.transform(mat.loc[impute_mask].to_numpy(dtype=float))[:, 0]

    obs_min, obs_max = float(obs.min()), float(obs.max())
    is_int = pd.api.types.is_integer_dtype(df[col])
    out = df[col].copy()
    applied = 0
    for idx, p_val in zip(df.index[impute_mask], transformed):
        if math.isnan(float(p_val)):
            continue
        clipped = min(max(float(p_val), obs_min), obs_max)
        out.at[idx] = _format_imputed_value(clipped, is_int)
        applied += 1

    return out, applied, f"MICE IterativeImputer (max_iter={max_iter}, predictors={predictors[:4]})"


def _op_impute_missing(ctx: OperationContext, op: PlannedOperation) -> OperationLogEntry:
    cols = _resolve_columns(ctx.df, op.target_columns)
    strategy = str(op.params.get("strategy") or op.params.get("method") or "median").lower()
    constant_val = op.params.get("value")
    group_by = op.params.get("group_by")
    force = bool(op.params.get("force", False))
    fallback_strategy = op.params.get("fallback_strategy")
    method_counts: Counter[str] = Counter()
    before_samples: List[Any] = []
    after_samples: List[Any] = []
    notes: List[str] = []
    any_failed = False

    def record_fills(col: str, rows: pd.Index, method: str) -> None:
        if rows.empty:
            return
        method_counts[method] += len(rows)
        col_imp = ctx.imputed_cells.setdefault(col, {})
        col_imp.update((str(idx), method) for idx in rows)
        for idx in rows[:3]:
            if len(before_samples) < 5:
                before_samples.append(f"{col}: null")
                after_samples.append(f"{col}: {to_json_safe(ctx.df.at[idx, col])} (imputed:{method})")

    supported_strategies = {"auto", "mean", "median", "mode", "constant", "ffill", "group", "knn", "regression", "mice"}
    if strategy not in supported_strategies:
        return OperationLogEntry(
            step_index=ctx.next_step(),
            detected_issue=f"Missing values (unsupported strategy: {strategy})",
            affected_column=", ".join(cols) or "none",
            operation=op.operation,
            affected_count=0,
            selected_method=strategy,
            reason=op.reason,
            validation_result=f"Failed: unsupported imputation strategy '{strategy}'",
            status="failed",
            timestamp=_now_iso(),
        )

    for col in cols:
        if col in ctx.protected_columns and not force:
            ctx.safety_blocked_count += 1
            ctx.add_flag(
                column=col,
                issue_type="protected_imputation_skipped",
                message=f"Did not impute missing values in protected identifier column '{col}'.",
                severity="info",
                category="protected_skip",
                plain_english=(
                    f"Missing values in ID column '{col}' were left blank intentionally—identifiers should never be guessed."
                ),
            )
            notes.append(f"{col}: skipped (protected ID)")
            continue

        col_type_hint, col_is_prot, _ = infer_column_type(ctx.df[col], col)
        is_pii_or_freetext_col = bool(
            PHONE_NAME_PATTERN.search(col)
            or EMAIL_NAME_PATTERN.search(col)
            or ADDRESS_NAME_PATTERN.search(col)
            or PERSON_NAME_PATTERN.search(col.strip())
            or FREE_TEXT_NAME_PATTERN.search(col)
            or col_is_prot
        )
        is_temporal_col = col_type_hint == "date" or pd.api.types.is_datetime64_any_dtype(ctx.df[col]) or bool(DATE_NAME_PATTERN.search(col))
        if (is_pii_or_freetext_col or is_temporal_col) and not force:
            ctx.safety_blocked_count += 1
            kind_lbl = (
                "temporal/date"
                if is_temporal_col
                else ("free-text/notes" if FREE_TEXT_NAME_PATTERN.search(col) else "protected PII/contact")
            )
            ctx.add_flag(
                column=col,
                issue_type="protected_imputation_skipped",
                message=f"Preserved nulls in {kind_lbl} column '{col}' to avoid fabricating sensitive, free-text, or temporal records.",
                severity="info",
                category="protected_skip",
                plain_english=(
                    f"Missing entries in {kind_lbl} column '{col}' were kept blank intentionally so no personal details, dates, or free-text notes are invented."
                ),
            )
            notes.append(f"{col}: skipped ({kind_lbl})")
            continue

        is_boolean = col_type_hint == "boolean"
        na_mask = ctx.df[col].isna()
        if is_boolean and not pd.api.types.is_bool_dtype(ctx.df[col]):
            na_mask |= ctx.df[col].astype(str).str.strip().isin(["", "?"])
        na_count = int(na_mask.sum())
        if na_count == 0:
            continue

        missing_ratio = na_count / max(len(ctx.df), 1)
        is_numeric_target = not is_boolean and (
            pd.api.types.is_numeric_dtype(ctx.df[col])
            or col_type_hint == "number"
            or strategy in {"median", "mean", "knn", "regression", "mice"}
        )
        max_allowed_missing = 0.45 if is_numeric_target else 0.30
        if missing_ratio > max_allowed_missing and strategy != "constant" and not force:
            ctx.safety_blocked_count += 1
            ctx.add_flag(
                column=col,
                issue_type="high_missingness",
                message=f"Column '{col}' has {missing_ratio*100:.1f}% missing values; preserved nulls to avoid inventing data.",
                severity="warning",
                category="protected_skip",
                plain_english=(
                    f"Column '{col}' is missing {missing_ratio*100:.1f}% of its values, so we left blank cells empty instead of guessing unreliable numbers."
                ),
            )
            notes.append(f"{col}: preserved ({missing_ratio*100:.1f}% missing)")
            continue

        if is_boolean and strategy in {"mode", "group", "auto", "median", "mean", "knn"}:
            recovered, mode = _boolean_fills(ctx, col, na_mask, notes)
            if not pd.api.types.is_bool_dtype(ctx.df[col]) and (recovered.any() or mode is not None):
                ctx.df[col] = ctx.df[col].astype(object)
            if recovered.any():
                ctx.df.loc[recovered, col] = True
                record_fills(col, ctx.df.index[recovered], "cross_column_rule")
            if mode is not None:
                remaining = na_mask & ~recovered
                ctx.df.loc[remaining, col] = mode
                record_fills(col, ctx.df.index[remaining], "mode")
            continue

        # Skip numeric imputation on preserved mixed-text columns (>5% non-missing non-numeric values)
        agg_param = str(op.params.get("agg", "")).lower()
        if strategy in {"auto", "median", "mean", "knn", "regression", "mice", "group"} and not pd.api.types.is_numeric_dtype(ctx.df[col]) and not force:
            parsed_chk = parse_numeric_series(ctx.df[col], allow_compact_suffix=True)
            str_chk = ctx.df[col].astype(object).fillna("").astype(str).str.strip().str.lower()
            obs_chk = (~na_mask) & (~str_chk.apply(lambda t: t in MISSING_TOKENS or is_core_missing_token(t)))
            obs_cnt_chk = int(obs_chk.sum())
            fail_cnt_chk = int((obs_chk & parsed_chk.isna()).sum())
            is_categorical_group = strategy == "group" and (agg_param == "mode" or fail_cnt_chk == obs_cnt_chk)
            if not is_categorical_group and obs_cnt_chk > 0 and (fail_cnt_chk / obs_cnt_chk) > 0.05:
                ctx.safety_blocked_count += 1
                notes.append(f"{col}: preserved nulls (mixed text/non-numeric values)")
                continue

        # Capture observed values to verify 100% preservation after imputation
        observed_before = ctx.df.loc[~na_mask, col].copy()
        fallback_df = ctx.df
        if (
            col_type_hint == "number" and pd.api.types.is_numeric_dtype(ctx.df[col])
            and strategy in {"auto", "mean", "median", "knn", "group"}
        ):
            estimates = _linear_relation_fills(ctx, col, notes)
            if not estimates.empty:
                ctx.df.loc[estimates.index, col] = estimates
                record_fills(col, estimates.index, "linear_relation")
                na_mask = ctx.df[col].isna()
                na_count = int(na_mask.sum())
                if not na_count:
                    continue
                # Do not train fallback estimators on values just predicted.
                if strategy in {"group", "knn"}:
                    fallback_df = ctx.df.drop(index=estimates.index)

        applied_here = 0
        method = strategy

        if strategy == "constant" and constant_val is not None:
            ctx.df.loc[na_mask, col] = constant_val
            applied_here = na_count
            notes.append(f"{col}: constant={constant_val}")
        elif strategy in {"auto", "median", "mean"}:
            num_s = pd.to_numeric(observed_before, errors="coerce").dropna()
            if len(num_s) == 0:
                notes.append(f"{col}: skipped (no numeric observations)")
                continue
            chosen_strat = strategy
            if strategy == "auto":
                skew_v = float(num_s.skew()) if len(num_s) >= 3 and float(num_s.std(ddof=0)) > 0 else 0.0
                chosen_strat = "median" if (not math.isnan(skew_v) and abs(skew_v) > 1.0) else "mean"
            method = chosen_strat
            val = float(num_s.median()) if chosen_strat == "median" else float(num_s.mean())
            is_int = pd.api.types.is_integer_dtype(ctx.df[col]) or (num_s % 1 == 0).all()
            fill_val = _format_imputed_value(val, is_int)
            ctx.df.loc[na_mask, col] = fill_val
            applied_here = na_count
            notes.append(f"{col}: {chosen_strat}={fill_val}")
        elif strategy == "mode":
            modes = ctx.df[col].dropna().mode()
            if len(modes) == 0:
                notes.append(f"{col}: skipped (no mode)")
                continue
            fill_val = modes.iloc[0]
            ctx.df.loc[na_mask, col] = fill_val
            applied_here = na_count
            notes.append(f"{col}: mode={to_json_safe(fill_val)}")
        elif strategy == "ffill":
            ctx.df[col] = ctx.df[col].ffill()
            applied_here = int(na_mask.sum() - ctx.df[col].isna().sum())
            notes.append(f"{col}: ffill ({applied_here} filled)")
        elif strategy == "group":
            if not group_by or str(group_by) not in ctx.df.columns:
                notes.append(f"{col}: skipped (valid group_by column required)")
                continue
            agg = str(op.params.get("agg", "median")).lower()
            min_gs = op.params.get("min_group_size")
            fb_global = bool(op.params.get("fallback_to_global", True))
            new_s, imp_cnt, _, g_note = _impute_column_group(
                fallback_df, col, str(group_by), agg=agg, min_group_size=min_gs, fallback_to_global=fb_global
            )
            ctx.df.loc[na_mask, col] = new_s.loc[ctx.df.index[na_mask]]
            applied_here = imp_cnt
            notes.append(f"{col}: {g_note}")
        elif strategy in {"knn", "regression", "mice"}:
            try:
                if strategy == "knn":
                    k = int(op.params.get("n_neighbors", 5))
                    new_s, imp_cnt, adv_note = _impute_column_knn(fallback_df, col, ctx.protected_columns, n_neighbors=k)
                elif strategy == "regression":
                    new_s, imp_cnt, adv_note = _impute_column_regression(ctx.df, col, ctx.protected_columns)
                else:
                    max_it = int(op.params.get("max_iter", 10))
                    new_s, imp_cnt, adv_note = _impute_column_mice(ctx.df, col, ctx.protected_columns, max_iter=max_it)
            except Exception as exc:
                any_failed = True
                notes.append(f"{col}: {strategy} failed ({exc})")
                imp_cnt = 0
                new_s = ctx.df[col]
                adv_note = str(exc)

            if imp_cnt > 0:
                ctx.df.loc[na_mask, col] = new_s.loc[ctx.df.index[na_mask]]
                applied_here = imp_cnt
                notes.append(f"{col}: {adv_note}")
            elif fallback_strategy in {"median", "mean", "mode"}:
                # Only fall back if explicitly justified/configured
                num_s = pd.to_numeric(observed_before, errors="coerce").dropna()
                if fallback_strategy in {"median", "mean"} and len(num_s) > 0:
                    val = float(num_s.median()) if fallback_strategy == "median" else float(num_s.mean())
                    is_int = pd.api.types.is_integer_dtype(ctx.df[col]) or (num_s % 1 == 0).all()
                    fill_val = _format_imputed_value(val, is_int)
                    ctx.df.loc[na_mask, col] = fill_val
                    applied_here = na_count
                    method = fallback_strategy
                    notes.append(f"{col}: {adv_note} -> fallback {fallback_strategy}={fill_val}")
            else:
                notes.append(f"{col}: preserved nulls ({adv_note})")

        # Integrity assertion: observed values must remain untouched
        if not ctx.df.loc[observed_before.index, col].equals(observed_before):
            ctx.df.loc[observed_before.index, col] = observed_before

        if applied_here > 0:
            record_fills(col, ctx.df.index[na_mask & ctx.df[col].notna()], method)

    affected = sum(method_counts.values())
    selected = ", ".join(method_counts) or strategy
    status: str = "applied" if affected > 0 else ("failed" if any_failed else "skipped")
    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue=f"Missing values (strategy: {selected})",
        affected_column=", ".join(cols) or "none",
        operation=op.operation,
        affected_count=affected,
        selected_method=selected,
        before_samples=before_samples,
        after_samples=after_samples,
        reason=op.reason if selected == strategy else f"Filled missing values using {selected}.",
        validation_result=f"{'Passed' if status != 'failed' else 'Failed'}: {'; '.join(notes) or 'no missing cells imputed'}",
        status=status,  # type: ignore[arg-type]
        timestamp=_now_iso(),
    )


def _op_flag_outliers(ctx: OperationContext, op: PlannedOperation) -> OperationLogEntry:
    cols = _resolve_columns(ctx.df, op.target_columns)
    flagged_count = 0
    samples: List[Any] = []

    for col in cols:
        if col in ctx.protected_columns:
            continue
        num_s = parse_numeric_series(ctx.df[col], allow_compact_suffix=True)
        imp_labels = set((ctx.imputed_cells.get(col) or {}).keys())
        if imp_labels:
            obs_mask = pd.Series([str(idx) not in imp_labels for idx in num_s.index], index=num_s.index)
            eval_s = num_s.where(obs_mask)
        else:
            eval_s = num_s
        valid = eval_s.dropna()
        if len(valid) < 8:
            continue
        q1 = float(valid.quantile(0.25))
        q3 = float(valid.quantile(0.75))
        iqr = q3 - q1
        low_bound = q1 - 1.5 * iqr
        high_bound = q3 + 1.5 * iqr

        # Also check obvious impossible negatives for age/salary/price/quantity columns
        non_neg_hint = bool(re.search(r"(age|salary|income|price|cost|amount|qty|quantity|duration|experience)", col, re.I))

        for idx, val in eval_s.items():
            if pd.isna(val):
                continue
            v = float(val)
            is_impossible_neg = non_neg_hint and v < 0
            is_iqr_outlier = iqr > 0 and (v < low_bound or v > high_bound)
            if is_impossible_neg or is_iqr_outlier:
                flagged_count += 1
                pos_r = int(ctx.df.index.get_loc(idx))
                msg = (
                    f"Impossible negative value {v} in '{col}'"
                    if is_impossible_neg
                    else f"Statistical outlier {v} in '{col}' (IQR bounds [{low_bound:.2f}, {high_bound:.2f}])"
                )
                plain = (
                    f"Row {pos_r + 1} in '{col}' has a negative value ({v}), which is usually a data-entry typo. "
                    "Your original number was kept untouched so you can verify or fix it."
                    if is_impossible_neg
                    else f"Row {pos_r + 1} in '{col}' has an unusually extreme value ({v}) compared to typical entries ({low_bound:.2f} to {high_bound:.2f}). "
                    "We kept it untouched in case it is a real outlier."
                )
                ctx.add_flag(
                    column=col,
                    issue_type="impossible_value" if is_impossible_neg else "statistical_outlier",
                    row_index=pos_r,
                    original_value=v,
                    message=msg,
                    severity="high" if is_impossible_neg else "warning",
                    category="needs_review" if is_impossible_neg else "kept_as_is",
                    plain_english=plain,
                )
                if len(samples) < 5:
                    samples.append(f"row {int(ctx.df.index.get_loc(idx)) + 1}: {col}={v}")

    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue="Suspicious outliers or domain-impossible numerical values",
        affected_column=", ".join(cols) or "none",
        operation=op.operation,
        affected_count=flagged_count,
        before_samples=samples,
        after_samples=["preserved & flagged for review"] * len(samples),
        reason=op.reason,
        validation_result="Passed: flagged anomalies without silently deleting data",
        status="flagged" if flagged_count > 0 else "skipped",
        timestamp=_now_iso(),
    )


def _op_cap_outliers(ctx: OperationContext, op: PlannedOperation) -> OperationLogEntry:
    cols = _resolve_columns(ctx.df, op.target_columns)
    affected = 0
    before_samples: List[Any] = []
    after_samples: List[Any] = []
    for col in cols:
        if col in ctx.protected_columns:
            continue
        num_s = pd.to_numeric(ctx.df[col], errors="coerce")
        valid = num_s.dropna()
        if len(valid) < 8:
            continue
        q1, q3 = float(valid.quantile(0.25)), float(valid.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            continue
        low = float(op.params.get("min_val", q1 - 1.5 * iqr))
        high = float(op.params.get("max_val", q3 + 1.5 * iqr))
        mask = (num_s < low) | (num_s > high)
        cnt = int(mask.sum())
        if cnt > 0:
            for idx in num_s[mask].head(3).index:
                before_samples.append(to_json_safe(num_s.at[idx]))
                clipped = min(max(float(num_s.at[idx]), low), high)
                after_samples.append(round(clipped, 4))
            ctx.df[col] = num_s.clip(lower=low, upper=high)
            affected += cnt

    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue="Extreme numerical outliers",
        affected_column=", ".join(cols) or "none",
        operation=op.operation,
        affected_count=affected,
        before_samples=before_samples,
        after_samples=after_samples,
        reason=op.reason,
        validation_result="Passed: winsorized values to IQR bounds",
        status="applied" if affected > 0 else "skipped",
        timestamp=_now_iso(),
    )


def _manual_value(df: pd.DataFrame, col: str, value: Any) -> Any:
    """Coerce a manual entry once, preserving typed values in other rows."""
    if value is None:
        return np.nan
    if pd.api.types.is_bool_dtype(df[col]):
        token = normalize_boolean_token(value)
        if token in BOOL_TOKENS:
            return BOOL_TOKENS[token]
    elif pd.api.types.is_numeric_dtype(df[col]):
        text = str(value).replace(",", "").strip()
        try:
            number = float(text)
        except ValueError:
            pass
        else:
            if not np.isfinite(number):
                raise ValueError("Enter a finite number or clear the cell.")
            if pd.api.types.is_integer_dtype(df[col]):
                if number.is_integer():
                    return int(text) if re.fullmatch(r"[+-]?\d+", text) else int(number)
                if (df[col].abs() > 2**53).any():
                    raise ValueError("A decimal would lose precision in other rows of this column.")
                df[col] = df[col].astype("Float64")
            return number
    else:
        return value
    # Preserve explicit text overrides in otherwise typed columns.
    df[col] = df[col].astype(object)
    return value


def _op_set_cell_value(ctx: OperationContext, op: PlannedOperation) -> OperationLogEntry:
    cols = _resolve_columns(ctx.df, op.target_columns)
    row_idx = op.params.get("row_index")
    new_val = op.params.get("value")
    if not cols or row_idx is None:
        return OperationLogEntry(
            step_index=ctx.next_step(),
            detected_issue="Targeted cell edit",
            affected_column=", ".join(cols) or "none",
            operation=op.operation,
            affected_count=0,
            reason=op.reason,
            validation_result="Skipped: missing row_index or column",
            status="skipped",
            timestamp=_now_iso(),
        )
    col = cols[0]
    pos_idx = int(row_idx)
    if pos_idx < 0 or pos_idx >= len(ctx.df):
        raise ValueError(f"Row index {pos_idx} is out of bounds (0..{len(ctx.df)-1}).")
    label_idx = ctx.df.index[pos_idx]

    old_val = ctx.df.at[label_idx, col]
    if isinstance(new_val, str) and new_val.strip().lower() in {"null", "none", "nan", ""}:
        new_val = None
    coerced_val = _manual_value(ctx.df, col, new_val)

    ctx.df.at[label_idx, col] = coerced_val
    if col in ctx.imputed_cells:
        ctx.imputed_cells[col].pop(str(label_idx), None)
    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue=f"User edit at row {pos_idx + 1}, column '{col}'",
        affected_column=col,
        operation=op.operation,
        affected_count=1,
        before_samples=[to_json_safe(old_val)],
        after_samples=[to_json_safe(coerced_val)],
        reason=op.reason,
        validation_result="Passed: updated target cell",
        status="user_edit",
        timestamp=_now_iso(),
    )


def _op_replace_values(ctx: OperationContext, op: PlannedOperation) -> OperationLogEntry:
    cols = _resolve_columns(ctx.df, op.target_columns) or list(ctx.df.columns)
    old_val = op.params.get("old_value")
    new_val = op.params.get("new_value")
    case_sensitive = bool(op.params.get("case_sensitive", False))
    row_indices = op.params.get("row_indices")

    affected = 0
    before_samples: List[Any] = []
    after_samples: List[Any] = []

    for col in cols:
        target_indices = row_indices if row_indices is not None else ctx.df.index
        # Read matches from the original dtype even if the first edit widens the column.
        source = ctx.df[col].copy()
        for idx in target_indices:
            if idx not in ctx.df.index:
                continue
            cur = source.at[idx]
            match = False
            if old_val is None:
                match = pd.isna(cur)
            elif pd.notna(cur):
                if isinstance(old_val, (int, float)) and pd.api.types.is_numeric_dtype(source):
                    match = cur == old_val
                elif case_sensitive:
                    match = str(cur) == str(old_val)
                else:
                    match = str(cur).strip().lower() == str(old_val).strip().lower()
            if match:
                affected += 1
                replacement = _manual_value(ctx.df, col, new_val)
                if len(before_samples) < 5:
                    before_samples.append(to_json_safe(cur))
                    after_samples.append(to_json_safe(replacement))
                ctx.df.at[idx, col] = replacement
                if col in ctx.imputed_cells:
                    ctx.imputed_cells[col].pop(str(idx), None)

    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue=f"Value replacement ({old_val} -> {new_val})",
        affected_column=", ".join(cols),
        operation=op.operation,
        affected_count=affected,
        before_samples=before_samples,
        after_samples=after_samples,
        reason=op.reason,
        validation_result=f"Passed: replaced {affected} matching values",
        status="user_edit" if affected > 0 else "skipped",
        timestamp=_now_iso(),
    )


def _op_rename_column(ctx: OperationContext, op: PlannedOperation) -> OperationLogEntry:
    cols = _resolve_columns(ctx.df, op.target_columns)
    new_name = str(op.params.get("new_name", "")).strip()
    if not cols or not new_name:
        return OperationLogEntry(
            step_index=ctx.next_step(),
            detected_issue="Column rename",
            affected_column=", ".join(cols) or "none",
            operation=op.operation,
            affected_count=0,
            reason=op.reason,
            validation_result="Skipped: missing target column or new_name",
            status="skipped",
            timestamp=_now_iso(),
        )
    old_name = cols[0]
    if new_name in ctx.df.columns and new_name != old_name:
        raise ValueError(f"Column '{new_name}' already exists.")
    ctx.df = ctx.df.rename(columns={old_name: new_name})
    if old_name in ctx.imputed_cells:
        ctx.imputed_cells[new_name] = ctx.imputed_cells.pop(old_name)
    for fl in ctx.flags:
        if fl.column == old_name:
            fl.column = new_name
    if old_name in ctx.protected_columns:
        ctx.protected_columns.remove(old_name)
        ctx.protected_columns.add(new_name)
    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue=f"Column rename '{old_name}' -> '{new_name}'",
        affected_column=new_name,
        operation=op.operation,
        affected_count=1,
        before_samples=[old_name],
        after_samples=[new_name],
        reason=op.reason,
        validation_result="Passed: column renamed without altering data",
        status="user_edit",
        timestamp=_now_iso(),
    )


def _op_delete_rows(ctx: OperationContext, op: PlannedOperation) -> OperationLogEntry:
    pos_indices = [int(i) for i in (op.params.get("row_indices") or []) if 0 <= int(i) < len(ctx.df)]
    if not pos_indices:
        return OperationLogEntry(
            step_index=ctx.next_step(),
            detected_issue="Row deletion",
            affected_column="*",
            operation=op.operation,
            affected_count=0,
            reason=op.reason,
            validation_result="Skipped: no matching row indices",
            status="skipped",
            timestamp=_now_iso(),
        )
    drop_positions = set(pos_indices)
    keep_mask = pd.Series([i not in drop_positions for i in range(len(ctx.df))], index=ctx.df.index)
    ctx.drop_rows_by_mask(keep_mask)
    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue="User-requested row deletion",
        affected_column="*",
        operation=op.operation,
        affected_count=len(pos_indices),
        before_samples=[f"rows: {pos_indices[:5]}"],
        after_samples=["deleted"],
        reason=op.reason,
        validation_result=f"Passed: deleted {len(pos_indices)} row(s)",
        status="user_edit",
        timestamp=_now_iso(),
    )


_YEAR_SPAN_RE = re.compile(r"((?:18|19|20)\d{2})\s*(?:([–\-])\s*((?:18|19|20)\d{2})?)?")


def _op_extract_year_range(ctx: OperationContext, op: PlannedOperation) -> OperationLogEntry:
    """Safely normalize release year / year-span strings like (2021), (2010–2022), (2013– )."""
    cols = _resolve_columns(ctx.df, op.target_columns)
    affected = 0
    single_years = 0
    closed_ranges = 0
    open_ranges = 0
    unparseable = 0
    before_samples: List[Any] = []
    after_samples: List[Any] = []

    for col in cols:
        if col in ctx.protected_columns:
            continue
        orig = ctx.df[col]
        non_na = orig.dropna()
        if non_na.empty:
            continue
        raw_s = non_na.astype(str).str.strip()
        raw_s = raw_s.loc[raw_s.ne("")]
        if raw_s.empty:
            continue

        norm_map: Dict[str, str] = {}
        kind_map: Dict[str, str] = {}
        for raw_tok in raw_s.unique().tolist():
            matches = _YEAR_SPAN_RE.findall(raw_tok)
            if not matches:
                continue
            start_y, dash, end_y = matches[-1]
            if end_y:
                norm_map[raw_tok] = f"{start_y}-{end_y}"
                kind_map[raw_tok] = "closed"
            elif dash:
                norm_map[raw_tok] = f"{start_y}-?"
                kind_map[raw_tok] = "open"
            else:
                norm_map[raw_tok] = start_y
                kind_map[raw_tok] = "single"

        mapped_kind = raw_s.map(kind_map)
        unparse_mask = mapped_kind.isna()
        if bool(unparse_mask.any()):
            unparseable += int(unparse_mask.sum())
            lbl_to_pos = {lbl: p for p, lbl in enumerate(ctx.df.index)}
            for idx in raw_s.index[unparse_mask].tolist():
                pos_r = int(lbl_to_pos.get(idx, 0))
                raw_txt = raw_s.at[idx]
                ctx.add_flag(
                    column=col,
                    issue_type="unparseable_year_range",
                    row_index=pos_r,
                    original_value=orig.at[idx],
                    message=f"Could not parse release year/range '{raw_txt}' in '{col}'; original value preserved.",
                    severity="warning",
                    category="needs_review",
                    plain_english=(
                        f"Row {pos_r + 1} in '{col}' contains '{raw_txt}', which doesn't look like a standard year or year span. "
                        "Your original text was kept untouched."
                    ),
                )

        valid_mask = ~unparse_mask
        if bool(valid_mask.any()):
            vk = mapped_kind.loc[valid_mask]
            closed_ranges += int((vk == "closed").sum())
            open_ranges += int((vk == "open").sum())
            single_years += int((vk == "single").sum())

            valid_raw = raw_s.loc[valid_mask]
            normalized_s = valid_raw.map(norm_map)
            diff_mask = normalized_s.ne(valid_raw)
            cnt = int(diff_mask.sum())
            if cnt > 0:
                affected += cnt
                if len(before_samples) < 6:
                    need = 6 - len(before_samples)
                    before_samples.extend(valid_raw.loc[diff_mask].head(need).tolist())
                    after_samples.extend(normalized_s.loc[diff_mask].head(need).tolist())
                ctx.df.loc[normalized_s.index[diff_mask], col] = normalized_s.loc[diff_mask]

    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue="Release year or open/closed year-range formatting",
        affected_column=", ".join(cols) or "none",
        operation=op.operation,
        affected_count=affected,
        selected_method="year_range_extraction",
        before_samples=before_samples,
        after_samples=after_samples,
        reason=op.reason,
        validation_result=(
            f"Passed: normalized {single_years} single year(s), preserved {closed_ranges} closed range(s) "
            f"and {open_ranges} ongoing range(s); left {unparseable} unparseable value(s) unchanged (flagged)"
        ),
        status="applied" if affected > 0 else "skipped",
        timestamp=_now_iso(),
    )


def _norm_entity_str(val: Any) -> str:
    if pd.isna(val):
        return ""
    return re.sub(r"[^a-z0-9 ]+", "", str(val).strip().lower()).strip()


def _op_flag_near_duplicates(ctx: OperationContext, op: PlannedOperation) -> OperationLogEntry:
    """Detect and flag potential near-duplicate entities without deleting any rows."""
    cols = _resolve_columns(ctx.df, op.target_columns)
    if not cols:
        # Auto-pick first non-protected text/category column
        cols = [
            str(c)
            for c in ctx.df.columns
            if str(c) not in ctx.protected_columns
            and (ctx.df[c].dtype == object or pd.api.types.is_string_dtype(ctx.df[c]))
        ][:2]

    if not cols:
        return OperationLogEntry(
            step_index=ctx.next_step(),
            detected_issue="Near-duplicate entity detection",
            affected_column="none",
            operation=op.operation,
            affected_count=0,
            selected_method="blocked_fuzzy_match",
            reason=op.reason,
            validation_result="Skipped: no text columns available",
            status="skipped",
            timestamp=_now_iso(),
        )

    primary_col = cols[0]
    context_cols = cols[1:] if len(cols) > 1 else [
        c for c in ctx.df.columns if str(c) != primary_col and str(c) not in ctx.protected_columns
    ][:6]
    threshold = float(op.params.get("threshold", 0.88))

    # Build O(N) blocking buckets on normalized prefix
    buckets: Dict[str, List[Tuple[int, str, str]]] = {}
    for pos, idx in enumerate(ctx.df.index):
        raw_val = ctx.df.at[idx, primary_col]
        norm = _norm_entity_str(raw_val)
        if len(norm) < 3:
            continue
        key = re.sub(r"\s+", "", norm)[:6]
        buckets.setdefault(key, []).append((pos, str(raw_val), norm))

    flagged_pairs = 0
    sample_pairs: List[str] = []
    max_flags_emit = 100

    for items in buckets.values():
        if len(items) < 2 or len(items) > 60:
            # Skip huge single-show buckets (e.g. 60+ distinct TV series episodes) unless exact context matches
            if len(items) > 60:
                continue
        for i in range(len(items)):
            pos_a, raw_a, norm_a = items[i]
            for j in range(i + 1, len(items)):
                pos_b, raw_b, norm_b = items[j]
                if raw_a == raw_b:
                    # Exact same primary string: only near-dup if secondary context is nearly identical too
                    # (preserves distinct TV episodes with different descriptions/durations)
                    ctx_diffs = 0
                    ctx_checked = 0
                    for cc in context_cols:
                        va = ctx.df.iloc[pos_a][cc]
                        vb = ctx.df.iloc[pos_b][cc]
                        if pd.isna(va) and pd.isna(vb):
                            continue
                        ctx_checked += 1
                        if _norm_entity_str(va) != _norm_entity_str(vb):
                            ctx_diffs += 1
                    if ctx_checked == 0 or ctx_diffs > 0:
                        continue
                    sim = 1.0
                else:
                    sim = difflib.SequenceMatcher(None, norm_a, norm_b).ratio()
                    if sim < threshold:
                        continue
                    # If context columns differ strongly (e.g. different years/episodes), skip
                    if context_cols:
                        cc0 = context_cols[0]
                        va0 = _norm_entity_str(ctx.df.iloc[pos_a][cc0])
                        vb0 = _norm_entity_str(ctx.df.iloc[pos_b][cc0])
                        if va0 and vb0 and va0 != vb0:
                            continue

                flagged_pairs += 1
                if flagged_pairs <= max_flags_emit:
                    ctx.add_flag(
                        column=primary_col,
                        issue_type="near_duplicate",
                        row_index=pos_b,
                        original_value=raw_b,
                        message=(
                            f"Possible near-duplicate of row {pos_a + 1} ('{raw_a}' vs '{raw_b}', "
                            f"similarity={sim:.2f} on {primary_col}); preserved for review."
                        ),
                        severity="warning",
                        category="kept_as_is",
                        plain_english=(
                            f"Row {pos_b + 1} ('{raw_b}') looks very similar to Row {pos_a + 1} ('{raw_a}') in '{primary_col}'. "
                            "Both rows were kept safely so you can confirm whether they are distinct records."
                        ),
                    )
                if len(sample_pairs) < 5:
                    sample_pairs.append(f"rows {pos_a + 1} & {pos_b + 1}: '{raw_a}' ~ '{raw_b}'")

    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue=f"Potential near-duplicate records on '{primary_col}'",
        affected_column=", ".join(cols),
        operation=op.operation,
        affected_count=flagged_pairs,
        selected_method="blocked_fuzzy_similarity",
        before_samples=sample_pairs,
        after_samples=["preserved & flagged for review"] * len(sample_pairs),
        reason=op.reason,
        validation_result=f"Passed (FLAG_ONLY): flagged {flagged_pairs} candidate near-duplicate pair(s) without deleting rows",
        status="flagged" if flagged_pairs > 0 else "skipped",
        timestamp=_now_iso(),
    )


_CORP_SUFFIX_MAP = {
    "corp": "corporation",
    "corp.": "corporation",
    "inc": "incorporated",
    "inc.": "incorporated",
    "ltd": "limited",
    "ltd.": "limited",
    "co": "company",
    "co.": "company",
}


_ROMAN_NUMERAL_UPPER_RE = re.compile(r"^X{0,3}(?:IX|IV|V?I{0,3})$")
_LOWER_MULTI_ROMAN_TOKENS = {
    "ii",
    "iii",
    "iv",
    "vi",
    "vii",
    "viii",
    "ix",
    "xi",
    "xii",
    "xiii",
    "xiv",
    "xv",
    "xvi",
    "xvii",
    "xviii",
    "xix",
    "xx",
}


def _extract_category_discriminator_tokens(val: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Extract numeric tokens and standalone single-letter / Roman numeral identifiers to prevent false merges."""
    raw = str(val).strip()
    collapsed = re.sub(r"\b(?:[A-Za-z]\.){2,}[A-Za-z]?\.?", lambda m: m.group(0).replace(".", ""), raw)
    base = cleanco.basename(collapsed).strip() or collapsed
    base2 = cleanco.basename(base).strip()
    if base2:
        base = base2

    digit_tokens = tuple(re.findall(r"\d+", base))
    # Capture single-letter code suffixes attached directly to digits (e.g. '1A' vs '1B')
    attached_suffixes = re.findall(r"(?<=\d)([A-Za-z])(?![A-Za-z])", base)

    raw_words = [w for w in re.split(r"[\s\-_/.,()&:]+", base) if w]
    code_tokens: List[str] = [s.lower() for s in attached_suffixes]
    for w in raw_words:
        if not w:
            continue
        if (w.isupper() and _ROMAN_NUMERAL_UPPER_RE.fullmatch(w)) or (w.lower() in _LOWER_MULTI_ROMAN_TOKENS):
            code_tokens.append(f"roman:{w.lower()}")
        elif len(w) == 1 and w.isalpha():
            code_tokens.append(w.lower())

    return digit_tokens, tuple(code_tokens)


def _normalize_fuzzy_token_key(val: str) -> str:
    raw = str(val).strip()
    collapsed = re.sub(r"\b(?:[A-Za-z]\.){2,}[A-Za-z]?\.?", lambda m: m.group(0).replace(".", ""), raw)
    base = cleanco.basename(collapsed).strip() or collapsed
    base2 = cleanco.basename(base).strip()
    if base2:
        base = base2
    cleaned = re.sub(r"[.,&]+", " ", base.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    tokens = [_CORP_SUFFIX_MAP.get(tok, tok) for tok in cleaned.split(" ") if tok]
    return " ".join(tokens)


def _fuzzy_cluster_similarity(raw_a: str, raw_b: str) -> float:
    na = _normalize_fuzzy_token_key(raw_a)
    nb = _normalize_fuzzy_token_key(raw_b)
    if not na or not nb:
        return 0.0
    if _extract_category_discriminator_tokens(raw_a) != _extract_category_discriminator_tokens(raw_b):
        return 0.0
    if na == nb:
        return 100.0
    if COUNTRY_ALIASES.get(raw_a.strip().lower()) and COUNTRY_ALIASES.get(raw_a.strip().lower()) == COUNTRY_ALIASES.get(raw_b.strip().lower()):
        return 100.0
    # Protect short single-token technical/domain codes (e.g. 'dohc' vs 'dohcv', 'ohc' vs 'ohcf',
    # 'http' vs 'https', 'usd' vs 'usdt') unless identical after case/punctuation normalization.
    sa = raw_a.strip()
    sb = raw_b.strip()
    if (not any(ch.isspace() for ch in sa) and len(sa) <= 6) or (
        not any(ch.isspace() for ch in sb) and len(sb) <= 6
    ):
        return 0.0
    # Prevent merging distinct short words or antonyms (e.g. male vs female) that share suffixes
    if na[0] != nb[0]:
        return 0.0
    if min(len(na), len(nb)) < 4:
        return 0.0
    return float(fuzz.token_sort_ratio(na, nb))


def _op_canonicalize_fuzzy_categories(
    ctx: OperationContext, op: PlannedOperation
) -> OperationLogEntry:
    """Cluster and merge high-confidence fuzzy category/entity duplicates via rapidfuzz."""
    cols = _resolve_columns(ctx.df, op.target_columns)
    threshold = float(op.params.get("threshold", 88.0))
    affected = 0
    before_samples: List[Any] = []
    after_samples: List[Any] = []

    for col in cols:
        if col in ctx.protected_columns:
            continue
        s = ctx.df[col]
        non_null = s.dropna().astype(str).str.strip()
        total_cnt = len(non_null)
        if total_cnt == 0:
            continue
        vc = non_null.value_counts()
        unique_vals = list(vc.index)
        if len(unique_vals) < 2 or len(unique_vals) > 250:
            continue

        # Order candidates by highest frequency first, then cleaner punctuation/casing
        ranked = sorted(
            unique_vals,
            key=lambda v: (-int(vc[v]), 1 if (v.islower() or v.isupper()) else 0, -len(v), v),
        )
        canonical_map: Dict[str, str] = {}
        assigned: Set[str] = set()

        for canon in ranked:
            if canon in assigned:
                continue
            assigned.add(canon)
            canon_freq = int(vc[canon])
            for variant in ranked:
                if variant in assigned:
                    continue
                sim = _fuzzy_cluster_similarity(canon, variant)
                if sim >= threshold:
                    var_freq = int(vc[variant])
                    strict_equiv = _normalize_fuzzy_token_key(canon) == _normalize_fuzzy_token_key(variant)
                    balanced_pair = (canon_freq / total_cnt > 0.15) and (var_freq / total_cnt > 0.15)
                    # Only absorb minor typos/variants into dominant canonicals (>=3x ratio and not balanced >15% categories)
                    # unless both differ solely by whitespace/casing/punctuation/legal suffix.
                    if strict_equiv or (canon_freq >= 3 * var_freq and not balanced_pair):
                        assigned.add(variant)
                        canonical_map[variant] = canon

        if not canonical_map:
            continue

        cluster_logged: Set[Tuple[str, str]] = set()
        for idx, raw in s.items():
            if pd.isna(raw):
                continue
            raw_str = str(raw)
            stripped = raw_str.strip()
            target = canonical_map.get(stripped)
            if target is not None and target != raw_str:
                affected += 1
                ctx.df.at[idx, col] = target
                pair = (raw_str, target)
                if pair not in cluster_logged and len(before_samples) < 8:
                    cluster_logged.add(pair)
                    before_samples.append(f"{col}: {raw_str} ({int(vc.get(stripped, 1))}x)")
                    after_samples.append(f"{col}: {target}")

    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue=f"Near-duplicate categorical/entity labels (similarity >= {int(threshold)}%)",
        affected_column=", ".join(cols) or "none",
        operation=op.operation,
        affected_count=affected,
        selected_method="rapidfuzz_cluster",
        before_samples=before_samples,
        after_samples=after_samples,
        reason=op.reason,
        validation_result=f"Passed: merged {len(before_samples)} fuzzy cluster variant(s) cleanly via rapidfuzz",
        status="applied" if affected > 0 else "skipped",
        timestamp=_now_iso(),
    )


def _resolve_country_canonical(raw: str, country_fmt: str = "name") -> Optional[str]:
    s = raw.strip()
    if not s or any(ch.isdigit() for ch in s):
        return None
    alias_hit = COUNTRY_ALIASES.get(s.lower())
    lookup_key = alias_hit or s
    matched = None
    try:
        matched = pycountry.countries.lookup(lookup_key)
    except LookupError:
        try:
            res = pycountry.countries.search_fuzzy(lookup_key)
            if len(res) == 1:
                matched = res[0]
        except LookupError:
            matched = None
    if matched is None:
        return None
    if country_fmt == "alpha_2":
        return str(matched.alpha_2)
    if country_fmt == "alpha_3":
        return str(matched.alpha_3)
    return str(getattr(matched, "common_name", None) or matched.name)


_DUMMY_EMAIL_LOCAL_PARTS = {
    "email",
    "user",
    "name",
    "test",
    "admin",
    "info",
    "demo",
    "sample",
    "placeholder",
    "fake",
    "dummy",
    "someone",
    "noreply",
    "no-reply",
    "firstname.lastname",
}
_DUMMY_EMAIL_RESERVED_DOMAINS = {
    "example.com",
    "example.org",
    "example.net",
    "domain.com",
    "domain.org",
    "test.com",
    "fake.com",
    "placeholder.com",
}
_DUMMY_EMAIL_PAIR_DOMAINS = {
    "company.org",
    "company.com",
    "email.com",
    "sample.com",
    "mail.com",
}
_EXPLICIT_DUMMY_EMAILS = {
    "email@example.com",
    "user@domain.com",
    "name@company.org",
    "test@example.com",
    "user@example.com",
    "admin@example.com",
}
_EXPLICIT_DUMMY_PHONE_DIGITS = {
    "1234567890",
    "0123456789",
    "0987654321",
    "9876543210",
    "1234567",
    "7654321",
    "5555555555",
    "5555555",
}


def _is_synthetic_dummy_contact(
    raw_val: Any,
    is_phone_col: bool = False,
    allow_untyped_phone: bool = False,
) -> Optional[str]:
    """Detect synthetic dummy/test email or phone placeholders without modifying data."""
    if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)):
        return None
    s = str(raw_val).strip()
    if not s or s.lower() in MISSING_TOKENS:
        return None

    low = s.lower()
    if "@" in low and EMAIL_PATTERN.match(s):
        if low in _EXPLICIT_DUMMY_EMAILS:
            return "dummy_email"
        local, _, domain = low.partition("@")
        if domain in _DUMMY_EMAIL_RESERVED_DOMAINS:
            return "dummy_email"
        if domain in _DUMMY_EMAIL_PAIR_DOMAINS and local in _DUMMY_EMAIL_LOCAL_PARTS:
            return "dummy_email"
        return None

    has_phone_sep = any(ch in s for ch in ("-", "(", ")", " ", "."))
    if (is_phone_col or allow_untyped_phone or has_phone_sep) and re.fullmatch(r"\+?[\d\s().\-]{7,20}", s):
        if DATE_HINT_PATTERN.match(s):
            return None
        digits = re.sub(r"\D", "", s)
        if 7 <= len(digits) <= 15:
            if digits in _EXPLICIT_DUMMY_PHONE_DIGITS:
                return "dummy_phone"
            if len(set(digits)) == 1:
                return "dummy_phone"
            if digits in "01234567890123456789" or digits in "09876543210987654321":
                return "dummy_phone"
    return None


def _op_standardize_entities(ctx: OperationContext, op: PlannedOperation) -> OperationLogEntry:
    """Standardize country codes/names via pycountry and phone numbers via phonenumbers."""
    cols = _resolve_columns(ctx.df, op.target_columns)
    explicit_entity = str(op.params.get("entity_type", "")).lower().strip()
    default_region = str(op.params.get("default_region", "US")).upper()
    country_fmt = str(op.params.get("country_format", "name")).lower()
    phone_fmt_name = str(op.params.get("phone_format", "E164")).upper()
    phone_fmt = (
        phonenumbers.PhoneNumberFormat.INTERNATIONAL
        if phone_fmt_name == "INTERNATIONAL"
        else phonenumbers.PhoneNumberFormat.E164
    )

    # Locate sibling country column (if any) to dynamically supply phone parsing regions per row
    sibling_country_col: Optional[str] = next(
        (str(c) for c in ctx.df.columns if COUNTRY_NAME_PATTERN.search(str(c))),
        None,
    )

    affected = 0
    before_samples: List[Any] = []
    after_samples: List[Any] = []

    for col in cols:
        if col in ctx.protected_columns:
            continue
        is_email = explicit_entity == "email" or (explicit_entity == "" and bool(EMAIL_NAME_PATTERN.search(col)))
        is_phone = explicit_entity == "phone" or (explicit_entity == "" and bool(PHONE_NAME_PATTERN.search(col)))
        is_country = explicit_entity == "country" or (explicit_entity == "" and bool(COUNTRY_NAME_PATTERN.search(col)))
        if not is_phone and not is_country and not is_email:
            # Auto-detect by sample
            non_null_sample = [str(v).strip() for v in ctx.df[col].dropna().head(40)]
            if non_null_sample and sum(1 for v in non_null_sample if "@" in v) / len(non_null_sample) >= 0.5:
                is_email = True
            elif non_null_sample and sum(1 for v in non_null_sample if _resolve_country_canonical(v) is not None) / len(non_null_sample) >= 0.6:
                is_country = True
            else:
                is_phone = True

        s = ctx.df[col]
        non_na = s.dropna()
        if non_na.empty:
            continue
        orig_str = non_na.astype(str)
        raw_s = orig_str.str.strip()
        raw_low = raw_s.str.lower()
        elig_mask = raw_s.ne("") & ~raw_low.isin(MISSING_TOKENS)

        if is_email:
            elig_mask &= ~raw_low.map(is_core_missing_token)
            if not bool(elig_mask.any()):
                continue
            work_orig = orig_str.loc[elig_mask]
            work_raw = raw_s.loc[elig_mask]
            email_norm_map: Dict[str, Optional[str]] = {}
            email_err_map: Dict[str, str] = {}
            for u in work_raw.unique().tolist():
                if _is_synthetic_dummy_contact(u) == "dummy_email":
                    email_norm_map[u] = None
                    continue
                try:
                    info = validate_email(u, check_deliverability=False)
                    email_norm_map[u] = info.normalized
                except EmailNotValidError:
                    email_norm_map[u] = "__INVALID__"
                    if "@@" in u:
                        email_err_map[u] = "contains a double '@@' symbol"
                    elif "@" not in u:
                        email_err_map[u] = "is missing an '@' symbol"
                    elif " " in u:
                        email_err_map[u] = "contains unexpected spaces"
                    else:
                        email_err_map[u] = "does not match a valid email format"

            mapped = work_raw.map(email_norm_map)
            invalid_mask = mapped.eq("__INVALID__")
            if bool(invalid_mask.any()):
                lbl_to_pos = {lbl: p for p, lbl in enumerate(ctx.df.index)}
                for idx in work_raw.index[invalid_mask].tolist():
                    pos_r = int(lbl_to_pos.get(idx, 0))
                    val = s.at[idx]
                    em_reason = email_err_map.get(work_raw.at[idx], "does not match a valid email format")
                    ctx.add_flag(
                        column=col,
                        issue_type="invalid_email_value",
                        row_index=pos_r,
                        original_value=val,
                        message=f"Invalid email address '{val}' in '{col}'; original value preserved.",
                        severity="warning",
                        category="needs_review",
                        plain_english=(
                            f"Row {pos_r + 1} has an email address (`{val}`) that {em_reason}. "
                            "We kept your original text so nothing is lost—you can fix it in Excel if needed."
                        ),
                    )
            valid_mask = mapped.notna() & (~invalid_mask)
            if bool(valid_mask.any()):
                diff_mask = mapped.loc[valid_mask].ne(work_orig.loc[valid_mask])
                cnt = int(diff_mask.sum())
                if cnt > 0:
                    affected += cnt
                    if len(before_samples) < 5:
                        need = 5 - len(before_samples)
                        for b_v, a_v in zip(
                            work_orig.loc[valid_mask].loc[diff_mask].head(need).tolist(),
                            mapped.loc[valid_mask].loc[diff_mask].head(need).tolist(),
                        ):
                            before_samples.append(f"{col}: {b_v}")
                            after_samples.append(f"{col}: {a_v}")
                    ctx.df.loc[mapped.loc[valid_mask].index[diff_mask], col] = mapped.loc[valid_mask].loc[diff_mask]

        elif is_country:
            if not bool(elig_mask.any()):
                continue
            work_orig = orig_str.loc[elig_mask]
            work_raw = raw_s.loc[elig_mask]
            country_map: Dict[str, Optional[str]] = {}
            for u in work_raw.unique().tolist():
                if _is_synthetic_dummy_contact(u, is_phone_col=True, allow_untyped_phone=True) == "dummy_phone":
                    country_map[u] = "__SKIP__"
                else:
                    canon = _resolve_country_canonical(u, country_fmt=country_fmt)
                    country_map[u] = canon if canon is not None else "__INVALID__"

            mapped = work_raw.map(country_map)
            invalid_mask = mapped.eq("__INVALID__")
            if bool(invalid_mask.any()):
                lbl_to_pos = {lbl: p for p, lbl in enumerate(ctx.df.index)}
                for idx in work_raw.index[invalid_mask].tolist():
                    pos_r = int(lbl_to_pos.get(idx, 0))
                    val = s.at[idx]
                    ctx.add_flag(
                        column=col,
                        issue_type="invalid_country_value",
                        row_index=pos_r,
                        original_value=val,
                        message=f"Unrecognized country token '{val}' in '{col}'; original value preserved.",
                        severity="warning",
                        category="needs_review",
                        plain_english=(
                            f"Row {pos_r + 1} in '{col}' contains '{val}', which wasn't recognized as a standard country name or ISO code. "
                            "Your original entry was kept untouched."
                        ),
                    )
            valid_mask = (~invalid_mask) & mapped.ne("__SKIP__") & mapped.notna()
            if bool(valid_mask.any()):
                diff_mask = mapped.loc[valid_mask].ne(work_orig.loc[valid_mask])
                cnt = int(diff_mask.sum())
                if cnt > 0:
                    affected += cnt
                    if len(before_samples) < 5:
                        need = 5 - len(before_samples)
                        for b_v, a_v in zip(
                            work_orig.loc[valid_mask].loc[diff_mask].head(need).tolist(),
                            mapped.loc[valid_mask].loc[diff_mask].head(need).tolist(),
                        ):
                            before_samples.append(f"{col}: {b_v}")
                            after_samples.append(f"{col}: {a_v}")
                    ctx.df.loc[mapped.loc[valid_mask].index[diff_mask], col] = mapped.loc[valid_mask].loc[diff_mask]

        elif is_phone:
            if not bool(elig_mask.any()):
                continue
            work_orig = orig_str.loc[elig_mask]
            work_raw = raw_s.loc[elig_mask]
            if sibling_country_col and sibling_country_col in ctx.df.columns:
                sib_str = ctx.df.loc[work_raw.index, sibling_country_col].fillna("").astype(str).str.strip()
                alpha_map = {
                    u: (_resolve_country_canonical(u, country_fmt="alpha_2") or default_region)
                    for u in sib_str.loc[sib_str.ne("")].unique().tolist()
                }
                region_s = sib_str.map(alpha_map).fillna(default_region)
            else:
                region_s = pd.Series(default_region, index=work_raw.index)

            pair_df = pd.DataFrame({"phone": work_raw, "region": region_s})
            unique_pairs = pair_df.drop_duplicates()
            phone_cache: Dict[Tuple[str, str], str] = {}
            for p_val, reg_val in zip(unique_pairs["phone"].tolist(), unique_pairs["region"].tolist()):
                if _is_synthetic_dummy_contact(p_val, is_phone_col=True, allow_untyped_phone=True) == "dummy_phone":
                    phone_cache[(p_val, reg_val)] = "__SKIP__"
                    continue
                fmt_res = "__INVALID__"
                try:
                    parsed_num = phonenumbers.parse(p_val, None if p_val.startswith("+") else reg_val)
                    if phonenumbers.is_valid_number(parsed_num):
                        fmt_res = phonenumbers.format_number(parsed_num, phone_fmt)
                except Exception:
                    pass
                phone_cache[(p_val, reg_val)] = fmt_res

            pair_idx = pd.MultiIndex.from_arrays([pair_df["phone"], pair_df["region"]])
            mapped = pd.Series([phone_cache[k] for k in pair_idx], index=work_raw.index)

            invalid_mask = mapped.eq("__INVALID__")
            if bool(invalid_mask.any()):
                lbl_to_pos = {lbl: p for p, lbl in enumerate(ctx.df.index)}
                for idx in work_raw.index[invalid_mask].tolist():
                    pos_r = int(lbl_to_pos.get(idx, 0))
                    val = s.at[idx]
                    ctx.add_flag(
                        column=col,
                        issue_type="invalid_phone_value",
                        row_index=pos_r,
                        original_value=val,
                        message=f"Unparseable phone number '{val}' in '{col}'; original value preserved.",
                        severity="warning",
                        category="needs_review",
                        plain_english=(
                            f"Row {pos_r + 1} in '{col}' has '{val}', which doesn't look like a valid phone number. "
                            "We kept your original text intact so you can verify or update it."
                        ),
                    )
            valid_mask = (~invalid_mask) & mapped.ne("__SKIP__")
            if bool(valid_mask.any()):
                diff_mask = mapped.loc[valid_mask].ne(work_orig.loc[valid_mask])
                cnt = int(diff_mask.sum())
                if cnt > 0:
                    affected += cnt
                    if len(before_samples) < 5:
                        need = 5 - len(before_samples)
                        for b_v, a_v in zip(
                            work_orig.loc[valid_mask].loc[diff_mask].head(need).tolist(),
                            mapped.loc[valid_mask].loc[diff_mask].head(need).tolist(),
                        ):
                            before_samples.append(f"{col}: {b_v}")
                            after_samples.append(f"{col}: {a_v}")
                    ctx.df.loc[mapped.loc[valid_mask].index[diff_mask], col] = mapped.loc[valid_mask].loc[diff_mask]

    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue="Inconsistent phone or country formats",
        affected_column=", ".join(cols) or "none",
        operation=op.operation,
        affected_count=affected,
        selected_method="pycountry_phonenumbers",
        before_samples=before_samples,
        after_samples=after_samples,
        reason=op.reason,
        validation_result="Passed: standardized valid phone/country entities and flagged invalid entries for review",
        status="applied" if affected > 0 else "skipped",
        timestamp=_now_iso(),
    )


def _op_validate_cross_column_rules(
    ctx: OperationContext, op: PlannedOperation
) -> OperationLogEntry:
    """Validate row-level semantic invariants (date ordering, min/max pairs, non-negative bounds)."""
    flagged_cnt = 0
    samples: List[str] = []
    cols_lower = {str(c).lower(): str(c) for c in ctx.df.columns}

    existing_neg_keys = {
        (f.row_index, f.column)
        for f in ctx.flags
        if f.issue_type in {"impossible_value", "cross_column_rule"}
    }

    # 1. Chronological date ordering pairs
    date_pairs = [
        ("start_date", "end_date"),
        ("hire_date", "termination_date"),
        ("hire_date", "end_date"),
        ("order_date", "ship_date"),
        ("order_date", "delivery_date"),
        ("created_at", "updated_at"),
        ("check_in", "check_out"),
    ]
    checked_pairs: List[Tuple[str, str]] = []
    for a_key, b_key in date_pairs:
        ca = cols_lower.get(a_key)
        cb = cols_lower.get(b_key)
        if ca and cb and ca != cb:
            checked_pairs.append((ca, cb))

    for ca, cb in checked_pairs:
        ord_a = infer_column_date_order(ctx.df[ca])
        ord_b = infer_column_date_order(ctx.df[cb])
        s_a = pd.to_datetime(ctx.df[ca], errors="coerce", format="mixed")
        s_b = pd.to_datetime(ctx.df[cb], errors="coerce", format="mixed")
        for idx in ctx.df.index[ctx.df[ca].notna()]:
            raw_a = ctx.df.at[idx, ca]
            if pd.isna(s_a.at[idx]) or (ord_a is not None and not isinstance(raw_a, (pd.Timestamp, datetime)) and NUMERIC_DATE_PARTS_RE.match(str(raw_a).strip())):
                alt_a = _parse_single_date(raw_a, date_order=ord_a)
                if alt_a is not None:
                    s_a.at[idx] = alt_a
        for idx in ctx.df.index[ctx.df[cb].notna()]:
            raw_b = ctx.df.at[idx, cb]
            if pd.isna(s_b.at[idx]) or (ord_b is not None and not isinstance(raw_b, (pd.Timestamp, datetime)) and NUMERIC_DATE_PARTS_RE.match(str(raw_b).strip())):
                alt_b = _parse_single_date(raw_b, date_order=ord_b)
                if alt_b is not None:
                    s_b.at[idx] = alt_b
        bad_mask = s_a.notna() & s_b.notna() & (s_b < s_a)
        for idx in ctx.df.index[bad_mask]:
            pos = int(ctx.df.index.get_loc(idx))
            flagged_cnt += 1
            msg = f"Chronological rule violated: '{cb}' ({ctx.df.at[idx, cb]}) precedes '{ca}' ({ctx.df.at[idx, ca]})."
            ctx.add_flag(
                column=cb,
                issue_type="cross_column_rule",
                row_index=pos,
                original_value=ctx.df.at[idx, cb],
                message=msg,
                severity="high",
                category="needs_review",
                plain_english=(
                    f"Row {pos + 1} has '{cb}' ({ctx.df.at[idx, cb]}) falling earlier than '{ca}' ({ctx.df.at[idx, ca]}). "
                    "Both dates were kept untouched so you can verify the timeline."
                ),
            )
            if len(samples) < 5:
                samples.append(f"row {pos + 1}: {cb} < {ca}")

    # 2. Min/Max paired column bounds
    for cl, orig_min in cols_lower.items():
        cand_max = None
        if cl.startswith("min_"):
            cand_max = cols_lower.get("max_" + cl[4:])
        elif cl.endswith("_min"):
            cand_max = cols_lower.get(cl[:-4] + "_max")
        elif cl.startswith("low_"):
            cand_max = cols_lower.get("high_" + cl[4:])
        if cand_max and cand_max != orig_min:
            n_min = pd.to_numeric(ctx.df[orig_min], errors="coerce")
            n_max = pd.to_numeric(ctx.df[cand_max], errors="coerce")
            bad_mm = n_min.notna() & n_max.notna() & (n_min > n_max)
            for idx in ctx.df.index[bad_mm]:
                pos = int(ctx.df.index.get_loc(idx))
                flagged_cnt += 1
                ctx.add_flag(
                    column=orig_min,
                    issue_type="cross_column_rule",
                    row_index=pos,
                    original_value=ctx.df.at[idx, orig_min],
                    message=f"Range rule violated: '{orig_min}' ({ctx.df.at[idx, orig_min]}) exceeds '{cand_max}' ({ctx.df.at[idx, cand_max]}).",
                    severity="high",
                    category="needs_review",
                    plain_english=(
                        f"Row {pos + 1} has '{orig_min}' ({ctx.df.at[idx, orig_min]}) larger than '{cand_max}' ({ctx.df.at[idx, cand_max]}). "
                        "Both numbers were kept untouched for your review."
                    ),
                )
                if len(samples) < 5:
                    samples.append(f"row {pos + 1}: {orig_min} > {cand_max}")

    # 3. Non-negative domain invariants on numeric columns not already flagged
    non_neg_re = re.compile(r"(age|salary|income|price|cost|amount|qty|quantity|duration|runtime|votes|revenue|gross|weight)", re.I)
    for col in ctx.df.columns:
        c_str = str(col)
        if c_str in ctx.protected_columns or not non_neg_re.search(c_str):
            continue
        num_s = pd.to_numeric(ctx.df[col], errors="coerce")
        neg_mask = num_s.notna() & (num_s < 0)
        for idx in ctx.df.index[neg_mask]:
            pos = int(ctx.df.index.get_loc(idx))
            if (pos, c_str) in existing_neg_keys:
                continue
            existing_neg_keys.add((pos, c_str))
            flagged_cnt += 1
            ctx.add_flag(
                column=c_str,
                issue_type="cross_column_rule",
                row_index=pos,
                original_value=ctx.df.at[idx, col],
                message=f"Negative value {ctx.df.at[idx, col]} violates non-negative invariant for '{c_str}'.",
                severity="high",
                category="needs_review",
                plain_english=(
                    f"Row {pos + 1} in '{c_str}' has a negative value ({ctx.df.at[idx, col]}), which is usually an error for this field. "
                    "Your value was kept untouched for verification."
                ),
            )
            if len(samples) < 5:
                samples.append(f"row {pos + 1}: {c_str}={ctx.df.at[idx, col]}")

    # 4. Synthetic dummy/test contact placeholders (FLAG_ONLY, leave cells unchanged)
    existing_dummy_keys = {
        (f.row_index, f.column)
        for f in ctx.flags
        if f.issue_type == "dummy_contact_placeholder"
    }
    for col in ctx.df.columns:
        c_str = str(col)
        if c_str in ctx.protected_columns or pd.api.types.is_numeric_dtype(ctx.df[col]):
            continue
        is_phone_col = bool(PHONE_NAME_PATTERN.search(c_str) or "contact" in c_str.lower())
        is_email_col = bool(EMAIL_NAME_PATTERN.search(c_str) or "contact" in c_str.lower())
        for idx, val in ctx.df[col].items():
            if not isinstance(val, str):
                continue
            kind = _is_synthetic_dummy_contact(
                val,
                is_phone_col=is_phone_col,
                allow_untyped_phone=is_phone_col or is_email_col,
            )
            if not kind:
                continue
            pos = int(ctx.df.index.get_loc(idx))
            if (pos, c_str) in existing_dummy_keys:
                continue
            existing_dummy_keys.add((pos, c_str))
            flagged_cnt += 1
            label = "email" if kind == "dummy_email" else "phone"
            ctx.add_flag(
                column=c_str,
                issue_type="dummy_contact_placeholder",
                row_index=pos,
                original_value=val,
                message=f"Synthetic dummy/test {label} placeholder '{val}' detected in '{c_str}'; preserved without modification.",
                severity="warning",
                category="needs_review",
                plain_english=(
                    f"Row {pos + 1} in '{c_str}' looks like a placeholder/test {label} (`{val}`). "
                    "We kept it untouched rather than deleting it or guessing a real contact."
                ),
            )
            if len(samples) < 5:
                samples.append(f"row {pos + 1}: {c_str}={val}")

    # 5. Mixed currency units on text columns (FLAG_ONLY, preserve original strings)
    existing_mixed_curr_cols = {
        col_item.strip()
        for f in ctx.flags
        if f.issue_type in {"mixed_currencies", "safety_flag_only"}
        for col_item in str(f.column).split(",")
        if col_item.strip()
    }
    for col in ctx.df.columns:
        c_str = str(col)
        if (
            c_str in ctx.protected_columns
            or c_str in existing_mixed_curr_cols
            or pd.api.types.is_numeric_dtype(ctx.df[col])
        ):
            continue
        currencies = detect_currencies(ctx.df[col])
        if len(currencies) > 1:
            flagged_cnt += 1
            ctx.add_flag(
                column=c_str,
                issue_type="mixed_currencies",
                row_index=None,
                original_value=", ".join(currencies),
                message=f"Column '{c_str}' mixes multiple currency units ({', '.join(currencies)}); preserved original text to avoid exchange-rate assumptions.",
                severity="high",
                category="protected_skip",
                plain_english=(
                    f"Column '{c_str}' mixes multiple currencies ({', '.join(currencies)}). "
                    "We kept your original text untouched so no exchange rates are guessed."
                ),
            )
            if len(samples) < 5:
                samples.append(f"col {c_str}: mixed {', '.join(currencies)}")

    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue="Cross-column & domain semantic invariants",
        affected_column="*",
        operation=op.operation,
        affected_count=flagged_cnt,
        selected_method="cross_column_validator",
        before_samples=samples,
        after_samples=["preserved & flagged for review"] * len(samples),
        reason=op.reason,
        validation_result=f"Passed (FLAG_ONLY): flagged {flagged_cnt} semantic invariant violation(s) without deleting records",
        status="flagged" if flagged_cnt > 0 else "skipped",
        timestamp=_now_iso(),
    )


def _op_flag_multivariate_anomalies(
    ctx: OperationContext, op: PlannedOperation
) -> OperationLogEntry:
    """Detect row-level multivariate outliers via IsolationForest when >= 3 numeric columns and >= 50 rows exist."""
    candidate_cols = _resolve_columns(ctx.df, op.target_columns) or [str(c) for c in ctx.df.columns]
    usable_cols: List[str] = []
    parsed_cols: Dict[str, pd.Series] = {}

    for col in candidate_cols:
        if col in ctx.protected_columns or DATE_NAME_PATTERN.search(col) or PHONE_NAME_PATTERN.search(col):
            continue
        num_s = parse_numeric_series(ctx.df[col], allow_compact_suffix=True)
        valid_vals = num_s.dropna()
        if len(valid_vals) >= 50 and valid_vals.nunique() > 1:
            usable_cols.append(col)
            parsed_cols[col] = num_s

    if len(usable_cols) < 3:
        return OperationLogEntry(
            step_index=ctx.next_step(),
            detected_issue="Multivariate row-level anomalies (IsolationForest)",
            affected_column=", ".join(usable_cols) or "*",
            operation=op.operation,
            affected_count=0,
            selected_method="isolation_forest",
            reason=op.reason,
            validation_result="Skipped: requires >= 3 non-constant numeric columns with >= 50 observations",
            status="skipped",
            timestamp=_now_iso(),
        )

    num_df = pd.DataFrame(parsed_cols).replace([np.inf, -np.inf], np.nan).dropna()
    if len(num_df) < 50:
        return OperationLogEntry(
            step_index=ctx.next_step(),
            detected_issue="Multivariate row-level anomalies (IsolationForest)",
            affected_column=", ".join(usable_cols[:5]),
            operation=op.operation,
            affected_count=0,
            selected_method="isolation_forest",
            reason=op.reason,
            validation_result="Skipped: fewer than 50 complete numeric rows available for IsolationForest",
            status="skipped",
            timestamp=_now_iso(),
        )

    iso = IsolationForest(contamination="auto", random_state=42, n_estimators=100)
    preds = iso.fit_predict(num_df.to_numpy(dtype=float))
    scores = iso.decision_function(num_df.to_numpy(dtype=float))

    means = num_df.mean()
    stds = num_df.std(ddof=0).replace(0.0, 1.0)
    z_df = ((num_df - means) / stds).abs()

    anomaly_positions = [
        (i, float(scores[i]), num_df.index[i])
        for i in range(len(preds))
        if int(preds[i]) == -1
    ]
    anomaly_positions.sort(key=lambda item: item[1])

    flagged_cnt = len(anomaly_positions)
    samples: List[str] = []
    for _, score_val, df_idx in anomaly_positions[:100]:
        pos = int(ctx.df.index.get_loc(df_idx))
        row_z = z_df.loc[df_idx]
        top_col = str(row_z.idxmax())
        top_val = to_json_safe(ctx.df.at[df_idx, top_col])
        ctx.add_flag(
            column=top_col,
            issue_type="multivariate_anomaly",
            row_index=pos,
            original_value=top_val,
            message=(
                f"Multivariate anomaly detected by IsolationForest across [{', '.join(usable_cols[:5])}] "
                f"(strongest deviation in '{top_col}'={top_val}, score={score_val:.3f}); preserved for review."
            ),
            severity="warning",
            category="kept_as_is",
            plain_english=(
                f"Row {pos + 1} has an unusual combination of numbers across columns (standing out most in '{top_col}' = {top_val}). "
                "We kept the row safely in case it is a genuine extreme record."
            ),
        )
        if len(samples) < 5:
            samples.append(f"row {pos + 1}: {top_col}={top_val}")

    return OperationLogEntry(
        step_index=ctx.next_step(),
        detected_issue="Multivariate cross-column anomalies",
        affected_column=", ".join(usable_cols[:5]),
        operation=op.operation,
        affected_count=flagged_cnt,
        selected_method="isolation_forest",
        before_samples=samples,
        after_samples=["preserved & flagged for review"] * len(samples),
        reason=op.reason,
        validation_result=f"Passed (FLAG_ONLY): IsolationForest flagged {flagged_cnt} multivariate anomaly row(s) without modifying data",
        status="flagged" if flagged_cnt > 0 else "skipped",
        timestamp=_now_iso(),
    )


def verify_cleaning_contract(
    df: pd.DataFrame,
    original_rows: int,
    original_cols: int,
    residual_flags: List[Dict[str, Any]],
    protected_columns: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Build and run a dynamic Pandera DataFrameSchema verification proof against cleaned data."""
    protected = protected_columns or set()
    columns_schema: Dict[str, pa.Column] = {}
    column_contracts: Dict[str, Dict[str, Any]] = {}
    checks_total = 0

    for col in df.columns:
        c_str = str(col)
        s = df[col]
        dt = s.dtype
        miss_cnt = int(s.isna().sum())
        nullable = miss_cnt > 0

        if pd.api.types.is_integer_dtype(dt):
            pa_dtype: Any = "Int64" if str(dt) == "Int64" else int
        elif pd.api.types.is_float_dtype(dt):
            pa_dtype = float
        elif pd.api.types.is_bool_dtype(dt):
            pa_dtype = "boolean" if str(dt) == "boolean" else bool
        elif str(dt) == "str" or isinstance(dt, pd.StringDtype):
            pa_dtype = str
        else:
            pa_dtype = object

        col_checks: List[pa.Check] = []
        checks_total += 1  # dtype + column existence check
        checks_total += 1  # nullability check

        if len(s) > 0 and miss_cnt < len(s):
            col_checks.append(
                pa.Check(lambda ser: bool(ser.notna().any()), name="non_empty_column", error=f"Column '{c_str}' became completely empty")
            )
            checks_total += 1

        if c_str in protected:
            col_checks.append(
                pa.Check(
                    lambda ser: not ser.dropna().astype(str).str.endswith(".0").any(),
                    name="protected_id_format_intact",
                    error=f"Protected ID '{c_str}' contains float '.0' coercion artifacts",
                )
            )
            checks_total += 1

        columns_schema[c_str] = pa.Column(
            pa_dtype,
            checks=col_checks,
            nullable=nullable,
            required=True,
            coerce=False,
        )
        column_contracts[c_str] = {
            "dtype": str(dt),
            "nullable": nullable,
            "missing_count": miss_cnt,
            "protected": c_str in protected,
        }

    schema = pa.DataFrameSchema(columns_schema, strict=True, coerce=False)
    failed_checks: List[Dict[str, Any]] = []
    schema_valid = True
    try:
        schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as err:
        schema_valid = False
        failure_cases = getattr(err, "failure_cases", None)
        if failure_cases is not None and len(failure_cases) > 0:
            for rec in failure_cases.head(15).to_dict(orient="records"):
                failed_checks.append(
                    {
                        "column": str(rec.get("column") or "*"),
                        "check": str(rec.get("check") or "schema_contract"),
                        "failure_case": to_json_safe(rec.get("failure_case")),
                    }
                )
        else:
            failed_checks.append({"column": "*", "check": "schema_contract", "failure_case": str(err)[:200]})
    except Exception as exc:
        schema_valid = False
        failed_checks.append({"column": "*", "check": "schema_validation_error", "failure_case": str(exc)[:200]})

    checks_passed = max(0, checks_total - len(failed_checks))
    return {
        "schema_valid": schema_valid,
        "pandera_version": getattr(pa, "__version__", "unknown"),
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "failed_checks": failed_checks,
        "row_reconciliation": {
            "original_rows": int(original_rows),
            "cleaned_rows": int(len(df)),
            "rows_delta": int(original_rows - len(df)),
            "original_cols": int(original_cols),
            "cleaned_cols": int(len(df.columns)),
        },
        "residual_issues_count": int(len(residual_flags)),
        "column_contracts": column_contracts,
        "verified_at": _now_iso(),
        "contract_summary": (
            f"Pandera contract verified {checks_passed}/{checks_total} schema checks across {len(df.columns)} columns."
            if schema_valid
            else f"Pandera contract flagged {len(failed_checks)} schema violation(s) out of {checks_total} checks."
        ),
    }


OperationHandler = Callable[[OperationContext, PlannedOperation], OperationLogEntry]

OPERATION_REGISTRY: Dict[str, Dict[str, Any]] = {
    "standardize_missing_tokens": {
        "handler": _op_standardize_missing_tokens,
        "description": "Convert string missing tokens (and optional column-scoped params: extra_tokens=[...]) to real null values.",
        "risk": "safe",
    },
    "trim_whitespace": {
        "handler": _op_trim_whitespace,
        "description": "Strip leading/trailing spaces, normalize internal newlines/CRs, and collapse repeated spaces in text columns.",
        "risk": "safe",
    },
    "normalize_case": {
        "handler": _op_normalize_case,
        "description": "Normalize text case (params: style='title'|'lower'|'upper'|'sentence').",
        "risk": "moderate",
    },
    "drop_empty_rows": {
        "handler": _op_drop_empty_rows,
        "description": "Remove rows where every cell is missing/null.",
        "risk": "safe",
    },
    "drop_empty_columns": {
        "handler": _op_drop_empty_columns,
        "description": "Remove columns where every cell is missing/null.",
        "risk": "safe",
    },
    "drop_unnamed_index_columns": {
        "handler": _op_drop_unnamed_index_columns,
        "description": "Remove redundant exported index columns (Unnamed: 0) verified to be sequential 0..N-1 or 1..N.",
        "risk": "safe",
    },
    "remove_exact_duplicates": {
        "handler": _op_remove_exact_duplicates,
        "description": "Remove exact duplicate rows, keeping the first occurrence.",
        "risk": "safe",
    },
    "deduplicate_by_id": {
        "handler": _op_deduplicate_by_id,
        "description": "Check/deduplicate rows sharing a unique identifier column; flags conflicting rows instead of deleting.",
        "risk": "moderate",
    },
    "cast_numeric": {
        "handler": _op_cast_numeric,
        "description": "Parse currency symbols ($, €, £, ¥, ₹), commas, %, negatives, and K/M/B magnitudes (e.g. $75.47M -> 75470000) into int/float; blocks mixed currencies and protected IDs.",
        "risk": "safe",
    },
    "standardize_dates": {
        "handler": _op_standardize_dates,
        "description": "Parse inconsistent date strings into a consistent format (params: output_format='YYYY-MM-DD' or 'DD-MM-YYYY').",
        "risk": "safe",
    },
    "standardize_booleans": {
        "handler": _op_standardize_booleans,
        "description": "Normalize yes/no, Y/N, 1/0, true/false into True/False.",
        "risk": "safe",
    },
    "standardize_categories": {
        "handler": _op_standardize_categories,
        "description": "Merge inconsistent category spellings/casing (optional params: mapping={old: new}).",
        "risk": "safe",
    },
    "canonicalize_fuzzy_categories": {
        "handler": _op_canonicalize_fuzzy_categories,
        "description": "Cluster and merge high-confidence fuzzy category/entity variants (>=88% similarity via rapidfuzz).",
        "risk": "safe",
    },
    "standardize_entities": {
        "handler": _op_standardize_entities,
        "description": "Normalize country names/codes (pycountry) and format phone numbers consistently (phonenumbers).",
        "risk": "safe",
    },
    "validate_cross_column_rules": {
        "handler": _op_validate_cross_column_rules,
        "description": "Check row-level semantic invariants (date ordering, min/max pairs, non-negative bounds) and flag violations.",
        "risk": "review_only",
    },
    "impute_missing": {
        "handler": _op_impute_missing,
        "description": "Adaptive imputation (params: strategy='median'|'mean'|'mode'|'constant'|'ffill'|'group'|'knn'|'regression'|'mice', group_by=..., value=...).",
        "risk": "moderate",
    },
    "extract_year_range": {
        "handler": _op_extract_year_range,
        "description": "Safely extract release years and start-end year spans (e.g. (2021) -> 2021, (2010-2022) -> 2010-2022, (2013- ) -> 2013-?) without forcing calendar dates.",
        "risk": "safe",
    },
    "flag_near_duplicates": {
        "handler": _op_flag_near_duplicates,
        "description": "Detect candidate near-duplicate entities via normalized blocking & similarity; FLAG_ONLY without deleting rows.",
        "risk": "review_only",
    },
    "flag_outliers": {
        "handler": _op_flag_outliers,
        "description": "Detect statistical IQR outliers and impossible negative values; flags them for review without deleting.",
        "risk": "safe",
    },
    "flag_multivariate_anomalies": {
        "handler": _op_flag_multivariate_anomalies,
        "description": "Detect row-level multivariate outliers across >=3 numeric columns and >=50 rows using IsolationForest (FLAG_ONLY).",
        "risk": "review_only",
    },
    "cap_outliers": {
        "handler": _op_cap_outliers,
        "description": "Winsorize extreme outliers to IQR or explicit [min_val, max_val] bounds.",
        "risk": "moderate",
    },
    "set_cell_value": {
        "handler": _op_set_cell_value,
        "description": "Set a specific cell value (params: row_index, value; target_columns=[col]).",
        "risk": "safe",
    },
    "replace_values": {
        "handler": _op_replace_values,
        "description": "Replace matching values in target columns (params: old_value, new_value).",
        "risk": "safe",
    },
    "rename_column": {
        "handler": _op_rename_column,
        "description": "Rename a column (params: new_name).",
        "risk": "moderate",
    },
    "delete_rows": {
        "handler": _op_delete_rows,
        "description": "Delete explicit row indices (params: row_indices=[...]).",
        "risk": "moderate",
    },
}


def execute_operations(
    df: pd.DataFrame,
    operations: List[PlannedOperation],
    protected_columns: Optional[Set[str]] = None,
    existing_flags: Optional[List[FlaggedIssue]] = None,
    imputed_cells: Optional[Dict[str, Dict[str, str]]] = None,
) -> Tuple[pd.DataFrame, List[OperationLogEntry], List[FlaggedIssue]]:
    """Validate and execute a sequence of planned operations through the centralized registry."""
    ctx = OperationContext(
        df,
        protected_columns=protected_columns,
        existing_flags=existing_flags,
        imputed_cells=imputed_cells,
    )

    for op in operations:
        spec = OPERATION_REGISTRY.get(op.operation)
        if spec is None:
            ctx.safety_blocked_count += 1
            ctx.logs.append(
                OperationLogEntry(
                    step_index=ctx.next_step(),
                    detected_issue="Unrecognized operation",
                    affected_column=", ".join(op.target_columns) or "*",
                    operation=op.operation,
                    affected_count=0,
                    reason=op.reason,
                    validation_result=f"Rejected: '{op.operation}' is not an approved registry operation",
                    status="skipped",
                    timestamp=_now_iso(),
                )
            )
            continue

        handler: OperationHandler = spec["handler"]
        try:
            entry = handler(ctx, op)
            ctx.logs.append(entry)
        except Exception as exc:
            ctx.logs.append(
                OperationLogEntry(
                    step_index=ctx.next_step(),
                    detected_issue="Operation execution error",
                    affected_column=", ".join(op.target_columns) or "*",
                    operation=op.operation,
                    affected_count=0,
                    reason=op.reason,
                    validation_result=f"Failed safely (no partial corruption): {exc}",
                    status="failed",
                    timestamp=_now_iso(),
                )
            )

    # Attach updated imputation provenance & safety block counts on df.attrs for session persistence
    ctx.df.attrs["imputed_cells"] = ctx.imputed_cells
    ctx.df.attrs["preserved_semantic_none_cols"] = ctx.preserved_semantic_none_cols
    ctx.df.attrs["safety_blocked_count"] = ctx.safety_blocked_count
    return ctx.df, ctx.logs, ctx.flags
