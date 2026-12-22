"""Session lifecycle, two-pass agentic cleaning pipeline, pandera verification proof, grid queries, chat, report & export."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import random
import re
import shutil
import time
import uuid
from datetime import datetime, timedelta, timezone
from itertools import count
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import openpyxl
import pandas as pd

try:
    import pyarrow as pa  # noqa: F401
    import pyarrow.parquet as pq

    HAS_PARQUET = True
except ImportError:
    pq = None  # type: ignore[assignment]
    HAS_PARQUET = False

try:
    import duckdb

    HAS_DUCKDB = True
except ImportError:
    duckdb = None  # type: ignore[assignment]
    HAS_DUCKDB = False

from .ai_provider import AIOrchestrator, collect_ai_telemetry
from .config import Settings
from .database import DEFAULT_CLIENT_ID, Database
from .models import (
    AbbreviationSuggestion,
    ChatResponse,
    CleaningPlan,
    CleaningRecipe,
    DatasetProfile,
    FlaggedIssue,
    GridQueryResponse,
    GridRow,
    ManualOperationRequest,
    OperationLogEntry,
    PipelineTelemetry,
    PlannedOperation,
    SessionOverview,
    SessionSummary,
    SystemMetrics,
)
from .operations import execute_operations, verify_cleaning_contract
from .profiler import (
    FREE_TEXT_NAME_PATTERN,
    detect_abbreviation_suggestions,
    inspect_xlsx_workbook,
    is_structured_categorical_imputable,
    profile_dataframe,
    read_dataset_file,
    to_json_safe,
)
from .stats_engine import build_schema_suggestions, execute_stat_query


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


_SAMPLE_COLUMNS = {
    "hr_workforce": ("employee_id", "full_name", "department", "hire_date", "salary", "age", "active", "zip_code"),
    "ecommerce_orders": ("order_id", "customer", "channel", "order_date", "order_total", "quantity", "shipped", "zip_code"),
    "sales_ledger": ("invoice_id", "client", "region", "invoice_date", "amount", "quantity", "paid", "sales_rep"),
    "warehouse_inventory": ("sku", "item_name", "warehouse", "received_date", "unit_price", "quantity", "inspected", "supplier"),
}


def _sample_rows(domain: str, rng: random.Random) -> List[List[Any]]:
    """Build synthetic records, then introduce defects at distinct random positions."""
    first_names = ("Avery", "Maya", "Leon", "Iris", "Nora", "Hugo", "Ravi", "Ella", "Omar", "Theo")
    last_names = ("Lee", "Patel", "Diaz", "Chen", "Shah", "Park", "Lopez", "Davis", "Singh", "Wilson")
    names = rng.sample([f"{first} {last}" for first in first_names for last in last_names], rng.randint(24, 40))
    today = datetime.now(timezone.utc).date()
    start = rng.randint(10000, 80000)
    missing_a, missing_b, missing_c, negative, extreme = rng.sample(range(len(names)), 5)
    missing = {missing_a: "?", missing_b: "N/A", missing_c: ""}
    rows = []
    for i, name in enumerate(names):
        day = today - timedelta(days=rng.randint(1, 900))
        date_text = day.strftime(("%Y-%m-%d", "%d/%m/%Y", "%Y/%m/%d")[i % 3])
        postal = rng.choice(("02139", "10001", "94107", "60602", "07030"))
        quantity = rng.randint(1, 12)
        if domain == "hr_workforce":
            prefix, entity, extra = "EMP", name, postal
            category = rng.choice(("Engineering", "Marketing", "Sales", "Finance"))
            amount, quantity = rng.randint(52, 124) * 1000, rng.randint(22, 63)
        elif domain == "ecommerce_orders":
            prefix, entity, extra = "ORD", name, postal
            category = rng.choice(("Web", "Mobile", "Marketplace", "Retail"))
            amount = rng.uniform(18, 135) * quantity
        elif domain == "sales_ledger":
            prefix, extra = "INV", name
            entity = rng.choice(("Atlas", "Orion", "Summit", "Beacon")) + rng.choice((" Labs", " Supply", " Trading"))
            category = rng.choice(("North", "South", "East", "West"))
            amount = rng.uniform(125, 980) * quantity
        else:
            prefix, extra = "SKU", rng.choice(("Meridian", "Arbor", "Keystone", "Pacific"))
            entity = rng.choice(("Steel", "Nylon", "Brass")) + rng.choice((" Spacer", " Washer", " Coupling", " Clamp"))
            category = rng.choice(("Warehouse 1", "Warehouse 2", "Warehouse 3"))
            amount, quantity = rng.uniform(2, 88), rng.randint(12, 540)

        if i % 3 == 0:
            entity = "  " + entity.lower().replace(" ", "   ") + " "
        if i % 4 == 0:
            category = category.upper()
        if i == negative:
            quantity = -rng.randint(1, 9)
        if i == extreme:
            amount *= 100
        price = missing.get(i, f"${amount:,.2f}" if i % 3 else f" {amount:.2f} ")
        flag = rng.choice(("True.", "False.", "Yes", "no", " Y ", "N"))
        rows.append([f"{prefix}-{start + i}", entity, category, date_text, price, quantity, flag, extra])

    rows.extend(rng.sample(rows, rng.randint(1, 3)))
    rng.shuffle(rows)
    return rows


def _sanitize_sheet_slug(sheet_name: str) -> str:
    return hashlib.sha1(sheet_name.encode("utf-8")).hexdigest()[:12]


def _sql_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _sql_lit(val: str) -> str:
    return "'" + str(val).replace("'", "''") + "'"


_NUMERIC_DUCK_TYPES = {
    "TINYINT",
    "SMALLINT",
    "INTEGER",
    "BIGINT",
    "HUGEINT",
    "UTINYINT",
    "USMALLINT",
    "UINTEGER",
    "UBIGINT",
    "UHUGEINT",
    "FLOAT",
    "DOUBLE",
    "DECIMAL",
}


def _save_dataframe(df: pd.DataFrame, base_dir: Path, stem: str, *, preserve_types: bool = False) -> Path:
    """Persist DataFrame as Apache Parquet (with ingestion_events sidecar), falling back to pickle if needed."""
    base_dir.mkdir(parents=True, exist_ok=True)
    if stem == "original":
        events = df.attrs.get("ingestion_events")
        if events is not None:
            (base_dir / "ingestion_events.json").write_text(
                json.dumps(events, default=str), encoding="utf-8"
            )
    if HAS_PARQUET:
        pq_path = base_dir / f"{stem}.parquet"
        pkl_path = base_dir / f"{stem}.pkl"
        pq_df = df.copy(deep=False)
        pq_df.attrs = {}
        try:
            pq_df.to_parquet(pq_path, index=True, engine="pyarrow")
            pkl_path.unlink(missing_ok=True)
            return pq_path
        except Exception:
            if preserve_types:
                # Arrow cannot represent mixed numbers and text in one column.
                # An explicit override must not stringify all other cells or break undo.
                df.to_pickle(pkl_path)
                pq_path.unlink(missing_ok=True)
                return pkl_path
            safe_df = df.copy()
            safe_df.attrs = {}
            for col in safe_df.columns:
                s = safe_df[col]
                if pd.api.types.is_object_dtype(s):
                    safe_df[col] = s.map(lambda v: None if pd.isna(v) else str(to_json_safe(v)))
            try:
                safe_df.to_parquet(pq_path, index=True, engine="pyarrow")
                pkl_path.unlink(missing_ok=True)
                return pq_path
            except Exception:
                pass
    pkl_path = base_dir / f"{stem}.pkl"
    df.to_pickle(pkl_path)
    (base_dir / f"{stem}.parquet").unlink(missing_ok=True)
    return pkl_path


def _resolve_df_file(base_dir: Path, stem: str) -> Optional[Path]:
    pq_path = base_dir / f"{stem}.parquet"
    if HAS_PARQUET and pq_path.exists():
        return pq_path
    pkl_path = base_dir / f"{stem}.pkl"
    if pkl_path.exists():
        return pkl_path
    return None


def _load_dataframe(base_dir: Path, stem: str) -> pd.DataFrame:
    path = _resolve_df_file(base_dir, stem)
    if path is None:
        raise FileNotFoundError(f"Dataset storage '{stem}' not found in {base_dir.name}.")
    if path.suffix == ".parquet":
        df = pd.read_parquet(path, engine="pyarrow")
    else:
        df = pd.read_pickle(path)
    if stem == "original":
        ev_path = base_dir / "ingestion_events.json"
        if ev_path.exists() and not df.attrs.get("ingestion_events"):
            try:
                df.attrs["ingestion_events"] = json.loads(ev_path.read_text(encoding="utf-8"))
            except Exception:
                pass
    return df


def _get_parquet_index_col(pq_path: Path) -> Optional[str]:
    if not HAS_PARQUET or pq is None:
        return None
    try:
        schema = pq.read_schema(pq_path)
        names = set(schema.names)
        pm = getattr(schema, "pandas_metadata", None) or {}
        idx_cols = pm.get("index_columns") or []
        if idx_cols and isinstance(idx_cols[0], str) and idx_cols[0] in names:
            return str(idx_cols[0])
        if "__index_level_0__" in names:
            return "__index_level_0__"
    except Exception:
        pass
    return None


def _serialize_df_cell(val: Any) -> Dict[str, Any]:
    """Losslessly serialize a Pandas/NumPy scalar or index label for JSON delta storage."""
    if pd.isna(val):
        return {"t": "na"}
    if isinstance(val, (bool, np.bool_)):
        return {"t": "bool", "v": bool(val)}
    if isinstance(val, (int, np.integer)):
        return {"t": "int", "v": int(val)}
    if isinstance(val, (float, np.floating)):
        return {"t": "float", "v": float(val)}
    if isinstance(val, pd.Timestamp) or hasattr(val, "isoformat"):
        return {"t": "dt", "v": val.isoformat()}
    return {"t": "str", "v": str(val)}


def _deserialize_df_cell(enc: Dict[str, Any]) -> Any:
    """Restore a cell value or index label encoded by _serialize_df_cell."""
    kind = enc.get("t")
    if kind == "na":
        return np.nan
    if kind == "bool":
        return bool(enc.get("v"))
    if kind == "int":
        return int(enc.get("v"))
    if kind == "float":
        return float(enc.get("v"))
    if kind == "dt":
        return pd.Timestamp(enc.get("v"))
    return enc.get("v")


def _restore_series_dtype(series: pd.Series, target_dtype: str) -> pd.Series:
    """Best-effort dtype restoration after restoring prior cell values."""
    if not target_dtype or str(series.dtype) == target_dtype:
        return series
    try:
        return series.astype(target_dtype)
    except Exception:
        return series


class SessionManager:
    """Coordinates dataset storage, 2-pass cleaning jobs, grid queries, verification chat, reports & export."""

    def __init__(self, settings: Settings, db: Database) -> None:
        self.settings = settings
        self.db = db
        self.ai = AIOrchestrator(settings)
        self._abbr_cache: Dict[str, Dict[str, Any]] = {}
        self._stage_events: Dict[str, List[asyncio.Event]] = {}
        self._sample_number = count()
        self._sample_domains = random.sample(list(_SAMPLE_COLUMNS), len(_SAMPLE_COLUMNS))

    def generate_sample(self, sample_name: str, file_format: Optional[str]) -> Tuple[str, bytes]:
        if sample_name == "hr_messy":
            # Older clients expect a CSV containing employee data.
            domain = "hr_workforce"
            file_format = file_format or "csv"
        else:
            index = next(self._sample_number)
            # Shift the starting domain each round so every domain appears in both formats.
            size = len(self._sample_domains)
            domain = self._sample_domains[(index + index // size) % size]
            file_format = file_format or ("csv", "xlsx")[index % 2]

        seed = uuid.uuid4()
        filename = f"{domain}_{seed.hex[:10]}.{file_format}"
        columns = _SAMPLE_COLUMNS[domain]
        rows = _sample_rows(domain, random.Random(seed.int))
        if file_format == "csv":
            data = pd.DataFrame(rows, columns=columns).to_csv(index=False)
            return filename, data.encode("utf-8")

        workbook = openpyxl.Workbook()
        cover = workbook.active
        cover.title = "README"
        cover.column_dimensions["A"].width = 76
        sheet = workbook.create_sheet(domain.replace("_", " ").title())
        cover.append([f"{sheet.title} | Sample workbook"])
        cover.append([f"Review the {sheet.title} tab for missing amounts, duplicates and outliers."])
        cover.append(["All records are synthetic. This cover stays outside the cleaning workflow."])
        sheet.append(columns)
        for row in rows:
            sheet.append(row)
        output = io.BytesIO()
        workbook.save(output)
        return filename, output.getvalue()

    def register_stage_listener(self, session_id: str) -> asyncio.Event:
        evt = asyncio.Event()
        self._stage_events.setdefault(session_id, []).append(evt)
        return evt

    def unregister_stage_listener(self, session_id: str, evt: asyncio.Event) -> None:
        lst = self._stage_events.get(session_id)
        if lst and evt in lst:
            lst.remove(evt)
        if lst is not None and len(lst) == 0:
            self._stage_events.pop(session_id, None)

    def _emit_stage_update(self, session_id: str) -> None:
        for evt in list(self._stage_events.get(session_id) or []):
            try:
                evt.set()
            except Exception:
                pass

    def _update_session_and_notify(self, session_id: str, **fields: Any) -> None:
        self.db.update_session(session_id, **fields)
        self._emit_stage_update(session_id)

    def cleanup_expired_sessions(self, retention_hours: Optional[int] = None) -> int:
        """Delete sessions and disk artifacts older than retention_hours."""
        hours = self.settings.session_retention_hours if retention_hours is None else retention_hours
        if hours is None or hours <= 0:
            return 0
        cutoff = datetime.now(timezone.utc) - timedelta(hours=int(hours))
        deleted_count = 0
        for sess in self.db.list_sessions_for_cleanup():
            raw_dt = str(sess.get("upload_date") or "").strip()
            if not raw_dt:
                continue
            try:
                dt = datetime.fromisoformat(raw_dt.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
            except Exception:
                continue
            if dt < cutoff:
                sid = str(sess["session_id"])
                try:
                    shutil.rmtree(self.session_dir(sid), ignore_errors=True)
                except Exception:
                    pass
                self.db.delete_session(sid)
                for k in list(self._abbr_cache.keys()):
                    if k == sid or k.startswith(f"{sid}::"):
                        self._abbr_cache.pop(k, None)
                deleted_count += 1
        return deleted_count

    def session_dir(self, session_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]{6,64}", session_id or ""):
            raise ValueError("Invalid session identifier.")
        sessions_root = (self.settings.resolved_storage_dir / "sessions").resolve()
        sessions_root.mkdir(parents=True, exist_ok=True)
        p = (sessions_root / session_id).resolve()
        if p.parent != sessions_root:
            raise ValueError("Invalid session path.")
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _resolve_sheet_context(
        self,
        session_id: str,
        sheet_name: Optional[str] = None,
        sess: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Optional[str], str, Path]:
        """Return (sess_row, resolved_sheet_name, sqlite_sheet_key, sheet_artifact_dir)."""
        row = sess or self.db.get_session_internal(session_id)
        if not row:
            raise FileNotFoundError(f"Session '{session_id}' not found.")
        primary = row.get("sheet_name")
        sheets = json.loads(row.get("sheets_json") or "[]")
        if not sheets and primary:
            sheets = [primary]
        resolved = sheet_name if (sheet_name and sheet_name in sheets) else primary
        if sheet_name and sheets and sheet_name not in sheets:
            raise ValueError(f"Sheet '{sheet_name}' was not cleaned in this session.")
        sdir = self.session_dir(session_id)
        if not resolved or resolved == primary:
            return row, resolved, "", sdir
        return row, resolved, resolved, sdir / "sheets" / _sanitize_sheet_slug(resolved)

    def _load_sheets_meta(self, session_id: str) -> Dict[str, Dict[str, Any]]:
        p = self.session_dir(session_id) / "sheets_meta.json"
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_sheets_meta(self, session_id: str, meta: Dict[str, Dict[str, Any]]) -> None:
        p = self.session_dir(session_id) / "sheets_meta.json"
        p.write_text(json.dumps(meta, default=str), encoding="utf-8")

    def _imputed_path(self, session_id: str, sheet_name: Optional[str] = None, sess: Optional[Dict[str, Any]] = None) -> Path:
        _, _, _, art_dir = self._resolve_sheet_context(session_id, sheet_name, sess)
        art_dir.mkdir(parents=True, exist_ok=True)
        return art_dir / "imputed_cells.json"

    def _load_imputed_cells(
        self, session_id: str, sheet_name: Optional[str] = None, sess: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Dict[str, str]]:
        p = self._imputed_path(session_id, sheet_name, sess)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return {}

    def _save_imputed_cells(
        self,
        session_id: str,
        imputed: Dict[str, Dict[str, str]],
        sheet_name: Optional[str] = None,
        sess: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._imputed_path(session_id, sheet_name, sess).write_text(json.dumps(imputed), encoding="utf-8")

    @staticmethod
    def _imputed_sets(imputed: Dict[str, Dict[str, str]]) -> Dict[str, Set[Any]]:
        return {col: set(rows.keys()) for col, rows in imputed.items() if rows}

    def initialize_upload(
        self,
        filename: str,
        raw_bytes: bytes,
        sheets: Optional[List[str]] = None,
        recipe: Optional[CleaningRecipe] = None,
        client_id: str = DEFAULT_CLIENT_ID,
    ) -> str:
        if not filename:
            raise ValueError("Missing filename.")
        ext = Path(filename).suffix.lower().lstrip(".")
        if ext not in {"csv", "xlsx"}:
            raise ValueError(f"Unsupported file format '.{ext}'. Please upload a CSV or XLSX file.")
        if len(raw_bytes) == 0:
            raise ValueError("Uploaded file is empty.")
        if len(raw_bytes) > self.settings.max_file_size_bytes:
            raise ValueError(
                f"File size exceeds the {self.settings.max_file_size_mb} MB limit."
            )

        session_id = uuid.uuid4().hex[:12]
        sdir = self.session_dir(session_id)
        orig_path = sdir / f"original.{ext}"
        orig_path.write_bytes(raw_bytes)

        cleaned_sheet_dfs: List[Tuple[Optional[str], pd.DataFrame]] = []
        try:
            if ext == "xlsx" and sheets:
                unique_sheets: List[str] = []
                for s_item in sheets:
                    s_clean = str(s_item)
                    if s_clean and s_clean not in unique_sheets:
                        unique_sheets.append(s_clean)
                if not unique_sheets:
                    raise ValueError("At least one worksheet must be selected.")
                for s_name in unique_sheets:
                    s_df, resolved_name = read_dataset_file(
                        orig_path, ext, self.settings.max_rows, sheet_name=s_name
                    )
                    cleaned_sheet_dfs.append((resolved_name, s_df))
            else:
                df, sheet_name = read_dataset_file(orig_path, ext, self.settings.max_rows)
                cleaned_sheet_dfs.append((sheet_name, df))
            if recipe is not None:
                named = {c for op in recipe.operations for c in op.target_columns if c != "*"}
                expected = named or set(recipe.source_columns)
                for name, frame in cleaned_sheet_dfs:
                    present = {str(c).lower() for c in frame.columns}
                    if expected and not any(c.lower() in present for c in expected):
                        where = f"worksheet '{name}'" if name else "this file"
                        examples = ", ".join(sorted(expected)[:4])
                        raise ValueError(
                            f"Cleaning rules don't match any columns in {where}. "
                            f"Expected columns such as {examples}. Choose matching rules or remove the attachment."
                        )
        except Exception:
            shutil.rmtree(sdir, ignore_errors=True)
            raise

        primary_sheet, primary_df = cleaned_sheet_dfs[0]
        sheet_names_list = [s for s, _ in cleaned_sheet_dfs if s]

        for idx_s, (s_name, s_df) in enumerate(cleaned_sheet_dfs):
            target_dir = sdir if idx_s == 0 else (sdir / "sheets" / _sanitize_sheet_slug(str(s_name)))
            _save_dataframe(s_df, target_dir, "original")
            _save_dataframe(s_df, target_dir, "working")

        self.db.create_session(
            {
                "session_id": session_id,
                "client_id": client_id,
                "dataset_name": Path(filename).name,
                "original_format": ext,
                "sheet_name": primary_sheet,
                "sheets_json": json.dumps(sheet_names_list),
                "recipe_json": recipe.model_dump_json() if recipe else "",
                "upload_date": _now_iso(),
                "status": "queued",
                "stage_index": 1,
                "stage_name": "Reading dataset",
                "progress_pct": 10,
                "original_rows": int(len(primary_df)),
                "original_cols": int(len(primary_df.columns)),
                "ai_mode": "pending",
                "ai_provider": self.settings.ai_provider,
                "ai_model": self.settings.ai_model,
                "ai_notice": "",
            }
        )
        return session_id

    @staticmethod
    def _build_ingestion_logs(ingestion_events: List[Dict[str, Any]]) -> List[OperationLogEntry]:
        logs: List[OperationLogEntry] = []
        now = _now_iso()
        for ev in ingestion_events:
            ev_type = ev.get("type")
            if ev_type == "header_offset_detected":
                logs.append(
                    OperationLogEntry(
                        step_index=0,
                        detected_issue="Metadata/report banner rows above table header",
                        affected_column="*",
                        operation="detect_header_offset",
                        affected_count=int(ev.get("count") or 0),
                        selected_method="dense_header_promotion",
                        before_samples=list(ev.get("before_samples") or []),
                        after_samples=list(ev.get("after_samples") or []),
                        reason=f"Skipped {ev.get('offset', 0)} non-tabular header banner row(s) on ingestion.",
                        validation_result="[SAFE_AUTOMATIC] Promoted true tabular header row",
                        status="applied",
                        timestamp=now,
                    )
                )
            elif ev_type == "summary_footer_removed":
                logs.append(
                    OperationLogEntry(
                        step_index=0,
                        detected_issue="Trailing report Total / Subtotal summary rows",
                        affected_column="*",
                        operation="strip_summary_footer",
                        affected_count=int(ev.get("count") or 0),
                        selected_method="footer_pattern_guard",
                        before_samples=list(ev.get("before_samples") or []),
                        after_samples=list(ev.get("after_samples") or []),
                        reason="Stripped trailing report Total/Subtotal row(s) so aggregates are not double-counted.",
                        validation_result="[SAFE_AUTOMATIC] Removed non-record summary footer row(s)",
                        status="applied",
                        timestamp=now,
                    )
                )
            elif ev_type == "mojibake_repaired":
                logs.append(
                    OperationLogEntry(
                        step_index=0,
                        detected_issue="Broken text encoding / mojibake sequences",
                        affected_column="*",
                        operation="repair_mojibake_ftfy",
                        affected_count=int(ev.get("count") or 0),
                        selected_method="ftfy_unicode_repair",
                        before_samples=list(ev.get("before_samples") or []),
                        after_samples=list(ev.get("after_samples") or []),
                        reason="Repaired malformed UTF-8/CP1252 mojibake sequences via ftfy on ingestion.",
                        validation_result="[SAFE_AUTOMATIC] Repaired encoded characters without altering ASCII",
                        status="applied",
                        timestamp=now,
                    )
                )
            elif ev_type == "multi_level_header_flattened":
                logs.append(
                    OperationLogEntry(
                        step_index=0,
                        detected_issue="Multi-level or merged spreadsheet headers",
                        affected_column="*",
                        operation="flatten_multilevel_headers",
                        affected_count=int(ev.get("count") or 0),
                        selected_method="pyjanitor_collapse_levels",
                        before_samples=list(ev.get("before_samples") or []),
                        after_samples=list(ev.get("after_samples") or []),
                        reason="Flattened multi-level/merged spreadsheet headers into single human-readable columns via pyjanitor.",
                        validation_result="[SAFE_AUTOMATIC] Preserved human-readable flattened headers",
                        status="applied",
                        timestamp=now,
                    )
                )
        return logs

    @staticmethod
    def _diagnose_residual_issues(
        mid_profile: DatasetProfile,
        pass1_ops: List[PlannedOperation],
        protected: Set[str],
    ) -> Dict[str, Any]:
        """Fast diagnostic scan after Pass 1 to trigger a targeted Reflection & Repair pass if needed."""
        already_fuzzy = {
            t.lower()
            for o in pass1_ops
            if o.operation == "canonicalize_fuzzy_categories"
            for t in o.target_columns
        }
        already_cast_attempted = {
            t.lower()
            for o in pass1_ops
            if o.operation == "cast_numeric"
            for t in o.target_columns
        }
        already_date_attempted = {
            t.lower()
            for o in pass1_ops
            if o.operation == "standardize_dates"
            for t in o.target_columns
        }

        tok_cols = [
            c.name
            for c in mid_profile.columns
            if c.string_missing_tokens > 0 or len(c.sentinel_placeholders) > 0
        ]
        res_num_cols = [
            c.name
            for c in mid_profile.columns
            if c.dtype == "number"
            and not c.is_protected_id
            and c.name not in protected
            and not c.has_mixed_currencies
            and not c.has_year_range_pattern
            and c.name.lower() not in already_cast_attempted
            and (c.has_compact_currency or bool(c.sentinel_placeholders) or any("stored as text" in h or "currency" in h for h in c.anomaly_hints))
        ]
        res_date_cols = [
            c.name
            for c in mid_profile.columns
            if c.dtype == "date"
            and not c.has_year_range_pattern
            and not c.is_protected_id
            and c.name not in protected
            and c.name.lower() not in already_date_attempted
            and any("mixed formats" in h for h in c.anomaly_hints)
        ]
        res_fuzzy_cols = [
            c.name
            for c in mid_profile.columns
            if not c.is_protected_id
            and not c.has_mixed_currencies
            and not c.has_compact_currency
            and c.semantic_hint not in {"identifier", "phone", "email", "country", "year_range", "person_name", "url", "address", "date", "composite_measurement"}
            and c.dtype in {"category", "text"}
            and 2 <= c.unique_count <= 200
            and c.cardinality_ratio <= 0.65
            and c.name.lower() not in already_fuzzy
        ]

        newly_exposed_dups = int(mid_profile.quality.duplicate_rows)
        needs_reflection = (
            newly_exposed_dups > 0
            or bool(tok_cols)
            or bool(res_num_cols)
            or bool(res_date_cols)
            or bool(res_fuzzy_cols)
        )
        return {
            "needs_reflection": needs_reflection,
            "newly_exposed_duplicates": newly_exposed_dups,
            "residual_missing_token_cols": tok_cols,
            "residual_numeric_cols": res_num_cols,
            "residual_date_cols": res_date_cols,
            "residual_fuzzy_cols": res_fuzzy_cols,
        }

    @staticmethod
    def _build_recipe_plan(
        recipe: CleaningRecipe,
        profile: DatasetProfile,
    ) -> CleaningPlan:
        """Bind an uploaded CleaningRecipe safely to a dataset's matching columns for 5-tier validation."""
        present_map = {c.name.lower(): c.name for c in profile.columns}
        bound_ops: List[PlannedOperation] = []
        for op in recipe.operations:
            targets = list(op.target_columns or [])
            if not targets or "*" in targets:
                bound_ops.append(op.model_copy())
                continue
            matched_targets = [present_map[t.lower()] for t in targets if t.lower() in present_map]
            if matched_targets:
                cloned = op.model_copy()
                cloned.target_columns = matched_targets
                bound_ops.append(cloned)
        protected = [present_map[p.lower()] for p in recipe.protected_columns if p.lower() in present_map]
        return CleaningPlan(
            domain=recipe.domain or "tabular",
            dataset_summary=(
                f"Applied cleaning rules from '{recipe.dataset_name or 'saved template'}' "
                f"({len(bound_ops)} matching operations validated via 5-tier safety gate)."
            ),
            column_semantics={},
            protected_columns=protected,
            operations=bound_ops,
            suggested_questions=[],
        )

    @staticmethod
    def _build_export_recipe(
        dataset_name: str,
        domain: str,
        orig_df: pd.DataFrame,
        protected: Set[str],
        planned_ops: List[PlannedOperation],
    ) -> CleaningRecipe:
        """Build a portable JSON recipe from verified non-destructive pipeline operations."""
        safe_ops = [
            op.model_copy()
            for op in planned_ops
            if op.operation not in {"delete_rows", "cap_outliers"}
        ]
        return CleaningRecipe(
            schema_version="1.0",
            dataset_name=dataset_name,
            domain=domain,
            source_columns=[str(c) for c in orig_df.columns],
            protected_columns=sorted(protected),
            operations=safe_ops,
        )

    async def _clean_single_sheet(
        self,
        session_id: str,
        sess: Dict[str, Any],
        art_dir: Path,
        sheet_db_key: str,
        sheet_label: Optional[str],
        attached_recipe: Optional[CleaningRecipe],
        is_primary: bool,
        sheet_progress_fn: Any,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        with collect_ai_telemetry() as ai_telemetry:
            sheet_progress_fn(1, "Reading dataset", 14)
            orig_df = _load_dataframe(art_dir, "original")
            ingestion_events = list(orig_df.attrs.get("ingestion_events") or [])
            ingestion_logs = self._build_ingestion_logs(ingestion_events)

            sheet_progress_fn(2, "Understanding structure", 28)
            before_profile = profile_dataframe(orig_df)

            sheet_progress_fn(3, "Detecting data quality issues", 42)
            sheet_progress_fn(4, "Planning cleaning operations", 55)

            if attached_recipe is not None:
                plan = self._build_recipe_plan(attached_recipe, before_profile)
                ai_mode = "fallback"
                ai_notice = "Applied the attached cleaning rules (.json) through the five-tier safety gate."
                present = {c.name.lower() for c in before_profile.columns}
                skipped = sorted({
                    name for op in attached_recipe.operations for name in op.target_columns
                    if name != "*" and name.lower() not in present
                })
                if skipped:
                    detail = "No matching columns for " + ", ".join(skipped)
                    ingestion_logs.append(OperationLogEntry(
                        step_index=0, detected_issue="Missing rule targets", operation="match_cleaning_rules",
                        affected_column=", ".join(skipped), affected_count=0, reason=detail,
                        validation_result="Skipped: " + detail, status="skipped", timestamp=_now_iso(),
                    ))
            else:
                plan, ai_mode, ai_notice = await self.ai.plan_cleaning(before_profile)

            pass1_ops_planned = len(plan.operations)
            protected: Set[str] = set(plan.protected_columns) | {
                c.name for c in before_profile.columns if c.is_protected_id
            }

            sheet_progress_fn(5, "Cleaning dataset", 72, ai_mode=ai_mode, ai_notice=ai_notice)
            executable_ops, held_logs, held_flags, op_tiers = self._validate_autonomous_plan(
                plan.operations, before_profile, protected
            )
            if attached_recipe is None:
                executable_ops, op_tiers = self._ensure_plan_completeness(
                    executable_ops, held_logs, op_tiers, before_profile, protected
                )
            executable_ops, op_tiers = self._order_pipeline_operations(executable_ops, op_tiers)
            cleaned_df, exec_logs, exec_flags = execute_operations(
                orig_df,
                executable_ops,
                protected_columns=protected,
                existing_flags=held_flags,
            )
            p1_runtime_blocks = int(cleaned_df.attrs.get("safety_blocked_count") or 0)
            for idx_log, entry in enumerate(exec_logs):
                if idx_log < len(op_tiers):
                    entry.validation_result = f"[{op_tiers[idx_log]}] {entry.validation_result}"

            imputed_cells_map: Dict[str, Dict[str, str]] = dict(cleaned_df.attrs.get("imputed_cells") or {})
            mid_profile = profile_dataframe(
                cleaned_df,
                max_sample_rows=3,
                imputed_cells=sum(len(r) for r in imputed_cells_map.values()),
                imputed_map=self._imputed_sets(imputed_cells_map),
            )
            diagnostics = self._diagnose_residual_issues(mid_profile, executable_ops, protected)
            pass2_logs: List[OperationLogEntry] = []
            pass2_held_logs: List[OperationLogEntry] = []
            pass2_held_flags: List[FlaggedIssue] = []
            pass2_applied_ops: List[PlannedOperation] = []
            pass2_reflection_ops_planned = 0
            p2_runtime_blocks = 0

            if diagnostics["needs_reflection"] and attached_recipe is None:
                pass1_dicts = [l.model_dump() for l in exec_logs]
                plan_p2, _, _ = await self.ai.plan_reflection_repair(
                    mid_profile, diagnostics, pass1_dicts, use_ai=(ai_mode == "ai")
                )
                pass2_reflection_ops_planned = len(plan_p2.operations)
                if plan_p2.operations:
                    p2_exec_ops, p2_held, p2_hflags, p2_tiers = self._validate_autonomous_plan(
                        plan_p2.operations, mid_profile, protected
                    )
                    p2_filtered_ops: List[PlannedOperation] = []
                    p2_filtered_tiers: List[str] = []
                    for op2, tier2 in zip(p2_exec_ops, p2_tiers):
                        if op2.operation in {"flag_outliers", "flag_near_duplicates", "flag_multivariate_anomalies", "validate_cross_column_rules"}:
                            continue
                        p2_filtered_ops.append(op2)
                        p2_filtered_tiers.append(tier2)

                    if p2_filtered_ops:
                        p2_filtered_ops, p2_filtered_tiers = self._order_pipeline_operations(
                            p2_filtered_ops, p2_filtered_tiers
                        )
                        pass2_applied_ops = p2_filtered_ops
                        cleaned_df, p2_logs, exec_flags = execute_operations(
                            cleaned_df,
                            p2_filtered_ops,
                            protected_columns=protected,
                            existing_flags=exec_flags,
                            imputed_cells=imputed_cells_map,
                        )
                        p2_runtime_blocks = int(cleaned_df.attrs.get("safety_blocked_count") or 0)
                        imputed_cells_map = dict(cleaned_df.attrs.get("imputed_cells") or imputed_cells_map)
                        for idx_p2, entry in enumerate(p2_logs):
                            t_lbl = p2_filtered_tiers[idx_p2] if idx_p2 < len(p2_filtered_tiers) else "SAFE_AUTOMATIC"
                            entry.validation_result = f"[Reflection Pass] [{t_lbl}] {entry.validation_result}"
                        pass2_logs = p2_logs
                    pass2_held_logs = p2_held
                    pass2_held_flags = p2_hflags

            op_logs = ingestion_logs + exec_logs + pass2_logs + held_logs + pass2_held_logs
            for idx_step, entry in enumerate(op_logs, start=1):
                entry.step_index = idx_step
                if entry.status == "skipped" and entry.affected_count == 0:
                    if "Rejected:" in entry.validation_result or "Skipped:" in entry.validation_result:
                        entry.reason = entry.validation_result
                    elif entry.operation in {
                        "flag_outliers",
                        "flag_near_duplicates",
                        "flag_multivariate_anomalies",
                        "validate_cross_column_rules",
                    }:
                        entry.reason = "Checked dataset; 0 anomalies or rule violations detected."
                    else:
                        entry.reason = (
                            "0 target cells remained after upstream cleanup steps; no changes needed."
                        )
            flags = exec_flags + pass2_held_flags

            sheet_progress_fn(6, "Validating results", 88)
            imputed_total = sum(len(rows) for rows in imputed_cells_map.values())
            after_profile = profile_dataframe(
                cleaned_df,
                imputed_cells=imputed_total,
                imputed_map=self._imputed_sets(imputed_cells_map),
            )
            flag_dicts = [f.model_dump() for f in flags]
            verification_proof = verify_cleaning_contract(
                cleaned_df,
                original_rows=int(len(orig_df)),
                original_cols=int(len(orig_df.columns)),
                residual_flags=flag_dicts,
                protected_columns=protected,
            )

            sheet_progress_fn(7, "Preparing cleaned dataset", 96)
            wpath = _save_dataframe(cleaned_df, art_dir, "working")
            opath = _resolve_df_file(art_dir, "original")
            self._save_imputed_cells(session_id, imputed_cells_map, sheet_name=sheet_label, sess=sess)
            log_dicts = [entry.model_dump() for entry in op_logs]
            self._build_and_save_grid_meta(
                art_dir,
                operation_logs=log_dicts,
                working_path=wpath,
                orig_path=opath,
                imputed_cells_map=imputed_cells_map,
                flags=flag_dicts,
                working_df=cleaned_df,
                orig_df=orig_df,
                after_profile=after_profile,
            )

            applied_count = sum(
                1 for entry in op_logs if entry.status == "applied" and entry.affected_count > 0
            )
            for ld in log_dicts:
                self.db.add_operation_log(session_id, ld, sheet_name=sheet_db_key)
            self.db.replace_flagged_issues(session_id, flag_dicts, sheet_name=sheet_db_key)

            total_duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            safety_gate_blocked_count = (
                len(held_logs) + len(pass2_held_logs) + p1_runtime_blocks + p2_runtime_blocks
            )
            telemetry = PipelineTelemetry(
                total_duration_ms=total_duration_ms,
                llm_calls_count=int(ai_telemetry["llm_calls_count"]),
                llm_total_latency_ms=round(float(ai_telemetry["llm_total_latency_ms"]), 2),
                prompt_tokens=int(ai_telemetry["prompt_tokens"]),
                completion_tokens=int(ai_telemetry["completion_tokens"]),
                provider_attempts=list(ai_telemetry["provider_attempts"]),
                pass1_ops_planned=pass1_ops_planned,
                pass2_reflection_ops_planned=pass2_reflection_ops_planned,
                safety_gate_blocked_count=safety_gate_blocked_count,
                pandera_checks_passed=int(verification_proof.get("checks_passed") or 0),
                pandera_checks_total=int(verification_proof.get("checks_total") or 0),
            )
            suggested_questions_list = self._build_grounded_suggested_questions(
                plan=plan,
                operation_logs=log_dicts,
                flagged_issues=flag_dicts,
                imputed_cells=imputed_cells_map,
                profile=after_profile,
            )
            recipe_obj = self._build_export_recipe(
                dataset_name=sess["dataset_name"],
                domain=plan.domain,
                orig_df=orig_df,
                protected=protected,
                planned_ops=executable_ops + pass2_applied_ops,
            )
            return {
                "is_primary": is_primary,
                "sheet_name": sheet_label,
                "original_rows": int(len(orig_df)),
                "original_cols": int(len(orig_df.columns)),
                "cleaned_rows": int(len(cleaned_df)),
                "cleaned_cols": int(len(cleaned_df.columns)),
                "transformations_count": applied_count,
                "quality_score_before": before_profile.quality.data_quality_score,
                "quality_score_after": after_profile.quality.data_quality_score,
                "ai_mode": ai_mode,
                "ai_notice": ai_notice,
                "domain": plan.domain,
                "ai_summary": plan.dataset_summary,
                "column_semantics": plan.column_semantics,
                "protected_columns": sorted(protected),
                "before_quality": before_profile.quality.model_dump(),
                "after_quality": after_profile.quality.model_dump(),
                "verification_proof": verification_proof,
                "telemetry": telemetry.model_dump(),
                "suggested_questions": suggested_questions_list,
                "recipe": recipe_obj.model_dump(),
            }

    async def run_cleaning_pipeline(self, session_id: str) -> None:
        sdir = self.session_dir(session_id)
        pipeline_t0 = time.perf_counter()
        try:
            sess = self.db.get_session_internal(session_id)
            if not sess:
                raise FileNotFoundError(f"Session '{session_id}' not found.")
            raw_sheets = json.loads(sess.get("sheets_json") or "[]")
            primary_sheet = sess.get("sheet_name")
            target_sheets: List[Optional[str]] = raw_sheets if raw_sheets else [primary_sheet]

            raw_recipe_str = (sess.get("recipe_json") or "").strip()
            attached_recipe = (
                CleaningRecipe.model_validate_json(raw_recipe_str) if raw_recipe_str else None
            )

            sheets_meta: Dict[str, Dict[str, Any]] = {}
            primary_res: Optional[Dict[str, Any]] = None
            total_sheets = max(1, len(target_sheets))

            for idx_s, s_label in enumerate(target_sheets):
                is_primary = idx_s == 0
                art_dir = (
                    sdir
                    if (is_primary or not s_label)
                    else (sdir / "sheets" / _sanitize_sheet_slug(str(s_label)))
                )
                sheet_db_key = "" if (is_primary or not s_label) else str(s_label)

                def _report_stage(stage_idx: int, stage_name: str, raw_pct: int, **extra: Any) -> None:
                    scaled_pct = int(
                        ((idx_s + max(0, min(99, raw_pct)) / 100.0) / total_sheets) * 98
                    )
                    label_suffix = f" ({s_label})" if total_sheets > 1 and s_label else ""
                    self._update_session_and_notify(
                        session_id,
                        status="processing",
                        stage_index=stage_idx,
                        stage_name=f"{stage_name}{label_suffix}",
                        progress_pct=max(10, min(98, scaled_pct)),
                        **extra,
                    )

                sheet_res = await self._clean_single_sheet(
                    session_id=session_id,
                    sess=sess,
                    art_dir=art_dir,
                    sheet_db_key=sheet_db_key,
                    sheet_label=s_label,
                    attached_recipe=attached_recipe,
                    is_primary=is_primary,
                    sheet_progress_fn=_report_stage,
                )
                if s_label:
                    sheets_meta[str(s_label)] = sheet_res
                if is_primary:
                    primary_res = sheet_res

            if len(target_sheets) > 1:
                self._save_sheets_meta(session_id, sheets_meta)

            assert primary_res is not None
            total_pipeline_ms = round((time.perf_counter() - pipeline_t0) * 1000.0, 2)
            tel = dict(primary_res["telemetry"])
            tel["total_duration_ms"] = total_pipeline_ms

            self._update_session_and_notify(
                session_id,
                status="completed",
                stage_index=7,
                stage_name="Completed",
                progress_pct=100,
                cleaned_rows=primary_res["cleaned_rows"],
                cleaned_cols=primary_res["cleaned_cols"],
                transformations_count=primary_res["transformations_count"],
                quality_score_before=primary_res["quality_score_before"],
                quality_score_after=primary_res["quality_score_after"],
                ai_mode=primary_res["ai_mode"],
                ai_notice=primary_res["ai_notice"],
                domain=primary_res["domain"],
                ai_summary=primary_res["ai_summary"],
                column_semantics_json=json.dumps(primary_res["column_semantics"]),
                protected_columns_json=json.dumps(primary_res["protected_columns"]),
                before_quality_json=json.dumps(primary_res["before_quality"]),
                after_quality_json=json.dumps(primary_res["after_quality"]),
                verification_proof_json=json.dumps(primary_res["verification_proof"]),
                telemetry_json=json.dumps(tel),
                suggested_questions_json=json.dumps(primary_res["suggested_questions"]),
                recipe_json=json.dumps(primary_res["recipe"]),
            )
        except Exception as exc:
            self._update_session_and_notify(
                session_id,
                status="failed",
                stage_name="Failed",
                error_message=str(exc),
            )

    @staticmethod
    def _build_grounded_suggested_questions(
        plan: CleaningPlan,
        operation_logs: List[Dict[str, Any]],
        flagged_issues: List[Dict[str, Any]],
        imputed_cells: Dict[str, Dict[str, str]],
        profile: DatasetProfile,
    ) -> List[str]:
        """Generate starter questions post-execution strictly from actually applied ops, imputations, and flags."""
        applied_logs = [
            l for l in operation_logs
            if l.get("status") in {"applied", "user_edit"} and int(l.get("affected_count") or 0) > 0
        ]
        applied_imp_total = sum(len(rows) for rows in imputed_cells.values())
        verified_imputed = imputed_cells if applied_imp_total > 0 else {}
        return build_schema_suggestions(
            profile,
            plan.domain,
            operation_logs=applied_logs,
            flagged_issues=flagged_issues,
            imputed_cells=verified_imputed,
        )

    def _validate_autonomous_plan(
        self,
        operations: List[PlannedOperation],
        profile: DatasetProfile,
        protected: Set[str],
    ) -> Tuple[List[PlannedOperation], List[OperationLogEntry], List[FlaggedIssue], List[str]]:
        """Independently classify and gate AI-recommended operations against safety tiers."""
        col_map = {c.name.lower(): c for c in profile.columns}
        executable: List[PlannedOperation] = []
        held_logs: List[OperationLogEntry] = []
        held_flags: List[FlaggedIssue] = []
        op_tiers: List[str] = []

        destructive_ops = {"delete_rows", "cap_outliers"}
        mutating_ops = {
            "cast_numeric",
            "impute_missing",
            "deduplicate_by_id",
            "standardize_dates",
            "standardize_booleans",
            "standardize_categories",
            "canonicalize_fuzzy_categories",
            "standardize_entities",
            "normalize_case",
            "rename_column",
            "set_cell_value",
            "replace_values",
            "cap_outliers",
        }

        for op in operations:
            targets_lower = [t.lower() for t in op.target_columns]
            hit_protected = [p for p in protected if p.lower() in targets_lower]
            year_range_hits = [
                col_map[t].name for t in targets_lower if t in col_map and col_map[t].has_year_range_pattern
            ]
            mixed_curr_hits = [
                col_map[t].name for t in targets_lower if t in col_map and col_map[t].has_mixed_currencies
            ]
            compact_curr_blocked = [
                col_map[t].name
                for t in targets_lower
                if t in col_map and col_map[t].has_compact_currency and op.params.get("allow_compact_currency") is False
            ]
            high_miss_hits = [
                col_map[t].name
                for t in targets_lower
                if t in col_map
                and (
                    col_map[t].missing_pct > 45.0
                    if col_map[t].dtype == "number"
                    else col_map[t].missing_pct > 30.0
                )
            ]
            protected_archetype_hits = [
                col_map[t].name
                for t in targets_lower
                if t in col_map
                and (
                    col_map[t].dtype == "date"
                    or col_map[t].semantic_hint in {"identifier", "phone", "email", "url", "address", "date", "year_range"}
                    or (
                        op.operation == "impute_missing"
                        and (
                            col_map[t].semantic_hint == "person_name"
                            or bool(FREE_TEXT_NAME_PATTERN.search(col_map[t].name))
                        )
                    )
                    or (
                        op.operation == "canonicalize_fuzzy_categories"
                        and (
                            col_map[t].semantic_hint == "composite_measurement"
                            or "composite_measurement" in col_map[t].pattern_signatures
                        )
                    )
                    or (
                        op.operation in {"impute_missing", "canonicalize_fuzzy_categories"}
                        and col_map[t].dtype == "text"
                        and col_map[t].semantic_hint != "composite_measurement"
                        and "composite_measurement" not in col_map[t].pattern_signatures
                        and col_map[t].cardinality_ratio > 0.65
                        and col_map[t].unique_count >= 15
                    )
                )
            ]

            effective_tier = op.safety_tier
            hold_reason: Optional[str] = None

            if op.operation in destructive_ops:
                effective_tier = "DESTRUCTIVE"
                hold_reason = f"Destructive operation '{op.operation}' held for manual review."
            elif op.operation in {"flag_outliers", "flag_near_duplicates", "flag_multivariate_anomalies", "validate_cross_column_rules"}:
                effective_tier = "FLAG_ONLY"
            elif hit_protected and op.operation in mutating_ops:
                effective_tier = "FLAG_ONLY"
                hold_reason = f"Protected identifier column(s) {', '.join(hit_protected)} cannot be auto-modified."
            elif op.operation in {"standardize_dates", "cast_numeric"} and year_range_hits:
                effective_tier = "FLAG_ONLY"
                hold_reason = f"Column(s) {', '.join(year_range_hits)} use release-year/range notation rather than calendar dates or accounting numbers."
            elif op.operation == "cast_numeric" and (mixed_curr_hits or compact_curr_blocked):
                effective_tier = "FLAG_ONLY"
                cols_h = mixed_curr_hits or compact_curr_blocked
                hold_reason = f"Column(s) {', '.join(cols_h)} contain mixed or disallowed currency notation; preserved for review."
            elif op.operation in {"impute_missing", "canonicalize_fuzzy_categories"} and protected_archetype_hits:
                effective_tier = "FLAG_ONLY"
                hold_reason = f"Protected archetype column(s) {', '.join(protected_archetype_hits)} (date, PII/contact, or high-cardinality free text) cannot be imputed or fuzzy-merged."
            elif op.operation == "impute_missing" and high_miss_hits and str(op.params.get("strategy", "median")).lower() != "constant":
                effective_tier = "FLAG_ONLY"
                hold_reason = f"Column(s) {', '.join(high_miss_hits)} exceed safe missingness limit; preserved null to avoid fabricating data."
            elif op.safety_tier == "FLAG_ONLY" and op.operation not in {"flag_outliers", "flag_near_duplicates", "flag_multivariate_anomalies", "validate_cross_column_rules"}:
                hold_reason = f"Marked FLAG_ONLY by planner: {op.reason}"

            if hold_reason:
                col_label = ", ".join(op.target_columns) or "*"
                held_logs.append(
                    OperationLogEntry(
                        step_index=0,
                        detected_issue=op.reason or f"Safety check on {op.operation}",
                        affected_column=col_label,
                        operation=op.operation,
                        affected_count=0,
                        before_samples=[],
                        after_samples=["held for review"],
                        reason=op.reason,
                        validation_result=f"[{effective_tier}] Held by backend safety validator: {hold_reason}",
                        status="flagged",
                        timestamp=_now_iso(),
                    )
                )
                held_flags.append(
                    FlaggedIssue(
                        id=uuid.uuid4().hex[:10],
                        row_index=None,
                        column=col_label,
                        issue_type=f"safety_{effective_tier.lower()}",
                        original_value=None,
                        message=hold_reason,
                        severity="info",
                        category="protected_skip",
                        plain_english=(
                            f"Skipped '{op.operation}' on {col_label} to protect your original data: {hold_reason}"
                        ),
                    )
                )
            else:
                executable.append(op)
                op_tiers.append(effective_tier)

        return executable, held_logs, held_flags, op_tiers

    def _ensure_plan_completeness(
        self,
        executable_ops: List[PlannedOperation],
        held_logs: List[OperationLogEntry],
        op_tiers: List[str],
        profile: DatasetProfile,
        protected: Set[str],
    ) -> Tuple[List[PlannedOperation], List[str]]:
        """Ensure critical safe, entity, fuzzy & verification operations omitted by AI are covered consistently."""
        ops = list(executable_ops)
        tiers = list(op_tiers)

        held_pairs = {
            (l.operation, c.strip().lower())
            for l in held_logs
            for c in l.affected_column.split(",")
        }

        def _covered_cols(op_name: str) -> Set[str]:
            covered: Set[str] = set()
            for o in ops:
                if o.operation == op_name:
                    for tc in o.target_columns:
                        covered.add(tc.lower())
            for op_n, col_l in held_pairs:
                if op_n == op_name:
                    covered.add(col_l)
            return covered

        # 0. Structural empty row removal
        has_empty_row_drop = any(o.operation == "drop_empty_rows" for o in ops) or any(
            l.operation == "drop_empty_rows" for l in held_logs
        )
        if profile.quality.empty_rows > 0 and not has_empty_row_drop:
            ops.append(
                PlannedOperation(
                    operation="drop_empty_rows",
                    target_columns=[],
                    safety_tier="SAFE_AUTOMATIC",
                    reason=f"Detected {profile.quality.empty_rows} completely empty row(s); safe structural cleanup ensured.",
                    risk_level="safe",
                )
            )
            tiers.append("SAFE_AUTOMATIC")

        # 0b. Missing-token, sentinel & domain placeholder coverage
        has_global_missing_tok = any(
            o.operation == "standardize_missing_tokens"
            and not o.target_columns
            and not (o.params or {}).get("extra_tokens")
            for o in ops
        )
        if not has_global_missing_tok:
            std_missing_covered = _covered_cols("standardize_missing_tokens")
            missing_tok_cols = [
                c.name
                for c in profile.columns
                if (c.string_missing_tokens > 0 or bool(c.sentinel_placeholders))
                and c.name.lower() not in std_missing_covered
            ]
            if missing_tok_cols:
                ops.append(
                    PlannedOperation(
                        operation="standardize_missing_tokens",
                        target_columns=missing_tok_cols,
                        safety_tier="SAFE_AUTOMATIC",
                        reason=f"Detected string missing tokens or sentinel placeholders in {', '.join(missing_tok_cols)}.",
                        risk_level="safe",
                    )
                )
                tiers.append("SAFE_AUTOMATIC")

        for c in profile.columns:
            if c.domain_placeholder_candidates and not c.is_protected_id and c.name not in protected:
                raw_tokens = [tok.split(" (")[0] for tok in c.domain_placeholder_candidates if tok.split(" (")[0]]
                if not raw_tokens:
                    continue
                already_covered = any(
                    o.operation == "standardize_missing_tokens"
                    and (not o.target_columns or any(tc.lower() == c.name.lower() for tc in o.target_columns))
                    and {str(t).strip().lower() for t in (o.params or {}).get("extra_tokens", [])}
                    >= {rt.strip().lower() for rt in raw_tokens}
                    for o in ops
                ) or any(
                    l.operation == "standardize_missing_tokens"
                    and any(col_s.strip().lower() == c.name.lower() for col_s in l.affected_column.split(","))
                    for l in held_logs
                )
                if not already_covered:
                    ops.append(
                        PlannedOperation(
                            operation="standardize_missing_tokens",
                            target_columns=[c.name],
                            params={"extra_tokens": raw_tokens},
                            safety_tier="CONTEXT_DEPENDENT",
                            reason=f"Detected domain placeholder(s) {raw_tokens} in '{c.name}'; safe placeholder normalization ensured.",
                            risk_level="moderate",
                        )
                    )
                    tiers.append("CONTEXT_DEPENDENT")

        # 0c. Whitespace & newline normalization
        has_global_ws = any(o.operation == "trim_whitespace" and not o.target_columns for o in ops)
        if not has_global_ws:
            ws_covered = _covered_cols("trim_whitespace")
            missing_ws_cols = [
                c.name
                for c in profile.columns
                if (c.has_internal_newlines or any("whitespace" in h.lower() for h in c.anomaly_hints))
                and c.name.lower() not in ws_covered
            ]
            if missing_ws_cols:
                ops.append(
                    PlannedOperation(
                        operation="trim_whitespace",
                        target_columns=missing_ws_cols,
                        params={"normalize_newlines": True, "collapse_internal": True},
                        safety_tier="SAFE_AUTOMATIC",
                        reason=f"Normalize whitespace and internal newlines in {', '.join(missing_ws_cols)}.",
                        risk_level="safe",
                    )
                )
                tiers.append("SAFE_AUTOMATIC")

        # 1. Exact duplicate removal
        has_dedup = any(o.operation in {"remove_exact_duplicates", "deduplicate_by_id"} for o in ops) or any(
            l.operation in {"remove_exact_duplicates", "deduplicate_by_id"} for l in held_logs
        )
        if profile.quality.duplicate_rows > 0 and not has_dedup:
            ops.append(
                PlannedOperation(
                    operation="remove_exact_duplicates",
                    target_columns=[],
                    safety_tier="SAFE_AUTOMATIC",
                    reason=f"Detected {profile.quality.duplicate_rows} exact duplicate row(s); safe exact deduplication ensured.",
                    risk_level="safe",
                )
            )
            tiers.append("SAFE_AUTOMATIC")

        # 2. Numeric casting
        cast_covered = _covered_cols("cast_numeric")
        missing_cast_cols = [
            c.name
            for c in profile.columns
            if c.dtype == "number"
            and not c.is_protected_id
            and c.name not in protected
            and not c.has_mixed_currencies
            and not c.has_year_range_pattern
            and (
                c.has_compact_currency
                or bool(c.sentinel_placeholders)
                or any("stored as text" in h or "currency" in h for h in c.anomaly_hints)
            )
            and c.name.lower() not in cast_covered
        ]
        if missing_cast_cols:
            ops.append(
                PlannedOperation(
                    operation="cast_numeric",
                    target_columns=missing_cast_cols,
                    params={"allow_compact_currency": True},
                    safety_tier="SAFE_AUTOMATIC",
                    reason=f"Convert numeric/compact-currency text in {', '.join(missing_cast_cols)} to numeric dtype.",
                    risk_level="safe",
                )
            )
            tiers.append("SAFE_AUTOMATIC")

        # 2b. Date, boolean, entity & fuzzy-category standardization
        date_covered = _covered_cols("standardize_dates")
        missing_date_cols = [
            c.name
            for c in profile.columns
            if c.dtype == "date"
            and not c.has_year_range_pattern
            and not c.is_protected_id
            and c.name not in protected
            and any("mixed formats" in h for h in c.anomaly_hints)
            and c.name.lower() not in date_covered
        ]
        if missing_date_cols:
            ops.append(
                PlannedOperation(
                    operation="standardize_dates",
                    target_columns=missing_date_cols,
                    params={"output_format": "YYYY-MM-DD"},
                    safety_tier="SAFE_AUTOMATIC",
                    reason=f"Standardize mixed date representations in {', '.join(missing_date_cols)} to ISO YYYY-MM-DD.",
                    risk_level="safe",
                )
            )
            tiers.append("SAFE_AUTOMATIC")

        bool_covered = _covered_cols("standardize_booleans")
        missing_bool_cols = [
            c.name
            for c in profile.columns
            if c.dtype == "boolean"
            and not c.is_protected_id
            and c.name not in protected
            and any("Inconsistent boolean" in h for h in c.anomaly_hints)
            and c.name.lower() not in bool_covered
        ]
        if missing_bool_cols:
            ops.append(
                PlannedOperation(
                    operation="standardize_booleans",
                    target_columns=missing_bool_cols,
                    safety_tier="SAFE_AUTOMATIC",
                    reason=f"Normalize inconsistent boolean tokens in {', '.join(missing_bool_cols)} to True/False.",
                    risk_level="safe",
                )
            )
            tiers.append("SAFE_AUTOMATIC")

        entity_covered = _covered_cols("standardize_entities")
        missing_entity_cols = [
            c.name
            for c in profile.columns
            if not c.is_protected_id
            and c.name not in protected
            and (
                c.semantic_hint in {"phone", "country", "email"}
                or "phone" in c.pattern_signatures
                or "country_code" in c.pattern_signatures
                or "email" in c.pattern_signatures
            )
            and c.name.lower() not in entity_covered
        ]
        if missing_entity_cols:
            ops.append(
                PlannedOperation(
                    operation="standardize_entities",
                    target_columns=missing_entity_cols,
                    safety_tier="SAFE_AUTOMATIC",
                    reason=f"Validate/standardize country, phone, and email entities in {', '.join(missing_entity_cols)}.",
                    risk_level="safe",
                )
            )
            tiers.append("SAFE_AUTOMATIC")

        fuzzy_covered = _covered_cols("canonicalize_fuzzy_categories")
        missing_fuzzy_cols = [
            c.name
            for c in profile.columns
            if not c.is_protected_id
            and c.name not in protected
            and not c.has_mixed_currencies
            and not c.has_compact_currency
            and c.semantic_hint not in {"identifier", "phone", "email", "country", "year_range", "person_name", "url", "address", "date", "composite_measurement"}
            and c.dtype in {"category", "text"}
            and 2 <= c.unique_count <= 200
            and c.cardinality_ratio <= 0.65
            and c.name.lower() not in fuzzy_covered
        ]
        if missing_fuzzy_cols:
            ops.append(
                PlannedOperation(
                    operation="canonicalize_fuzzy_categories",
                    target_columns=missing_fuzzy_cols,
                    params={"threshold": 88.0},
                    safety_tier="SAFE_AUTOMATIC",
                    reason=f"Cluster high-similarity fuzzy variants in {', '.join(missing_fuzzy_cols)}.",
                    risk_level="safe",
                )
            )
            tiers.append("SAFE_AUTOMATIC")

        case_covered = _covered_cols("normalize_case")
        missing_name_case_cols = [
            c.name
            for c in profile.columns
            if not c.is_protected_id
            and c.name not in protected
            and c.dtype in {"text", "category"}
            and any("uniform lowercase/uppercase" in h for h in c.anomaly_hints)
            and c.name.lower() not in case_covered
        ]
        if missing_name_case_cols:
            ops.append(
                PlannedOperation(
                    operation="normalize_case",
                    target_columns=missing_name_case_cols,
                    params={"style": "title", "only_uniform_case": True},
                    safety_tier="CONTEXT_DEPENDENT",
                    reason=f"Normalize uniformly lowercase or uppercase person names in {', '.join(missing_name_case_cols)} to Title Case.",
                    risk_level="safe",
                )
            )
            tiers.append("CONTEXT_DEPENDENT")

        # 3. Adaptive imputation (numeric 0.5%..35%, and structured categorical/composite <=25%; never IDs, dates, or PII)
        imp_covered = _covered_cols("impute_missing")
        cat_group_candidates = [
            c.name
            for c in profile.columns
            if c.dtype == "category"
            and not c.is_protected_id
            and c.name not in protected
            and not c.has_mixed_currencies
            and not c.has_compact_currency
            and c.semantic_hint not in {"identifier", "phone", "email", "url", "address", "date", "year_range"}
            and 2 <= c.unique_count <= 30
            and c.missing_pct < 20.0
        ]
        for c in profile.columns:
            if c.name.lower() in imp_covered or c.name in protected:
                continue
            if (
                c.dtype == "number"
                and not c.is_protected_id
                and c.semantic_hint not in {"identifier", "phone", "email", "url", "address", "date"}
                and 0.5 <= c.missing_pct <= 35.0
                and c.non_null_count >= 25
            ):
                strat = "median" if (c.skewness is not None and abs(c.skewness) > 1.0) else "mean"
                ops.append(
                    PlannedOperation(
                        operation="impute_missing",
                        target_columns=[c.name],
                        params={"strategy": strat},
                        safety_tier="STATISTICAL_CORRECTION",
                        reason=f"'{c.name}' ({c.distribution_shape or 'numeric'}) has {c.missing_pct}% missingness; {strat} imputation ensured.",
                        risk_level="moderate",
                    )
                )
                tiers.append("STATISTICAL_CORRECTION")
            elif is_structured_categorical_imputable(c):
                other_groups = [g for g in cat_group_candidates if g != c.name]
                is_composite = (
                    c.semantic_hint == "composite_measurement"
                    or "composite_measurement" in c.pattern_signatures
                )
                if other_groups and c.non_null_count >= 25 and not is_composite:
                    ops.append(
                        PlannedOperation(
                            operation="impute_missing",
                            target_columns=[c.name],
                            params={
                                "strategy": "group",
                                "group_by": other_groups[0],
                                "agg": "mode",
                                "fallback_to_global": True,
                            },
                            safety_tier="STATISTICAL_CORRECTION",
                            reason=f"Structured categorical column '{c.name}' ({c.missing_pct}% missing) group-mode imputed by '{other_groups[0]}'.",
                            risk_level="moderate",
                        )
                    )
                else:
                    ops.append(
                        PlannedOperation(
                            operation="impute_missing",
                            target_columns=[c.name],
                            params={"strategy": "mode"},
                            safety_tier="STATISTICAL_CORRECTION",
                            reason=f"Structured {'composite measurement' if is_composite else 'categorical'} column '{c.name}' ({c.missing_pct}% missing) safely imputed via mode.",
                            risk_level="moderate",
                        )
                    )
                tiers.append("STATISTICAL_CORRECTION")

        # 4. Outlier, IsolationForest multivariate anomalies & cross-column invariants
        eligible_outlier_cols = [
            c.name
            for c in profile.columns
            if c.dtype == "number" and not c.is_protected_id and c.name not in protected and c.non_null_count >= 8
        ]
        if eligible_outlier_cols:
            flag_covered = _covered_cols("flag_outliers")
            uncovered_flag_cols = [c for c in eligible_outlier_cols if c.lower() not in flag_covered]
            if uncovered_flag_cols:
                ops.append(
                    PlannedOperation(
                        operation="flag_outliers",
                        target_columns=uncovered_flag_cols,
                        safety_tier="FLAG_ONLY",
                        reason="Inspect observed numeric values for statistical IQR outliers without deleting rows.",
                        risk_level="review_only",
                    )
                )
                tiers.append("FLAG_ONLY")

        has_mv = any(o.operation == "flag_multivariate_anomalies" for o in ops) or any(
            l.operation == "flag_multivariate_anomalies" for l in held_logs
        )
        if not has_mv and len(eligible_outlier_cols) >= 3 and profile.row_count >= 50:
            ops.append(
                PlannedOperation(
                    operation="flag_multivariate_anomalies",
                    target_columns=eligible_outlier_cols,
                    safety_tier="FLAG_ONLY",
                    reason="Detect row-level multivariate outliers across numeric columns via IsolationForest (FLAG_ONLY).",
                    risk_level="review_only",
                )
            )
            tiers.append("FLAG_ONLY")

        has_cross_rules = any(o.operation == "validate_cross_column_rules" for o in ops) or any(
            l.operation == "validate_cross_column_rules" for l in held_logs
        )
        if not has_cross_rules:
            ops.append(
                PlannedOperation(
                    operation="validate_cross_column_rules",
                    target_columns=[],
                    safety_tier="FLAG_ONLY",
                    reason="Validate chronological date ordering, min/max bounds, and domain invariants.",
                    risk_level="review_only",
                )
            )
            tiers.append("FLAG_ONLY")

        return ops, tiers

    @staticmethod
    def _order_pipeline_operations(
        executable_ops: List[PlannedOperation],
        op_tiers: List[str],
    ) -> Tuple[List[PlannedOperation], List[str]]:
        """Order cleaning steps safely: structural -> normalize -> dedup -> cast/entities/fuzzy -> impute -> flag."""
        phase_map = {
            "drop_empty_rows": 0,
            "drop_empty_columns": 0,
            "drop_unnamed_index_columns": 0,
            "standardize_missing_tokens": 1,
            "trim_whitespace": 1,
            "remove_exact_duplicates": 2,
            "deduplicate_by_id": 2,
            "cast_numeric": 3,
            "extract_year_range": 3,
            "standardize_dates": 3,
            "standardize_booleans": 3,
            "standardize_entities": 3,
            "standardize_categories": 3,
            "canonicalize_fuzzy_categories": 3,
            "normalize_case": 3,
            "impute_missing": 4,
            "flag_outliers": 5,
            "flag_near_duplicates": 5,
            "validate_cross_column_rules": 5,
            "flag_multivariate_anomalies": 5,
            "cap_outliers": 5,
        }
        # Stable secondary ordering within phase 3 & phase 5
        sub_order = {
            "standardize_categories": 1,
            "canonicalize_fuzzy_categories": 1,
            "normalize_case": 2,
            "flag_outliers": 0,
            "flag_near_duplicates": 1,
            "validate_cross_column_rules": 2,
            "flag_multivariate_anomalies": 3,
            "cap_outliers": 4,
        }
        paired = list(enumerate(zip(executable_ops, op_tiers)))
        paired.sort(key=lambda item: (phase_map.get(item[1][0].operation, 3), sub_order.get(item[1][0].operation, 0), item[0]))
        return [p[1][0] for p in paired], [p[1][1] for p in paired]

    def _load_working_and_original(
        self, session_id: str, sheet_name: Optional[str] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        _, _, _, art_dir = self._resolve_sheet_context(session_id, sheet_name)
        return _load_dataframe(art_dir, "working"), _load_dataframe(art_dir, "original")

    @staticmethod
    def _build_grid_meta_cache_key(
        working_path: Path,
        ipath: Path,
        flags: List[Dict[str, Any]],
    ) -> List[Any]:
        w_st = working_path.stat()
        i_mtime = ipath.stat().st_mtime_ns if ipath.exists() else 0
        flags_sig = hashlib.md5(
            json.dumps(
                [(f.get("id"), f.get("row_index"), f.get("column")) for f in flags],
                default=str,
            ).encode("utf-8")
        ).hexdigest()
        # Invalidate older caches that compared by current column name and display text.
        return [2, int(w_st.st_mtime_ns), int(w_st.st_size), int(i_mtime), flags_sig]

    @staticmethod
    def _grid_values_differ(before: Any, after: Any) -> bool:
        # JSON numbers can compare equal across integer/float storage, but true is not 1.
        return before != after or isinstance(before, bool) != isinstance(after, bool)

    @staticmethod
    def _renamed_columns(operation_logs: List[Dict[str, Any]], columns: Set[str]) -> Dict[str, str]:
        """Resolve active rename chains back to the original upload."""
        renamed: Dict[str, str] = {}
        for entry in operation_logs:
            if (entry["operation"] == "rename_column" and entry["status"] in {"applied", "user_edit"}
                    and entry.get("before_samples") and entry.get("after_samples")):
                old, new = entry["before_samples"][0], entry["after_samples"][0]
                renamed[new] = renamed.pop(old, old)
        return {col: src for col, src in renamed.items() if col in columns and col != src}

    @staticmethod
    def _grid_original_frame(original: pd.DataFrame, renamed: Dict[str, str]) -> pd.DataFrame:
        if not renamed:
            return original
        aliases = {src: col for col, src in renamed.items()}
        # A rename can reuse the name of a column dropped during cleaning.
        original = original.drop(columns=renamed.keys() - aliases.keys(), errors="ignore")
        return original.rename(columns=aliases)

    @classmethod
    def _modified_mask(
        cls, current: pd.Series, original: Optional[pd.Series], new_rows: pd.Series,
        estimated: Optional[pd.Series],
    ) -> pd.Series:
        if original is None:
            changed = pd.Series(True, index=current.index)
        else:
            changed = new_rows | (current.isna() != original.isna())
            observed = current.notna() & original.notna() & ~new_rows
            if observed.any():
                changed.loc[observed] = [
                    cls._grid_values_differ(to_json_safe(a), to_json_safe(b))
                    for a, b in zip(current[observed].tolist(), original[observed].tolist())
                ]
        # The Modified and Estimated filters describe distinct cells, possibly on the same row.
        return changed if estimated is None else changed & ~estimated

    @staticmethod
    def _duck_changed_expr(
        col_name: str,
        source_columns: Dict[str, str],
        w_types: Dict[str, str],
        o_types: Dict[str, str],
    ) -> str:
        modified = f"NOT COALESCE(list_contains(ia.cols, {_sql_lit(col_name)}), FALSE)"
        if col_name not in source_columns:
            return modified
        source = source_columns[col_name]
        wc, oc = f"w.{_sql_ident(col_name)}", f"o.{_sql_ident(source)}"
        wt, ot = w_types[col_name], o_types[source]
        w_is_num = any(wt.startswith(nt) for nt in _NUMERIC_DUCK_TYPES)
        o_is_num = any(ot.startswith(nt) for nt in _NUMERIC_DUCK_TYPES)
        if wt == ot or (w_is_num and o_is_num):
            different = f"{wc} IS DISTINCT FROM {oc}"
        else:
            # A conversion such as "1200" to 1200 is visible even when the text matches.
            different = f"{wc} IS NOT NULL OR {oc} IS NOT NULL"
        return f"({modified} AND (o.__dj_o_lbl__ IS NULL OR {different}))"

    @classmethod
    def _duck_grid_filters(
        cls, columns: List[str], sources: Dict[str, str], w_types: Dict[str, str], o_types: Dict[str, str],
        column: Optional[str] = None,
    ) -> Dict[str, str]:
        targets = [column] if column else columns
        return {
            "all": "TRUE",
            "missing": "(" + (" OR ".join(f"w.{_sql_ident(c)} IS NULL" for c in targets) or "FALSE") + ")",
            "flagged": f"list_contains(fa.cols, {_sql_lit(column)})" if column else "fa.cols IS NOT NULL",
            "imputed": f"list_contains(ia.cols, {_sql_lit(column)})" if column else "ia.cols IS NOT NULL",
            "changed": "(" + (" OR ".join(
                cls._duck_changed_expr(c, sources, w_types, o_types) for c in targets
            ) or "FALSE") + ")",
        }

    @staticmethod
    def _register_aux_tables_duckdb(
        con: Any,
        work_cols_set: Set[str],
        imputed_cells_map: Dict[str, Dict[str, str]],
        flags: List[Dict[str, Any]],
    ) -> None:
        imp_rows = [
            (str(lbl_k), str(c))
            for c, row_map in imputed_cells_map.items()
            if str(c) in work_cols_set
            for lbl_k in row_map.keys()
        ]
        if imp_rows:
            imp_df = pd.DataFrame(imp_rows, columns=["__dj_lbl__", "__col__"])
            con.register("_raw_imp_tbl", imp_df)
            con.execute(
                "CREATE TEMP TABLE imp_agg AS SELECT __dj_lbl__, LIST(__col__) AS cols FROM _raw_imp_tbl GROUP BY __dj_lbl__"
            )
        else:
            con.execute("CREATE TEMP TABLE imp_agg(__dj_lbl__ VARCHAR, cols VARCHAR[])")

        flag_rows = [
            (int(fl["row_index"]), str(fl["column"]))
            for fl in flags
            if fl.get("row_index") is not None and str(fl.get("column")) in work_cols_set
        ]
        if flag_rows:
            flag_df = pd.DataFrame(flag_rows, columns=["__dj_pos__", "__col__"])
            con.register("_raw_flag_tbl", flag_df)
            con.execute(
                "CREATE TEMP TABLE flag_agg AS SELECT __dj_pos__::BIGINT AS __dj_pos__, LIST(__col__) AS cols FROM _raw_flag_tbl GROUP BY __dj_pos__"
            )
        else:
            con.execute("CREATE TEMP TABLE flag_agg(__dj_pos__ BIGINT, cols VARCHAR[])")

    def _build_and_save_grid_meta(
        self,
        art_dir: Path,
        operation_logs: List[Dict[str, Any]],
        working_path: Optional[Path] = None,
        orig_path: Optional[Path] = None,
        imputed_cells_map: Optional[Dict[str, Dict[str, str]]] = None,
        flags: Optional[List[Dict[str, Any]]] = None,
        working_df: Optional[pd.DataFrame] = None,
        orig_df: Optional[pd.DataFrame] = None,
        after_profile: Optional[DatasetProfile] = None,
    ) -> Dict[str, Any]:
        """Compute & persist disk-backed grid_meta.json (multi-worker safe replacement for memory cache)."""
        wpath = working_path or _resolve_df_file(art_dir, "working")
        opath = orig_path or _resolve_df_file(art_dir, "original")
        if wpath is None or opath is None:
            raise FileNotFoundError(f"Dataset files not found in {art_dir}")
        ipath = art_dir / "imputed_cells.json"
        if imputed_cells_map is None:
            imputed_cells_map = json.loads(ipath.read_text(encoding="utf-8")) if ipath.exists() else {}
        if flags is None:
            flags = []

        cache_key = self._build_grid_meta_cache_key(wpath, ipath, flags)

        if working_df is None and (after_profile is None or not (HAS_DUCKDB and HAS_PARQUET and wpath.suffix == ".parquet" and opath.suffix == ".parquet")):
            working_df = _load_dataframe(art_dir, "working")
        if after_profile is None:
            assert working_df is not None
            imputed_sets = self._imputed_sets(imputed_cells_map)
            imputed_total = sum(len(rows) for rows in imputed_cells_map.values())
            after_profile = profile_dataframe(
                working_df, max_sample_rows=0, imputed_cells=imputed_total, imputed_map=imputed_sets
            )

        columns_dicts = [cp.model_dump() for cp in after_profile.columns]
        work_cols = [cp["name"] for cp in columns_dicts]
        work_cols_set = set(work_cols)

        renamed = self._renamed_columns(operation_logs, work_cols_set)

        mode_counts: Dict[str, Dict[str, int]] = {
            "missing": {},
            "flagged": {},
            "imputed": {},
            "changed": {},
        }

        if HAS_DUCKDB and HAS_PARQUET and wpath.suffix == ".parquet" and opath.suffix == ".parquet":
            w_idx_col = _get_parquet_index_col(wpath)
            o_idx_col = _get_parquet_index_col(opath)
            w_lit = _sql_lit(wpath.as_posix())
            o_lit = _sql_lit(opath.as_posix())
            w_lbl_expr = f"w.{_sql_ident(w_idx_col)}" if w_idx_col else "(ROW_NUMBER() OVER () - 1)"
            o_lbl_expr = f"o.{_sql_ident(o_idx_col)}" if o_idx_col else "(ROW_NUMBER() OVER () - 1)"

            con = duckdb.connect(":memory:")
            try:
                w_desc = con.execute(f"DESCRIBE SELECT * FROM read_parquet({w_lit})").fetchall()
                o_desc = con.execute(f"DESCRIBE SELECT * FROM read_parquet({o_lit})").fetchall()
                w_types = {str(r[0]): str(r[1]).upper() for r in w_desc}
                o_types = {str(r[0]): str(r[1]).upper() for r in o_desc}
                sources = {c: renamed.get(c, c) for c in work_cols}
                source_columns = {c: src for c, src in sources.items() if src in o_types and src != o_idx_col}

                self._register_aux_tables_duckdb(con, work_cols_set, imputed_cells_map, flags)
                con.execute(
                    f"""
                    CREATE TEMP VIEW w_src AS
                    SELECT (ROW_NUMBER() OVER () - 1)::BIGINT AS __dj_pos__,
                           CAST({w_lbl_expr} AS VARCHAR) AS __dj_lbl__,
                           w.*
                    FROM read_parquet({w_lit}) w
                    """
                )
                con.execute(
                    f"""
                    CREATE TEMP VIEW o_src AS
                    SELECT CAST({o_lbl_expr} AS VARCHAR) AS __dj_o_lbl__,
                           o.*
                    FROM read_parquet({o_lit}) o
                    QUALIFY ROW_NUMBER() OVER (PARTITION BY CAST({o_lbl_expr} AS VARCHAR)) = 1
                    """
                )

                join_clause = "FROM w_src w LEFT JOIN o_src o ON w.__dj_lbl__ = o.__dj_o_lbl__ LEFT JOIN imp_agg ia ON w.__dj_lbl__ = ia.__dj_lbl__ LEFT JOIN flag_agg fa ON w.__dj_pos__ = fa.__dj_pos__"

                filters = self._duck_grid_filters(work_cols, source_columns, w_types, o_types)
                totals = ", ".join(f"COUNT(*) FILTER (WHERE {expr})" for expr in filters.values())
                tot_row = con.execute(f"SELECT {totals} {join_clause}").fetchone()
                filter_counts = dict(zip(filters, tot_row))

                # Compute per-column mode counts in clean chunked aggregate passes
                for start_c in range(0, len(work_cols), 30):
                    chunk = work_cols[start_c : start_c + 30]
                    exprs: List[str] = []
                    for c in chunk:
                        qc = _sql_ident(c)
                        c_lit = _sql_lit(c)
                        chg_e = self._duck_changed_expr(c, source_columns, w_types, o_types)
                        exprs.extend(
                            [
                                f"COUNT(*) FILTER (WHERE w.{qc} IS NULL)::BIGINT",
                                f"COUNT(*) FILTER (WHERE list_contains(COALESCE(fa.cols, []), {c_lit}))::BIGINT",
                                f"COUNT(*) FILTER (WHERE list_contains(COALESCE(ia.cols, []), {c_lit}))::BIGINT",
                                f"COUNT(*) FILTER (WHERE {chg_e})::BIGINT",
                            ]
                        )
                    counts_row = con.execute(f"SELECT {', '.join(exprs)} {join_clause}").fetchone()
                    for idx_c, c in enumerate(chunk):
                        base_i = idx_c * 4
                        m_cnt, f_cnt, i_cnt, c_cnt = (
                            int(counts_row[base_i]),
                            int(counts_row[base_i + 1]),
                            int(counts_row[base_i + 2]),
                            int(counts_row[base_i + 3]),
                        )
                        if m_cnt > 0:
                            mode_counts["missing"][c] = m_cnt
                        if f_cnt > 0:
                            mode_counts["flagged"][c] = f_cnt
                        if i_cnt > 0:
                            mode_counts["imputed"][c] = i_cnt
                        if c_cnt > 0:
                            mode_counts["changed"][c] = c_cnt

                meta = {
                    "key": cache_key,
                    "columns": columns_dicts,
                    "filter_counts": filter_counts,
                    "mode_counts": mode_counts,
                    "w_idx_col": w_idx_col,
                    "o_idx_col": o_idx_col,
                    "w_types": w_types,
                    "o_types": o_types,
                    "source_columns": source_columns,
                    "renamed_columns": renamed,
                }
                (art_dir / "grid_meta.json").write_text(json.dumps(meta), encoding="utf-8")
                return meta
            finally:
                con.close()

        # Pickle fallback path (environment without pyarrow/duckdb)
        assert working_df is not None
        if orig_df is None:
            orig_df = _load_dataframe(art_dir, "original")
        orig_df = self._grid_original_frame(orig_df, renamed)
        flagged_rows_by_col: Dict[str, Set[int]] = {}
        for fl in flags:
            if fl.get("row_index") is not None:
                flagged_rows_by_col.setdefault(str(fl["column"]), set()).add(int(fl["row_index"]))

        row_count = len(working_df)
        orig_aligned_source = (
            orig_df
            if orig_df.index.is_unique
            else orig_df.loc[~orig_df.index.duplicated(keep="first")]
        )
        orig_aligned = orig_aligned_source.reindex(working_df.index)
        new_row_mask = pd.Series(~working_df.index.isin(orig_aligned_source.index), index=working_df.index)
        lbl_str_series = pd.Series([str(lbl) for lbl in working_df.index], index=working_df.index)
        mode_totals = {
            "missing": pd.Series(False, index=working_df.index),
            "flagged": pd.Series(False, index=working_df.index),
            "imputed": pd.Series(False, index=working_df.index),
            "changed": pd.Series(False, index=working_df.index),
        }
        for c in working_df.columns:
            c_str = str(c)
            ws = working_df[c]
            m_mask = ws.isna()
            m_cnt = int(m_mask.sum())
            if m_cnt > 0:
                mode_counts["missing"][c_str] = m_cnt
                mode_totals["missing"] |= m_mask
            f_rows = flagged_rows_by_col.get(c_str)
            if f_rows:
                f_mask = pd.Series([i in f_rows for i in range(row_count)], index=working_df.index)
                f_cnt = int(f_mask.sum())
                if f_cnt > 0:
                    mode_counts["flagged"][c_str] = f_cnt
                    mode_totals["flagged"] |= f_mask
            imp_rows = imputed_cells_map.get(c_str)
            i_mask = lbl_str_series.isin(imp_rows) if imp_rows else None
            if i_mask is not None:
                i_cnt = int(i_mask.sum())
                if i_cnt > 0:
                    mode_counts["imputed"][c_str] = i_cnt
                    mode_totals["imputed"] |= i_mask
            c_mask = self._modified_mask(ws, orig_aligned.get(c), new_row_mask, i_mask)
            c_cnt = int(c_mask.sum())
            if c_cnt > 0:
                mode_counts["changed"][c_str] = c_cnt
                mode_totals["changed"] |= c_mask

        filter_counts = {
            "all": int(row_count),
            "changed": int(mode_totals["changed"].sum()),
            "imputed": int(mode_totals["imputed"].sum()),
            "missing": int(mode_totals["missing"].sum()),
            "flagged": int(mode_totals["flagged"].sum()),
        }
        meta = {
            "key": cache_key,
            "columns": columns_dicts,
            "renamed_columns": renamed,
            "filter_counts": filter_counts,
            "mode_counts": mode_counts,
        }
        (art_dir / "grid_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return meta

    def query_grid(
        self,
        session_id: str,
        page: int = 1,
        page_size: int = 100,
        search: str = "",
        sort_by: Optional[str] = None,
        sort_dir: str = "asc",
        filter_mode: str = "all",
        filter_col: Optional[str] = None,
        sheet_name: Optional[str] = None,
    ) -> GridQueryResponse:
        _, _, db_key, art_dir = self._resolve_sheet_context(session_id, sheet_name)
        wpath = _resolve_df_file(art_dir, "working")
        opath = _resolve_df_file(art_dir, "original")
        if wpath is None or opath is None:
            raise FileNotFoundError(f"Dataset files for session '{session_id}' not found.")

        ipath = art_dir / "imputed_cells.json"
        imputed_cells_map = json.loads(ipath.read_text(encoding="utf-8")) if ipath.exists() else {}
        flags = self.db.get_flagged_issues(session_id, sheet_name=db_key)
        flagged_map: Dict[Tuple[int, str], bool] = {}
        for fl in flags:
            if fl.get("row_index") is not None:
                flagged_map[(int(fl["row_index"]), str(fl["column"]))] = True

        norm_mode = filter_mode.strip().lower()
        if norm_mode == "modified":
            norm_mode = "changed"
        elif norm_mode == "estimated":
            norm_mode = "imputed"
        if norm_mode not in {"all", "missing", "flagged", "changed", "imputed"}:
            norm_mode = "all"

        cache_key = self._build_grid_meta_cache_key(wpath, ipath, flags)
        meta_path = art_dir / "grid_meta.json"
        meta: Optional[Dict[str, Any]] = None
        if meta_path.exists():
            try:
                loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if loaded_meta.get("key") == cache_key:
                    meta = loaded_meta
            except Exception:
                meta = None
        if meta is None:
            meta = self._build_and_save_grid_meta(
                art_dir,
                operation_logs=self.db.get_operation_logs(session_id, sheet_name=db_key),
                working_path=wpath,
                orig_path=opath,
                imputed_cells_map=imputed_cells_map,
                flags=flags,
            )

        columns = [cp for cp in meta["columns"]]
        work_cols = [c["name"] for c in columns]
        work_cols_set = set(work_cols)
        filter_counts = dict(meta["filter_counts"])
        mode_counts = meta["mode_counts"]
        matched_columns = dict(mode_counts.get(norm_mode, {})) if norm_mode != "all" else {}
        total_rows_count = int(filter_counts.get("all", 0))
        page_size = max(10, min(500, page_size))

        # High-speed DuckDB SQL execution path directly on Apache Parquet files
        if HAS_DUCKDB and HAS_PARQUET and wpath.suffix == ".parquet" and opath.suffix == ".parquet":
            w_idx_col = meta.get("w_idx_col") or _get_parquet_index_col(wpath)
            o_idx_col = meta.get("o_idx_col") or _get_parquet_index_col(opath)
            w_types = dict(meta.get("w_types") or {})
            o_types = dict(meta.get("o_types") or {})
            source_columns = meta["source_columns"]
            common_cols = list(source_columns)

            w_lit = _sql_lit(wpath.as_posix())
            o_lit = _sql_lit(opath.as_posix())
            w_lbl_expr = f"w.{_sql_ident(w_idx_col)}" if w_idx_col else "(ROW_NUMBER() OVER () - 1)"
            o_lbl_expr = f"o.{_sql_ident(o_idx_col)}" if o_idx_col else "(ROW_NUMBER() OVER () - 1)"

            con = duckdb.connect(":memory:")
            try:
                self._register_aux_tables_duckdb(con, work_cols_set, imputed_cells_map, flags)
                con.execute(
                    f"""
                    CREATE TEMP VIEW w_src AS
                    SELECT (ROW_NUMBER() OVER () - 1)::BIGINT AS __dj_pos__,
                           CAST({w_lbl_expr} AS VARCHAR) AS __dj_lbl__,
                           w.*
                    FROM read_parquet({w_lit}) w
                    """
                )
                con.execute(
                    f"""
                    CREATE TEMP VIEW o_src AS
                    SELECT CAST({o_lbl_expr} AS VARCHAR) AS __dj_o_lbl__,
                           o.*
                    FROM read_parquet({o_lit}) o
                    QUALIFY ROW_NUMBER() OVER (PARTITION BY CAST({o_lbl_expr} AS VARCHAR)) = 1
                    """
                )
                join_clause = "FROM w_src w LEFT JOIN o_src o ON w.__dj_lbl__ = o.__dj_o_lbl__ LEFT JOIN imp_agg ia ON w.__dj_lbl__ = ia.__dj_lbl__ LEFT JOIN flag_agg fa ON w.__dj_pos__ = fa.__dj_pos__"

                where_parts: List[str] = []
                params: List[Any] = []

                q = search.strip().lower()
                if q and work_cols:
                    search_terms = [
                        f"CONTAINS(LOWER(COALESCE(CAST(w.{_sql_ident(c)} AS VARCHAR), '')), ?)"
                        for c in work_cols
                    ]
                    where_parts.append("(" + " OR ".join(search_terms) + ")")
                    params.extend([q] * len(work_cols))

                # Badges describe the current search across all columns. A column chip
                # further narrows the active mode without changing the other badges.
                filters = self._duck_grid_filters(work_cols, source_columns, w_types, o_types)
                if q:
                    search_sql = " AND ".join(where_parts) or "TRUE"
                    predicates = list(filters.values())
                    if norm_mode != "all":
                        predicates.extend(
                            self._duck_grid_filters(work_cols, source_columns, w_types, o_types, c)[norm_mode]
                            for c in work_cols
                        )
                    totals = ", ".join(f"COUNT(*) FILTER (WHERE {expr})" for expr in predicates)
                    counts = con.execute(f"SELECT {totals} {join_clause} WHERE {search_sql}", params).fetchone()
                    filter_counts = dict(zip(filters, counts))
                    matched_columns = {c: n for c, n in zip(work_cols, counts[len(filters):]) if n}

                filtered_total = filter_counts[norm_mode]
                if norm_mode != "all":
                    if filter_col and filter_col in work_cols_set:
                        filters = self._duck_grid_filters(work_cols, source_columns, w_types, o_types, filter_col)
                        filtered_total = matched_columns.get(filter_col, 0)
                    where_parts.append(filters[norm_mode])
                where_sql = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""

                total_pages = max(1, (filtered_total + page_size - 1) // page_size)
                page = max(1, min(page, total_pages))
                offset = (page - 1) * page_size

                if sort_by and sort_by in work_cols_set:
                    dir_kw = "DESC NULLS LAST" if sort_dir.lower() == "desc" else "ASC NULLS LAST"
                    order_sql = f"ORDER BY w.{_sql_ident(sort_by)} {dir_kw}, w.__dj_pos__ ASC"
                else:
                    order_sql = "ORDER BY w.__dj_pos__ ASC"

                w_select = [f"w.{_sql_ident(c)} AS {_sql_ident(f'__w_{i}')}" for i, c in enumerate(work_cols)]
                o_select = [f"o.{_sql_ident(source_columns[c])} AS {_sql_ident(f'__o_{i}')}" for i, c in enumerate(common_cols)]
                select_items = ["w.__dj_pos__", "w.__dj_lbl__", "(o.__dj_o_lbl__ IS NOT NULL) AS __has_orig__"] + w_select + o_select
                sql_page = (
                    f"SELECT {', '.join(select_items)} {join_clause} {where_sql} "
                    f"{order_sql} LIMIT {int(page_size)} OFFSET {int(offset)}"
                )
                fetched = con.execute(sql_page, params).fetchall()
            finally:
                con.close()

            n_w = len(work_cols)
            rows: List[GridRow] = []
            for row_tuple in fetched:
                pos = int(row_tuple[0])
                lbl_str = str(row_tuple[1])
                has_orig = bool(row_tuple[2])
                w_vals_slice = row_tuple[3 : 3 + n_w]
                o_vals_slice = row_tuple[3 + n_w :]
                o_val_by_col = {col_name: o_vals_slice[idx_c] for idx_c, col_name in enumerate(common_cols)}

                values: Dict[str, Any] = {}
                changed_cols: List[str] = []
                flagged_cols: List[str] = []
                orig_vals: Dict[str, Any] = {}
                imputed_cols: Dict[str, str] = {}

                for idx_c, col_str in enumerate(work_cols):
                    val = to_json_safe(w_vals_slice[idx_c])
                    values[col_str] = val
                    imp_method = imputed_cells_map.get(col_str, {}).get(lbl_str)
                    if imp_method:
                        imputed_cols[col_str] = imp_method
                    if flagged_map.get((pos, col_str)):
                        flagged_cols.append(col_str)
                    if has_orig and col_str in o_val_by_col:
                        ov = to_json_safe(o_val_by_col[col_str])
                        orig_vals[col_str] = ov
                    if col_str not in orig_vals or self._grid_values_differ(orig_vals[col_str], val):
                        changed_cols.append(col_str)

                rows.append(
                    GridRow(
                        row_index=pos,
                        values=values,
                        changed_columns=changed_cols,
                        imputed_columns=imputed_cols,
                        flagged_columns=flagged_cols,
                        original_values=orig_vals,
                    )
                )

            return GridQueryResponse(
                session_id=session_id,
                columns=columns,
                renamed_columns=meta["renamed_columns"],
                rows=rows,
                total_rows=total_rows_count,
                filtered_rows=filtered_total,
                page=page,
                page_size=page_size,
                total_pages=total_pages,
                filter_counts=filter_counts,
                matched_columns=matched_columns,
            )

        # Fallback Pandas path (when pyarrow/duckdb are not available or legacy .pkl session)
        working, original = _load_dataframe(art_dir, "working"), _load_dataframe(art_dir, "original")
        original = self._grid_original_frame(original, meta["renamed_columns"])
        has_sort = bool(sort_by and sort_by in working.columns)
        fast_unfiltered = not search.strip() and norm_mode == "all" and not has_sort

        if fast_unfiltered:
            filtered_total = int(len(working))
            total_pages = max(1, (filtered_total + page_size - 1) // page_size)
            page = max(1, min(page, total_pages))
            start = (page - 1) * page_size
            end = start + page_size
            slice_df = working.iloc[start:end]
            slice_positions = [start + i for i in range(len(slice_df))]
        else:
            pos_indices = list(range(len(working)))
            mask = pd.Series(True, index=working.index)
            if search.strip():
                q = search.strip().lower()
                search_mask = pd.Series(False, index=working.index)
                for col in working.columns:
                    search_mask |= (
                        working[col].astype(object).fillna("").astype(str).str.lower().str.contains(q, regex=False)
                    )
                mask &= search_mask

            orig_aligned_source = (
                original if original.index.is_unique else original.loc[~original.index.duplicated(keep="first")]
            )
            orig_aligned = orig_aligned_source.reindex(working.index)
            lbl_str_series = pd.Series([str(lbl) for lbl in working.index], index=working.index)

            if search.strip():
                filter_counts["all"] = int(mask.sum())
                matched_columns = {}
            modes = mode_counts if search.strip() else ([norm_mode] if norm_mode != "all" else [])
            new_rows = pd.Series(~working.index.isin(orig_aligned_source.index), index=working.index)
            active_mask = pd.Series(False, index=working.index)
            for mode in modes:
                any_col = pd.Series(False, index=working.index)
                for c in working.columns:
                    if mode == "missing":
                        cell_mask = working[c].isna()
                    elif mode == "flagged":
                        cell_mask = pd.Series(
                            [(i, str(c)) in flagged_map for i in pos_indices], index=working.index, dtype=bool
                        )
                    else:
                        estimated = lbl_str_series.isin(imputed_cells_map.get(str(c), {}))
                        cell_mask = estimated if mode == "imputed" else self._modified_mask(
                            working[c], orig_aligned.get(c), new_rows, estimated
                        )
                    any_col |= cell_mask
                    if mode == norm_mode:
                        if search.strip():
                            count = int((mask & cell_mask).sum())
                            if count:
                                matched_columns[str(c)] = count
                        if filter_col not in work_cols_set or c == filter_col:
                            active_mask |= cell_mask
                filter_counts[mode] = int((mask & any_col).sum())
            if norm_mode != "all":
                mask &= active_mask

            filtered_df = working.loc[mask].copy()
            filtered_df["__pos__"] = [pos for pos, keep in zip(pos_indices, mask.tolist()) if keep]
            if sort_by and sort_by in filtered_df.columns:
                ascending = sort_dir.lower() != "desc"
                try:
                    filtered_df = filtered_df.sort_values(by=sort_by, ascending=ascending, na_position="last")
                except TypeError:
                    filtered_df["__sort__"] = filtered_df[sort_by].astype(str)
                    filtered_df = filtered_df.sort_values(by="__sort__", ascending=ascending).drop(columns=["__sort__"])
            filtered_total = int(len(filtered_df))
            total_pages = max(1, (filtered_total + page_size - 1) // page_size)
            page = max(1, min(page, total_pages))
            start = (page - 1) * page_size
            end = start + page_size
            slice_df = filtered_df.iloc[start:end]
            slice_positions = [int(p) for p in slice_df["__pos__"].tolist()]

        common_cols = [c for c in working.columns if c in original.columns]
        common_set = set(common_cols)
        col_pairs = [(c, str(c)) for c in working.columns]
        slice_labels = list(slice_df.index)
        work_records = slice_df[list(working.columns)].to_dict(orient="records")
        orig_idx_set = set(original.index)
        orig_records: Dict[Any, Dict[Any, Any]] = {}
        use_orig_map = original.index.is_unique and bool(common_cols) and bool(slice_labels)
        if use_orig_map:
            matched_labels = [lbl for lbl in slice_labels if lbl in orig_idx_set]
            if matched_labels:
                orig_records = original.loc[matched_labels, common_cols].to_dict(orient="index")

        rows = []
        for idx_i, lbl in enumerate(slice_labels):
            pos = slice_positions[idx_i]
            lbl_str = str(lbl)
            rec = work_records[idx_i]
            values = {}
            changed_cols = []
            flagged_cols = []
            orig_vals = {}
            imputed_cols = {}
            orig_rec = orig_records.get(lbl) if use_orig_map else None
            has_orig = (orig_rec is not None) if use_orig_map else (lbl in orig_idx_set)
            for c, col_str in col_pairs:
                val = to_json_safe(rec[c])
                values[col_str] = val
                imp_method = imputed_cells_map.get(col_str, {}).get(lbl_str)
                if imp_method:
                    imputed_cols[col_str] = imp_method
                if flagged_map.get((pos, col_str)):
                    flagged_cols.append(col_str)
                if has_orig and c in common_set:
                    raw_ov = orig_rec[c] if orig_rec is not None else original.at[lbl, c]
                    ov = to_json_safe(raw_ov)
                    orig_vals[col_str] = ov
                if col_str not in orig_vals or self._grid_values_differ(orig_vals[col_str], val):
                    changed_cols.append(col_str)
            rows.append(
                GridRow(
                    row_index=pos,
                    values=values,
                    changed_columns=changed_cols,
                    imputed_columns=imputed_cols,
                    flagged_columns=flagged_cols,
                    original_values=orig_vals,
                )
            )

        return GridQueryResponse(
            session_id=session_id,
            columns=columns,
            renamed_columns=meta["renamed_columns"],
            rows=rows,
            total_rows=total_rows_count,
            filtered_rows=filtered_total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
            filter_counts=filter_counts,
            matched_columns=matched_columns,
        )

    def get_column_disposition(
        self, session_id: str, sheet_name: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Return per-column transparency breakdown: observed, imputed (with method), preserved missing, and flagged."""
        sess, resolved_sheet, db_key, art_dir = self._resolve_sheet_context(session_id, sheet_name)
        working = _load_dataframe(art_dir, "working")
        imp_dict = self._load_imputed_cells(session_id, sheet_name=resolved_sheet, sess=sess)
        imputed_total = sum(len(rows) for rows in imp_dict.values())
        profile = profile_dataframe(
            working,
            max_sample_rows=0,
            imputed_cells=imputed_total,
            imputed_map=self._imputed_sets(imp_dict),
        )
        prof_map = {cp.name: cp for cp in profile.columns}
        flags = self.db.get_flagged_issues(session_id, sheet_name=db_key)
        flag_counts: Dict[str, int] = {}
        for fl in flags:
            c = str(fl.get("column") or "")
            flag_counts[c] = flag_counts.get(c, 0) + 1

        total_rows = max(len(working), 1)
        out: List[Dict[str, Any]] = []
        for col in working.columns:
            c_str = str(col)
            cp = prof_map.get(c_str)
            col_imp = imp_dict.get(c_str, {})
            imp_cnt = len(col_imp)
            methods = sorted(set(col_imp.values()))
            rem_missing = cp.missing_count if cp is not None else int(working[col].isna().sum())
            non_null = cp.non_null_count if cp is not None else int(working[col].notna().sum())
            obs_count = max(0, non_null - imp_cnt)
            miss_pct = cp.missing_pct if cp is not None else round(rem_missing / total_rows * 100, 2)
            fl_cnt = flag_counts.get(c_str, 0)

            if rem_missing == 0 and imp_cnt == 0 and fl_cnt == 0:
                status_label = "Cleaned & Complete"
            elif rem_missing == 0 and imp_cnt == 0 and fl_cnt > 0:
                status_label = "Flagged for Review"
            elif imp_cnt > 0 and rem_missing == 0:
                status_label = (
                    f"Imputed ({', '.join(methods)}) · Flagged"
                    if fl_cnt > 0
                    else f"Imputed ({', '.join(methods)})"
                )
            elif miss_pct >= 45.0:
                status_label = "Preserved Missing (Excessive Missingness)"
            elif fl_cnt > 0:
                status_label = "Preserved Missing & Flagged"
            else:
                status_label = "Preserved Missing (Non-Fabricable)"

            out.append(
                {
                    "column": c_str,
                    "dtype": str(working[col].dtype),
                    "observed_count": obs_count,
                    "imputed_count": imp_cnt,
                    "imputed_methods": methods,
                    "remaining_missing": rem_missing,
                    "missing_pct": miss_pct,
                    "flagged_count": fl_cnt,
                    "disposition": status_label,
                }
            )
        return out

    def compute_detailed_status(
        self,
        sess: Dict[str, Any],
        flags: Optional[List[Dict[str, Any]]] = None,
        imputed_total: Optional[int] = None,
        sheet_name: Optional[str] = None,
    ) -> str:
        raw_status = str(sess.get("status") or "queued")
        if raw_status == "failed":
            return "processing_failed"
        if raw_status in {"queued", "processing"}:
            return raw_status
        sid = str(sess["session_id"])
        _, resolved_sheet, db_key, _ = self._resolve_sheet_context(sid, sheet_name, sess=sess)
        sheet_meta = self._load_sheets_meta(sid).get(str(resolved_sheet)) if (resolved_sheet and resolved_sheet != sess.get("sheet_name")) else None
        after_q = (
            sheet_meta.get("after_quality", {})
            if sheet_meta
            else json.loads(sess.get("after_quality_json") or "{}")
        )
        if flags is None:
            flags = self.db.get_flagged_issues(sid, sheet_name=db_key)
        if imputed_total is None:
            try:
                imputed_total = sum(
                    len(rows)
                    for rows in self._load_imputed_cells(sid, sheet_name=resolved_sheet, sess=sess).values()
                )
            except Exception:
                imputed_total = 0

        has_high_or_held = any(
            fl.get("severity") == "high"
            or str(fl.get("issue_type", "")).startswith("safety_")
            for fl in flags
        )
        if (
            int(after_q.get("duplicate_rows") or 0) > 0
            or int(after_q.get("type_mismatch_columns") or 0) > 0
            or int(after_q.get("inconsistent_missing_tokens") or 0) > 0
            or has_high_or_held
        ):
            return "requires_review"
        if int(after_q.get("missing_cells") or 0) > 0 or len(flags) > 0 or imputed_total > 0:
            return "cleaned_with_unresolved_issues"
        return "cleaned_successfully"

    def compute_cleaning_status(
        self,
        sess: Dict[str, Any],
        flags: Optional[List[Dict[str, Any]]] = None,
        sheet_name: Optional[str] = None,
    ) -> str:
        """Consolidated completion outcome: `ready_to_export` vs `action_needed` for critical file/schema blockers."""
        raw_status = str(sess.get("status") or "queued")
        if raw_status in {"queued", "processing"}:
            return raw_status
        if raw_status == "failed":
            return "action_needed"

        sid = str(sess["session_id"])
        _, resolved_sheet, db_key, _ = self._resolve_sheet_context(sid, sheet_name, sess=sess)
        sheet_meta = self._load_sheets_meta(sid).get(str(resolved_sheet)) if (resolved_sheet and resolved_sheet != sess.get("sheet_name")) else None
        after_q = (
            sheet_meta.get("after_quality", {})
            if sheet_meta
            else json.loads(sess.get("after_quality_json") or "{}")
        )
        vproof = (
            sheet_meta.get("verification_proof", {})
            if sheet_meta
            else json.loads(sess.get("verification_proof_json") or "{}")
        )
        if flags is None:
            flags = self.db.get_flagged_issues(sid, sheet_name=db_key)

        schema_failed = vproof.get("schema_valid") is False
        empty_output = int(after_q.get("row_count", sess.get("cleaned_rows") or 0)) == 0
        has_blocking_duplicates = int(after_q.get("duplicate_rows") or 0) > 0
        has_blocking_mismatches = int(after_q.get("type_mismatch_columns") or 0) > 0
        has_critical_blocker_flags = any(
            str(fl.get("issue_type", "")) == "mixed_currencies"
            for fl in flags
        )
        if schema_failed or empty_output or has_blocking_duplicates or has_blocking_mismatches or has_critical_blocker_flags:
            return "action_needed"
        return "ready_to_export"

    def get_export_summary(
        self, session_id: str, sheet_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """Return verified before/after export reconciliation & pandera contract metrics."""
        sess, resolved_sheet, db_key, _ = self._resolve_sheet_context(session_id, sheet_name)
        sheet_meta = self._load_sheets_meta(session_id).get(str(resolved_sheet)) if (resolved_sheet and resolved_sheet != sess.get("sheet_name")) else None
        before_q = (
            sheet_meta.get("before_quality", {})
            if sheet_meta
            else json.loads(sess.get("before_quality_json") or "{}")
        )
        after_q = (
            sheet_meta.get("after_quality", {})
            if sheet_meta
            else json.loads(sess.get("after_quality_json") or "{}")
        )
        vproof = (
            sheet_meta.get("verification_proof", {})
            if sheet_meta
            else json.loads(sess.get("verification_proof_json") or "{}")
        )
        op_logs = self.db.get_operation_logs(session_id, sheet_name=db_key)
        flags = self.db.get_flagged_issues(session_id, sheet_name=db_key)
        imp_dict = self._load_imputed_cells(session_id, sheet_name=resolved_sheet, sess=sess)
        imputed_total = sum(len(rows) for rows in imp_dict.values())

        row_ops = {
            "remove_exact_duplicates",
            "deduplicate_by_id",
            "drop_empty_rows",
            "drop_empty_columns",
            "drop_unnamed_index_columns",
            "delete_rows",
            "detect_header_offset",
            "strip_summary_footer",
        }
        exact_dups_removed = sum(
            int(l.get("affected_count") or 0)
            for l in op_logs
            if l.get("operation") == "remove_exact_duplicates" and l.get("status") in {"applied", "user_edit"}
        )
        values_corrected = sum(
            int(l.get("affected_count") or 0)
            for l in op_logs
            if l.get("status") in {"applied", "user_edit"}
            and l.get("operation") not in (row_ops | {"impute_missing", "rename_column"})
        )
        cleaning_status = self.compute_cleaning_status(sess, flags=flags, sheet_name=resolved_sheet)
        detailed_status = self.compute_detailed_status(
            sess, flags=flags, imputed_total=imputed_total, sheet_name=resolved_sheet
        )

        needs_review_count = 0
        kept_as_is_count = 0
        protected_skip_count = 0
        for fl in flags:
            cat = str(fl.get("category") or "").strip()
            if cat not in {"needs_review", "kept_as_is", "protected_skip"}:
                itype = str(fl.get("issue_type") or "")
                if itype in {"statistical_outlier", "multivariate_anomaly", "near_duplicate"}:
                    cat = "kept_as_is"
                elif itype.startswith("safety_") or itype in {
                    "protected_column",
                    "mixed_currencies",
                    "lossy_numeric_cast_refused",
                    "lossy_date_cast_refused",
                    "protected_imputation_skipped",
                    "high_missingness",
                }:
                    cat = "protected_skip"
                else:
                    cat = "needs_review"
            if cat == "kept_as_is":
                kept_as_is_count += 1
            elif cat == "protected_skip":
                protected_skip_count += 1
            else:
                needs_review_count += 1

        if cleaning_status in {"action_needed", "processing_failed"}:
            readiness_headline = "Action needed — critical schema or file blocker detected"
            readiness_subtitle = (
                "Inspect the operations log and Pandera schema contract verification details below before exporting."
            )
        elif needs_review_count == 0:
            readiness_headline = "Clean & Verified — Ready to Export"
            readiness_subtitle = (
                "All schema, type, and integrity checks passed. Original values and protected fields were preserved safely."
            )
        else:
            plural = "" if needs_review_count == 1 else "s"
            readiness_headline = f"Clean & Verified — {needs_review_count} Optional Review Note{plural}"
            readiness_subtitle = (
                f"Safe to export immediately. {needs_review_count} record{plural} noted below for optional "
                "manual verification without altering your original data."
            )

        return {
            "original_rows": int(before_q.get("row_count") or sess.get("original_rows") or 0),
            "exported_rows": int(after_q.get("row_count", sess.get("cleaned_rows") or 0)),
            "exact_duplicates_removed": exact_dups_removed,
            "remaining_duplicates": int(after_q.get("duplicate_rows") or 0),
            "values_corrected": values_corrected,
            "values_imputed": imputed_total,
            "remaining_missing": int(after_q.get("missing_cells") or 0),
            "issues_flagged": len(flags),
            "needs_review_count": needs_review_count,
            "kept_as_is_count": kept_as_is_count,
            "protected_skip_count": protected_skip_count,
            "readiness_headline": readiness_headline,
            "readiness_subtitle": readiness_subtitle,
            "cleaning_status": cleaning_status,
            "detailed_status": detailed_status,
            "verification_proof": vproof,
        }

    def get_system_metrics(self, client_id: str = DEFAULT_CLIENT_ID) -> SystemMetrics:
        """Compute aggregate observability stats for one browser's sessions."""
        sessions = self.db.list_sessions(client_id)
        completed = [s for s in sessions if s.get("status") == "completed"]
        total_cleaned = len(completed)

        lifts = [
            float(s.get("quality_score_after") or 0.0) - float(s.get("quality_score_before") or 0.0)
            for s in completed
        ]
        avg_lift = round(sum(lifts) / len(lifts), 2) if lifts else 0.0

        durations: List[float] = []
        total_prompt = 0
        total_completion = 0
        total_calls = 0
        total_blocks = 0
        fallback_count = 0
        provider_breakdown: Dict[str, int] = {}

        for s in completed:
            raw_tel = json.loads(s.get("telemetry_json") or "{}")
            has_tel = isinstance(raw_tel, dict) and bool(raw_tel)
            if has_tel:
                durations.append(float(raw_tel.get("total_duration_ms") or 0.0))
                total_prompt += int(raw_tel.get("prompt_tokens") or 0)
                total_completion += int(raw_tel.get("completion_tokens") or 0)
                total_calls += int(raw_tel.get("llm_calls_count") or 0)
                total_blocks += int(raw_tel.get("safety_gate_blocked_count") or 0)

            attempts = raw_tel.get("provider_attempts", []) if has_tel else []
            is_fb = (s.get("ai_mode") == "fallback") or ("local_deterministic:fallback" in attempts)
            if is_fb:
                fallback_count += 1
            mode_key = str(s.get("ai_mode") or "unknown")
            provider_breakdown[mode_key] = provider_breakdown.get(mode_key, 0) + 1

        avg_latency = round(sum(durations) / len(durations), 2) if durations else 0.0
        fb_rate = round(fallback_count / total_cleaned, 4) if total_cleaned > 0 else 0.0
        fb_rate_pct = round(fb_rate * 100.0, 2)

        return SystemMetrics(
            total_datasets_cleaned=total_cleaned,
            total_sessions=len(sessions),
            average_quality_score_lift=avg_lift,
            average_pipeline_latency_ms=avg_latency,
            total_llm_tokens=total_prompt + total_completion,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_completion,
            total_llm_calls=total_calls,
            provider_fallback_rate=fb_rate,
            provider_fallback_rate_pct=fb_rate_pct,
            safety_gate_block_count=total_blocks,
            provider_breakdown=provider_breakdown,
        )

    def generate_cleaning_report(
        self, session_id: str, report_format: str = "md", sheet_name: Optional[str] = None
    ) -> Tuple[str, str, str]:
        """Generate a downloadable Cleaning Proof & Audit Report in Markdown or JSON."""
        sess, resolved_sheet, db_key, _ = self._resolve_sheet_context(session_id, sheet_name)
        sheet_meta = self._load_sheets_meta(session_id).get(str(resolved_sheet)) if (resolved_sheet and resolved_sheet != sess.get("sheet_name")) else None
        before_q = (
            sheet_meta.get("before_quality", {})
            if sheet_meta
            else json.loads(sess.get("before_quality_json") or "{}")
        )
        after_q = (
            sheet_meta.get("after_quality", {})
            if sheet_meta
            else json.loads(sess.get("after_quality_json") or "{}")
        )
        vproof = (
            sheet_meta.get("verification_proof", {})
            if sheet_meta
            else json.loads(sess.get("verification_proof_json") or "{}")
        )
        raw_telemetry = (
            sheet_meta.get("telemetry", {})
            if sheet_meta
            else json.loads(sess.get("telemetry_json") or "{}")
        )
        telemetry_obj = PipelineTelemetry.model_validate(raw_telemetry) if raw_telemetry else None
        op_logs = self.db.get_operation_logs(session_id, sheet_name=db_key)
        flags = self.db.get_flagged_issues(session_id, sheet_name=db_key)
        col_disp = self.get_column_disposition(session_id, sheet_name=resolved_sheet)
        exp_sum = self.get_export_summary(session_id, sheet_name=resolved_sheet)

        stem = Path(sess["dataset_name"]).stem
        fmt = report_format.lower().strip()

        if fmt == "json":
            payload = {
                "dataset_name": sess["dataset_name"],
                "session_id": session_id,
                "original_format": sess["original_format"],
                "sheet_name": resolved_sheet,
                "cleaning_status": exp_sum["cleaning_status"],
                "detailed_status": exp_sum["detailed_status"],
                "export_summary": exp_sum,
                "before_quality": before_q,
                "after_quality": after_q,
                "verification_proof": vproof,
                "telemetry": telemetry_obj.model_dump() if telemetry_obj else None,
                "column_disposition": col_disp,
                "operation_logs": op_logs,
                "flagged_issues": flags,
            }
            return json.dumps(payload, indent=2, default=str), f"{stem}_cleaning_proof.json", "application/json"

        lines: List[str] = [
            f"# The Data Janitor — Cleaning Proof & Audit Report",
            "",
            f"- **Dataset:** `{sess['dataset_name']}` ({sess['original_format'].upper()}"
            + (f" · sheet `{resolved_sheet}`" if resolved_sheet else "")
            + ")",
            f"- **Session ID:** `{session_id}`",
            f"- **Completion Outcome:** `{exp_sum['cleaning_status']}` ({exp_sum['detailed_status']})",
            f"- **Quality Score:** `{before_q.get('data_quality_score', 0)}` → **`{after_q.get('data_quality_score', 0)} / 100`** *(statistically estimated cells weighted at 0.35x uncertainty)*",
            f"- **Dimensions:** `{exp_sum['original_rows']:,}` → **`{exp_sum['exported_rows']:,}` rows** × `{after_q.get('column_count', 0)}` columns",
            "",
            "## 1. Export & Transformation Reconciliation",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Original Rows | {exp_sum['original_rows']:,} |",
            f"| Exported Rows | {exp_sum['exported_rows']:,} |",
            f"| Exact Duplicates Removed | {exp_sum['exact_duplicates_removed']:,} |",
            f"| Value corrections across steps | {exp_sum['values_corrected']:,} |",
            f"| Values Estimated (Imputed) | {exp_sum['values_imputed']:,} |",
            f"| Remaining Preserved Nulls | {exp_sum['remaining_missing']:,} |",
            f"| Flagged Records for Review | {exp_sum['issues_flagged']:,} |",
            "",
            "## 2. Pandera Schema Verification Proof",
            "",
            f"- **Contract Status:** `{'VALID' if vproof.get('schema_valid', True) else 'VIOLATIONS DETECTED'}`",
            f"- **Checks Passed:** `{vproof.get('checks_passed', 0)} / {vproof.get('checks_total', 0)}` (Pandera `{vproof.get('pandera_version', 'installed')}`)",
            f"- **Summary:** {vproof.get('contract_summary', 'Schema verified.')}",
            "",
            "## 3. Column Disposition",
            "",
            "| Column | Dtype | Observed | Estimated | Missing | Flagged | Disposition |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
        for cd in col_disp:
            column = cd["column"].replace("|", r"\|")
            lines.append(
                f"| `{column}` | `{cd['dtype']}` | {cd['observed_count']:,} | {cd['imputed_count']:,} | {cd['remaining_missing']:,} | {cd['flagged_count']:,} | {cd['disposition']} |"
            )

        lines.extend(["", "## 4. Executed Operations Log", ""])
        for l in op_logs:
            lines.append(
                f"{l['step_index']}. **{l['operation']}** on `{l['affected_column']}` — {l['affected_count']:,} affected (`{l['status']}`) · {l['validation_result']}"
            )
            if l["status"] == "user_edit" and l["before_samples"] and l["after_samples"]:
                before = json.dumps(l["before_samples"][0], ensure_ascii=False, default=str)
                after = json.dumps(l["after_samples"][0], ensure_ascii=False, default=str)
                lines.append(f"   - {l['detected_issue']} · `{before}` → `{after}`")

        lines.extend(["", "## 5. Flagged Records & Warnings", ""])
        if not flags:
            lines.append("No active flags remain on this sheet.")
        else:
            for fl in flags[:100]:
                row_lbl = f"Row {int(fl['row_index']) + 1}" if fl.get("row_index") is not None else "Column"
                lines.append(f"- **[{fl.get('severity', 'warning').upper()}]** `{fl.get('column')}` ({row_lbl}, `{fl.get('issue_type')}`): {fl.get('message')}")
            if len(flags) > 100:
                lines.append(f"- *... plus {len(flags) - 100:,} additional flagged entries.*")

        if telemetry_obj is not None:
            total_toks = telemetry_obj.prompt_tokens + telemetry_obj.completion_tokens
            route_str = ", ".join(telemetry_obj.provider_attempts) if telemetry_obj.provider_attempts else "none"
            lines.extend(
                [
                    "",
                    "## 6. Pipeline Telemetry & Observability",
                    "",
                    "| Metric | Value |",
                    "|---|---:|",
                    f"| Total Pipeline Duration | {telemetry_obj.total_duration_ms:.2f} ms |",
                    f"| LLM Calls Count | {telemetry_obj.llm_calls_count} |",
                    f"| LLM Total Latency | {telemetry_obj.llm_total_latency_ms:.2f} ms |",
                    f"| Tokens Used (Prompt / Completion) | {total_toks:,} ({telemetry_obj.prompt_tokens:,} / {telemetry_obj.completion_tokens:,}) |",
                    f"| Provider Route | `{route_str}` |",
                    f"| Planned Ops (Pass 1 / Pass 2) | {telemetry_obj.pass1_ops_planned} / {telemetry_obj.pass2_reflection_ops_planned} |",
                    f"| Safety Gate Interventions | {telemetry_obj.safety_gate_blocked_count} |",
                    f"| Pandera Contract Checks | {telemetry_obj.pandera_checks_passed} / {telemetry_obj.pandera_checks_total} |",
                ]
            )

        return "\n".join(lines) + "\n", f"{stem}_cleaning_proof.md", "text/markdown"

    async def ask_assistant(
        self, session_id: str, question: str, sheet_name: Optional[str] = None
    ) -> ChatResponse:
        sess, resolved_sheet, db_key, _ = self._resolve_sheet_context(session_id, sheet_name)
        working, original = self._load_working_and_original(session_id, sheet_name=resolved_sheet)
        profile = profile_dataframe(working, max_sample_rows=3)

        sheet_meta = self._load_sheets_meta(session_id).get(str(resolved_sheet)) if (resolved_sheet and resolved_sheet != sess.get("sheet_name")) else None
        op_logs = self.db.get_operation_logs(session_id, sheet_name=db_key)
        flags = self.db.get_flagged_issues(session_id, sheet_name=db_key)
        imp_cells = self._load_imputed_cells(session_id, sheet_name=resolved_sheet, sess=sess)
        before_q = sheet_meta.get("before_quality", {}) if sheet_meta else json.loads(sess.get("before_quality_json") or "{}")
        after_q = sheet_meta.get("after_quality", {}) if sheet_meta else json.loads(sess.get("after_quality_json") or "{}")
        vproof = sheet_meta.get("verification_proof", {}) if sheet_meta else json.loads(sess.get("verification_proof_json") or "{}")
        col_disps = self.get_column_disposition(session_id, sheet_name=resolved_sheet)
        exp_sum = self.get_export_summary(session_id, sheet_name=resolved_sheet)

        renamed = self._renamed_columns(op_logs, set(working.columns))
        original = self._grid_original_frame(original, renamed)
        stat_plan, stats_result, answer, ai_mode, ai_notice = await self.ai.answer_dataset_question(
            question,
            df_clean=working,
            df_raw=original,
            profile=profile,
            operation_logs=op_logs,
            flagged_issues=flags,
            column_dispositions=col_disps,
            verification_proof=vproof,
            export_summary=exp_sum,
            before_quality=before_q,
            after_quality=after_q,
            imputed_cells=imp_cells,
        )

        now = _now_iso()
        self.db.add_chat_message(session_id, "user", question, {"sheet": resolved_sheet}, now)
        self.db.add_chat_message(
            session_id,
            "assistant",
            answer,
            {"sheet": resolved_sheet, "metric": stat_plan.metric, "stats_result": stats_result, "ai_mode": ai_mode, "ai_notice": ai_notice},
            now,
        )

        return ChatResponse(
            answer=answer,
            metric=stat_plan.metric,
            stats_result=stats_result,
            chart_data=None,
            ai_mode=ai_mode,  # type: ignore[arg-type]
            ai_notice=ai_notice,
        )

    def export_cleaned_file(
        self,
        session_id: str,
        export_format: Optional[str] = None,
        sheet_name: Optional[str] = None,
    ) -> Tuple[Path, str, str]:
        """Generate cleaned dataset export in CSV, multi-sheet XLSX, Parquet, or JSON without modifying originals."""
        sess, resolved_sheet, _, art_dir = self._resolve_sheet_context(session_id, sheet_name)
        sdir = self.session_dir(session_id)
        fmt = (export_format or sess["original_format"]).lower().strip().lstrip(".")
        stem = Path(sess["dataset_name"]).stem
        export_name = f"{stem}_cleaned.{fmt}"
        out_path = (sdir if fmt == "xlsx" else art_dir) / export_name

        if fmt == "csv":
            working, _ = self._load_working_and_original(session_id, sheet_name=resolved_sheet)
            working.to_csv(out_path, index=False, encoding="utf-8-sig")
            return out_path, export_name, "text/csv"

        if fmt == "parquet":
            working, _ = self._load_working_and_original(session_id, sheet_name=resolved_sheet)
            if not HAS_PARQUET:
                raise ValueError("Parquet export requires pyarrow, which is not installed.")
            exp_df = working.copy(deep=False)
            exp_df.attrs = {}
            try:
                exp_df.to_parquet(out_path, index=False, engine="pyarrow")
            except Exception:
                safe_df = working.copy()
                safe_df.attrs = {}
                for col in safe_df.columns:
                    if pd.api.types.is_object_dtype(safe_df[col]):
                        safe_df[col] = safe_df[col].map(lambda v: None if pd.isna(v) else str(to_json_safe(v)))
                safe_df.to_parquet(out_path, index=False, engine="pyarrow")
            return out_path, export_name, "application/vnd.apache.parquet"

        if fmt == "json":
            working, _ = self._load_working_and_original(session_id, sheet_name=resolved_sheet)
            records = [
                {str(k): to_json_safe(v) for k, v in row.items()}
                for row in working.to_dict(orient="records")
            ]
            out_path.write_text(json.dumps(records, indent=2, default=str), encoding="utf-8")
            return out_path, export_name, "application/json"

        if fmt == "xlsx":
            orig_xlsx = sdir / "original.xlsx"
            sheets_list = json.loads(sess.get("sheets_json") or "[]")
            primary = sess.get("sheet_name") or "Sheet1"
            cleaned_targets = sheets_list if sheets_list else [primary]

            if orig_xlsx.exists():
                wb = openpyxl.load_workbook(orig_xlsx)
                for target_s in cleaned_targets:
                    working_s, _ = self._load_working_and_original(session_id, sheet_name=target_s)
                    if target_s in wb.sheetnames:
                        ws = wb[target_s]
                        ws.delete_rows(1, ws.max_row + 1)
                    else:
                        ws = wb.create_sheet(title=target_s)
                    ws.append([str(c) for c in working_s.columns])
                    for row in working_s.itertuples(index=False, name=None):
                        ws.append([None if pd.isna(v) else to_json_safe(v) for v in row])
                wb.save(out_path)
                wb.close()
            else:
                with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
                    for target_s in cleaned_targets:
                        working_s, _ = self._load_working_and_original(
                            session_id, sheet_name=target_s if sheets_list else None
                        )
                        working_s.to_excel(writer, sheet_name=str(target_s or "Sheet1"), index=False)
            return (
                out_path,
                export_name,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

        raise ValueError(f"Unsupported export format: {fmt}")

    def export_cleaning_recipe(
        self, session_id: str, sheet_name: Optional[str] = None
    ) -> Tuple[str, str]:
        """Export a portable JSON CleaningRecipe containing verified non-destructive pipeline steps."""
        sess, resolved_sheet, _, _ = self._resolve_sheet_context(session_id, sheet_name)
        sheet_meta = self._load_sheets_meta(session_id).get(str(resolved_sheet)) if (resolved_sheet and resolved_sheet != sess.get("sheet_name")) else None
        if sheet_meta and sheet_meta.get("recipe"):
            recipe_dict = sheet_meta["recipe"]
        else:
            raw = (sess.get("recipe_json") or "").strip()
            if raw:
                recipe_dict = json.loads(raw)
            else:
                _, orig_df = self._load_working_and_original(session_id, sheet_name=resolved_sheet)
                protected = json.loads(sess.get("protected_columns_json") or "[]")
                recipe_dict = CleaningRecipe(
                    schema_version="1.0",
                    dataset_name=sess["dataset_name"],
                    domain=sess.get("domain") or "",
                    source_columns=[str(c) for c in orig_df.columns],
                    protected_columns=protected,
                    operations=[],
                ).model_dump()
        stem = Path(sess["dataset_name"]).stem
        return json.dumps(recipe_dict, indent=2, default=str), f"{stem}_cleaning_rules.json"

    def build_session_summary(self, sess: Dict[str, Any]) -> SessionSummary:
        """Convert a SQLite session row dict into an API SessionSummary."""
        sheets_list = json.loads(sess.get("sheets_json") or "[]")
        if not sheets_list and sess.get("sheet_name"):
            sheets_list = [sess["sheet_name"]]
        return SessionSummary(
            session_id=sess["session_id"],
            dataset_name=sess["dataset_name"],
            original_format=sess["original_format"],
            sheet_name=sess.get("sheet_name"),
            sheets=sheets_list,
            upload_date=sess["upload_date"],
            original_rows=int(sess.get("original_rows") or 0),
            original_cols=int(sess.get("original_cols") or 0),
            cleaned_rows=int(sess.get("cleaned_rows") or 0),
            cleaned_cols=int(sess.get("cleaned_cols") or 0),
            status=sess["status"],
            cleaning_status=self.compute_cleaning_status(sess),
            detailed_status=self.compute_detailed_status(sess),
            transformations_count=int(sess.get("transformations_count") or 0),
            quality_score_before=float(sess.get("quality_score_before") or 0.0),
            quality_score_after=float(sess.get("quality_score_after") or 0.0),
            ai_mode=sess.get("ai_mode") or "pending",
            ai_provider=sess.get("ai_provider") or self.settings.ai_provider,
            ai_model=sess.get("ai_model") or self.settings.ai_model,
            ai_notice=sess.get("ai_notice") or "",
        )

    def get_abbreviation_suggestions(
        self,
        session_id: str,
        sess: Optional[Dict[str, Any]] = None,
        working_df: Optional[pd.DataFrame] = None,
        sheet_name: Optional[str] = None,
    ) -> List[AbbreviationSuggestion]:
        """Compute non-mutating abbreviation -> canonical label suggestions for a completed session."""
        row, resolved_sheet, db_key, art_dir = self._resolve_sheet_context(session_id, sheet_name, sess=sess)
        if row.get("status") != "completed":
            return []
        wpath = _resolve_df_file(art_dir, "working")
        if working_df is None:
            if wpath is None:
                return []
            working_df = _load_dataframe(art_dir, "working")

        sheet_meta = (
            self._load_sheets_meta(session_id).get(str(resolved_sheet))
            if (resolved_sheet and resolved_sheet != row.get("sheet_name"))
            else None
        )
        prefix = f"{db_key}::" if db_key else ""
        dismissed_raw = self.db.get_dismissed_abbreviations(session_id)
        dismissed = {
            item[len(prefix):] if prefix and item.startswith(prefix) else item
            for item in dismissed_raw
            if not prefix or item.startswith(prefix)
        }
        w_st = wpath.stat() if wpath else None
        cache_id = f"{session_id}::{db_key}" if db_key else session_id
        cache_key = (
            w_st.st_mtime_ns if w_st else 0,
            w_st.st_size if w_st else len(working_df),
            tuple(sorted(dismissed)),
        )
        cached = self._abbr_cache.get(cache_id)
        if cached and cached.get("key") == cache_key:
            return cached["suggestions"]

        protected = set(
            sheet_meta.get("protected_columns", [])
            if sheet_meta
            else json.loads(row.get("protected_columns_json") or "[]")
        )
        raw = detect_abbreviation_suggestions(
            working_df,
            protected_columns=protected,
            dismissed_ids=dismissed,
        )
        suggestions = [AbbreviationSuggestion.model_validate(item) for item in raw]
        self._abbr_cache[cache_id] = {"key": cache_key, "suggestions": suggestions}
        return suggestions

    def build_session_overview(
        self, session_id: str, sheet_name: Optional[str] = None
    ) -> SessionOverview:
        """Assemble the full SessionOverview payload consistently across GET and mutation endpoints."""
        sess, resolved_sheet, db_key, art_dir = self._resolve_sheet_context(session_id, sheet_name)
        sheets_list = json.loads(sess.get("sheets_json") or "[]")
        if not sheets_list and sess.get("sheet_name"):
            sheets_list = [sess["sheet_name"]]
        is_secondary = bool(resolved_sheet and resolved_sheet != sess.get("sheet_name"))
        sheet_meta = self._load_sheets_meta(session_id).get(str(resolved_sheet)) if is_secondary else None

        op_logs = self.db.get_operation_logs(session_id, sheet_name=db_key)
        flags = self.db.get_flagged_issues(session_id, sheet_name=db_key)

        if sheet_meta:
            domain = str(sheet_meta.get("domain") or "")
            ai_summary = str(sheet_meta.get("ai_summary") or "")
            column_semantics = dict(sheet_meta.get("column_semantics") or {})
            protected_columns = list(sheet_meta.get("protected_columns") or [])
            before_quality = dict(sheet_meta.get("before_quality") or {})
            after_quality = dict(sheet_meta.get("after_quality") or {})
            verification_proof = dict(sheet_meta.get("verification_proof") or {})
            suggested_questions = list(sheet_meta.get("suggested_questions") or [])
            raw_tel = dict(sheet_meta.get("telemetry") or {})
        else:
            domain = sess.get("domain") or ""
            ai_summary = sess.get("ai_summary") or ""
            column_semantics = json.loads(sess.get("column_semantics_json") or "{}")
            protected_columns = json.loads(sess.get("protected_columns_json") or "[]")
            before_quality = json.loads(sess.get("before_quality_json") or "{}")
            after_quality = json.loads(sess.get("after_quality_json") or "{}")
            verification_proof = json.loads(sess.get("verification_proof_json") or "{}")
            suggested_questions = json.loads(sess.get("suggested_questions_json") or "[]")
            raw_tel = json.loads(sess.get("telemetry_json") or "{}")

        if not suggested_questions:
            try:
                working = _load_dataframe(art_dir, "working")
                imp_cells = self._load_imputed_cells(session_id, sheet_name=resolved_sheet, sess=sess)
                suggested_questions = build_schema_suggestions(
                    profile_dataframe(working, max_sample_rows=0),
                    domain,
                    operation_logs=op_logs,
                    flagged_issues=flags,
                    imputed_cells=imp_cells,
                )
            except Exception:
                suggested_questions = []

        try:
            column_disposition = self.get_column_disposition(session_id, sheet_name=resolved_sheet)
        except Exception:
            column_disposition = []

        try:
            export_summary = self.get_export_summary(session_id, sheet_name=resolved_sheet)
        except Exception:
            export_summary = {}

        try:
            abbreviation_suggestions = self.get_abbreviation_suggestions(
                session_id, sess=sess, sheet_name=resolved_sheet
            )
        except Exception:
            abbreviation_suggestions = []

        undo_count, redo_count = self.db.get_manual_stack_counts(session_id, sheet_name=db_key)
        telemetry = PipelineTelemetry.model_validate(raw_tel) if raw_tel else None

        summary_obj = self.build_session_summary(sess)
        if sheet_meta:
            summary_obj = summary_obj.model_copy(
                update={
                    "sheet_name": resolved_sheet,
                    "ai_mode": sheet_meta.get("ai_mode", summary_obj.ai_mode),
                    "ai_notice": sheet_meta.get("ai_notice", summary_obj.ai_notice),
                    "original_rows": int(sheet_meta.get("original_rows", summary_obj.original_rows)),
                    "original_cols": int(sheet_meta.get("original_cols", summary_obj.original_cols)),
                    "cleaned_rows": int(sheet_meta.get("cleaned_rows", summary_obj.cleaned_rows)),
                    "cleaned_cols": int(sheet_meta.get("cleaned_cols", summary_obj.cleaned_cols)),
                    "transformations_count": int(
                        sheet_meta.get("transformations_count", summary_obj.transformations_count)
                    ),
                    "quality_score_before": float(
                        sheet_meta.get("quality_score_before", summary_obj.quality_score_before)
                    ),
                    "quality_score_after": float(
                        sheet_meta.get("quality_score_after", summary_obj.quality_score_after)
                    ),
                    "cleaning_status": self.compute_cleaning_status(sess, flags=flags, sheet_name=resolved_sheet),
                    "detailed_status": self.compute_detailed_status(sess, flags=flags, sheet_name=resolved_sheet),
                }
            )

        names = {item["column"] for item in column_disposition}
        renamed = self._renamed_columns(op_logs, names)
        if renamed:
            column_semantics = {
                col: column_semantics[renamed.get(col, col)] for col in names
                if renamed.get(col, col) in column_semantics
            }
        return SessionOverview(
            summary=summary_obj,
            domain=domain,
            ai_summary=ai_summary,
            cleaned_sheets=sheets_list,
            active_sheet=resolved_sheet,
            column_semantics=column_semantics,
            protected_columns=protected_columns,
            before_quality=before_quality,
            after_quality=after_quality,
            verification_proof=verification_proof,
            suggested_questions=suggested_questions,
            column_disposition=column_disposition,
            export_summary=export_summary,
            operation_logs=op_logs,
            flagged_issues=flags,
            chat_messages=[
                msg for msg in self.db.get_chat_messages(session_id)
                if len(sheets_list) <= 1 or msg["meta"].get("sheet") == resolved_sheet
            ],
            telemetry=telemetry,
            undo_count=undo_count,
            redo_count=redo_count,
            abbreviation_suggestions=abbreviation_suggestions,
        )

    def _refresh_session_after_manual_mutation(
        self,
        session_id: str,
        working_df: pd.DataFrame,
        imp_cells: Dict[str, Dict[str, str]],
        op_logs: List[Dict[str, Any]],
        flags: List[Dict[str, Any]],
        protected: Set[str],
        sheet_name: Optional[str] = None,
    ) -> SessionOverview:
        """Persist updated working DataFrame/provenance and recompute Pandera & quality stats."""
        sess, resolved_sheet, db_key, art_dir = self._resolve_sheet_context(session_id, sheet_name)
        wpath = _save_dataframe(working_df, art_dir, "working", preserve_types=True)
        opath = _resolve_df_file(art_dir, "original")
        self._save_imputed_cells(session_id, imp_cells, sheet_name=resolved_sheet, sess=sess)
        cache_id = f"{session_id}::{db_key}" if db_key else session_id
        self._abbr_cache.pop(cache_id, None)

        imputed_total = sum(len(rows) for rows in imp_cells.values())
        after_profile = profile_dataframe(
            working_df,
            imputed_cells=imputed_total,
            imputed_map=self._imputed_sets(imp_cells),
        )
        is_secondary = bool(resolved_sheet and resolved_sheet != sess.get("sheet_name"))
        all_sheets_meta = self._load_sheets_meta(session_id)
        sheet_meta = all_sheets_meta.get(str(resolved_sheet)) if is_secondary else None

        orig_rows_count = int(
            sheet_meta.get("original_rows") if sheet_meta else (sess.get("original_rows") or len(working_df))
        )
        orig_cols_count = int(
            sheet_meta.get("original_cols") if sheet_meta else (sess.get("original_cols") or len(working_df.columns))
        )
        verification_proof = verify_cleaning_contract(
            working_df,
            original_rows=orig_rows_count,
            original_cols=orig_cols_count,
            residual_flags=flags,
            protected_columns=protected,
        )

        self._build_and_save_grid_meta(
            art_dir,
            operation_logs=op_logs,
            working_path=wpath,
            orig_path=opath,
            imputed_cells_map=imp_cells,
            flags=flags,
            working_df=working_df,
            after_profile=after_profile,
        )

        self.db.replace_operation_logs(session_id, op_logs, sheet_name=db_key)
        self.db.replace_flagged_issues(session_id, flags, sheet_name=db_key)

        applied_logs = [
            l for l in op_logs
            if l.get("status") in {"applied", "user_edit"} and int(l.get("affected_count") or 0) > 0
        ]
        applied_count = len(applied_logs)
        domain = str(sheet_meta.get("domain") or "") if sheet_meta else (sess.get("domain") or "")
        suggested_questions = build_schema_suggestions(
            after_profile,
            domain,
            operation_logs=applied_logs,
            flagged_issues=flags,
            imputed_cells=imp_cells if imputed_total > 0 else {},
        )

        if sheet_meta is not None:
            sheet_meta["cleaned_rows"] = int(len(working_df))
            sheet_meta["cleaned_cols"] = int(len(working_df.columns))
            sheet_meta["transformations_count"] = applied_count
            sheet_meta["quality_score_after"] = after_profile.quality.data_quality_score
            sheet_meta["protected_columns"] = sorted(protected)
            sheet_meta["after_quality"] = after_profile.quality.model_dump()
            sheet_meta["verification_proof"] = verification_proof
            sheet_meta["suggested_questions"] = suggested_questions
            all_sheets_meta[str(resolved_sheet)] = sheet_meta
            self._save_sheets_meta(session_id, all_sheets_meta)
        else:
            if resolved_sheet and str(resolved_sheet) in all_sheets_meta:
                all_sheets_meta[str(resolved_sheet)].update(
                    {
                        "cleaned_rows": int(len(working_df)),
                        "cleaned_cols": int(len(working_df.columns)),
                        "transformations_count": applied_count,
                        "quality_score_after": after_profile.quality.data_quality_score,
                        "protected_columns": sorted(protected),
                        "after_quality": after_profile.quality.model_dump(),
                        "verification_proof": verification_proof,
                        "suggested_questions": suggested_questions,
                    }
                )
                self._save_sheets_meta(session_id, all_sheets_meta)
            self.db.update_session(
                session_id,
                cleaned_rows=int(len(working_df)),
                cleaned_cols=int(len(working_df.columns)),
                transformations_count=applied_count,
                quality_score_after=after_profile.quality.data_quality_score,
                protected_columns_json=json.dumps(sorted(protected)),
                after_quality_json=json.dumps(after_profile.quality.model_dump()),
                verification_proof_json=json.dumps(verification_proof),
                suggested_questions_json=json.dumps(suggested_questions),
            )
        return self.build_session_overview(session_id, sheet_name=resolved_sheet)

    @staticmethod
    def _apply_cell_delta(
        working: pd.DataFrame,
        imp_cells: Dict[str, Dict[str, str]],
        delta: Dict[str, Any],
        reverse: bool,
    ) -> None:
        """Apply or revert a lightweight cell-level delta on working DataFrame & imputed map."""
        val_key = "before" if reverse else "after"
        imp_key = "imputed_before" if reverse else "imputed_after"
        dtypes_map = delta.get("col_dtypes_before" if reverse else "col_dtypes_after") or {}

        for col in {c["col"] for c in delta.get("cells", [])}:
            if col in working.columns and not pd.api.types.is_object_dtype(working[col]):
                working[col] = working[col].astype(object)

        for cell in delta.get("cells", []):
            col = cell["col"]
            if col not in working.columns:
                continue
            label = _deserialize_df_cell(cell["label"])
            val = _deserialize_df_cell(cell[val_key])
            if label in working.index:
                working.at[label, col] = val
            imp_val = cell.get(imp_key)
            if imp_val is None:
                if col in imp_cells:
                    imp_cells[col].pop(str(label), None)
                    if not imp_cells[col]:
                        imp_cells.pop(col, None)
            else:
                imp_cells.setdefault(col, {})[str(label)] = imp_val

        for col, dt_str in dtypes_map.items():
            if col in working.columns:
                working[col] = _restore_series_dtype(working[col], dt_str)

    @staticmethod
    def _remove_log_entry(op_logs: List[Dict[str, Any]], target_log: Dict[str, Any]) -> List[Dict[str, Any]]:
        target_step = target_log.get("step_index")
        target_op = target_log.get("operation")
        target_ts = target_log.get("timestamp")
        removed = False
        kept: List[Dict[str, Any]] = []
        for item in reversed(op_logs):
            if (
                not removed
                and item.get("step_index") == target_step
                and item.get("operation") == target_op
                and item.get("timestamp") == target_ts
            ):
                removed = True
                continue
            kept.append(item)
        kept.reverse()
        return kept

    def apply_manual_operation(
        self,
        session_id: str,
        req: ManualOperationRequest,
        sheet_name: Optional[str] = None,
    ) -> SessionOverview:
        """Execute a validated user edit operation, push a compact undo delta, and refresh session audit."""
        sess, resolved_sheet, db_key, art_dir = self._resolve_sheet_context(session_id, sheet_name)
        working = _load_dataframe(art_dir, "working")
        imp_cells = self._load_imputed_cells(session_id, sheet_name=resolved_sheet, sess=sess)
        op_logs = self.db.get_operation_logs(session_id, sheet_name=db_key)
        raw_flags = self.db.get_flagged_issues(session_id, sheet_name=db_key)
        flag_objs = [FlaggedIssue.model_validate(f) for f in raw_flags]
        sheet_meta = (
            self._load_sheets_meta(session_id).get(str(resolved_sheet))
            if (resolved_sheet and resolved_sheet != sess.get("sheet_name"))
            else None
        )
        protected: Set[str] = set(
            sheet_meta.get("protected_columns", [])
            if sheet_meta
            else json.loads(sess.get("protected_columns_json") or "[]")
        )

        next_step = max((int(l.get("step_index") or 0) for l in op_logs), default=0) + 1
        delta: Optional[Dict[str, Any]] = None

        def _exec_manual(planned_op: PlannedOperation) -> Tuple[pd.DataFrame, Dict[str, Dict[str, str]], List[OperationLogEntry], List[FlaggedIssue]]:
            imp_copy = {k: dict(v) for k, v in imp_cells.items()}
            res_df, res_logs, res_flags = execute_operations(
                working,
                [planned_op],
                protected_columns=protected,
                existing_flags=[f.model_copy() for f in flag_objs],
                imputed_cells=imp_copy,
            )
            if res_logs and res_logs[0].status == "failed":
                raise ValueError(res_logs[0].validation_result)
            res_imp = dict(res_df.attrs.get("imputed_cells") or {})
            return res_df, res_imp, res_logs, res_flags

        if req.op == "set_cell_value":
            if not req.column or req.column not in working.columns:
                raise ValueError("Target column not found.")
            if req.row_index is None or req.row_index < 0 or req.row_index >= len(working):
                raise ValueError(f"Row index {req.row_index} is out of bounds.")
            col = req.column
            pos = int(req.row_index)
            label_idx = working.index[pos]
            old_val_enc = _serialize_df_cell(working.at[label_idx, col])
            old_imp = imp_cells.get(col, {}).get(str(label_idx))
            col_dtype_before = str(working[col].dtype)

            planned = PlannedOperation(
                operation="set_cell_value",
                target_columns=[col],
                params={"row_index": pos, "value": req.value},
                safety_tier="SAFE_AUTOMATIC",
                reason=f"Manual edit at row {pos + 1}, column '{col}'.",
                risk_level="safe",
            )
            new_df, new_imp, new_logs, new_flags = _exec_manual(planned)
            if not new_logs or int(new_logs[0].affected_count or 0) == 0:
                return self.build_session_overview(session_id, sheet_name=resolved_sheet)

            new_val_enc = _serialize_df_cell(new_df.at[label_idx, col])
            new_imp_val = new_imp.get(col, {}).get(str(label_idx))
            if old_val_enc == new_val_enc and old_imp == new_imp_val:
                return self.build_session_overview(session_id, sheet_name=resolved_sheet)

            entry = new_logs[0]
            entry.step_index = next_step
            entry.selected_method = "manual_edit"
            entry_dict = entry.model_dump()
            delta = {
                "op_type": "set_cell_value",
                "col_dtypes_before": {col: col_dtype_before},
                "col_dtypes_after": {col: str(new_df[col].dtype)},
                "cells": [
                    {
                        "col": col,
                        "label": _serialize_df_cell(label_idx),
                        "before": old_val_enc,
                        "after": new_val_enc,
                        "imputed_before": old_imp,
                        "imputed_after": new_imp_val,
                    }
                ],
                "op_log": entry_dict,
            }

        elif req.op == "replace_values":
            target_cols = [req.column] if req.column else list(working.columns)
            for c in target_cols:
                if c not in working.columns:
                    raise ValueError(f"Column '{c}' not found.")
            row_labels = (
                [working.index[i] for i in req.row_indices if 0 <= i < len(working)]
                if req.row_indices is not None
                else None
            )
            col_dtypes_before = {c: str(working[c].dtype) for c in target_cols}
            planned = PlannedOperation(
                operation="replace_values",
                target_columns=target_cols,
                params={
                    "old_value": req.old_value,
                    "new_value": req.new_value,
                    "case_sensitive": req.case_sensitive,
                    "row_indices": row_labels,
                },
                safety_tier="SAFE_AUTOMATIC",
                reason=f"Manual bulk replace '{req.old_value}' -> '{req.new_value}' in {', '.join(target_cols)}.",
                risk_level="safe",
            )
            new_df, new_imp, new_logs, new_flags = _exec_manual(planned)
            if not new_logs or int(new_logs[0].affected_count or 0) == 0:
                return self.build_session_overview(session_id, sheet_name=resolved_sheet)

            changed_cells: List[Dict[str, Any]] = []
            for c in target_cols:
                old_s = working[c]
                new_s = new_df[c]
                diff_mask = old_s.isna() != new_s.isna()
                present = old_s.notna() & new_s.notna()
                diff_mask |= present & old_s.ne(new_s).fillna(False)
                imp_b_col = imp_cells.get(c, {})
                imp_a_col = new_imp.get(c, {})
                diff_labels = set(working.index[diff_mask.fillna(False)].tolist())
                for lbl_str in set(imp_b_col.keys()) ^ set(imp_a_col.keys()):
                    for idx_cand in working.index:
                        if str(idx_cand) == lbl_str:
                            diff_labels.add(idx_cand)
                            break
                for lbl in diff_labels:
                    changed_cells.append(
                        {
                            "col": c,
                            "label": _serialize_df_cell(lbl),
                            "before": _serialize_df_cell(working.at[lbl, c]),
                            "after": _serialize_df_cell(new_df.at[lbl, c]),
                            "imputed_before": imp_b_col.get(str(lbl)),
                            "imputed_after": imp_a_col.get(str(lbl)),
                        }
                    )

            if not changed_cells:
                return self.build_session_overview(session_id, sheet_name=resolved_sheet)

            entry = new_logs[0]
            entry.step_index = next_step
            entry.selected_method = "manual_edit"
            entry_dict = entry.model_dump()
            delta = {
                "op_type": "replace_values",
                "col_dtypes_before": col_dtypes_before,
                "col_dtypes_after": {c: str(new_df[c].dtype) for c in target_cols},
                "cells": changed_cells,
                "op_log": entry_dict,
            }

        elif req.op == "rename_column":
            if not req.column or req.column not in working.columns:
                raise ValueError("Target column not found.")
            new_name = str(req.new_name or "").strip()
            if not new_name:
                raise ValueError("New column name is required.")
            old_name = req.column
            if new_name.lower() in {"*", "__index_level_0__", "__pos__", "__sort__"} or new_name.lower().startswith("__dj_"):
                raise ValueError("Choose a different column name. This name is reserved.")
            if any(c != old_name and c.lower() == new_name.lower() for c in working.columns):
                raise ValueError(f"Column '{new_name}' already exists.")
            if old_name == new_name:
                return self.build_session_overview(session_id, sheet_name=resolved_sheet)

            planned = PlannedOperation(
                operation="rename_column",
                target_columns=[old_name],
                params={"new_name": new_name},
                safety_tier="SAFE_AUTOMATIC",
                reason=f"Manual column rename '{old_name}' -> '{new_name}'.",
                risk_level="safe",
            )
            new_df, new_imp, new_logs, new_flags = _exec_manual(planned)
            if not new_logs or int(new_logs[0].affected_count or 0) == 0:
                return self.build_session_overview(session_id, sheet_name=resolved_sheet)

            if old_name in protected:
                protected.remove(old_name)
                protected.add(new_name)
            entry = new_logs[0]
            entry.step_index = next_step
            entry.selected_method = "manual_edit"
            entry_dict = entry.model_dump()
            delta = {
                "op_type": "rename_column",
                "old_name": old_name,
                "new_name": new_name,
                "op_log": entry_dict,
            }

        elif req.op == "delete_rows":
            pos_list = sorted({int(i) for i in (req.row_indices or []) if 0 <= int(i) < len(working)})
            if not pos_list:
                raise ValueError("No valid row indices specified for deletion.")
            col_names = [str(c) for c in working.columns]
            col_dtypes = {str(c): str(working[c].dtype) for c in working.columns}
            deleted_rows: List[Dict[str, Any]] = []
            for pos in pos_list:
                lbl = working.index[pos]
                deleted_rows.append(
                    {
                        "pos": pos,
                        "label": _serialize_df_cell(lbl),
                        "values": {
                            col: _serialize_df_cell(working.iat[pos, ci])
                            for ci, col in enumerate(col_names)
                        },
                        "imputed": {
                            col: imp_cells[col][str(lbl)]
                            for col in imp_cells
                            if str(lbl) in imp_cells[col]
                        },
                    }
                )
            flags_before = [f.model_dump() for f in flag_objs]

            planned = PlannedOperation(
                operation="delete_rows",
                target_columns=["*"],
                params={"row_indices": pos_list},
                safety_tier="DESTRUCTIVE",
                reason=f"Manual deletion of {len(pos_list)} row(s).",
                risk_level="review_only",
            )
            new_df, new_imp, new_logs, new_flags = _exec_manual(planned)
            if not new_logs or int(new_logs[0].affected_count or 0) == 0:
                return self.build_session_overview(session_id, sheet_name=resolved_sheet)

            entry = new_logs[0]
            entry.step_index = next_step
            entry.selected_method = "manual_edit"
            entry_dict = entry.model_dump()
            flags_after = [f.model_dump() for f in new_flags]
            delta = {
                "op_type": "delete_rows",
                "columns": col_names,
                "col_dtypes": col_dtypes,
                "deleted_rows": deleted_rows,
                "flags_before": flags_before,
                "flags_after": flags_after,
                "op_log": entry_dict,
            }
        else:
            raise ValueError(f"Unsupported manual operation: {req.op}")

        op_logs.append(delta["op_log"])
        flag_dicts = [f.model_dump() for f in new_flags]
        if req.op in {"set_cell_value", "replace_values"} and flag_dicts:
            # Flags use working row positions. After deduplication these may differ
            # from the index labels used by the cell and imputation deltas.
            resolved_flags = []
            active_flags = []
            for index, flag in enumerate(flag_dicts):
                pos, col = flag["row_index"], flag["column"]
                if (
                    pos is not None
                    and 0 <= pos < len(working)
                    and col in working.columns
                    and (req.column is None or col == req.column)
                    and (req.op != "set_cell_value" or pos == req.row_index)
                ):
                    # Compare stored values after coercion, so confirming an estimate
                    # or entering an equivalent number does not dismiss a warning.
                    before = to_json_safe(working[col].iat[pos])
                    after = to_json_safe(new_df[col].iat[pos])
                    if self._grid_values_differ(before, after) and self._grid_values_differ(
                        flag["original_value"], after
                    ):
                        resolved_flags.append((index, flag))
                        continue
                active_flags.append(flag)
            if resolved_flags:
                delta["resolved_flags"] = resolved_flags
                flag_dicts = active_flags
        self.db.clear_manual_stack(session_id, "redo", sheet_name=db_key)
        self.db.push_manual_delta(session_id, "undo", req.op, delta, _now_iso(), sheet_name=db_key)
        return self._refresh_session_after_manual_mutation(
            session_id,
            new_df,
            new_imp,
            op_logs,
            flag_dicts,
            protected,
            sheet_name=resolved_sheet,
        )

    def _replay_manual_delta(
        self, session_id: str, direction: str, sheet_name: Optional[str] = None
    ) -> SessionOverview:
        """Undo or redo the latest manual operation using the SQLite delta stack."""
        sess, resolved_sheet, db_key, art_dir = self._resolve_sheet_context(session_id, sheet_name)
        source_stack = "undo" if direction == "undo" else "redo"
        dest_stack = "redo" if direction == "undo" else "undo"
        record = self.db.pop_manual_delta(session_id, source_stack, sheet_name=db_key)
        if not record:
            raise ValueError(f"Nothing to {direction}.")

        delta = record["delta"]
        op_type = record["op_type"]
        reverse = direction == "undo"

        working = _load_dataframe(art_dir, "working")
        imp_cells = self._load_imputed_cells(session_id, sheet_name=resolved_sheet, sess=sess)
        op_logs = self.db.get_operation_logs(session_id, sheet_name=db_key)
        flags = self.db.get_flagged_issues(session_id, sheet_name=db_key)
        sheet_meta = (
            self._load_sheets_meta(session_id).get(str(resolved_sheet))
            if (resolved_sheet and resolved_sheet != sess.get("sheet_name"))
            else None
        )
        protected: Set[str] = set(
            sheet_meta.get("protected_columns", [])
            if sheet_meta
            else json.loads(sess.get("protected_columns_json") or "[]")
        )

        if op_type in {"set_cell_value", "replace_values"}:
            self._apply_cell_delta(working, imp_cells, delta, reverse=reverse)
            # Restore only this edit's flags, preserving independent dismissals.
            resolved = delta.get("resolved_flags", [])
            if reverse:
                for index, flag in resolved:
                    flags.insert(index, flag)
            elif resolved:
                resolved_ids = {flag["id"] for _, flag in resolved}
                # A user may have explicitly dismissed a restored flag before redo.
                delta["resolved_flags"] = [
                    (index, flag) for index, flag in enumerate(flags) if flag["id"] in resolved_ids
                ]
                flags = [flag for flag in flags if flag["id"] not in resolved_ids]
        elif op_type == "rename_column":
            src_col = delta["new_name"] if reverse else delta["old_name"]
            dst_col = delta["old_name"] if reverse else delta["new_name"]
            if src_col in working.columns:
                working = working.rename(columns={src_col: dst_col})
            if src_col in imp_cells:
                imp_cells[dst_col] = imp_cells.pop(src_col)
            for fl in flags:
                if fl.get("column") == src_col:
                    fl["column"] = dst_col
            if src_col in protected:
                protected.remove(src_col)
                protected.add(dst_col)
        elif op_type == "delete_rows":
            # A dismissal made since the last replay must survive both directions.
            source = "flags_after" if reverse else "flags_before"
            dismissed = {f["id"] for f in delta[source]} - {f["id"] for f in flags}
            for key in ("flags_before", "flags_after"):
                delta[key] = [f for f in delta[key] if f["id"] not in dismissed]
            if reverse:
                deleted_map = {int(d["pos"]): d for d in delta.get("deleted_rows", [])}
                cols = delta.get("columns") or list(working.columns)
                total_len = len(working) + len(deleted_map)
                rebuilt_rows: List[Dict[str, Any]] = []
                rebuilt_idx: List[Any] = []
                rem_ptr = 0
                for pos in range(total_len):
                    if pos in deleted_map:
                        d_item = deleted_map[pos]
                        lbl = _deserialize_df_cell(d_item["label"])
                        row_vals = {
                            c: _deserialize_df_cell(enc)
                            for c, enc in d_item["values"].items()
                        }
                        rebuilt_idx.append(lbl)
                        rebuilt_rows.append(row_vals)
                        for col, tag in (d_item.get("imputed") or {}).items():
                            imp_cells.setdefault(col, {})[str(lbl)] = tag
                    else:
                        rebuilt_idx.append(working.index[rem_ptr])
                        rebuilt_rows.append(working.iloc[rem_ptr].to_dict())
                        rem_ptr += 1
                working = pd.DataFrame(rebuilt_rows, index=pd.Index(rebuilt_idx, name=working.index.name), columns=cols)
                for col, dt_str in (delta.get("col_dtypes") or {}).items():
                    if col in working.columns:
                        working[col] = _restore_series_dtype(working[col], dt_str)
                flags = list(delta.get("flags_before") or [])
            else:
                del_positions = {int(d["pos"]) for d in delta.get("deleted_rows", [])}
                keep_mask = [i not in del_positions for i in range(len(working))]
                for pos in del_positions:
                    if 0 <= pos < len(working):
                        lbl_str = str(working.index[pos])
                        for col in list(imp_cells.keys()):
                            imp_cells[col].pop(lbl_str, None)
                            if not imp_cells[col]:
                                imp_cells.pop(col, None)
                working = working.loc[keep_mask].copy()
                flags = list(delta.get("flags_after") or [])
        else:
            raise ValueError(f"Cannot {direction} unsupported operation '{op_type}'.")

        op_log = delta.get("op_log")
        if isinstance(op_log, dict):
            if reverse:
                op_logs = self._remove_log_entry(op_logs, op_log)
            else:
                op_logs.append(op_log)

        self.db.push_manual_delta(
            session_id, dest_stack, op_type, delta, record.get("created_at") or _now_iso(), sheet_name=db_key
        )
        return self._refresh_session_after_manual_mutation(
            session_id,
            working,
            imp_cells,
            op_logs,
            flags,
            protected,
            sheet_name=resolved_sheet,
        )

    def undo_manual_operation(
        self, session_id: str, sheet_name: Optional[str] = None
    ) -> SessionOverview:
        return self._replay_manual_delta(session_id, "undo", sheet_name=sheet_name)

    def redo_manual_operation(
        self, session_id: str, sheet_name: Optional[str] = None
    ) -> SessionOverview:
        return self._replay_manual_delta(session_id, "redo", sheet_name=sheet_name)

    def dismiss_flag(
        self, session_id: str, flag_id: str, sheet_name: Optional[str] = None
    ) -> SessionOverview:
        _, resolved_sheet, db_key, _ = self._resolve_sheet_context(session_id, sheet_name)
        removed = self.db.delete_flagged_issue(session_id, flag_id, sheet_name=db_key)
        if removed is None:
            raise FileNotFoundError(f"Flag '{flag_id}' not found.")
        return self._refresh_after_flag_dismissal(session_id, resolved_sheet)

    def dismiss_all_flags(
        self, session_id: str, sheet_name: Optional[str] = None
    ) -> SessionOverview:
        _, resolved_sheet, db_key, _ = self._resolve_sheet_context(session_id, sheet_name)
        self.db.replace_flagged_issues(session_id, [], sheet_name=db_key)
        return self._refresh_after_flag_dismissal(session_id, resolved_sheet)

    def _refresh_after_flag_dismissal(
        self, session_id: str, sheet_name: Optional[str]
    ) -> SessionOverview:
        sess, resolved_sheet, db_key, art_dir = self._resolve_sheet_context(session_id, sheet_name)
        working = _load_dataframe(art_dir, "working")
        imp_cells = self._load_imputed_cells(session_id, sheet_name=resolved_sheet, sess=sess)
        flags = self.db.get_flagged_issues(session_id, sheet_name=db_key)
        all_sheets_meta = self._load_sheets_meta(session_id)
        is_secondary = bool(resolved_sheet and resolved_sheet != sess.get("sheet_name"))
        sheet_meta = all_sheets_meta.get(str(resolved_sheet)) if is_secondary else None

        protected: Set[str] = set(
            sheet_meta.get("protected_columns", [])
            if sheet_meta
            else json.loads(sess.get("protected_columns_json") or "[]")
        )
        orig_rows_count = int(
            sheet_meta.get("original_rows") if sheet_meta else (sess.get("original_rows") or len(working))
        )
        orig_cols_count = int(
            sheet_meta.get("original_cols") if sheet_meta else (sess.get("original_cols") or len(working.columns))
        )
        verification_proof = verify_cleaning_contract(
            working,
            original_rows=orig_rows_count,
            original_cols=orig_cols_count,
            residual_flags=flags,
            protected_columns=protected,
        )
        logs = self.db.get_operation_logs(session_id, sheet_name=db_key)
        profile = profile_dataframe(
            working, max_sample_rows=0, imputed_cells=sum(len(v) for v in imp_cells.values()),
            imputed_map=self._imputed_sets(imp_cells),
        )
        questions = build_schema_suggestions(
            profile, operation_logs=logs, flagged_issues=flags, imputed_cells=imp_cells,
        )
        self._build_and_save_grid_meta(
            art_dir,
            operation_logs=logs,
            after_profile=profile,
            working_path=_resolve_df_file(art_dir, "working"),
            orig_path=_resolve_df_file(art_dir, "original"),
            imputed_cells_map=imp_cells,
            flags=flags,
            working_df=working,
        )
        if sheet_meta is not None:
            sheet_meta["suggested_questions"] = questions
            sheet_meta["verification_proof"] = verification_proof
            all_sheets_meta[str(resolved_sheet)] = sheet_meta
            self._save_sheets_meta(session_id, all_sheets_meta)
        else:
            self.db.update_session(
                session_id,
                suggested_questions_json=json.dumps(questions),
                verification_proof_json=json.dumps(verification_proof),
            )
        return self.build_session_overview(session_id, sheet_name=resolved_sheet)

    def dismiss_abbreviation(
        self, session_id: str, suggestion_id: str, sheet_name: Optional[str] = None
    ) -> SessionOverview:
        _, resolved_sheet, db_key, _ = self._resolve_sheet_context(session_id, sheet_name)
        stored_id = f"{db_key}::{suggestion_id}" if db_key else suggestion_id
        self.db.add_dismissed_abbreviation(session_id, stored_id, _now_iso())
        cache_id = f"{session_id}::{db_key}" if db_key else session_id
        self._abbr_cache.pop(cache_id, None)
        return self.build_session_overview(session_id, sheet_name=resolved_sheet)
