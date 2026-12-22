"""SQLite persistence for cleaning sessions, logs, flagged issues, chat messages, and undo/redo metadata."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple


DEFAULT_CLIENT_ID = "default"

_STACK_TABLES = {
    "undo": "manual_undo_stack",
    "redo": "manual_redo_stack",
}


class Database:
    """Lightweight SQLite store for session metadata and history."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    client_id TEXT DEFAULT 'default',
                    dataset_name TEXT NOT NULL,
                    original_format TEXT NOT NULL,
                    sheet_name TEXT,
                    sheets_json TEXT DEFAULT '[]',
                    recipe_json TEXT DEFAULT '',
                    upload_date TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage_index INTEGER DEFAULT 0,
                    stage_name TEXT DEFAULT 'Queued',
                    progress_pct INTEGER DEFAULT 0,
                    original_rows INTEGER DEFAULT 0,
                    original_cols INTEGER DEFAULT 0,
                    cleaned_rows INTEGER DEFAULT 0,
                    cleaned_cols INTEGER DEFAULT 0,
                    transformations_count INTEGER DEFAULT 0,
                    quality_score_before REAL DEFAULT 0.0,
                    quality_score_after REAL DEFAULT 0.0,
                    ai_mode TEXT DEFAULT 'pending',
                    ai_provider TEXT DEFAULT 'groq',
                    ai_model TEXT DEFAULT '',
                    ai_notice TEXT DEFAULT '',
                    domain TEXT DEFAULT '',
                    ai_summary TEXT DEFAULT '',
                    column_semantics_json TEXT DEFAULT '{}',
                    protected_columns_json TEXT DEFAULT '[]',
                    before_quality_json TEXT DEFAULT '{}',
                    after_quality_json TEXT DEFAULT '{}',
                    verification_proof_json TEXT DEFAULT '{}',
                    suggested_questions_json TEXT DEFAULT '[]',
                    telemetry_json TEXT DEFAULT '{}',
                    error_message TEXT
                );

                CREATE TABLE IF NOT EXISTS operation_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    sheet_name TEXT DEFAULT '',
                    step_index INTEGER NOT NULL,
                    detected_issue TEXT NOT NULL,
                    affected_column TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    affected_count INTEGER NOT NULL,
                    selected_method TEXT,
                    before_samples_json TEXT NOT NULL,
                    after_samples_json TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    validation_result TEXT NOT NULL,
                    status TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS flagged_issues (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    sheet_name TEXT DEFAULT '',
                    row_index INTEGER,
                    column_name TEXT NOT NULL,
                    issue_type TEXT NOT NULL,
                    original_value_json TEXT,
                    message TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    category TEXT DEFAULT 'needs_review',
                    plain_english TEXT DEFAULT '',
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    meta_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS manual_undo_stack (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    sheet_name TEXT DEFAULT '',
                    op_type TEXT NOT NULL,
                    delta_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS manual_redo_stack (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    sheet_name TEXT DEFAULT '',
                    op_type TEXT NOT NULL,
                    delta_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS dismissed_abbreviations (
                    session_id TEXT NOT NULL,
                    suggestion_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, suggestion_id),
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );
                """
            )
            # Lightweight schema migration for existing SQLite databases
            cols = {r[1] for r in conn.execute("PRAGMA table_info(sessions)").fetchall()}
            if "client_id" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN client_id TEXT DEFAULT 'default'")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_client_date ON sessions(client_id, upload_date DESC)"
            )
            if "suggested_questions_json" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN suggested_questions_json TEXT DEFAULT '[]'")
            if "verification_proof_json" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN verification_proof_json TEXT DEFAULT '{}'")
            if "telemetry_json" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN telemetry_json TEXT DEFAULT '{}'")
            if "sheets_json" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN sheets_json TEXT DEFAULT '[]'")
            if "recipe_json" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN recipe_json TEXT DEFAULT ''")
            log_cols = {r[1] for r in conn.execute("PRAGMA table_info(operation_logs)").fetchall()}
            if "selected_method" not in log_cols:
                conn.execute("ALTER TABLE operation_logs ADD COLUMN selected_method TEXT")
            if "sheet_name" not in log_cols:
                conn.execute("ALTER TABLE operation_logs ADD COLUMN sheet_name TEXT DEFAULT ''")
            flag_cols = {r[1] for r in conn.execute("PRAGMA table_info(flagged_issues)").fetchall()}
            if "category" not in flag_cols:
                conn.execute("ALTER TABLE flagged_issues ADD COLUMN category TEXT DEFAULT 'needs_review'")
            if "plain_english" not in flag_cols:
                conn.execute("ALTER TABLE flagged_issues ADD COLUMN plain_english TEXT DEFAULT ''")
            if "sheet_name" not in flag_cols:
                conn.execute("ALTER TABLE flagged_issues ADD COLUMN sheet_name TEXT DEFAULT ''")
            for tbl in ("manual_undo_stack", "manual_redo_stack"):
                t_cols = {r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
                if "sheet_name" not in t_cols:
                    conn.execute(f"ALTER TABLE {tbl} ADD COLUMN sheet_name TEXT DEFAULT ''")

    def create_session(self, record: Dict[str, Any]) -> None:
        rec = dict(record)
        rec.setdefault("client_id", DEFAULT_CLIENT_ID)
        rec.setdefault("sheets_json", "[]")
        rec.setdefault("recipe_json", "")
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, client_id, dataset_name, original_format, sheet_name, sheets_json, recipe_json, upload_date,
                    status, stage_index, stage_name, progress_pct,
                    original_rows, original_cols, ai_mode, ai_provider, ai_model, ai_notice
                ) VALUES (
                    :session_id, :client_id, :dataset_name, :original_format, :sheet_name, :sheets_json, :recipe_json, :upload_date,
                    :status, :stage_index, :stage_name, :progress_pct,
                    :original_rows, :original_cols, :ai_mode, :ai_provider, :ai_model, :ai_notice
                )
                """,
                rec,
            )

    def update_session(self, session_id: str, **fields: Any) -> None:
        if not fields:
            return
        assignments = ", ".join(f"{k} = :{k}" for k in fields)
        fields["session_id"] = session_id
        with self.connect() as conn:
            conn.execute(f"UPDATE sessions SET {assignments} WHERE session_id = :session_id", fields)

    def get_session(self, session_id: str, client_id: str = DEFAULT_CLIENT_ID) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ? AND client_id = ?", (session_id, client_id)
            ).fetchone()
            return dict(row) if row else None

    def get_session_internal(self, session_id: str) -> Optional[Dict[str, Any]]:
        """For background processing and operations after the API has checked ownership."""
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
            return dict(row) if row else None

    def list_sessions(self, client_id: str = DEFAULT_CLIENT_ID) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions WHERE client_id = ? ORDER BY upload_date DESC", (client_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    def list_sessions_for_cleanup(self) -> List[Dict[str, Any]]:
        """Expiry runs across all browsers and only needs the ID and upload time."""
        with self.connect() as conn:
            return [dict(r) for r in conn.execute("SELECT session_id, upload_date FROM sessions")]

    def delete_session(self, session_id: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM operation_logs WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM flagged_issues WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM manual_undo_stack WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM manual_redo_stack WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM dismissed_abbreviations WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))

    def add_operation_log(self, session_id: str, entry: Dict[str, Any], sheet_name: str = "") -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO operation_logs (
                    session_id, sheet_name, step_index, detected_issue, affected_column, operation,
                    affected_count, selected_method, before_samples_json, after_samples_json,
                    reason, validation_result, status, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    sheet_name or "",
                    entry["step_index"],
                    entry["detected_issue"],
                    entry["affected_column"],
                    entry["operation"],
                    entry["affected_count"],
                    entry.get("selected_method"),
                    json.dumps(entry.get("before_samples", []), default=str),
                    json.dumps(entry.get("after_samples", []), default=str),
                    entry["reason"],
                    entry["validation_result"],
                    entry["status"],
                    entry["timestamp"],
                ),
            )

    def get_operation_logs(self, session_id: str, sheet_name: str = "") -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM operation_logs WHERE session_id = ? AND COALESCE(sheet_name, '') = ? ORDER BY id ASC",
                (session_id, sheet_name or ""),
            ).fetchall()
            result = []
            for r in rows:
                d = dict(r)
                d["before_samples"] = json.loads(d.pop("before_samples_json") or "[]")
                d["after_samples"] = json.loads(d.pop("after_samples_json") or "[]")
                result.append(d)
            return result

    def replace_operation_logs(
        self, session_id: str, entries: List[Dict[str, Any]], sheet_name: str = ""
    ) -> None:
        sk = sheet_name or ""
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM operation_logs WHERE session_id = ? AND COALESCE(sheet_name, '') = ?",
                (session_id, sk),
            )
            for entry in entries:
                conn.execute(
                    """
                    INSERT INTO operation_logs (
                        session_id, sheet_name, step_index, detected_issue, affected_column, operation,
                        affected_count, selected_method, before_samples_json, after_samples_json,
                        reason, validation_result, status, timestamp
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        sk,
                        entry["step_index"],
                        entry["detected_issue"],
                        entry["affected_column"],
                        entry["operation"],
                        entry["affected_count"],
                        entry.get("selected_method"),
                        json.dumps(entry.get("before_samples", []), default=str),
                        json.dumps(entry.get("after_samples", []), default=str),
                        entry["reason"],
                        entry["validation_result"],
                        entry["status"],
                        entry["timestamp"],
                    ),
                )

    def replace_flagged_issues(
        self, session_id: str, issues: List[Dict[str, Any]], sheet_name: str = ""
    ) -> None:
        sk = sheet_name or ""
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM flagged_issues WHERE session_id = ? AND COALESCE(sheet_name, '') = ?",
                (session_id, sk),
            )
            for issue in issues:
                conn.execute(
                    """
                    INSERT INTO flagged_issues (
                        id, session_id, sheet_name, row_index, column_name, issue_type,
                        original_value_json, message, severity, category, plain_english
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        issue["id"],
                        session_id,
                        sk,
                        issue.get("row_index"),
                        issue["column"],
                        issue["issue_type"],
                        json.dumps(issue.get("original_value"), default=str),
                        issue["message"],
                        issue.get("severity", "warning"),
                        issue.get("category", "needs_review"),
                        issue.get("plain_english", ""),
                    ),
                )

    def get_flagged_issues(self, session_id: str, sheet_name: str = "") -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM flagged_issues WHERE session_id = ? AND COALESCE(sheet_name, '') = ?",
                (session_id, sheet_name or ""),
            ).fetchall()
            result = []
            for r in rows:
                d = dict(r)
                itype = str(d.get("issue_type") or "")
                cat = d.get("category")
                if not cat:
                    if itype in {"statistical_outlier", "multivariate_anomaly", "near_duplicate"}:
                        cat = "kept_as_is"
                    elif itype.startswith("safety_") or itype in {
                        "protected_column", "mixed_currencies", "lossy_numeric_cast_refused",
                        "lossy_date_cast_refused", "protected_imputation_skipped", "high_missingness",
                    }:
                        cat = "protected_skip"
                    else:
                        cat = "needs_review"
                result.append(
                    {
                        "id": d["id"],
                        "row_index": d["row_index"],
                        "column": d["column_name"],
                        "issue_type": itype,
                        "original_value": json.loads(d["original_value_json"]) if d["original_value_json"] else None,
                        "message": d["message"],
                        "severity": d["severity"],
                        "category": cat,
                        "plain_english": d.get("plain_english") or d["message"],
                    }
                )
            return result

    def add_chat_message(
        self, session_id: str, role: str, content: str, meta: Optional[Dict[str, Any]] = None, created_at: str = ""
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_messages (session_id, role, content, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, role, content, json.dumps(meta or {}, default=str), created_at),
            )

    def get_chat_messages(self, session_id: str) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
            out = []
            for r in rows:
                out.append(
                    {
                        "id": r["id"],
                        "role": r["role"],
                        "content": r["content"],
                        "meta": json.loads(r["meta_json"] or "{}"),
                        "created_at": r["created_at"],
                    }
                )
            return out

    def push_manual_delta(
        self,
        session_id: str,
        stack: str,
        op_type: str,
        delta: Dict[str, Any],
        created_at: str = "",
        sheet_name: str = "",
    ) -> int:
        table = _STACK_TABLES.get(stack)
        if table is None:
            raise ValueError(f"Unsupported manual stack: {stack}")
        with self.connect() as conn:
            cur = conn.execute(
                f"INSERT INTO {table} (session_id, sheet_name, op_type, delta_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (session_id, sheet_name or "", op_type, json.dumps(delta, default=str), created_at),
            )
            return int(cur.lastrowid or 0)

    def pop_manual_delta(
        self, session_id: str, stack: str, sheet_name: str = ""
    ) -> Optional[Dict[str, Any]]:
        table = _STACK_TABLES.get(stack)
        if table is None:
            raise ValueError(f"Unsupported manual stack: {stack}")
        sk = sheet_name or ""
        with self.connect() as conn:
            row = conn.execute(
                f"SELECT id, op_type, delta_json, created_at FROM {table} WHERE session_id = ? AND COALESCE(sheet_name, '') = ? ORDER BY id DESC LIMIT 1",
                (session_id, sk),
            ).fetchone()
            if not row:
                return None
            conn.execute(f"DELETE FROM {table} WHERE id = ?", (row["id"],))
            return {
                "id": row["id"],
                "op_type": row["op_type"],
                "delta": json.loads(row["delta_json"] or "{}"),
                "created_at": row["created_at"],
            }

    def clear_manual_stack(self, session_id: str, stack: str = "redo", sheet_name: str = "") -> None:
        table = _STACK_TABLES.get(stack)
        if table is None:
            raise ValueError(f"Unsupported manual stack: {stack}")
        with self.connect() as conn:
            conn.execute(
                f"DELETE FROM {table} WHERE session_id = ? AND COALESCE(sheet_name, '') = ?",
                (session_id, sheet_name or ""),
            )

    def get_manual_stack_counts(self, session_id: str, sheet_name: str = "") -> Tuple[int, int]:
        sk = sheet_name or ""
        with self.connect() as conn:
            undo_row = conn.execute(
                "SELECT COUNT(*) AS c FROM manual_undo_stack WHERE session_id = ? AND COALESCE(sheet_name, '') = ?",
                (session_id, sk),
            ).fetchone()
            redo_row = conn.execute(
                "SELECT COUNT(*) AS c FROM manual_redo_stack WHERE session_id = ? AND COALESCE(sheet_name, '') = ?",
                (session_id, sk),
            ).fetchone()
            return (
                int(undo_row["c"] if undo_row else 0),
                int(redo_row["c"] if redo_row else 0),
            )

    def delete_flagged_issue(self, session_id: str, flag_id: str, sheet_name: str = "") -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM flagged_issues WHERE session_id = ? AND id = ? AND COALESCE(sheet_name, '') = ?",
                (session_id, flag_id, sheet_name),
            ).fetchone()
            if not row:
                return None
            conn.execute(
                "DELETE FROM flagged_issues WHERE session_id = ? AND id = ? AND COALESCE(sheet_name, '') = ?",
                (session_id, flag_id, sheet_name),
            )
            d = dict(row)
            return {
                "id": d["id"],
                "row_index": d["row_index"],
                "column": d["column_name"],
                "issue_type": str(d.get("issue_type") or ""),
                "original_value": json.loads(d["original_value_json"]) if d["original_value_json"] else None,
                "message": d["message"],
                "severity": d["severity"],
                "category": d.get("category") or "needs_review",
                "plain_english": d.get("plain_english") or d["message"],
            }

    def add_dismissed_abbreviation(self, session_id: str, suggestion_id: str, created_at: str = "") -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO dismissed_abbreviations (session_id, suggestion_id, created_at) VALUES (?, ?, ?)",
                (session_id, suggestion_id, created_at),
            )

    def get_dismissed_abbreviations(self, session_id: str) -> Set[str]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT suggestion_id FROM dismissed_abbreviations WHERE session_id = ?",
                (session_id,),
            ).fetchall()
            return {str(r["suggestion_id"]) for r in rows}
