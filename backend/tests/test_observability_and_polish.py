"""Tests for structured AI telemetry, /api/metrics, DB migration, and final universal polish."""

from __future__ import annotations

import io
import json
import sqlite3
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict

import httpx
import openpyxl
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.ai_provider import AIOrchestrator
from app.config import Settings
from app.database import Database
from app.main import app
from app.models import CleaningPlan, DatasetProfile, PlannedOperation
from app.operations import execute_operations
from app.orchestrator import SessionManager
from app.profiler import _select_primary_xlsx_sheet, profile_dataframe
from app.stats_engine import build_schema_suggestions


def test_flag_questions_agree_with_distinct_rows_or_unlocated_items():
    profile = profile_dataframe(pd.DataFrame({"age": [-2, -5]}))
    for flags, expected in [
        ([{"row_index": 0}, {"row_index": 0}], "Why was 1 row flagged?"),
        ([{"row_index": 0}, {"row_index": 1}], "Why were 2 rows flagged?"),
        ([{"row_index": None}], "Why was 1 item flagged?"),
        ([{}, {}], "Why were 2 items flagged?"),
    ]:
        assert expected in build_schema_suggestions(profile, flagged_issues=flags)


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    storage_dir = tmp_path / "storage"
    db_path = storage_dir / "obs_test.db"
    test_settings = Settings(
        groq_api_key="",
        ai_api_key="",
        gemini_api_key="",
        openrouter_api_key="",
        storage_dir=str(storage_dir),
        database_path=str(db_path),
        max_file_size_mb=25,
        max_rows=100000,
    )
    test_db = Database(db_path)
    test_mgr = SessionManager(test_settings, test_db)

    import app.main as main_mod

    monkeypatch.setattr(main_mod, "settings", test_settings)
    monkeypatch.setattr(main_mod, "db", test_db)
    monkeypatch.setattr(main_mod, "manager", test_mgr)
    return test_mgr, test_db, test_settings


def _wait(client: TestClient, session_id: str, timeout: float = 20.0) -> Dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/sessions/{session_id}/status")
        assert r.status_code == 200
        d = r.json()
        if d["status"] in {"completed", "failed"}:
            return d
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for session {session_id}")


def test_sqlite_telemetry_migration_on_legacy_db(tmp_path: Path):
    """Legacy sessions survive schema upgrades and stay in the default client history."""
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY,
            dataset_name TEXT NOT NULL,
            original_format TEXT NOT NULL,
            sheet_name TEXT,
            upload_date TEXT NOT NULL,
            status TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO sessions VALUES ('legacy01', 'old.csv', 'csv', NULL, '2026-01-01', 'completed')"
    )
    conn.commit()
    conn.close()

    migrated = Database(db_path)
    with migrated.connect() as c:
        cols = {r[1] for r in c.execute("PRAGMA table_info(sessions)").fetchall()}
    assert "telemetry_json" in cols
    assert "verification_proof_json" in cols
    assert "client_id" in cols
    assert migrated.get_session("legacy01")["client_id"] == "default"
    assert migrated.list_sessions("browser-a") == []
    assert len(Database(db_path).list_sessions()) == 1


def test_telemetry_deterministic_overview_and_proof_report(isolated_env):
    """Deterministic run records PipelineTelemetry in SQLite, SessionOverview, and .md/.json Proof Reports."""
    client = TestClient(app)
    empty_metrics = client.get("/api/metrics").json()
    assert empty_metrics["total_datasets_cleaned"] == 0
    assert empty_metrics["average_quality_score_lift"] == 0.0
    assert empty_metrics["provider_fallback_rate"] == 0.0

    csv_data = (
        "emp_id,name,department,salary,hire_date\n"
        "E001,  alice  ,HR,\"$90,000\",2021-01-10\n"
        "E002,bob,it,\"$85,000\",10/02/2021\n"
        "E002,bob,it,\"$85,000\",10/02/2021\n"
        "E003,carol,IT,\"$95,000\",2022-05-01\n"
    ).encode("utf-8")

    sid = client.post("/api/sessions/upload", files={"file": ("tel_hr.csv", csv_data, "text/csv")}).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"

    ov = client.get(f"/api/sessions/{sid}").json()
    tel = ov["telemetry"]
    assert tel is not None
    assert tel["total_duration_ms"] > 0
    assert tel["llm_calls_count"] == 0
    assert tel["llm_total_latency_ms"] == 0.0
    assert tel["prompt_tokens"] == 0
    assert tel["completion_tokens"] == 0
    assert tel["provider_attempts"] == ["local_deterministic:fallback"]
    assert tel["pass1_ops_planned"] >= 1
    assert tel["pandera_checks_total"] > 0
    assert tel["pandera_checks_passed"] == tel["pandera_checks_total"]

    rep_json = client.get(f"/api/sessions/{sid}/report?format=json").json()
    assert rep_json["telemetry"] == tel

    rep_md = client.get(f"/api/sessions/{sid}/report?format=md")
    assert rep_md.status_code == 200
    assert "Pipeline Telemetry & Observability" in rep_md.text
    assert "local_deterministic:fallback" in rep_md.text


def test_llm_failover_usage_tokens_safety_gate_and_system_metrics(isolated_env, monkeypatch: pytest.MonkeyPatch):
    """Verify HTTP usage token tracking, char/4 fallback, provider failover telemetry, safety blocks, and /api/metrics."""
    mgr, _, test_settings = isolated_env
    test_settings.ai_provider = "groq"
    test_settings.groq_api_key = "gsk-fake"
    test_settings.gemini_api_key = "AIza-fake"
    mgr.ai = AIOrchestrator(test_settings)

    plan_payload = CleaningPlan(
        domain="Finance & Payroll",
        dataset_summary="Payroll table with risky/protected ops to test safety gate telemetry.",
        protected_columns=["emp_id"],
        operations=[
            PlannedOperation(
                operation="trim_whitespace",
                target_columns=["name"],
                safety_tier="SAFE_AUTOMATIC",
                reason="Trim names",
            ),
            PlannedOperation(
                operation="delete_rows",
                target_columns=[],
                params={"row_indices": [0]},
                safety_tier="SAFE_AUTOMATIC",  # Held by safety gate (+1)
                reason="Unsafe row deletion",
            ),
            PlannedOperation(
                operation="cast_numeric",
                target_columns=["emp_id"],
                safety_tier="SAFE_AUTOMATIC",  # Held by protected ID gate (+1)
                reason="Unsafe ID cast",
            ),
        ],
    ).model_dump_json()

    call_log = []

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, headers: Dict[str, str], json: Dict[str, Any]):
            call_log.append(url)
            req = httpx.Request("POST", url)
            if "groq.com" in url:
                return httpx.Response(429, request=req, json={"error": {"message": "Rate limited"}})
            # First Gemini call returns explicit API usage; any subsequent call omits usage to test char/4 fallback
            if len(call_log) == 2:
                return httpx.Response(
                    200,
                    request=req,
                    json={
                        "choices": [{"message": {"content": plan_payload}}],
                        "usage": {"prompt_tokens": 310, "completion_tokens": 90},
                    },
                )
            return httpx.Response(
                200,
                request=req,
                json={"choices": [{"message": {"content": plan_payload}}]},
            )

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    csv_ai = (
        "emp_id,name,salary\n"
        "001,  Alice ,\"$75,000\"\n"
        "002,  Bob ,\"$82,000\"\n"
    ).encode("utf-8")

    client = TestClient(app)
    sid1 = client.post("/api/sessions/upload", files={"file": ("payroll_ai.csv", csv_ai, "text/csv")}).json()["session_id"]
    st1 = _wait(client, sid1)
    assert st1["status"] == "completed"
    assert st1["ai_mode"] == "ai"

    ov1 = client.get(f"/api/sessions/{sid1}").json()
    tel1 = ov1["telemetry"]
    assert tel1["provider_attempts"] == ["groq:rate_limited", "gemini:success"]
    assert tel1["llm_calls_count"] == 2
    assert tel1["prompt_tokens"] == 310
    assert tel1["completion_tokens"] == 90
    assert tel1["llm_total_latency_ms"] >= 0.0
    assert tel1["pass1_ops_planned"] == 3
    assert tel1["safety_gate_blocked_count"] == 2

    # Second upload with char/4 fallback (no usage field returned) + runtime lossy cast block
    csv_lossy = (
        "item_id,amount\n"
        "I1,10\nI2,20\nI3,30\nI4,40\nI5,50\nI6,60\nI7,70\nI8,80\nI9,pending\nI10,waived\n"
    ).encode("utf-8")
    # Disable Groq/Gemini to test deterministic fallback on session 2 + runtime lossy block
    test_settings.groq_api_key = ""
    test_settings.gemini_api_key = ""
    mgr.ai = AIOrchestrator(test_settings)

    sid2 = client.post("/api/sessions/upload", files={"file": ("lossy.csv", csv_lossy, "text/csv")}).json()["session_id"]
    st2 = _wait(client, sid2)
    assert st2["status"] == "completed"
    ov2 = client.get(f"/api/sessions/{sid2}").json()
    assert ov2["telemetry"]["safety_gate_blocked_count"] >= 1  # >5% lossy cast refused

    # Aggregate GET /api/metrics across both sessions
    metrics = client.get("/api/metrics").json()
    assert metrics["total_datasets_cleaned"] == 2
    assert metrics["total_llm_tokens"] == 400
    assert metrics["total_prompt_tokens"] == 310
    assert metrics["total_completion_tokens"] == 90
    assert metrics["total_llm_calls"] == 2
    assert metrics["provider_fallback_rate"] == pytest.approx(0.5)
    assert metrics["safety_gate_block_count"] >= 3
    assert metrics["average_pipeline_latency_ms"] > 0.0
    assert metrics["average_quality_score_lift"] >= 0.0

    # Also test char/4 token fallback directly via OpenAICompatibleProvider._chat_json
    import asyncio
    from app.ai_provider import OpenAICompatibleProvider, collect_ai_telemetry

    prov = OpenAICompatibleProvider(
        test_settings, provider_name="gemini", api_key="k", base_url="https://example.com/v1", model="m"
    )
    orch_single = AIOrchestrator(test_settings)
    orch_single.providers = [prov]
    orch_single.provider = prov

    with collect_ai_telemetry() as bucket:
        from app.profiler import profile_dataframe

        prof = profile_dataframe(pd.DataFrame({"a": [" 1 ", " 2 "]}))
        asyncio.run(orch_single.plan_cleaning(prof))
        assert bucket["prompt_tokens"] > 0
        assert bucket["completion_tokens"] > 0


def test_polish_acronyms_midnight_dates_and_camelcase_raw_xlsx_selection(tmp_path: Path):
    """Verify acronym priority when lowercase outnumbers uppercase, date objects midnight strip, and CamelCase RawData tab."""
    # 1. Category acronym priority even when lowercase 'it' outnumbers 'IT'
    df_cat = pd.DataFrame(
        {
            "Department": ["it", "it", "it", "IT", "Hr", "HR", "finance", "FINANCE", "R&D", "r&d", "QA", "PR", "VP", "CEO", "CFO", "CTO", "UK", "USA", "UAE", "EU"],
            "Title": ["SENIOR VP OF R&D", "finance", "HR", "it", "qa"] + ["Marketing"] * 15,
        }
    )
    cleaned, _, _ = execute_operations(
        df_cat,
        [
            PlannedOperation(operation="standardize_categories", target_columns=["Department"], reason="Category polish"),
            PlannedOperation(operation="normalize_case", target_columns=["Title"], params={"style": "title", "only_uniform_case": False}, reason="Title polish"),
        ],
    )
    assert set(cleaned["Department"].iloc[:4].tolist()) == {"IT"}
    assert set(cleaned["Department"].iloc[4:6].tolist()) == {"HR"}
    assert set(cleaned["Department"].iloc[6:8].tolist()) == {"Finance"}
    assert set(cleaned["Department"].iloc[8:10].tolist()) == {"R&D"}
    assert cleaned["Title"].iloc[0] == "Senior VP Of R&D"
    assert cleaned["Title"].iloc[1] == "Finance"
    assert cleaned["Title"].iloc[2] == "HR"

    # 2. Midnight-zero timestamps (including datetime.date and datetime.datetime) serialize as YYYY-MM-DD
    df_dt = pd.DataFrame(
        {
            "d_str": ["2010-08-06 00:00:00", "2021-03-13T00:00:00"],
            "d_obj": [datetime(2010, 8, 6, 0, 0), date(2021, 3, 13)],
        }
    )
    cleaned_dt, _, _ = execute_operations(
        df_dt,
        [
            PlannedOperation(
                operation="standardize_dates",
                target_columns=["d_str", "d_obj"],
                params={"output_format": "YYYY-MM-DD HH:MM:SS"},
                reason="Strip midnight zeros",
            )
        ],
    )
    assert cleaned_dt["d_str"].tolist() == ["2010-08-06", "2021-03-13"]
    assert cleaned_dt["d_obj"].tolist() == ["2010-08-06", "2021-03-13"]

    # 3. Multi-sheet XLSX with CamelCase 'RawData' vs wider 'Workbook' & 'DataIssuesGuide'
    wb = openpyxl.Workbook()
    ws_wb = wb.active
    ws_wb.title = "Workbook"
    ws_wb.append(["ID", "Name", "Dept", "Date", "Day", "Month", "Year", "Salary"])
    for i in range(20):
        ws_wb.append([i + 1, "Alice", "Finance", datetime(2020, 1, 1), "Wed", "Jan", 2020, 70000])

    ws_raw = wb.create_sheet("RawData")
    ws_raw.append(["Name", "Dept", "Date", "Salary"])
    for i in range(20):
        ws_raw.append(["  alice  ", "HR", "2020-01-01 00:00:00", "$70,000"])

    ws_guide = wb.create_sheet("DataIssuesGuide")
    ws_guide.append(["Column", "Note"])
    for i in range(25):
        ws_guide.append([f"Col{i}", "Info"])

    xlsx_path = tmp_path / "camelcase_sheets.xlsx"
    wb.save(xlsx_path)
    wb.close()

    assert _select_primary_xlsx_sheet(xlsx_path, ["Workbook", "RawData", "DataIssuesGuide"]) == "RawData"



def test_flagged_issue_categories_and_plain_english_across_operations(tmp_path: Path):
    """Verify FlaggedIssue populates category (needs_review, kept_as_is, protected_skip) and plain_english."""
    # 1. Invalid emails, date-order violations, outliers, impossible negatives
    df = pd.DataFrame(
        {
            "emp_id": [f"E{i:03d}" for i in range(1, 13)],
            "email": ["alice@acme.org", "not-an-email", "bob@@bad"] + [f"u{i}@acme.org" for i in range(4, 13)],
            "order_date": ["2024-01-10", "2024-05-15"] + ["2024-02-01"] * 10,
            "ship_date": ["2024-01-15", "2024-03-01"] + ["2024-02-10"] * 10,  # row 1 ship_date < order_date
            "age": [29, -5, 31, 32, 30, 28, 33, 34, 27, 35, 31, 140],  # -5 impossible, 140 outlier
            "mixed_fx": ["$100", "€200"] + ["$150"] * 10,
            "notes_num": ["10", "20", "30", "40", "50", "60", "70", "80", "90", "100", "pending", "waived"],  # >5% text
            "sparse": [1.0, 2.0] + [None] * 10,  # >45% missing
        }
    )

    _, _, flags = execute_operations(
        df,
        [
            PlannedOperation(operation="standardize_entities", target_columns=["email"], reason="Validate emails"),
            PlannedOperation(operation="cast_numeric", target_columns=["mixed_fx", "notes_num"], reason="Test safety skips"),
            PlannedOperation(operation="impute_missing", target_columns=["sparse"], params={"strategy": "median"}, reason="Test >45% missing guard"),
            PlannedOperation(operation="flag_outliers", target_columns=["age"], reason="Flag age anomalies"),
            PlannedOperation(operation="validate_cross_column_rules", target_columns=[], reason="Validate date order"),
        ],
        protected_columns={"emp_id"},
    )

    by_type = {}
    for fl in flags:
        by_type.setdefault(fl.issue_type, []).append(fl)

    # Invalid emails -> needs_review with plain-English '@' explanation
    assert by_type["invalid_email_value"][0].category == "needs_review"
    assert "@" in by_type["invalid_email_value"][0].plain_english
    assert "not-an-email" in by_type["invalid_email_value"][0].plain_english

    # Date-order violation -> needs_review
    date_flags = [f for f in by_type["cross_column_rule"] if f.column == "ship_date"]
    assert len(date_flags) == 1
    assert date_flags[0].category == "needs_review"
    assert "ship_date" in date_flags[0].plain_english and "order_date" in date_flags[0].plain_english

    # Impossible negative (-5) -> needs_review; extreme outlier (140) -> kept_as_is
    assert by_type["impossible_value"][0].category == "needs_review"
    assert "negative" in by_type["impossible_value"][0].plain_english.lower()
    assert by_type["statistical_outlier"][0].category == "kept_as_is"
    assert "kept it untouched" in by_type["statistical_outlier"][0].plain_english.lower()

    # Protected skips: mixed_currencies, lossy_numeric_cast_refused, high_missingness
    assert by_type["mixed_currencies"][0].category == "protected_skip"
    assert "currencies" in by_type["mixed_currencies"][0].plain_english.lower()
    assert by_type["lossy_numeric_cast_refused"][0].category == "protected_skip"
    assert "skipped" in by_type["lossy_numeric_cast_refused"][0].plain_english.lower()
    assert "erased" in by_type["lossy_numeric_cast_refused"][0].plain_english.lower()
    assert by_type["high_missingness"][0].category == "protected_skip"
    assert "guessing" in by_type["high_missingness"][0].plain_english.lower()

    # Legacy flagged_issues table migrates cleanly to store category and plain_english
    legacy_db_path = tmp_path / "legacy_flags.db"
    conn = sqlite3.connect(str(legacy_db_path))
    conn.execute(
        """
        CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY,
            dataset_name TEXT NOT NULL,
            original_format TEXT NOT NULL,
            sheet_name TEXT,
            upload_date TEXT NOT NULL,
            status TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE flagged_issues (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            row_index INTEGER,
            column_name TEXT NOT NULL,
            issue_type TEXT NOT NULL,
            original_value_json TEXT,
            message TEXT NOT NULL,
            severity TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()

    migrated_db = Database(legacy_db_path)
    with migrated_db.connect() as c:
        fcols = {r[1] for r in c.execute("PRAGMA table_info(flagged_issues)").fetchall()}
    assert "category" in fcols and "plain_english" in fcols


def test_verification_assistant_audit_qa_suggestions_and_hybrid_synthesis(isolated_env, monkeypatch: pytest.MonkeyPatch):
    """Verify full audit-aware Q&A (column_audit, flag_explanation, provenance_summary, changes_summary, readiness_check), starter chips, and hybrid synthesis."""
    mgr, _, test_settings = isolated_env

    # Build a 30-row messy HR dataset with:
    # - written & formatted salaries (including 1 genuine N/A -> imputed)
    # - mixed Joining Date formats (standardized to YYYY-MM-DD)
    # - invalid emails & negative age (needs_review flags)
    # - salary outlier $450,000 (kept_as_is flag)
    # - 1 exact duplicate row (removed cleanly)
    lines = ["employee_id,full_name,department,joining_date,salary,age,email"]
    for i in range(1, 31):
        sal = "N/A" if i == 3 else ("\"$450,000\"" if i == 25 else f"\"${60000 + (i % 5) * 3500:,}\"")
        jdate = "15/02/2021" if i == 1 else ("March 5, 2022" if i == 2 else f"2021-0{(i % 9) + 1}-12")
        age = "-5" if i == 4 else str(26 + (i % 12))
        em = "not-an-email" if i == 5 else ("bob@@bad" if i == 6 else f"emp{i}@acme-real.com")
        dept = "HR" if i % 2 == 0 else "finance"
        lines.append(f"E{i:03d},  alice {i} ,{dept},{jdate},{sal},{age},{em}")
    # Duplicate of row 1
    lines.append("E001,  alice 1 ,finance,15/02/2021,\"$63,500\",27,emp1@acme-real.com")
    raw_csv = ("\n".join(lines) + "\n").encode("utf-8")

    client = TestClient(app)
    sid = client.post("/api/sessions/upload", files={"file": ("hr_audit_qa.csv", raw_csv, "text/csv")}).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"

    # Check dynamic context-aware starter chips reflect what actually happened
    ov = client.get(f"/api/sessions/{sid}").json()
    sugg = ov["suggested_questions"]
    assert len(sugg) == 4
    joined_sugg = " ".join(sugg).lower()
    assert "what changed in" in joined_sugg
    assert "flagged" in joined_sugg
    assert "estimated" in joined_sugg
    assert "ready" in joined_sugg

    # Check FlaggedIssue payloads returned by overview API have category + plain_english
    flags = ov["flagged_issues"]
    assert any(f["category"] == "needs_review" and f["plain_english"] for f in flags)
    assert any(f["category"] == "kept_as_is" and f["plain_english"] for f in flags)

    # 1. Column-specific audit question: "What happened to Salary?"
    q_sal = client.post(f"/api/sessions/{sid}/chat", json={"question": "What happened to Salary?"}).json()
    assert q_sal["metric"] == "column_audit"
    assert q_sal["stats_result"]["column"] == "salary"
    assert q_sal["stats_result"]["imputed_count"] == 1
    assert q_sal["stats_result"]["observed_count"] == 29
    assert "29" in q_sal["answer"] and "1" in q_sal["answer"]

    # 2. Column-specific audit question: "Did you change Joining Date?"
    q_date = client.post(f"/api/sessions/{sid}/chat", json={"question": "Did you change joining_date?"}).json()
    assert q_date["metric"] == "column_audit"
    assert q_date["stats_result"]["column"] == "joining_date"
    assert "YYYY-MM-DD" in q_date["answer"]

    # 3. Missing-column audit question still explicitly refuses without substitution
    q_missing_col = client.post(f"/api/sessions/{sid}/chat", json={"question": "What happened to bonus_pool?"}).json()
    assert "error" in q_missing_col["stats_result"]
    assert "bonus_pool" in q_missing_col["answer"]

    # 4. Flag explanation: "Why were rows flagged?"
    q_flags = client.post(f"/api/sessions/{sid}/chat", json={"question": "Why are rows flagged?"}).json()
    assert q_flags["metric"] == "flag_explanation"
    assert q_flags["stats_result"]["total_flags"] == len(flags)
    assert q_flags["stats_result"]["safe_to_export"] is True
    assert "Needs Your Review" in q_flags["answer"]
    assert "Unusual Values Kept Safe" in q_flags["answer"]
    assert "not-an-email" in q_flags["answer"]

    # 5. Provenance question: "Which values were guessed vs real?"
    q_prov = client.post(f"/api/sessions/{sid}/chat", json={"question": "Which values were guessed vs real?"}).json()
    assert q_prov["metric"] == "provenance_summary"
    assert q_prov["stats_result"]["total_imputed"] == 1
    assert "salary" in q_prov["stats_result"]["imputed_by_column"]
    assert "1" in q_prov["answer"]

    # 6. Changes summary: "What did you clean? Were any rows removed?"
    q_chg = client.post(f"/api/sessions/{sid}/chat", json={"question": "What did you clean? Were any rows removed?"}).json()
    assert q_chg["metric"] == "changes_summary"
    assert q_chg["stats_result"]["rows_removed"] == 1
    assert "31" in q_chg["answer"] and "30" in q_chg["answer"]

    # 7. Readiness check: "Is this ready for Excel / Power BI / SQL / ML?"
    q_ready = client.post(f"/api/sessions/{sid}/chat", json={"question": "Is this ready for Excel / Power BI / SQL / ML?"}).json()
    assert q_ready["metric"] == "readiness_check"
    assert q_ready["stats_result"]["bi_ready"] is True
    assert q_ready["stats_result"]["sql_ready"] is True
    assert "Yes" in q_ready["answer"]
    assert "Pandera" in q_ready["answer"]

    # 8. Hybrid synthesis when LLM is configured: deterministic facts computed first, LLM polishes prose
    test_settings.groq_api_key = "gsk-hybrid"
    mgr.ai = AIOrchestrator(test_settings)
    assert mgr.ai.provider is not None

    async def mock_parse(q: str, prof: DatasetProfile):
        from app.models import StatQueryPlan
        return StatQueryPlan(metric="provenance_summary")

    captured_payload: Dict[str, Any] = {}

    async def mock_polish(q: str, stats_res: Dict[str, Any], raw_sum: str) -> str:
        captured_payload["stats_res"] = stats_res
        return f"Only {stats_res['total_imputed']} cell was estimated in salary; {stats_res['total_observed']} cells remain original observed data."

    monkeypatch.setattr(mgr.ai.provider, "parse_stat_query", mock_parse)
    monkeypatch.setattr(mgr.ai.provider, "format_stat_answer", mock_polish)

    q_hybrid = client.post(f"/api/sessions/{sid}/chat", json={"question": "Which values were estimated?"}).json()
    assert q_hybrid["ai_mode"] == "ai"
    assert captured_payload["stats_res"]["total_imputed"] == 1
    assert "1 cell was estimated" in q_hybrid["answer"]


def test_semantic_none_preservation_and_explicit_missing_tokens():
    """Semantic 'None'/'NONE' in columns with explicit NaN/N/A is preserved as 'None', while 'NaN' becomes null."""
    import numpy as np

    df = pd.DataFrame(
        {
            "Allergies": ["None", "Penicillin", "NaN", np.nan, "Pollen", "None", "null", "None"],
            "Medication": ["NONE", "Aspirin", "N/A", "NONE", "Ibuprofen", "NONE", np.nan, "Metformin"],
            "Dose": ["10", "20", "None", "NaN", "30", "None", "40", "50"],
        }
    )
    cleaned, logs, _ = execute_operations(
        df,
        [
            PlannedOperation(
                operation="standardize_missing_tokens",
                target_columns=["Allergies", "Medication", "Dose"],
                reason="Standardize missing tokens while preserving semantic None categories",
            )
        ],
    )
    assert logs[0].status == "applied"
    # Semantic 'None' & 'NONE' preserved cleanly as 'None'
    assert cleaned.loc[0, "Allergies"] == "None"
    assert cleaned.loc[5, "Allergies"] == "None"
    assert cleaned.loc[7, "Allergies"] == "None"
    assert cleaned.loc[0, "Medication"] == "None"
    assert cleaned.loc[3, "Medication"] == "None"
    assert cleaned.loc[5, "Medication"] == "None"
    # Explicit missing tokens still converted cleanly to NaN
    assert pd.isna(cleaned.loc[2, "Allergies"])
    assert pd.isna(cleaned.loc[3, "Allergies"])
    assert pd.isna(cleaned.loc[6, "Allergies"])
    assert pd.isna(cleaned.loc[2, "Medication"])
    assert pd.isna(cleaned.loc[6, "Medication"])
    # Numeric column still clears both 'None' and 'NaN' to NaN
    assert pd.isna(cleaned.loc[2, "Dose"])
    assert pd.isna(cleaned.loc[3, "Dose"])
    assert pd.isna(cleaned.loc[5, "Dose"])


def test_structured_categorical_composite_imputation_and_readiness_framing(isolated_env):
    """Verify <=25% categorical/composite ('140/90') mode imputation with provenance, PII/free-text protection, and readiness headlines."""
    client = TestClient(app)

    rows = [
        "patient_id,full_name,email,phone_number,blood_pressure,status,allergies,sparse_cat,notes,age",
        "P001,alice smith,alice@real-clinic.org,+14155550101,140/90,Active,None,TierA,Patient stable on follow-up visit,34",
        "P002,bob jones,,+14155550102,120/80,Pending,Penicillin,,Reported mild headache after lunch,41",
        "P003,carol lee,carol@real-clinic.org,,140/90,Active,NaN,TierA,Schedule blood panel next Tuesday,29",
        "P004,david kim,david@real-clinic.org,+14155550104,,Active,None,,Patient doing well without side effects,52",
        "P005,eva wong,eva@real-clinic.org,+14155550105,140/90,,Pollen,TierB,,47",
        "P006,frank moore,frank@real-clinic.org,+14155550106,120/80,Inactive,None,,No acute complaints noted today,38",
        "P007,grace chen,grace@real-clinic.org,+14155550107,130/85,Active,None,TierA,Routine annual checkup completed cleanly,44",
        "P008,henry diaz,henry@real-clinic.org,+14155550108,140/90,Active,Pollen,,Cleared for regular exercise routine,31",
        "P009,iris patel,iris@real-clinic.org,+14155550109,120/80,Pending,None,,Follow up in four weeks for vitals,36",
        "P010,jack wu,jack@real-clinic.org,+14155550110,140/90,Active,Penicillin,,Mild seasonal allergy symptoms observed,45",
    ]
    raw_csv = ("\n".join(rows) + "\n").encode("utf-8")

    sid = client.post(
        "/api/sessions/upload",
        files={"file": ("clinical_vitals.csv", raw_csv, "text/csv")},
    ).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"

    ov = client.get(f"/api/sessions/{sid}").json()
    disp = {d["column"]: d for d in ov["column_disposition"]}
    grid = client.get(f"/api/sessions/{sid}/grid?page=1&page_size=50").json()["rows"]

    assert disp["blood_pressure"]["remaining_missing"] == 0
    assert disp["blood_pressure"]["imputed_count"] == 1
    assert "mode" in disp["blood_pressure"]["imputed_methods"]
    assert grid[3]["values"]["blood_pressure"] == "140/90"
    assert "blood_pressure" in grid[3]["imputed_columns"]
    assert grid[1]["values"]["blood_pressure"] == "120/80"
    assert "blood_pressure" not in grid[1]["imputed_columns"]

    assert disp["status"]["remaining_missing"] == 0
    assert disp["status"]["imputed_count"] == 1
    assert "mode" in disp["status"]["imputed_methods"]

    assert disp["allergies"]["remaining_missing"] == 0
    assert disp["allergies"]["imputed_count"] == 1
    assert disp["allergies"]["observed_count"] == 9
    assert grid[0]["values"]["allergies"] == "None"
    assert "allergies" not in grid[0]["imputed_columns"]

    assert disp["email"]["imputed_count"] == 0
    assert disp["email"]["remaining_missing"] == 1
    assert grid[1]["values"]["email"] is None

    assert disp["phone_number"]["imputed_count"] == 0
    assert disp["phone_number"]["remaining_missing"] == 1
    assert grid[2]["values"]["phone_number"] is None

    assert disp["notes"]["imputed_count"] == 0
    assert disp["notes"]["remaining_missing"] == 1
    assert grid[4]["values"]["notes"] is None

    assert disp["sparse_cat"]["imputed_count"] == 0
    assert disp["sparse_cat"]["remaining_missing"] == 6

    exp_sum = ov["export_summary"]
    assert exp_sum["needs_review_count"] == 0
    assert exp_sum["readiness_headline"] == "Clean & Verified — Ready to Export"
    assert (
        exp_sum["readiness_subtitle"]
        == "All schema, type, and integrity checks passed. Original values and protected fields were preserved safely."
    )

    bad_rows = [
        "emp_id,email,age,salary",
        "E01,bad-email,29,60000",
        "E02,ok@real.com,-4,62000",
        "E03,ok2@real.com,35,64000",
        "E04,ok3@real.com,40,66000",
    ]
    sid2 = client.post(
        "/api/sessions/upload",
        files={"file": ("review_notes.csv", ("\n".join(bad_rows) + "\n").encode("utf-8"), "text/csv")},
    ).json()["session_id"]
    st2 = _wait(client, sid2)
    assert st2["status"] == "completed"
    ov2 = client.get(f"/api/sessions/{sid2}").json()
    exp2 = ov2["export_summary"]
    nrc = exp2["needs_review_count"]
    assert nrc >= 2
    assert exp2["readiness_headline"] == f"Clean & Verified — {nrc} Optional Review Notes"
    assert (
        exp2["readiness_subtitle"]
        == f"Safe to export immediately. {nrc} records noted below for optional manual verification without altering your original data."
    )


def test_grounded_suggestions_column_audit_mappings_and_skipped_reasons(isolated_env, monkeypatch: pytest.MonkeyPatch):
    """Verify post-execution grounded starter chips, exact column_audit mappings, and execution-accurate skipped reasons."""
    from app.profiler import profile_dataframe
    from app.stats_engine import _build_column_audit

    mgr, _, test_settings = isolated_env
    test_settings.groq_api_key = "gsk-grounded"
    mgr.ai = AIOrchestrator(test_settings)

    # Pass 1 LLM returns a speculative ungrounded starter chip claiming 'eng' -> 'Engineering'
    async def mock_ai_plan(prof: DatasetProfile) -> CleaningPlan:
        return CleaningPlan(
            domain="HR Roster",
            dataset_summary="HR roster with empty row and department variants.",
            protected_columns=["employee_id"],
            operations=[
                PlannedOperation(operation="drop_empty_rows", target_columns=[], safety_tier="SAFE_AUTOMATIC", reason="Drop empty rows"),
                PlannedOperation(operation="trim_whitespace", target_columns=["full_name"], safety_tier="SAFE_AUTOMATIC", reason="Trim names"),
                PlannedOperation(operation="canonicalize_fuzzy_categories", target_columns=["department"], safety_tier="SAFE_AUTOMATIC", reason="Merge fuzzy depts"),
                PlannedOperation(operation="impute_missing", target_columns=["department"], params={"strategy": "mode"}, safety_tier="STATISTICAL_CORRECTION", reason="Structured categorical column 'department' (8.33% missing) safely imputed via mode."),
            ],
            suggested_questions=[
                "Are the standardized department categories correctly merged (e.g., 'eng' → 'Engineering')?",
                "Which values were estimated vs. original?",
            ],
        )

    assert mgr.ai.provider is not None
    monkeypatch.setattr(mgr.ai.provider, "generate_cleaning_plan", mock_ai_plan)

    # Row 11 is completely empty so pre-cleaning department missingness drops to 0 after drop_empty_rows;
    # 'sales' (1x) merges to 'SALES' (1x -> wait, need >=3x ratio or strict equiv: 'sales' == 'SALES' is strict_equiv!), while 'eng' stays untouched.
    csv_text = (
        "employee_id,full_name,department,salary\n"
        "E001,  alice johnson ,Engineering,92500\n"
        "E002,bob smith,eng,85000\n"
        "E003,Carol White,SALES,79000\n"
        "E004,David Brown,sales,78200\n"
        "E005,Eva Green,Marketing,105000\n"
        "E006,Frank Miller,Marketing,88000\n"
        "E007,Grace Lee,Engineering,112000\n"
        "E008,Henry Wilson,Engineering,67500\n"
        "E009,Ivy Chen,Engineering,95000\n"
        "E010,Jack Taylor,Engineering,96000\n"
        ",,,\n"
    ).encode("utf-8")

    client = TestClient(app)
    sid = client.post("/api/sessions/upload", files={"file": ("grounded_hr.csv", csv_text, "text/csv")}).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"

    ov = client.get(f"/api/sessions/{sid}").json()
    sugg = ov["suggested_questions"]
    assert len(sugg) >= 3
    joined_sugg = " ".join(sugg).lower()
    # Speculative ungrounded chip claiming 'eng' -> 'Engineering' is NEVER surfaced
    assert "eng" not in joined_sugg
    # 0 cells were imputed, so no false "estimated vs. original" chip
    assert "estimated" not in joined_sugg

    # Skipped impute_missing operation reflects execution truth instead of pre-Pass-1 planned reason
    imp_logs = [l for l in ov["operation_logs"] if l["operation"] == "impute_missing"]
    assert len(imp_logs) >= 1
    for il in imp_logs:
        if il["status"] == "skipped" and il["affected_count"] == 0:
            assert "0 target cells remained after upstream cleanup steps" in il["reason"]

    # Direct check of _build_grounded_suggested_questions helper
    prof_dummy = profile_dataframe(pd.DataFrame({"department": ["Engineering", "eng", "SALES"], "salary": [90000, 85000, 78000]}))
    grounded_direct = mgr._build_grounded_suggested_questions(
        plan=CleaningPlan(domain="HR", suggested_questions=["Are 'eng' -> 'Engineering' merged?"]),
        operation_logs=[{"operation": "canonicalize_fuzzy_categories", "affected_column": "department", "affected_count": 1, "status": "applied"}],
        flagged_issues=[],
        imputed_cells={},
        profile=prof_dummy,
    )
    assert all("eng" not in q.lower() for q in grounded_direct)
    assert any("department" in q.lower() for q in grounded_direct)

    # _build_column_audit exposes exact actual_value_mappings and remaining_unique_values
    cleaned_df, orig_df = mgr._load_working_and_original(sid)
    audit_res, _, audit_msg = _build_column_audit(
        cleaned_df,
        "department",
        orig_df,
        ov["operation_logs"],
        ov["flagged_issues"],
        ov["column_disposition"],
        {},
    )
    assert audit_res["remaining_unique_values"] == ["eng", "Engineering", "Marketing", "SALES"]
    assert audit_res["actual_value_mappings"] == [{"before": "sales", "after": "SALES", "count": 1}]
    assert "eng" in audit_msg and "sales" in audit_msg

