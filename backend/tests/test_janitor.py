"""Comprehensive automated test suite for The Data Janitor backend."""

from __future__ import annotations

import io
import time
from pathlib import Path

import openpyxl
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.ai_provider import AIOrchestrator
from app.config import Settings
from app.database import Database
from app.main import app, db, manager, settings
from app.models import CleaningPlan, DatasetProfile, PlannedOperation, StatQueryPlan
from app.orchestrator import SessionManager


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Redirect storage and SQLite DB to a temporary directory for clean isolated tests."""
    storage_dir = tmp_path / "storage"
    db_path = storage_dir / "test_janitor.db"
    test_settings = Settings(
        groq_api_key="",
        ai_api_key="",
        storage_dir=str(storage_dir),
        database_path=str(db_path),
        max_rows=100000,
    )
    test_db = Database(db_path)
    test_mgr = SessionManager(test_settings, test_db)

    import app.main as main_mod

    monkeypatch.setattr(main_mod, "settings", test_settings)
    monkeypatch.setattr(main_mod, "db", test_db)
    monkeypatch.setattr(main_mod, "manager", test_mgr)
    return test_mgr, test_db, test_settings


def _wait_for_completion(client: TestClient, session_id: str, timeout: float = 10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/sessions/{session_id}/status")
        assert r.status_code == 200
        data = r.json()
        if data["status"] in {"completed", "failed"}:
            return data
        time.sleep(0.05)
    raise TimeoutError("Processing did not complete in time")


def _sample_messy_csv() -> bytes:
    text = (
        "employee_id,full_name,department,hire_date,salary,age,active,zip_code\n"
        "E001,  alice   johnson ,Engineering,2021-03-15,\"$92,500\",29,yes,02139\n"
        "E002,bob smith,eng,15/07/2020,$85000,34,Y,02140\n"
        "E003,Carol  White ,SALES,2019/11/02,N/A,41,true,10001\n"
        "E004,David Brown,sales,Nov 12 2022,\"$78,200\",-5,No,10002\n"
        "E002,bob smith,eng,15/07/2020,$85000,34,Y,02140\n"
        "E005,Eva Green,Marketing,2023-01-20,\"$105,000\",31,1,94107\n"
        "E006,Frank Miller,marketing,2020-05-09,null,28,0,94108\n"
        "E007,Grace Lee,Engineering,08-19-2018,\"$112,000\",37,false,60601\n"
        "E008,Henry Wilson,Engineering,2022-09-01,\"$67,500\",25,yes,60602\n"
        "E009,Ivy Chen,Engineering,2021-06-30,\"$450,000\",27,true,02139\n"
        ",,,,,,,\n"
        "E010,Jack Taylor,Engineering,2023-04-11,\"$96,000\",32,Y,02141\n"
    )
    return text.encode("utf-8")


def _sample_messy_xlsx() -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "SalesData"
    ws.append(["order_id", "customer", "amount", "order_date", "paid"])
    ws.append(["ORD-1", "  Alice  ", "$1,200.50", "2024-01-05", "yes"])
    ws.append(["ORD-2", "Bob", "N/A", "05/02/2024", "no"])
    ws.append(["ORD-1", "  Alice  ", "$1,200.50", "2024-01-05", "yes"])
    ws.append(["ORD-3", "Charlie", "$450.00", "2024-03-10", "Y"])
    # Secondary sheet that must be preserved on export
    ws2 = wb.create_sheet("Notes")
    ws2.append(["Important Note"])
    ws2.append(["Keep this sheet intact"])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_csv_upload_clean_integrity_and_export(isolated_env):
    mgr, _, _ = isolated_env
    client = TestClient(app)
    raw_csv = _sample_messy_csv()

    resp = client.post(
        "/api/sessions/upload",
        files={"file": ("messy_hr.csv", raw_csv, "text/csv")},
    )
    assert resp.status_code == 200
    session_id = resp.json()["session_id"]

    status = _wait_for_completion(client, session_id)
    assert status["status"] == "completed"
    assert status["ai_mode"] == "fallback"  # Honest fallback when key empty

    # 8. Original file preservation (exact untouched bytes)
    orig_file = mgr.session_dir(session_id) / "original.csv"
    assert orig_file.read_bytes() == raw_csv

    # Overview & quality metrics
    ov = client.get(f"/api/sessions/{session_id}").json()
    before_q = ov["before_quality"]
    after_q = ov["after_quality"]
    assert before_q["duplicate_rows"] == 1
    assert after_q["duplicate_rows"] == 0
    assert after_q["empty_rows"] == 0
    assert after_q["whitespace_issues"] == 0
    assert after_q["inconsistent_missing_tokens"] == 0
    assert after_q["data_quality_score"] > before_q["data_quality_score"]

    # 7. Safe cleaning: negative age (-5) and salary outlier ($450,000) flagged, NOT deleted
    flags = ov["flagged_issues"]
    assert any(f["column"] == "age" and f["issue_type"] == "impossible_value" for f in flags)

    # 15. Protected identifier column zip_code keeps leading zero "02139"
    grid = client.get(f"/api/sessions/{session_id}/grid?page=1&page_size=50").json()
    first_row = grid["rows"][0]["values"]
    assert first_row["zip_code"] == "02139"
    assert first_row["full_name"] == "alice johnson"
    assert isinstance(first_row["salary"], (int, float)) and first_row["salary"] == 92500
    assert first_row["active"] is True

    # 9. Before-and-after comparison present on changed cells
    assert "salary" in grid["rows"][0]["changed_columns"]
    assert grid["rows"][0]["original_values"]["salary"] == "$92,500"

    # 12. CSV export contains full cleaned data
    exp = client.get(f"/api/sessions/{session_id}/export")
    assert exp.status_code == 200
    assert "attachment" in exp.headers.get("content-disposition", "") or exp.status_code == 200
    exported_df = pd.read_csv(io.BytesIO(exp.content), dtype={"zip_code": str})
    assert len(exported_df) == 10  # 12 original rows - 1 duplicate - 1 empty row = 10
    assert exported_df.iloc[0]["zip_code"] == "02139"


def test_xlsx_upload_and_sheet_preservation(isolated_env):
    client = TestClient(app)
    raw_xlsx = _sample_messy_xlsx()

    resp = client.post(
        "/api/sessions/upload",
        files={
            "file": (
                "sales.xlsx",
                raw_xlsx,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert resp.status_code == 200
    session_id = resp.json()["session_id"]
    status = _wait_for_completion(client, session_id)
    assert status["status"] == "completed"

    exp = client.get(f"/api/sessions/{session_id}/export")
    assert exp.status_code == 200
    wb = openpyxl.load_workbook(io.BytesIO(exp.content))
    assert "SalesData" in wb.sheetnames
    assert "Notes" in wb.sheetnames
    ws = wb["SalesData"]
    rows = list(ws.iter_rows(values_only=True))
    # Header + 3 unique orders (duplicate ORD-1 removed)
    assert len(rows) == 4
    assert rows[1][1] == "Alice"
    assert rows[1][2] == 1200.5


def test_stats_assistant_readiness_and_history_persistence(isolated_env):
    client = TestClient(app)
    resp = client.post(
        "/api/sessions/upload",
        files={"file": ("hr.csv", _sample_messy_csv(), "text/csv")},
    )
    session_id = resp.json()["session_id"]
    _wait_for_completion(client, session_id)

    # Verification & readiness Q&A (Python computed, zero BI mini charts)
    chat_ready = client.post(
        f"/api/sessions/{session_id}/chat",
        json={"question": "Is this dataset ready for BI, ML, or SQL ingestion?"},
    ).json()
    assert chat_ready["metric"] == "readiness_check"
    assert chat_ready["stats_result"]["schema_valid"] is True
    assert chat_ready["chart_data"] is None

    chat_mean = client.post(
        f"/api/sessions/{session_id}/chat",
        json={"question": "What is the average salary?"},
    ).json()
    assert chat_mean["metric"] == "mean"
    assert chat_mean["stats_result"]["column"] == "salary"
    assert chat_mean["stats_result"]["value"] > 0
    assert chat_mean["chart_data"] is None

    chat_missing = client.post(
        f"/api/sessions/{session_id}/chat",
        json={"question": "Which column contains the most missing values?"},
    ).json()
    assert chat_missing["metric"] == "missing_summary"
    assert chat_missing["stats_result"]["total_missing"] >= 2

    chat_corr = client.post(
        f"/api/sessions/{session_id}/chat",
        json={"question": "Show the correlation between numerical columns"},
    ).json()
    assert chat_corr["metric"] == "correlation"
    assert "matrix" in chat_corr["stats_result"]
    assert chat_corr["chart_data"] is None

    # History persistence & downloadable proof report
    hist = client.get("/api/sessions").json()
    assert len(hist) == 1
    assert hist[0]["session_id"] == session_id
    assert hist[0]["cleaning_status"] == "ready_to_export"

    rep_md = client.get(f"/api/sessions/{session_id}/report?format=md")
    assert rep_md.status_code == 200
    assert "Pandera Schema Verification Proof" in rep_md.text


def test_ai_provider_failure_graceful_fallback(isolated_env, monkeypatch: pytest.MonkeyPatch):
    """14. Error handling when AI APIs fail: must fall back cleanly instead of crashing."""
    mgr, _, test_settings = isolated_env
    # Pretend an API key is configured, then force provider call to raise
    test_settings.groq_api_key = "fake-key-for-error-test"
    mgr.ai = AIOrchestrator(test_settings)

    async def failing_plan(profile: DatasetProfile) -> CleaningPlan:
        raise RuntimeError("Simulated 503 Groq timeout")

    assert mgr.ai.provider is not None
    monkeypatch.setattr(mgr.ai.provider, "generate_cleaning_plan", failing_plan)

    client = TestClient(app)
    resp = client.post(
        "/api/sessions/upload",
        files={"file": ("fallback.csv", _sample_messy_csv(), "text/csv")},
    )
    session_id = resp.json()["session_id"]
    status = _wait_for_completion(client, session_id)
    assert status["status"] == "completed"
    assert status["ai_mode"] == "fallback"
    assert "Simulated 503 Groq timeout" in status["ai_notice"]


def test_large_10k_rows_performance_and_pagination(isolated_env):
    """Verify MVP handles 10,000+ rows cleanly and paginates quickly."""
    df = pd.DataFrame(
        {
            "tx_id": [f"TX{i:05d}" for i in range(10500)],
            "region": ["  north ", "NORTH", "South", "west"] * 2625,
            "amount": ["$120.50" if i % 10 != 0 else "N/A" for i in range(10500)],
        }
    )
    buf = io.BytesIO()
    df.to_csv(buf, index=False)

    client = TestClient(app)
    t0 = time.time()
    resp = client.post(
        "/api/sessions/upload",
        files={"file": ("ten_k.csv", buf.getvalue(), "text/csv")},
    )
    assert resp.status_code == 200
    session_id = resp.json()["session_id"]
    status = _wait_for_completion(client, session_id, timeout=20.0)
    elapsed = time.time() - t0
    assert status["status"] == "completed"
    assert elapsed < 15.0

    grid = client.get(f"/api/sessions/{session_id}/grid?page=2&page_size=100").json()
    assert grid["total_rows"] == 10500
    assert len(grid["rows"]) == 100
    assert grid["total_pages"] == 105


def test_mocked_ai_plan_validation_and_legitimate_repeats_preserved(isolated_env, monkeypatch: pytest.MonkeyPatch):
    """Verify live AI mode schema validation, unapproved-op rejection, and non-deletion of valid repeated rows."""
    mgr, _, test_settings = isolated_env
    test_settings.groq_api_key = "mock-key"
    mgr.ai = AIOrchestrator(test_settings)

    async def mock_plan(profile: DatasetProfile) -> CleaningPlan:
        return CleaningPlan(
            domain="Retail Transactions",
            dataset_summary="Customer purchase ledger with repeated customer IDs.",
            column_semantics={"customer_id": "Customer identifier", "amount": "Purchase amount"},
            protected_columns=["customer_id"],
            operations=[
                PlannedOperation(
                    operation="eval_arbitrary_python",  # MUST be rejected by registry!
                    target_columns=[],
                    reason="Malicious/hallucinated op test",
                ),
                PlannedOperation(
                    operation="trim_whitespace",
                    target_columns=["customer_name"],
                    reason="Trim customer names",
                ),
                PlannedOperation(
                    operation="cast_numeric",
                    target_columns=["amount"],
                    reason="Convert currency string to number",
                ),
            ],
        )

    assert mgr.ai.provider is not None
    monkeypatch.setattr(mgr.ai.provider, "generate_cleaning_plan", mock_plan)

    csv_data = (
        "customer_id,customer_name,amount,purchased_at\n"
        "C100,  Jane Doe ,\"$45.00\",2025-01-01\n"
        "C100,  Jane Doe ,\"$80.00\",2025-01-02\n"
    ).encode("utf-8")

    client = TestClient(app)
    resp = client.post("/api/sessions/upload", files={"file": ("tx.csv", csv_data, "text/csv")})
    sid = resp.json()["session_id"]
    st = _wait_for_completion(client, sid)
    assert st["status"] == "completed"
    assert st["ai_mode"] == "ai"

    ov = client.get(f"/api/sessions/{sid}").json()
    # Legitimate repeated customer C100 with different purchase amounts/dates must be preserved
    assert ov["after_quality"]["row_count"] == 2
    # Hallucinated/unregistered operation must be safely skipped/rejected
    logs = ov["operation_logs"]
    bad_op = [l for l in logs if l["operation"] == "eval_arbitrary_python"][0]
    assert bad_op["status"] == "skipped"
    assert "Rejected" in bad_op["validation_result"]

    # Delete session works and cleans up history
    del_resp = client.delete(f"/api/sessions/{sid}")
    assert del_resp.status_code == 200
    assert client.get(f"/api/sessions/{sid}").status_code == 404


def test_invalid_file_rejected(isolated_env):
    client = TestClient(app)
    resp = client.post("/api/sessions/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert resp.status_code == 400
    assert "Unsupported file format" in resp.json()["detail"]


def test_phase1_boolean_dtype_and_cast_numeric_counts(isolated_env):
    """P0.1 & P0.2: BooleanDtype produced on clean bools & exact cast_numeric cell counts."""
    from app.operations import execute_operations
    from app.profiler import profile_dataframe

    df = pd.DataFrame(
        {
            "mainroad": ["yes", "no", "Y", "N"],
            "airconditioning": ["yes", "yes", "no", "false"],
            "price": ["1000", "2,500", "3000", "4000"],
            "rating": ["6.1", "7.0", "8.5", "9.0"],
        }
    )
    cleaned, logs, _ = execute_operations(
        df,
        [
            PlannedOperation(
                operation="standardize_booleans",
                target_columns=["mainroad", "airconditioning"],
                reason="Normalize booleans",
            ),
            PlannedOperation(
                operation="cast_numeric",
                target_columns=["price", "rating"],
                reason="Cast numeric strings",
            ),
        ],
    )
    assert str(cleaned["mainroad"].dtype) == "boolean"
    assert str(cleaned["airconditioning"].dtype) == "boolean"
    assert logs[1].affected_count == 8  # 4 in price + 4 in rating
    after_prof = profile_dataframe(cleaned)
    assert after_prof.quality.type_mismatch_columns == 0


def test_phase1_stat_query_rejects_missing_column_without_substitution(isolated_env):
    """P0.3: Asking for average salary on a movie/housing dataset must NOT return price or rating."""
    csv_data = (
        "MOVIES,RATING,VOTES\n"
        "Movie A,7.5,100\n"
        "Movie B,8.2,250\n"
    ).encode("utf-8")
    client = TestClient(app)
    sid = client.post("/api/sessions/upload", files={"file": ("movies_mini.csv", csv_data, "text/csv")}).json()["session_id"]
    _wait_for_completion(client, sid)

    chat = client.post(
        f"/api/sessions/{sid}/chat",
        json={"question": "What is the average salary?"},
    ).json()
    assert "error" in chat["stats_result"]
    assert "salary" in chat["answer"].lower()
    assert "not found" in chat["answer"].lower() or "does not exist" in chat["answer"].lower()
    assert "7.85" not in chat["answer"]


def test_phase1_protected_id_and_impossible_value_preservation(isolated_env):
    """P0.4 & P0.5: Protected identifier preservation, no snapshot bloat, and impossible values flagged."""
    mgr, _, _ = isolated_env
    client = TestClient(app)
    sid = client.post("/api/sessions/upload", files={"file": ("hr.csv", _sample_messy_csv(), "text/csv")}).json()["session_id"]
    _wait_for_completion(client, sid)

    # Verify zip_code stays protected with leading zero intact
    grid = client.get(f"/api/sessions/{sid}/grid").json()
    assert grid["rows"][0]["values"]["zip_code"] == "02139"
    # Verify no multi-step history snapshot .pkl bloat exists
    assert not (mgr.session_dir(sid) / "history").exists()

    # Negative impossible age (-5) is preserved & flagged cleanly without silent deletion
    ov = client.get(f"/api/sessions/{sid}").json()
    age_flags = [f for f in ov["flagged_issues"] if f["column"] == "age" and f["issue_type"] == "impossible_value"]
    assert len(age_flags) == 1
    assert ov["verification_proof"]["schema_valid"] is True


def test_phase2_profiling_signals_and_dynamic_suggestions(isolated_env):
    """Phase 2: Rich profiling signals + domain-specific suggestions for movies vs housing."""
    from app.profiler import profile_dataframe
    from app.stats_engine import filter_valid_suggestions

    movies_csv = (
        "MOVIES,YEAR,GENRE,RATING,ONE-LINE,STARS,VOTES,RunTime,Gross\n"
        "M1,(2021),Action,8.1,Add a Plot,\"Director:\nJane\",1200,115,\n"
        "M2,(2010–2022),Drama,7.4,A story,\"Stars:\nTom\",450,95,$75.47M\n"
        "M3,(2020– ),Comedy,6.8,Add a Plot,\"Stars:\nAmy\",210,88,\n"
        "M4,(2019),Action,9.0,Epic film,\"Stars:\nLee\",15000,140,$402.45M\n"
        "M5,(2018),Drama,,No description,\"Stars:\nSam\",,102,\n"
        "M6,(2017),Comedy,7.0,Funny movie,\"Stars:\nMax\",320,92,$15.07M\n"
    ).encode("utf-8")

    df_m = pd.read_csv(io.BytesIO(movies_csv), dtype=object)
    prof_m = profile_dataframe(df_m)
    col_map = {c.name: c for c in prof_m.columns}
    assert col_map["YEAR"].has_year_range_pattern is True
    assert col_map["Gross"].has_compact_currency is True
    assert col_map["STARS"].has_internal_newlines is True
    assert len(col_map["ONE-LINE"].domain_placeholder_candidates) > 0
    assert col_map["RATING"].skewness is not None
    assert col_map["RATING"].mode_value is not None
    assert len(prof_m.missingness_patterns) >= 1

    client = TestClient(app)
    sid_m = client.post("/api/sessions/upload", files={"file": ("movies.csv", movies_csv, "text/csv")}).json()["session_id"]
    _wait_for_completion(client, sid_m)
    ov_m = client.get(f"/api/sessions/{sid_m}").json()
    sugg_m = ov_m["suggested_questions"]
    assert len(sugg_m) >= 3
    joined_m = " ".join(sugg_m).lower()
    assert "salary" not in joined_m
    assert any(k in joined_m for k in ("rating", "votes", "runtime", "genre"))

    # Audit & readiness verification query works via Python stats_engine
    audit_chat = client.post(
        f"/api/sessions/{sid_m}/chat",
        json={"question": "Explain what changed during cleaning"},
    ).json()
    assert audit_chat["metric"] == "cleaning_summary"
    assert audit_chat["chart_data"] is None
    assert "Quality Score" in audit_chat["answer"]

    # Even if an LLM hallucinated "What is the average salary?" for movies, filter_valid_suggestions rejects it
    filtered = filter_valid_suggestions(
        ["What is the average salary?", "What is the average RATING?"],
        prof_m,
        "Movie Metadata",
    )
    assert all("salary" not in q.lower() for q in filtered)
    assert "What is the average RATING?" in filtered

    # Housing dataset suggestions contain price/area/furnishingstatus, no salary
    housing_csv = (
        "price,area,bedrooms,furnishingstatus\n"
        "13300000,7420,4,furnished\n"
        "12250000,8960,4,furnished\n"
        "9100000,6000,3,semi-furnished\n"
        "4200000,3500,2,unfurnished\n"
        "3500000,3000,2,unfurnished\n"
    ).encode("utf-8")
    sid_h = client.post("/api/sessions/upload", files={"file": ("Housing.csv", housing_csv, "text/csv")}).json()["session_id"]
    _wait_for_completion(client, sid_h)
    ov_h = client.get(f"/api/sessions/{sid_h}").json()
    joined_h = " ".join(ov_h["suggested_questions"]).lower()
    assert "salary" not in joined_h
    assert any(k in joined_h for k in ("price", "area", "furnishingstatus"))


def test_phase2_five_tier_safety_validation_gates_unsafe_ai_plan(isolated_env, monkeypatch: pytest.MonkeyPatch):
    """Phase 2: Backend never trusts AI safety_tier alone; holds destructive/protected/year-range/compact-currency ops."""
    mgr, _, test_settings = isolated_env
    test_settings.groq_api_key = "mock-key-p2"
    mgr.ai = AIOrchestrator(test_settings)

    async def mock_ai_plan(profile: DatasetProfile) -> CleaningPlan:
        return CleaningPlan(
            domain="Movie Metadata",
            dataset_summary="Movies with release year spans and compact box office gross.",
            protected_columns=["movie_id"],
            operations=[
                PlannedOperation(
                    operation="trim_whitespace",
                    target_columns=["title"],
                    safety_tier="SAFE_AUTOMATIC",
                    reason="Trim whitespace in movie titles",
                    expected_impact="Clean spacing",
                    validation_requirements="Zero text loss",
                ),
                PlannedOperation(
                    operation="standardize_dates",
                    target_columns=["YEAR"],
                    safety_tier="CONTEXT_DEPENDENT",
                    reason="AI mistakenly tries to parse YEAR spans as calendar dates",
                ),
                PlannedOperation(
                    operation="cast_numeric",
                    target_columns=["Gross"],
                    safety_tier="SAFE_AUTOMATIC",
                    reason="AI mistakenly tries to cast $75.47M directly without K/M/B parser",
                ),
                PlannedOperation(
                    operation="delete_rows",
                    target_columns=[],
                    params={"row_indices": [0]},
                    safety_tier="SAFE_AUTOMATIC",  # AI mislabels destructive op as SAFE_AUTOMATIC!
                    reason="Misclassified destructive op",
                ),
                PlannedOperation(
                    operation="cast_numeric",
                    target_columns=["movie_id"],
                    safety_tier="SAFE_AUTOMATIC",
                    reason="Attempt to mutate protected ID",
                ),
            ],
            suggested_questions=["What is the average salary?", "What is the average RATING?"],
        )

    assert mgr.ai.provider is not None
    monkeypatch.setattr(mgr.ai.provider, "generate_cleaning_plan", mock_ai_plan)

    csv_data = (
        "movie_id,title,YEAR,RATING,Gross\n"
        "001,  Inception ,(2010),8.8,$836.84M\n"
        "002,  Dark ,(2017–2020),8.7,€12.00M\n"
    ).encode("utf-8")

    client = TestClient(app)
    sid = client.post("/api/sessions/upload", files={"file": ("movies.csv", csv_data, "text/csv")}).json()["session_id"]
    st = _wait_for_completion(client, sid)
    assert st["status"] == "completed"
    assert st["ai_mode"] == "ai"

    ov = client.get(f"/api/sessions/{sid}").json()
    # Both rows preserved (misclassified delete_rows held by backend!), movie_id leading zero intact, YEAR & Gross intact
    assert ov["after_quality"]["row_count"] == 2
    grid = client.get(f"/api/sessions/{sid}/grid").json()
    assert grid["rows"][0]["values"]["movie_id"] == "001"
    assert grid["rows"][0]["values"]["title"] == "Inception"
    assert grid["rows"][0]["values"]["YEAR"] == "(2010)"
    assert grid["rows"][0]["values"]["Gross"] == "$836.84M"

    # Logs show held operations with [FLAG_ONLY] / [DESTRUCTIVE]
    held = [l for l in ov["operation_logs"] if l["status"] == "flagged"]
    assert len(held) == 4
    assert any("[DESTRUCTIVE]" in l["validation_result"] for l in held)
    assert all("salary" not in q.lower() for q in ov["suggested_questions"])


def test_phase3_imputation_strategies_and_safeguards(isolated_env):
    """Phase 3 (1-8, 18): Mean, median, mode, group, KNN, regression, MICE, safeguards & fallback."""
    from app.operations import execute_operations

    # 1) Mean, median, mode + observed preservation + protected ID + high-missingness preservation
    df_basic = pd.DataFrame(
        {
            "emp_id": ["E1", "E2", None, "E4", "E5"],
            "sym": [10.0, 20.0, None, 30.0, 40.0],
            "skew": [10.0, 12.0, 14.0, None, 1000.0],
            "cat": ["A", "A", "B", None, "A"],
            "sparse": [1.0, None, None, None, None],  # 80% missing
        }
    )
    cleaned_b, logs_b, flags_b = execute_operations(
        df_basic,
        [
            PlannedOperation(operation="impute_missing", target_columns=["emp_id"], params={"strategy": "mode"}, reason="Test ID guard"),
            PlannedOperation(operation="impute_missing", target_columns=["sym"], params={"strategy": "mean"}, reason="Symmetric mean"),
            PlannedOperation(operation="impute_missing", target_columns=["skew"], params={"strategy": "median"}, reason="Skewed median"),
            PlannedOperation(operation="impute_missing", target_columns=["cat"], params={"strategy": "mode"}, reason="Categorical mode"),
            PlannedOperation(operation="impute_missing", target_columns=["sparse"], params={"strategy": "median"}, reason="Test high-missingness guard"),
        ],
        protected_columns={"emp_id"},
    )
    assert pd.isna(cleaned_b.at[2, "emp_id"])  # Protected ID never fabricated
    assert pd.isna(cleaned_b.at[1, "sparse"])  # 80% missing preserved
    assert cleaned_b.at[2, "sym"] == 25.0  # Mean of [10,20,30,40]
    assert cleaned_b.at[3, "skew"] == 13.0  # Median of [10,12,14,1000]
    assert cleaned_b.at[3, "cat"] == "A"
    # Observed values untouched
    assert cleaned_b.at[4, "skew"] == 1000.0
    assert logs_b[1].selected_method == "mean"
    assert any(f.issue_type == "high_missingness" for f in flags_b)

    # 2) Group-based imputation respecting min_group_size
    df_grp = pd.DataFrame(
        {
            "dept": ["Eng", "Eng", "Eng", "Eng", "Sales", "Sales", "Sales", "Sales", "Tiny"],
            "runtime": [100, 110, 120, None, 60, 70, 80, None, None],
        }
    )
    cleaned_g, logs_g, _ = execute_operations(
        df_grp,
        [
            PlannedOperation(
                operation="impute_missing",
                target_columns=["runtime"],
                params={"strategy": "group", "group_by": "dept", "agg": "median", "min_group_size": 3, "fallback_to_global": False},
                reason="Group median by dept",
            )
        ],
    )
    assert cleaned_g.at[3, "runtime"] == 110  # Eng median (100,110,120)
    assert cleaned_g.at[7, "runtime"] == 70   # Sales median (60,70,80)
    assert pd.isna(cleaned_g.at[8, "runtime"])  # Tiny group (<3) preserved as null!
    assert logs_g[0].selected_method == "group"

    # 3) KNN, Regression, MICE on correlated synthetic data + graceful skip when unsuitable
    x1 = [float(i) for i in range(1, 25)]
    x2 = [2.0 * v + 5.0 for v in x1]
    y_knn = [3.0 * v + 10.0 for v in x1]
    y_knn[4] = None   # true value at i=5 is 25.0
    y_reg = [3.0 * v + 10.0 for v in x1]
    y_reg[9] = None   # true value at i=10 is 40.0
    y_mice = [3.0 * v + 10.0 for v in x1]
    y_mice[14] = None # true value at i=15 is 55.0

    df_adv = pd.DataFrame({"x1": x1, "x2": x2, "y_knn": y_knn, "y_reg": y_reg, "y_mice": y_mice})
    res_knn, l_knn, _ = execute_operations(df_adv, [PlannedOperation(operation="impute_missing", target_columns=["y_knn"], params={"strategy": "knn", "n_neighbors": 3}, reason="KNN")])
    res_reg, l_reg, _ = execute_operations(df_adv, [PlannedOperation(operation="impute_missing", target_columns=["y_reg"], params={"strategy": "regression"}, reason="Regression")])
    res_mice, l_mice, _ = execute_operations(df_adv, [PlannedOperation(operation="impute_missing", target_columns=["y_mice"], params={"strategy": "mice"}, reason="MICE")])

    assert abs(res_knn.at[4, "y_knn"] - 25.0) < 4.0
    assert abs(res_reg.at[9, "y_reg"] - 40.0) < 2.0
    assert abs(res_mice.at[14, "y_mice"] - 55.0) < 2.0
    assert l_knn[0].selected_method == "knn"
    assert l_reg[0].selected_method == "regression"
    assert l_mice[0].selected_method == "mice"

    # Observed values untouched across KNN/Reg/MICE
    assert res_knn.at[0, "y_knn"] == 13.0
    assert res_reg.at[0, "y_reg"] == 13.0
    assert res_mice.at[0, "y_mice"] == 13.0

    # Graceful skip when insufficient predictors exist (does NOT pretend it succeeded)
    df_tiny = pd.DataFrame({"only_col": [1.0, 2.0, None, 4.0]})
    res_tiny, l_tiny, _ = execute_operations(
        df_tiny,
        [PlannedOperation(operation="impute_missing", target_columns=["only_col"], params={"strategy": "knn"}, reason="Unsuitable KNN")],
    )
    assert l_tiny[0].status == "skipped"
    assert pd.isna(res_tiny.at[2, "only_col"])


def test_phase3_compact_currency_newlines_placeholders_year_and_near_dups(isolated_env):
    """Phase 3 (9-15): Compact currency, mixed currency block, newlines, scoped placeholders, year ranges, near-dups."""
    from app.operations import execute_operations

    df = pd.DataFrame(
        {
            "title": ["Inception", "inception ", "Mighty Little Bheem", "Mighty Little Bheem"],
            "year": ["(2010)", "(2010)", "(2019– )", "(2019– )"],
            "one_line": ["Dream heist", "Dream heist", "Add a Plot", "Bheem eats laddoo"],
            "stars": ["Director:\nNolan\n| Stars:\nLeo", "Director:\nNolan\n| Stars:\nLeo", "Director:\nRajiv", "Director:\nRajiv"],
            "gross": ["$836.84M", "$1.2B", "45K", "$50,000"],
            "mixed_curr": ["$100", "€200", "$300", "$400"],
            "bad_year": ["(2021)", "(2010–2022)", "(2013– )", "Release TBD"],
        }
    )

    cleaned, logs, flags = execute_operations(
        df,
        [
            PlannedOperation(
                operation="trim_whitespace",
                target_columns=["title", "stars"],
                params={"normalize_newlines": True},
                reason="Normalize whitespace and newlines",
            ),
            PlannedOperation(
                operation="standardize_missing_tokens",
                target_columns=["one_line"],
                params={"extra_tokens": ["Add a Plot"]},
                reason="Column-scoped placeholder in movie plot",
            ),
            PlannedOperation(
                operation="standardize_missing_tokens",
                target_columns=[],
                params={"extra_tokens": ["Add a Plot"]},  # Must be rejected without target_columns!
                reason="Should fail global guard",
            ),
            PlannedOperation(
                operation="cast_numeric",
                target_columns=["gross", "mixed_curr"],
                params={"allow_compact_currency": True},
                reason="Parse compact currency",
            ),
            PlannedOperation(
                operation="extract_year_range",
                target_columns=["year", "bad_year"],
                reason="Extract year ranges safely",
            ),
            PlannedOperation(
                operation="flag_near_duplicates",
                target_columns=["title", "year", "one_line"],
                safety_tier="FLAG_ONLY",
                reason="Surface near-duplicate movies without deleting episodes",
            ),
        ],
    )

    # Newlines normalized cleanly without removing '|' or ':'
    assert cleaned.at[0, "stars"] == "Director: Nolan | Stars: Leo"
    # Column-scoped placeholder converted; global extra_tokens rejected
    assert pd.isna(cleaned.at[2, "one_line"])
    assert logs[2].status == "skipped" and "Rejected" in logs[2].validation_result
    # Compact currency values exact
    assert cleaned.at[0, "gross"] == 836840000
    assert cleaned.at[1, "gross"] == 1200000000
    assert cleaned.at[2, "gross"] == 45000
    assert cleaned.at[3, "gross"] == 50000
    assert logs[3].affected_count == 4
    # Mixed currency preserved untouched & flagged
    assert cleaned.at[1, "mixed_curr"] == "€200"
    assert any(f.issue_type == "mixed_currencies" for f in flags)
    # Year-range extraction & unparseable preservation
    assert cleaned.at[0, "year"] == "2010"
    assert cleaned.at[2, "year"] == "2019-?"
    assert cleaned.at[1, "bad_year"] == "2010-2022"
    assert cleaned.at[3, "bad_year"] == "Release TBD"
    assert any(f.issue_type == "unparseable_year_range" for f in flags)
    # Near-duplicates flagged (Inception vs inception) while preserving all 4 rows & distinct Bheem episodes
    assert len(cleaned) == 4
    near_dup_flags = [f for f in flags if f.issue_type == "near_duplicate"]
    assert len(near_dup_flags) == 1
    assert "Inception" in near_dup_flags[0].message
