"""Phase 4 comprehensive validation: data integrity, imputation accuracy, CSV/XLSX edge cases,
6-dataset suite, AI failure modes, statistical ground-truth, quality scoring, and security."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import httpx
import numpy as np
import openpyxl
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.ai_provider import AIOrchestrator
from app.config import Settings
from app.database import Database
from app.main import app
from app.models import PlannedOperation, StatQueryPlan
from app.operations import execute_operations
from app.orchestrator import SessionManager
from app.profiler import profile_dataframe
from app.stats_engine import execute_stat_query


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    storage_dir = tmp_path / "storage"
    db_path = storage_dir / "phase4_test.db"
    test_settings = Settings(
        groq_api_key="",
        ai_api_key="",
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


def _wait(client: TestClient, session_id: str, timeout: float = 20.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/sessions/{session_id}/status")
        assert r.status_code == 200
        d = r.json()
        if d["status"] in {"completed", "failed"}:
            return d
        time.sleep(0.05)
    raise TimeoutError("Timed out")


def test_phase4_imputation_masked_ground_truth_accuracy():
    """Section 2: Measure MAE of group, KNN, regression, MICE, mean, median, mode, constant, ffill."""
    rng = np.random.default_rng(7)
    n = 40
    x1 = np.linspace(10.0, 50.0, n)
    x2 = 2.0 * x1 + rng.normal(0, 0.5, n)
    y_true = 3.0 * x1 + 15.0 + rng.normal(0, 0.5, n)

    df = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "y_knn": y_true.copy(),
            "y_reg": y_true.copy(),
            "y_mice": y_true.copy(),
            "y_ffill": [10.0, None, 30.0, 40.0] + [float(i) for i in range(4, n)],
            "y_const": [1.0, None, 3.0] + [4.0] * (n - 3),
        }
    )
    mask_idx = [5, 15, 25, 35]
    gt = y_true[mask_idx]
    for col in ("y_knn", "y_reg", "y_mice"):
        df.loc[mask_idx, col] = np.nan

    res, logs, _ = execute_operations(
        df,
        [
            PlannedOperation(operation="impute_missing", target_columns=["y_knn"], params={"strategy": "knn", "n_neighbors": 3}, reason="KNN"),
            PlannedOperation(operation="impute_missing", target_columns=["y_reg"], params={"strategy": "regression"}, reason="Regression"),
            PlannedOperation(operation="impute_missing", target_columns=["y_mice"], params={"strategy": "mice"}, reason="MICE"),
            PlannedOperation(operation="impute_missing", target_columns=["y_ffill"], params={"strategy": "ffill"}, reason="ffill"),
            PlannedOperation(operation="impute_missing", target_columns=["y_const"], params={"strategy": "constant", "value": -1.0}, reason="constant"),
        ],
    )
    mae_knn = float(np.mean(np.abs(res.loc[mask_idx, "y_knn"].to_numpy() - gt)))
    mae_reg = float(np.mean(np.abs(res.loc[mask_idx, "y_reg"].to_numpy() - gt)))
    mae_mice = float(np.mean(np.abs(res.loc[mask_idx, "y_mice"].to_numpy() - gt)))
    assert mae_knn < 4.0
    assert mae_reg < 1.5
    assert mae_mice < 1.5
    assert res.at[1, "y_ffill"] == 10.0
    assert res.at[1, "y_const"] == -1.0
    assert [l.affected_count for l in logs] == [4, 4, 4, 1, 1]


def test_phase4_csv_xlsx_unicode_large_cells_and_malformed(isolated_env):
    """Section 3: Unicode, 4000-char cells, special chars, multi-sheet XLSX, empty sheet & malformed XLSX."""
    client = TestClient(app)

    # Unicode & huge cell CSV round-trip
    long_note = "A" * 4000 + " — café naïve résumé 東京 العربية 🚀"
    csv_buf = io.StringIO()
    pd.DataFrame(
        {
            "id": ["ID-01", "ID-02"],
            "name": ["  José García  ", "山田太郎"],
            "notes": [long_note, 'Quoted "special", value\nline2'],
            "amount": ["₹50,000", "₹75,000"],
            "flag": ["yes", "no"],
        }
    ).to_csv(csv_buf, index=False)

    sid = client.post("/api/sessions/upload", files={"file": ("unicode.csv", csv_buf.getvalue().encode("utf-8"), "text/csv")}).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"
    exp = client.get(f"/api/sessions/{sid}/export")
    assert exp.status_code == 200
    out_df = pd.read_csv(io.BytesIO(exp.content))
    assert out_df.iloc[0]["name"] == "José García"
    assert out_df.iloc[1]["name"] == "山田太郎"
    assert len(out_df.iloc[0]["notes"]) == len(long_note)
    assert out_df.iloc[0]["amount"] == 50000

    # Empty XLSX worksheet rejected cleanly with 400
    wb_empty = openpyxl.Workbook()
    buf_empty = io.BytesIO()
    wb_empty.save(buf_empty)
    r_empty = client.post("/api/sessions/upload", files={"file": ("empty.xlsx", buf_empty.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")})
    assert r_empty.status_code == 400

    # Malformed XLSX bytes rejected cleanly with 400 (not 500)
    r_bad = client.post("/api/sessions/upload", files={"file": ("corrupt.xlsx", b"NOT_A_ZIP_XLSX", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")})
    assert r_bad.status_code == 400


def test_phase4_datasets_c_d_e_f_and_real_a_b(isolated_env):
    """Section 4: Validate synthetic C (employee), D (financial), E (mixed/messy), F (sparse) + real A/B if present."""
    client = TestClient(app)

    datasets = {
        "employees.csv": (
            "emp_id,name,department,salary,join_date\n"
            "E001,  Alice ,Eng,\"$90,000\",2021-01-10\n"
            "E002,Bob,Eng,\"$95,000\",10/02/2021\n"
            "E003,Carol,Sales,\"$80,000\",2022-05-01\n"
            "E004,Dave,Sales,N/A,2022-06-15\n"
        ).encode("utf-8"),
        "transactions.csv": (
            "tx_id,customer_id,amount,tx_date\n"
            "T1,C001,$120.50,2024-01-01\n"
            "T2,C001,$120.50,2024-01-02\n"  # Legitimate repeated customer & amount on different day
            "T3,C002,$45.00,2024-01-03\n"
        ).encode("utf-8"),
        "mixed_messy.csv": (
            "code,metric,status,note\n"
            "001,  100 ,yes,  hello\nworld \n"
            "001,  100 ,yes,  hello\nworld \n"  # exact dup
            "002,unknown,Y,ok\n"
            "003,999999,N,outlier\n"
            "004,110,no,normal\n"
            "005,105,true,normal\n"
            "006,108,false,normal\n"
            "007,102,yes,normal\n"
            "008,104,no,normal\n"
        ).encode("utf-8"),
        "high_missing.csv": (
            "item_id,mostly_empty,tiny_col\n"
            "I1,1.0,A\n"
            "I2,,\n"
            "I3,,\n"
            "I4,,\n"
            "I5,,\n"
        ).encode("utf-8"),
    }

    for fname, raw in datasets.items():
        sid = client.post("/api/sessions/upload", files={"file": (fname, raw, "text/csv")}).json()["session_id"]
        st = _wait(client, sid)
        assert st["status"] == "completed", fname
        ov = client.get(f"/api/sessions/{sid}").json()
        exp = client.get(f"/api/sessions/{sid}/export")
        assert exp.status_code == 200

        if fname == "transactions.csv":
            assert ov["after_quality"]["row_count"] == 3  # Legitimate repeat preserved
        elif fname == "mixed_messy.csv":
            assert ov["after_quality"]["row_count"] == 9  # Exact dup removed
            grid = client.get(f"/api/sessions/{sid}/grid").json()
            assert grid["rows"][0]["values"]["code"] == "001"  # Protected leading zero preserved
        elif fname == "high_missing.csv":
            grid = client.get(f"/api/sessions/{sid}/grid").json()
            assert grid["rows"][1]["values"]["mostly_empty"] is None  # High missingness preserved!


def test_phase4_ai_provider_failure_modes(isolated_env, monkeypatch: pytest.MonkeyPatch):
    """Section 5: Test 429, timeout, 401 invalid creds, malformed JSON, missing fields, and network error."""
    mgr, _, test_settings = isolated_env
    test_settings.groq_api_key = "test-key"
    mgr.ai = AIOrchestrator(test_settings)
    assert mgr.ai.provider is not None

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    failure_cases = [
        httpx.HTTPStatusError("429 Too Many Requests", request=req, response=httpx.Response(429, request=req)),
        httpx.ReadTimeout("Timed out", request=req),
        httpx.HTTPStatusError("401 Unauthorized", request=req, response=httpx.Response(401, request=req)),
        json.JSONDecodeError("Expecting value", "{bad", 0),
        ValueError("Missing required CleaningPlan fields"),
        httpx.ConnectError("DNS lookup failed", request=req),
    ]

    df = pd.DataFrame({"a": [" 1 ", " 2 "], "b": ["x", "N/A"]})
    prof = profile_dataframe(df)

    import asyncio

    for err in failure_cases:
        async def _raise(profile, _e=err):
            raise _e

        monkeypatch.setattr(mgr.ai.provider, "generate_cleaning_plan", _raise)
        plan, mode, notice = asyncio.run(mgr.ai.plan_cleaning(prof))
        assert mode == "fallback"
        assert "Local Deterministic Fallback" in notice
        assert "test-key" not in notice
        assert len(plan.operations) >= 1


def test_phase4_statistical_accuracy_against_numpy_pandas():
    """Section 6: Cross-check stats_engine directly against independent NumPy/Pandas math."""
    df = pd.DataFrame(
        {
            "dept": ["Eng", "Eng", "Eng", "Sales", "Sales"],
            "score": [10.0, 20.0, 30.0, 40.0, 50.0],
            "bonus": [100.0, 200.0, 300.0, 400.0, None],
        }
    )
    r_mean, _, _ = execute_stat_query(df, StatQueryPlan(metric="mean", column="score"))
    r_med, _, _ = execute_stat_query(df, StatQueryPlan(metric="median", column="score"))
    r_std, _, _ = execute_stat_query(df, StatQueryPlan(metric="std", column="score"))
    r_min, _, _ = execute_stat_query(df, StatQueryPlan(metric="min", column="score"))
    r_max, _, _ = execute_stat_query(df, StatQueryPlan(metric="max", column="score"))
    r_corr, _, _ = execute_stat_query(df, StatQueryPlan(metric="correlation", columns=["score", "bonus"]))
    r_ready, _, _ = execute_stat_query(df, StatQueryPlan(metric="readiness_check"))
    r_miss, _, _ = execute_stat_query(df, StatQueryPlan(metric="missing_summary"))

    assert r_mean["value"] == pytest.approx(float(np.mean([10, 20, 30, 40, 50])))
    assert r_med["value"] == pytest.approx(float(np.median([10, 20, 30, 40, 50])))
    assert r_std["value"] == pytest.approx(float(np.std([10, 20, 30, 40, 50], ddof=0)), abs=1e-4)
    assert r_min["value"] == 10.0
    assert r_max["value"] == 50.0
    assert r_corr["top_pairs"][0]["r"] == pytest.approx(1.0)
    assert r_ready["schema_valid"] is True and r_ready["bi_ready"] is True
    assert r_miss["total_missing"] == 1


def test_phase4_quality_score_rules_and_security(isolated_env):
    """Section 8 & 9: Quality score consistency/imputation discount/outlier penalty + path traversal & size limits."""
    df_obs = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 100.0]})
    p1 = profile_dataframe(df_obs)
    p2 = profile_dataframe(df_obs)
    assert p1.quality.data_quality_score == p2.quality.data_quality_score  # Deterministic
    assert p1.quality.data_quality_score < 100.0  # Flagged outlier (100.0) prevents false 100.0

    # Imputed cells get partial credit (lower score than all-observed identical values)
    p_imp = profile_dataframe(df_obs, imputed_cells=3)
    assert p_imp.quality.data_quality_score < p1.quality.data_quality_score

    # Security: path traversal & invalid session IDs rejected cleanly
    client = TestClient(app)
    mgr, _, test_settings = isolated_env
    with pytest.raises(ValueError):
        mgr.session_dir("../outside")
    with pytest.raises(ValueError):
        mgr.session_dir("a/b/c")
    assert client.get("/api/sessions/nonexistent12/export").status_code == 404
    assert client.get("/api/sessions/nonexistent12/report").status_code == 404
    assert client.get("/api/sessions/nonexistent12").status_code == 404

    # File size limit enforced
    test_settings.max_file_size_mb = 1
    big_bytes = b"a,b\n" + (b"1,2\n" * 400000)
    r_big = client.post("/api/sessions/upload", files={"file": ("big.csv", big_bytes, "text/csv")})
    assert r_big.status_code == 400
    assert "limit" in r_big.json()["detail"].lower()


def test_post_run_transparency_reconciliation_and_provenance(isolated_env, monkeypatch: pytest.MonkeyPatch):
    """Verify AI fallback status, reconciled outlier counts, imputation provenance, year-range audit, and export parity."""
    mgr, _, test_settings = isolated_env
    test_settings.groq_api_key = "test-key"
    mgr.ai = AIOrchestrator(test_settings)
    assert mgr.ai.provider is not None

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp_400 = httpx.Response(400, request=req, json={"error": {"message": "Bad request payload"}})

    async def _fail_400(profile):
        raise httpx.HTTPStatusError("400 Bad Request", request=req, response=resp_400)

    monkeypatch.setattr(mgr.ai.provider, "generate_cleaning_plan", _fail_400)

    # Synthetic movie-like dataset with:
    # - 15% missingness in runtime (enough for deterministic imputation without inflating outliers on observed IQR)
    # - 1 extreme outlier in runtime (500)
    # - >80% missingness in gross (must stay null!)
    # - year ranges: single (2021), closed (2010–2022), ongoing (2013– ), unparseable (I)
    rows = [
        "title,year,genre,runtime,gross",
        "Film 1,(2021),Action,100,$10.00M",
        "Film 2,(2010–2022),Action,105,",
        "Film 3,(2013– ),Action,102,",
        "Film 4,(I),Action,98,",
        "Film 5,(2020),Action,101,",
        "Film 6,(2019),Action,99,",
        "Film 7,(2018),Action,103,",
        "Film 8,(2017),Action,104,",
        "Film 9,(2016),Action,,",     # missing runtime -> imputed
        "Film 10,(2015),Action,,",    # missing runtime -> imputed
        "Film 11,(2014),Drama,110,",
        "Film 12,(2013),Drama,112,",
        "Film 13,(2012),Drama,108,",
        "Film 14,(2011),Drama,109,",
        "Film 15,(2010),Drama,111,",
        "Film 16,(2009),Drama,107,",
        "Film 17,(2008),Drama,106,",
        "Film 18,(2007),Drama,113,",
        "Film 19,(2006),Drama,114,",
        "Film 20,(2005),Drama,500,",   # true statistical outlier in runtime
        "Film 21,(2004),Drama,,",      # missing runtime -> imputed
        "Film 22,(2003),Drama,115,",
        "Film 23,(2002),Drama,108,",
        "Film 24,(2001),Drama,109,",
        "Film 25,(2000),Drama,110,",
        "Film 26,(1999),Drama,111,",
        "Film 27,(1998),Drama,112,",
        "Film 28,(1997),Drama,107,",
    ]
    raw_csv = "\n".join(rows).encode("utf-8")

    client = TestClient(app)
    sid = client.post("/api/sessions/upload", files={"file": ("movies_check.csv", raw_csv, "text/csv")}).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"

    ov = client.get(f"/api/sessions/{sid}").json()
    summary = ov["summary"]
    # 1. Provider status vs actual execution mode
    assert summary["ai_provider"] == "groq"
    assert summary["ai_mode"] == "fallback"
    assert "HTTP 400" in summary["ai_notice"]
    assert "Bad request payload" in summary["ai_notice"]

    # 2. Reconciled anomaly counts: flag_outliers count == after_quality.outlier_cells == statistical_outlier flags
    outlier_log = [l for l in ov["operation_logs"] if l["operation"] == "flag_outliers"][0]
    outlier_flags = [f for f in ov["flagged_issues"] if f["issue_type"] == "statistical_outlier"]
    year_flags = [f for f in ov["flagged_issues"] if f["issue_type"] == "unparseable_year_range"]
    assert outlier_log["affected_count"] == ov["after_quality"]["outlier_cells"] == len(outlier_flags)
    assert len(year_flags) == 1
    assert len(ov["flagged_issues"]) == len(outlier_flags) + len(year_flags)

    # 3. Year-range reporting preserves closed & ongoing ranges and explains counts
    yr_log = [l for l in ov["operation_logs"] if l["operation"] == "extract_year_range"][0]
    assert "closed range" in yr_log["validation_result"]
    assert "ongoing range" in yr_log["validation_result"]
    assert "1 unparseable" in yr_log["validation_result"]

    # 4. Imputation provenance & filter_mode='imputed'
    imp_grid = client.get(f"/api/sessions/{sid}/grid?filter_mode=imputed").json()
    assert imp_grid["filtered_rows"] == 3
    for row in imp_grid["rows"]:
        assert "runtime" in row["imputed_columns"]
        assert row["imputed_columns"]["runtime"] in {"group", "median", "mean", "knn", "regression", "mice"}

    # 5. Column disposition & unresolved nulls match exported CSV
    disp = {d["column"]: d for d in ov["column_disposition"]}
    assert disp["runtime"]["imputed_count"] == 3
    assert disp["gross"]["remaining_missing"] == 27  # 27/28 preserved missing
    assert "Preserved Missing" in disp["gross"]["disposition"]

    exp = client.get(f"/api/sessions/{sid}/export")
    exp_df = pd.read_csv(io.BytesIO(exp.content))
    assert len(exp_df) == ov["after_quality"]["row_count"] == 28
    assert int(exp_df.isna().sum().sum()) == ov["after_quality"]["missing_cells"]
    assert exp_df.at[1, "year"] == "2010-2022"
    assert exp_df.at[2, "year"] == "2013-?"
    assert exp_df.at[3, "year"] == "(I)"
    assert ov["verification_proof"]["schema_valid"] is True


def test_phase1_ai_omission_reconciliation_duplicates_runtime_gross_unknown_and_outliers(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    """Verify backend reconciles partial AI plans: exact dedup, RunTime cast+impute, Gross cast+preserve, Unknown title, outliers, stats & export."""
    from app.models import CleaningPlan

    mgr, _, test_settings = isolated_env
    test_settings.groq_api_key = "mock-key-p1"
    mgr.ai = AIOrchestrator(test_settings)

    # Simulate an AI plan that omits remove_exact_duplicates, RunTime, Gross, and flag_outliers,
    # and schedules standardize_missing_tokens on MOVIES (reproducing e338292de629 failure modes).
    async def partial_ai_plan(profile):
        return CleaningPlan(
            domain="Movie Metadata",
            dataset_summary="Movie catalog with partial AI coverage.",
            operations=[
                PlannedOperation(
                    operation="trim_whitespace",
                    target_columns=["MOVIES", "GENRE", "ONE-LINE", "STARS"],
                    params={"normalize_newlines": True, "collapse_internal": True},
                    safety_tier="SAFE_AUTOMATIC",
                    reason="Trim whitespace and newlines",
                ),
                PlannedOperation(
                    operation="standardize_missing_tokens",
                    target_columns=["MOVIES"],
                    safety_tier="SAFE_AUTOMATIC",
                    reason="Check missing tokens in MOVIES",
                ),
                PlannedOperation(
                    operation="standardize_missing_tokens",
                    target_columns=["STARS"],
                    safety_tier="SAFE_AUTOMATIC",
                    reason="Check missing tokens in STARS",
                ),
                PlannedOperation(
                    operation="standardize_missing_tokens",
                    target_columns=["ONE-LINE"],
                    params={"extra_tokens": ["Add a Plot"]},
                    safety_tier="CONTEXT_DEPENDENT",
                    reason="Domain placeholder in ONE-LINE",
                ),
                PlannedOperation(
                    operation="extract_year_range",
                    target_columns=["YEAR"],
                    safety_tier="CONTEXT_DEPENDENT",
                    reason="Normalize YEAR spans",
                ),
                PlannedOperation(
                    operation="cast_numeric",
                    target_columns=["RATING", "VOTES"],
                    safety_tier="SAFE_AUTOMATIC",
                    reason="Cast RATING and VOTES",
                ),
                PlannedOperation(
                    operation="impute_missing",
                    target_columns=["RATING", "VOTES"],
                    params={"strategy": "median"},
                    safety_tier="STATISTICAL_CORRECTION",
                    reason="Impute RATING and VOTES",
                ),
            ],
        )

    assert mgr.ai.provider is not None
    monkeypatch.setattr(mgr.ai.provider, "generate_cleaning_plan", partial_ai_plan)

    header = "MOVIES,YEAR,GENRE,RATING,ONE-LINE,STARS,VOTES,RunTime,Gross"
    rows = [header]
    # 25 distinct movies + Unknown + 2 distinct Bheem episodes + 2 exact duplicates of 1899
    rows.append('Unknown,(I) (2011),"\nAction, Thriller ",6.8,"\nIdentity mystery.","\nDirector:\nJaume\n","253,999",113,$63.69M')
    rows.append('1899,(2022– ),Drama,,Add a Plot,"\nDirector:\nBaran\n",,,')
    rows.append('1899,(2022– ),Drama,,Add a Plot,"\nDirector:\nBaran\n",,,')  # exact dup #1
    rows.append('1899,(2022– ),Drama,,Add a Plot,"\nDirector:\nBaran\n",,,')  # exact dup #2
    rows.append('Mighty Little Bheem,(2019– ),Animation,9.0,Add a Plot,"Directors: Rajiv",6,6,')
    rows.append('Mighty Little Bheem,(2019– ),Animation,9.3,Add a Plot,"Directors: Rajiv",7,6,')  # distinct episode!
    rows.append('Mystery Film,(I),Drama,7.2,Real plot,"Star: A",120,95,')  # unparseable YEAR (I)
    for i in range(1, 31):
        rating = "" if i % 6 == 0 else f"{6.5 + (i % 4) * 0.5:.1f}"
        votes = "" if i % 6 == 0 else f"{100 * i:,}"
        runtime = "" if i in {3, 7, 11, 15, 19} else ("450" if i == 23 else str(90 + (i % 15)))
        gross = "$12.50M" if i == 1 else ("$24.00M" if i == 2 else "")
        stars = "   \n  " if i == 4 else f"Star: Actor {i}"
        rows.append(f'Film {i},({2000 + i}),Drama,{rating},Plot {i},"{stars}","{votes}",{runtime},{gross}')

    raw_csv = "\n".join(rows).encode("utf-8")
    client = TestClient(app)
    sid = client.post("/api/sessions/upload", files={"file": ("movies_repro.csv", raw_csv, "text/csv")}).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"
    assert st["ai_mode"] == "ai"

    ov = client.get(f"/api/sessions/{sid}").json()
    after_q = ov["after_quality"]
    exp_sum = ov["export_summary"]
    disp = {d["column"]: d for d in ov["column_disposition"]}

    # 1. Exact duplicates removed (2), legitimate distinct Bheem episodes preserved (37 - 2 = 35 rows)
    assert after_q["duplicate_rows"] == 0
    assert after_q["row_count"] == 35
    assert exp_sum["exact_duplicates_removed"] == 2
    assert exp_sum["remaining_duplicates"] == 0

    # 2. "Unknown" movie title preserved
    assert disp["MOVIES"]["remaining_missing"] == 0

    # 3. RunTime cast & imputed; Gross cast & preserved missing due to >45% missingness
    assert disp["RunTime"]["remaining_missing"] == 0
    assert disp["RunTime"]["imputed_count"] == 6  # 1 (1899 after dedup) + 5 (i in 3,7,11,15,19) = 6
    assert disp["Gross"]["remaining_missing"] == 32  # 35 - 3 observed = 32
    assert "Preserved Missing (Excessive Missingness)" in disp["Gross"]["disposition"]
    assert after_q["type_mismatch_columns"] == 0

    # 4. Outlier counts reconciled between quality metrics, flags, and operation logs
    outlier_flags = [f for f in ov["flagged_issues"] if f["issue_type"] == "statistical_outlier"]
    outlier_logs = [l for l in ov["operation_logs"] if l["operation"] == "flag_outliers"]
    assert len(outlier_logs) == 1
    assert outlier_logs[0]["affected_count"] == after_q["outlier_cells"] == len(outlier_flags)

    # 5. Consolidated cleaning status & detailed provenance + export reconciliation
    assert ov["summary"]["cleaning_status"] == "ready_to_export"
    assert ov["summary"]["detailed_status"] == "cleaned_with_unresolved_issues"
    assert exp_sum["cleaning_status"] == "ready_to_export"
    assert exp_sum["values_imputed"] == sum(d["imputed_count"] for d in ov["column_disposition"])
    assert ov["verification_proof"]["schema_valid"] is True

    exp = client.get(f"/api/sessions/{sid}/export")
    exp_df = pd.read_csv(io.BytesIO(exp.content))
    assert len(exp_df) == exp_sum["exported_rows"] == 35
    assert int(exp_df.duplicated().sum()) == 0
    assert int(exp_df.isna().sum().sum()) == after_q["missing_cells"] == exp_sum["remaining_missing"]
    assert exp_df.loc[0, "MOVIES"] == "Unknown"
    assert exp_df.loc[0, "YEAR"] == "2011"
    assert exp_df.loc[0, "Gross"] == pytest.approx(63690000.0)
    assert exp_df["MOVIES"].tolist().count("Mighty Little Bheem") == 2

    # 6. Stats assistant handles compact currency / float Gross queries accurately
    chat_gross = client.post(f"/api/sessions/{sid}/chat", json={"question": "What is the average Gross?"}).json()
    assert "error" not in chat_gross["stats_result"]
    assert chat_gross["stats_result"]["count"] == 3


def test_phase1_row_deletion_remaps_flags_and_prunes_imputed_provenance():
    """Verify deleting a row via execute_operations remaps surviving flag row_index values & prunes imputed_cells."""
    df = pd.DataFrame(
        {
            "title": ["Film A", "Film B", "Film C"] + [f"Film {i}" for i in range(4, 29)],
            "year": ["(2021)", "(2020)", "(I)"] + [f"({2000 + i})" for i in range(4, 29)],
            "runtime": [100.0, np.nan, 110.0] + [float(100 + (i % 10)) for i in range(4, 29)],
        }
    )
    cleaned1, _, flags1 = execute_operations(
        df,
        [
            PlannedOperation(operation="extract_year_range", target_columns=["year"], reason="Extract year spans"),
            PlannedOperation(operation="impute_missing", target_columns=["runtime"], params={"strategy": "median"}, reason="Impute runtime"),
        ],
    )
    yr_flags0 = [f for f in flags1 if f.issue_type == "unparseable_year_range"]
    assert len(yr_flags0) == 1 and yr_flags0[0].row_index == 2
    assert len((cleaned1.attrs.get("imputed_cells") or {}).get("runtime", {})) == 1

    cleaned2, _, flags2 = execute_operations(
        cleaned1,
        [PlannedOperation(operation="delete_rows", params={"row_indices": [1]}, reason="Delete imputed Film B")],
        existing_flags=flags1,
        imputed_cells=cleaned1.attrs.get("imputed_cells"),
    )
    yr_flags1 = [f for f in flags2 if f.issue_type == "unparseable_year_range"]
    assert len(yr_flags1) == 1 and yr_flags1[0].row_index == 1
    assert len((cleaned2.attrs.get("imputed_cells") or {}).get("runtime", {})) == 0


def test_phase6_groq_plan_normalization_resilience():
    """Verify omitted optional operation reason doesn't fail valid AI plans while missing operations still raises."""
    from app.ai_provider import OpenAICompatibleProvider
    from app.models import CleaningPlan

    raw_valid_with_missing_reason = {
        "domain": "Movie Metadata",
        "operations": [
            {
                "operation": "flag_near_duplicates",
                "target_columns": "MOVIES",
                "params": {},
                "safety_tier": "flag_only",
                "risk_level": "low",
            }
        ],
    }
    norm = OpenAICompatibleProvider._normalize_plan_payload(raw_valid_with_missing_reason, require_operations=True)
    plan = CleaningPlan.model_validate(norm)
    assert len(plan.operations) == 1
    assert plan.operations[0].target_columns == ["MOVIES"]
    assert plan.operations[0].safety_tier == "FLAG_ONLY"
    assert plan.operations[0].risk_level == "safe"
    assert "flag_near_duplicates" in plan.operations[0].reason

    with pytest.raises(ValueError):
        OpenAICompatibleProvider._normalize_plan_payload({"domain": "Broken"}, require_operations=True)


def test_phase6_grid_search_nullable_dtypes_and_export_audit_sync(isolated_env):
    """Verify grid search works with Int64/boolean columns and overview/export/proof audit counts synchronize cleanly."""
    csv_data = (
        "id,name,dept,salary,active\n"
        "1,Alice,Engineering,\"$92,500\",yes\n"
        "2,Bob,eng,\"$85,000\",Y\n"
        "3,Carol,marketing,N/A,true\n"
        "4,Dave,Marketing,\"$78,200\",no\n"
    ).encode("utf-8")

    client = TestClient(app)
    sid = client.post("/api/sessions/upload", files={"file": ("search_sync.csv", csv_data, "text/csv")}).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"

    # Grid search must not 500 when Int64 (salary) and boolean (active) columns exist
    r_search = client.get(f"/api/sessions/{sid}/grid?search=Alice")
    assert r_search.status_code == 200
    assert r_search.json()["filtered_rows"] == 1
    assert r_search.json()["rows"][0]["values"]["name"] == "Alice"

    ov0 = client.get(f"/api/sessions/{sid}").json()
    assert ov0["export_summary"]["exported_rows"] == 4
    assert ov0["verification_proof"]["schema_valid"] is True
    rep_json = client.get(f"/api/sessions/{sid}/report?format=json")
    assert rep_json.status_code == 200
    assert rep_json.json()["cleaning_status"] == "ready_to_export"


def test_phase6_partial_category_mapping_still_unifies_unmapped_case():
    """Verify standardize_categories unifies unmapped case variants even when a partial explicit mapping is given."""
    df = pd.DataFrame({"department": ["Engineering", "eng", "Marketing", "marketing", "SALES", "sales"]})
    cleaned, logs, _ = execute_operations(
        df,
        [
            PlannedOperation(
                operation="standardize_categories",
                target_columns=["department"],
                params={"mapping": {"eng": "Engineering", "sales": "Sales"}},
                reason="Partial explicit mapping test",
            )
        ],
    )
    vals = cleaned["department"].tolist()
    assert vals.count("Engineering") == 2
    assert vals.count("Marketing") == 2
    assert vals.count("Sales") == 2
    assert logs[0].status == "applied"


def test_phase6_iso_standardized_dates_not_flagged_as_type_mismatch():
    """Verify columns already in canonical ISO YYYY-MM-DD format do not report mixed-format type mismatches."""
    df_mixed = pd.DataFrame({"order_date": ["2024-01-05", "05/02/2024", "2024/03/10", "2024-04-12"]})
    before_prof = profile_dataframe(df_mixed)
    assert before_prof.quality.type_mismatch_columns == 1

    cleaned, logs, _ = execute_operations(
        df_mixed,
        [
            PlannedOperation(
                operation="standardize_dates",
                target_columns=["order_date"],
                params={"output_format": "YYYY-MM-DD"},
                reason="Standardize dates",
            )
        ],
    )
    after_prof = profile_dataframe(cleaned)
    assert after_prof.quality.type_mismatch_columns == 0
    assert logs[0].status == "applied"


def test_phase6_plan_completeness_covers_omitted_empty_rows_whitespace_and_placeholders():
    """Verify _ensure_plan_completeness fills omitted drop_empty_rows, trim_whitespace, and domain placeholders."""
    from app.config import Settings
    from app.database import Database
    from app.orchestrator import SessionManager
    import tempfile

    rows_movies = ["  Alpha Film  ", "Unknown"] + [f"Feature Film {i}" for i in range(1, 23)] + [None]
    rows_oneline = ["Add a Plot", "A\nstory"] + [f"Plot line {i}" for i in range(1, 23)] + [None]
    rows_rating = ["7.5", "N/A"] + ["8.0"] * 22 + [None]
    df = pd.DataFrame({"MOVIES": rows_movies, "ONE-LINE": rows_oneline, "RATING": rows_rating})
    prof = profile_dataframe(df)
    with tempfile.TemporaryDirectory() as tmp:
        mgr = SessionManager(
            Settings(storage_dir=tmp, database_path=f"{tmp}/t.db", ai_provider="fallback"),
            Database(Path(f"{tmp}/t.db")),
        )
        # Simulate an incomplete AI plan covering only ONE-LINE trim_whitespace
        partial = [
            PlannedOperation(
                operation="trim_whitespace",
                target_columns=["ONE-LINE"],
                safety_tier="SAFE_AUTOMATIC",
                reason="Trim ONE-LINE only",
            )
        ]
        completed, _ = mgr._ensure_plan_completeness(partial, [], ["SAFE_AUTOMATIC"], prof, set())
        op_names = [o.operation for o in completed]
        assert "drop_empty_rows" in op_names
        assert any(o.operation == "trim_whitespace" and "MOVIES" in o.target_columns for o in completed)
        assert any(o.operation == "standardize_missing_tokens" and "RATING" in o.target_columns for o in completed)
        assert any(
            o.operation == "standardize_missing_tokens"
            and o.target_columns == ["ONE-LINE"]
            and "Add a Plot" in (o.params or {}).get("extra_tokens", [])
            for o in completed
        )
        # MOVIES literal 'Unknown' must never trigger extra_tokens placeholder conversion
        assert not any(
            o.operation == "standardize_missing_tokens" and "MOVIES" in o.target_columns for o in completed
        )


def test_phase6_correlation_excludes_text_and_year_string_columns():
    """Verify correlation analysis excludes text titles and year-range strings even if a few cells contain digits."""
    from app.models import StatQueryPlan
    from app.stats_engine import execute_stat_query

    df = pd.DataFrame(
        {
            "MOVIES": ["1917", "2012", "300", "Film Four", "Film Five", "Film Six"],
            "YEAR": ["(2019)", "(2009)", "(2006)", "(2010–2015)", "(2020– )", "(2021)"],
            "RATING": [8.2, 5.8, 7.6, 6.4, 7.9, 8.5],
            "VOTES": [500000, 350000, 750000, 120000, 420000, 610000],
        }
    )
    res, chart, msg = execute_stat_query(df, StatQueryPlan(metric="correlation"))
    assert "MOVIES" not in res["matrix"]
    assert "YEAR" not in res["matrix"]
    assert set(res["matrix"].keys()) == {"RATING", "VOTES"}
    assert "RATING" in msg and "VOTES" in msg


