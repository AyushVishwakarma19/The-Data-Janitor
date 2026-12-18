"""Universal domain-agnostic safety, parsing, loss-prevention, anomaly detection & LLM failover test suite."""

from __future__ import annotations

import asyncio
import io
import json
import re
import time
from datetime import datetime
from pathlib import Path

import httpx
import openpyxl
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.ai_provider import AIOrchestrator, OpenAICompatibleProvider
from app.config import Settings
from app.database import Database
from app.main import app
from app.models import CleaningPlan, PlannedOperation
from app.operations import OperationContext, _op_impute_missing, execute_operations
from app.orchestrator import SessionManager
from app.profiler import _select_primary_xlsx_sheet, detect_currencies, infer_column_date_order, parse_numeric_series, profile_dataframe


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    storage_dir = tmp_path / "storage"
    db_path = storage_dir / "universal_test.db"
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


def _wait(client: TestClient, session_id: str, timeout: float = 25.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/sessions/{session_id}/status")
        assert r.status_code == 200
        d = r.json()
        if d["status"] in {"completed", "failed"}:
            return d
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for session {session_id}")


# 1. HR Messy Dataset
def test_universal_hr_messy_dataset(isolated_env):
    """Verify written-out numbers parse cleanly before imputation, names Title-Case, dates -> YYYY-MM-DD, missing contacts stay untouched."""
    csv_lines = [
        "Employee ID,Name,Age,Salary,Joining Date,Email,Phone Number",
        "H001,  alice  ,thirty,SIXTY THOUSAND,15/02/2021,email@example.com,123-456-7890",
        "H002,BOB JONES,twenty-five,55000,2020.05.01,,",
        "H003,charlie lee,N/A,one hundred twenty thousand,15th Jan 2020,charlie@acme-real.com,+1 415-555-2671",
        "H004,diana cruz,35,N/A,05-Mar-2021,,+1 415-555-0114",
    ]
    # Add 26 uncorrelated rows so |r| < 0.2 and median imputation activates cleanly (Age median 35, Salary median 65000)
    ages_tail = [68, 65, 26, 27, 52, 55, 28, 29, 44, 45, 31, 31, 40, 39, 32, 33, 38, 37, 34, 34, 36, 36, 34, 35, 35, 35]
    sals_tail = [65000, 65000, 68000, 67000, 64000, 64800, 75000, 72000, 62000, 64500, 95000, 82000, 58000, 63000, 140000, 110000, 56000, 61000, 180000, 250000, 52000, 57000, 220000, 53000, 65000, 65000]
    for i, (a, s) in enumerate(zip(ages_tail, sals_tail), start=5):
        csv_lines.append(
            f"H{i:03d},worker {i},{a},{s},2021-0{(i % 9) + 1}-12,w{i}@acme-real.com,+1 415-555-01{i:02d}"
        )
    raw = ("\n".join(csv_lines) + "\n").encode("utf-8")

    client = TestClient(app)
    sid = client.post("/api/sessions/upload", files={"file": ("hr_messy.csv", raw, "text/csv")}).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"

    grid = client.get(f"/api/sessions/{sid}/grid?page=1&page_size=50").json()
    rows = grid["rows"]
    assert len(rows) == 30

    assert rows[0]["values"]["Age"] == 30 and "Age" not in rows[0]["imputed_columns"]
    assert rows[1]["values"]["Age"] == 25 and "Age" not in rows[1]["imputed_columns"]
    assert rows[0]["values"]["Salary"] == 60000 and "Salary" not in rows[0]["imputed_columns"]
    assert rows[2]["values"]["Salary"] == 120000 and "Salary" not in rows[2]["imputed_columns"]
    # Genuine N/A imputed to median without clobbering parsed numbers
    assert rows[2]["values"]["Age"] == 35 and "Age" in rows[2]["imputed_columns"]
    assert rows[3]["values"]["Salary"] == 65000 and "Salary" in rows[3]["imputed_columns"]

    assert rows[0]["values"]["Name"] == "Alice"
    assert rows[1]["values"]["Name"] == "Bob Jones"
    assert rows[2]["values"]["Name"] == "Charlie Lee"
    assert rows[3]["values"]["Name"] == "Diana Cruz"

    for r in rows:
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(r["values"]["Joining Date"]))
    # Missing contacts in row 1 & row 3 must NEVER be fabricated/imputed
    assert rows[1]["values"]["Email"] is None and rows[1]["values"]["Phone Number"] is None
    assert rows[3]["values"]["Email"] is None
    assert rows[0]["values"]["Email"] == "email@example.com"
    assert rows[0]["values"]["Phone Number"] == "123-456-7890"


# 2. Financial / Accounting Dataset + Formula Errors + IsolationForest + Skewness Rules
def test_universal_financial_accounting_mixed_currencies_and_anomalies(isolated_env):
    """Verify parens negatives, $2.5M, %, currency codes, spreadsheet errors -> null, mixed currency block, |skew|>1 median & IsolationForest."""
    raw_s = pd.Series(["(1,250.00)", "$2.5M", "USD 1,250.00", "45.5%", "$(1,250.50)", "#DIV/0!", "#REF!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "Err:502"])
    parsed = parse_numeric_series(raw_s)
    assert float(parsed.iloc[0]) == pytest.approx(-1250.0)
    assert float(parsed.iloc[1]) == pytest.approx(2_500_000.0)
    assert float(parsed.iloc[2]) == pytest.approx(1250.0)
    assert float(parsed.iloc[3]) == pytest.approx(45.5)
    assert float(parsed.iloc[4]) == pytest.approx(-1250.5)
    for k in range(5, 12):
        assert pd.isna(parsed.iloc[k])

    assert detect_currencies(pd.Series(["USD 100", "INR 500"])) == ["INR", "USD"]
    assert detect_currencies(pd.Series(["$100", "€200"])) == ["$", "€"]

    # 55-row ledger with >=3 numeric columns (tests IsolationForest) + mixed_fx + skewed imputation
    lines = ["tx_id,net_amount,margin_pct,quantity,unit_price,mixed_fx"]
    for i in range(1, 56):
        if i == 1:
            amt = '"(1,250.00)"'
            fx = '"$100"'
        elif i == 2:
            amt = '"$2.5M"'
            fx = '"€200"'
        elif i == 3:
            amt = "#DIV/0!"  # Excel error -> null -> skewed median imputation (NOT 999999 / NaN error!)
            fx = '"$300"'
        elif i == 4:
            amt = "1000"
            fx = '"USD 400"'
        elif i == 55:
            # Explicit multivariate outlier: high quantity * tiny unit_price * huge net_amount
            lines.append(f"TX{i:03d},500000,99.0%,1,950000,\"$100\"")
            continue
        else:
            amt = f'"{1000 + (i % 7) * 150}"'
            fx = '"$100"'
        margin = f"{12.0 + (i % 5) * 2.5:.1f}%"
        qty = 5 + (i % 6)
        uprice = 100 + (i % 6) * 20
        lines.append(f"TX{i:03d},{amt},{margin},{qty},{uprice},{fx}")
    fin_csv = ("\n".join(lines) + "\n").encode("utf-8")

    client = TestClient(app)
    sid = client.post("/api/sessions/upload", files={"file": ("finance.csv", fin_csv, "text/csv")}).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"

    grid = client.get(f"/api/sessions/{sid}/grid?page=1&page_size=60").json()
    rows = grid["rows"]
    assert len(rows) == 55
    assert rows[0]["values"]["net_amount"] == pytest.approx(-1250.0)
    assert rows[1]["values"]["net_amount"] == pytest.approx(2_500_000.0)
    assert rows[0]["values"]["margin_pct"] == pytest.approx(14.5)
    # Row 2 (#DIV/0!) converted to null cleanly and imputed via median because |skew| > 1.0 (not distorted by mean of $2.5M!)
    assert "net_amount" in rows[2]["imputed_columns"]
    assert rows[2]["values"]["net_amount"] < 5000.0

    # Mixed currencies preserved untouched and flagged
    assert rows[0]["values"]["mixed_fx"] == "$100"
    assert rows[1]["values"]["mixed_fx"] == "€200"

    ov = client.get(f"/api/sessions/{sid}").json()
    assert any(f["column"] == "mixed_fx" and f["issue_type"] in {"mixed_currencies", "safety_flag_only"} for f in ov["flagged_issues"])
    assert any(f["issue_type"] == "multivariate_anomaly" for f in ov["flagged_issues"])
    assert any(l["operation"] == "flag_multivariate_anomalies" and l["selected_method"] == "isolation_forest" for l in ov["operation_logs"])


# 3. E-Commerce / CRM Dataset (cleanco, ZIP leading-zeros, invalid emails, PII & free-text protection)
def test_universal_ecommerce_crm_cleanco_email_validator_and_protections(isolated_env):
    """Verify cleanco+rapidfuzz company canonicalization, leading-zero ZIPs, email-validator flags & protected free-text."""
    reviews = [f"Great fast delivery and sturdy packaging order note number {i}!" for i in range(1, 21)]
    df_lines = ["order_id,vendor,zip_code,customer_email,ship_date,review_text,amount"]
    vendors = [
        "Acme Inc.", "Acme Inc.", "Acme Inc.", "ACME Corp", "Acme Corporation",
        "Beta Ltd", "Beta Ltd", "Beta Limited",
    ]
    zips = ["02139", "02139-1234", "10001", "94107", "07001", "02139", "10001", "94107"]
    emails = [
        "alice@shop.io", "bob@@invalid", "not-an-email", "carol@store.com",
        "", "dave@retail.org", "eve@site.net", "frank@site.net",
    ]
    dates = ["2025-01-10", "", "2025/02/15", "15-Mar-2025", "2025-04-01", "2025-05-01", "2025-06-01", "2025-07-01"]
    for i in range(20):
        v = vendors[i % len(vendors)]
        z = zips[i % len(zips)]
        em = emails[i % len(emails)] if i < 8 else f"cust{i}@shop.io"
        dt = dates[i % len(dates)]
        rev = "" if i == 4 else reviews[i]
        amt = f"${50 + i * 5}.00"
        df_lines.append(f"ORD-{i+1:03d},{v},{z},{em},{dt},{rev},{amt}")
    crm_csv = ("\n".join(df_lines) + "\n").encode("utf-8")

    client = TestClient(app)
    sid = client.post("/api/sessions/upload", files={"file": ("crm_orders.csv", crm_csv, "text/csv")}).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"

    grid = client.get(f"/api/sessions/{sid}/grid?page=1&page_size=30").json()
    rows = grid["rows"]
    # Vendors canonicalized via cleanco + rapidfuzz while Beta stays distinct from Acme
    vendor_vals = {r["values"]["vendor"] for r in rows}
    assert vendor_vals == {"Acme Inc.", "Beta Ltd"}
    # Protected leading-zero ZIP codes remain strings
    assert rows[0]["values"]["zip_code"] == "02139"
    assert rows[1]["values"]["zip_code"] == "02139-1234"
    # Missing date, missing email, missing free-text review NEVER imputed/fabricated
    assert rows[1]["values"]["ship_date"] is None
    assert rows[4]["values"]["customer_email"] is None
    assert rows[4]["values"]["review_text"] is None
    # Invalid emails preserved untouched and flagged via email-validator
    assert rows[1]["values"]["customer_email"] == "bob@@invalid"
    assert rows[2]["values"]["customer_email"] == "not-an-email"

    ov = client.get(f"/api/sessions/{sid}").json()
    invalid_em_flags = [f for f in ov["flagged_issues"] if f["issue_type"] == "invalid_email_value"]
    assert len(invalid_em_flags) >= 2


# 4. BI Export with 4 Title/Comment Rows & Footer + Multi-Level Merged Excel Headers
def test_universal_bi_export_banner_comments_footer_and_multilevel_xlsx(isolated_env):
    """Verify 4 title/comment rows + Grand Total footer stripped cleanly in CSV and merged multi-level headers flattened in XLSX."""
    bi_csv = (
        "# Generated by Enterprise BI Exporter v4\n"
        "# Security Classification: Internal, Do Not Distribute\n"
        "Quarterly Regional Sales Report\n"
        "Prepared: 2026-12-14\n"
        "region,product,revenue,status\n"
        "North,Widget A,$1200,Complete\n"
        "South,Widget B,$800,Complete\n"
        "East,Widget C,$500,Pending\n"
        "Grand Total,,$2500,\n"
    ).encode("utf-8")

    client = TestClient(app)
    sid = client.post("/api/sessions/upload", files={"file": ("bi_4row.csv", bi_csv, "text/csv")}).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"

    ov = client.get(f"/api/sessions/{sid}").json()
    assert ov["after_quality"]["row_count"] == 3
    op_names = [l["operation"] for l in ov["operation_logs"]]
    assert "detect_header_offset" in op_names
    assert "strip_summary_footer" in op_names

    grid = client.get(f"/api/sessions/{sid}/grid").json()
    assert [r["values"]["region"] for r in grid["rows"]] == ["North", "South", "East"]
    assert grid["rows"][0]["values"]["revenue"] == 1200

    # XLSX workbook with 2 title/comment rows + merged super-header (Compensation -> Base/Bonus)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "CompSummary"
    ws.append(["# HR Compensation Report"])
    ws.append(["FY 2026 Overview"])
    ws.append([None, "Compensation", None, "Location"])
    ws.merge_cells("B3:C3")
    ws.append(["Employee", "Base", "Bonus", "City"])
    ws.append(["Alice", "$100000", "$15000", "Boston"])
    ws.append(["Bob", "$95000", "$10000", "Austin"])
    ws.append(["Grand Total", "$195000", "$25000", None])

    buf = io.BytesIO()
    wb.save(buf)

    sid_x = client.post(
        "/api/sessions/upload",
        files={"file": ("merged_headers.xlsx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    ).json()["session_id"]
    st_x = _wait(client, sid_x)
    assert st_x["status"] == "completed"

    ov_x = client.get(f"/api/sessions/{sid_x}").json()
    assert ov_x["after_quality"]["row_count"] == 2
    assert any(l["operation"] == "flatten_multilevel_headers" for l in ov_x["operation_logs"])
    grid_x = client.get(f"/api/sessions/{sid_x}/grid").json()
    col_names = [c["name"] for c in grid_x["columns"]]
    assert "Employee" in col_names
    assert "Compensation Base" in col_names
    assert "Compensation Bonus" in col_names
    assert "Location City" in col_names
    assert grid_x["rows"][0]["values"]["Compensation Base"] == 100000


# 5. Zero-Data-Loss Cast Guard (80% numbers + 20% meaningful text notes, and >5% lossy dates)
def test_universal_lossy_cast_protection_preserves_meaningful_text(isolated_env):
    """Verify columns with >5% unparseable observed text/dates refuse lossy coercion and keep all original values intact."""
    df_direct = pd.DataFrame(
        {
            "metric": ["10", "20", "30", "40", "50", "60", "70", "80", "pending review", "manual waiver"],
            "event_date": ["2025-01-01", "2025-02-01", "2025-03-01", "2025-04-01", "TBD Q3", "2025-06-01", "2025-07-01", "2025-08-01", "after board vote", "2025-10-01"],
        }
    )
    cleaned_dir, logs_dir, flags_dir = execute_operations(
        df_direct,
        [
            PlannedOperation(operation="cast_numeric", target_columns=["metric"], reason="Cast numeric"),
            PlannedOperation(operation="standardize_dates", target_columns=["event_date"], params={"output_format": "YYYY-MM-DD"}, reason="Standardize dates"),
        ],
    )
    assert cleaned_dir["metric"].tolist() == df_direct["metric"].tolist()
    assert cleaned_dir["event_date"].tolist() == df_direct["event_date"].tolist()
    assert any(f.issue_type == "lossy_numeric_cast_refused" and "pending review" in f.message for f in flags_dir)
    assert any(f.issue_type == "lossy_date_cast_refused" and "TBD Q3" in f.message for f in flags_dir)
    assert logs_dir[0].status == "flagged"
    assert logs_dir[1].status == "flagged"

    # Full E2E upload test: 80% numbers (24 rows) + 20% meaningful text notes (6 rows)
    rows = ["item_id,amount_or_note"]
    notes = ["pending invoice", "manual approval", "disputed charge", "deferred billing", "see contract", "waived fee"]
    for i in range(24):
        rows.append(f"IT{i+1:02d},{100 + i * 10}")
    for i, note in enumerate(notes):
        rows.append(f"IT{i+25:02d},{note}")
    lossy_csv = ("\n".join(rows) + "\n").encode("utf-8")

    client = TestClient(app)
    sid = client.post("/api/sessions/upload", files={"file": ("lossy_guard.csv", lossy_csv, "text/csv")}).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"

    grid = client.get(f"/api/sessions/{sid}/grid?page=1&page_size=50").json()
    vals = [str(r["values"]["amount_or_note"]) for r in grid["rows"]]
    for note in notes:
        assert note in vals
    ov = client.get(f"/api/sessions/{sid}").json()
    assert any(f["issue_type"] == "lossy_numeric_cast_refused" and f["column"] == "amount_or_note" for f in ov["flagged_issues"])


# 6. Multi-Provider Free-Tier LLM Failover & Local-Row Privacy Guard
def test_universal_multi_provider_failover_and_local_privacy(monkeypatch: pytest.MonkeyPatch):
    """Verify Groq -> Gemini -> OpenRouter failover, fallback to LocalDeterministicEngine, and zero raw sample leakage."""
    cfg = Settings(
        ai_provider="groq",
        groq_api_key="gsk-test-1",
        gemini_api_key="AIza-test-2",
        openrouter_api_key="sk-or-test-3",
    )
    chain = cfg.provider_configs()
    assert [c["provider"] for c in chain] == ["groq", "gemini", "openrouter"]
    assert "generativelanguage.googleapis.com/v1beta/openai" in chain[1]["base_url"]
    assert "openrouter.ai/api/v1" in chain[2]["base_url"]

    # Verify _compact_profile_payload keeps raw dataset rows local (never leaked to LLM)
    secret_df = pd.DataFrame(
        {
            "customer_email": ["topsecret.alice@private-bank.com", "topsecret.bob@private-bank.com"],
            "balance": [1000.0, 2500.0],
        }
    )
    prof = profile_dataframe(secret_df)
    payload = OpenAICompatibleProvider._compact_profile_payload(prof)
    dumped = json.dumps(payload)
    assert "sample_rows" not in payload
    assert all("sample_values" not in col for col in payload["columns"])
    assert "pattern_signatures" in payload["columns"][0]
    assert "top_values" in payload["columns"][0]
    assert "skewness" in payload["columns"][1]
    assert dumped  # valid compact JSON schema summary

    orch = AIOrchestrator(cfg)
    assert [p.name for p in orch.providers] == ["groq", "gemini", "openrouter"]

    req_groq = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")

    async def fail_groq(profile):
        raise httpx.HTTPStatusError("429 Too Many Requests", request=req_groq, response=httpx.Response(429, request=req_groq))

    async def ok_gemini(profile):
        return CleaningPlan(
            domain="Banking Ledger",
            dataset_summary="Compact ledger schema.",
            operations=[PlannedOperation(operation="trim_whitespace", target_columns=[], reason="Trim spaces")],
        )

    monkeypatch.setattr(orch.providers[0], "generate_cleaning_plan", fail_groq)
    monkeypatch.setattr(orch.providers[1], "generate_cleaning_plan", ok_gemini)

    plan, mode, notice = asyncio.run(orch.plan_cleaning(prof))
    assert mode == "ai"
    assert "gemini" in notice
    assert "failover from groq" in notice
    assert plan.domain == "Banking Ledger"

    # Now fail all 3 free-tier providers -> seamless fallback to LocalDeterministicEngine without leaking keys
    async def fail_all(profile):
        raise RuntimeError("Provider down")

    for prov in orch.providers:
        monkeypatch.setattr(prov, "generate_cleaning_plan", fail_all)

    fb_plan, fb_mode, fb_notice = asyncio.run(orch.plan_cleaning(prof))
    assert fb_mode == "fallback"
    assert "Local Deterministic Fallback" in fb_notice
    assert "gsk-test-1" not in fb_notice and "AIza-test-2" not in fb_notice and "sk-or-test-3" not in fb_notice
    assert len(fb_plan.operations) >= 1


# 7. Enumerated / Alphanumeric Category Guards & Typo Dominance Ratio Guard
def test_universal_enumerated_categories_typo_ratio_and_balanced_guards(isolated_env):
    """Verify Warehouse 1/2/3, Supplier A/B/C/D, Tier 1/2, Phase I/II, Region N/S stay distinct while rare typos & suffixes merge."""
    warehouses = (
        ["Warehouse 1"] * 6
        + ["Warehoues 1"]  # minor typo -> MUST absorb into dominant Warehouse 1
        + ["Warehouse 2"] * 5
        + ["Warehouse 3"] * 4
    )
    suppliers = (
        ["Supplier A"] * 4
        + ["Supplier B"] * 4
        + ["Supplier C"] * 4
        + ["Supplier D"] * 4
    )
    phases = (
        ["Phase I"] * 4
        + ["Phase II"] * 4
        + ["Tier 1"] * 4
        + ["Tier 2"] * 4
    )
    regions = ["Region N"] * 8 + ["Region S"] * 8
    balanced_near = ["North Annex"] * 8 + ["South Annex"] * 8
    vendors = ["Acme Corp"] * 12 + ["Acme Corp."] * 4

    df = pd.DataFrame(
        {
            "warehouse": warehouses,
            "supplier": suppliers,
            "stage": phases,
            "region": regions,
            "balanced_pair": balanced_near,
            "vendor": vendors,
        }
    )
    cleaned, _, _ = execute_operations(
        df,
        [
            PlannedOperation(
                operation="canonicalize_fuzzy_categories",
                target_columns=["warehouse", "supplier", "stage", "region", "balanced_pair", "vendor"],
                params={"threshold": 88.0},
                reason="Safe canonicalization with enumerated & dominance guards",
            )
        ],
    )
    assert set(cleaned["warehouse"].unique()) == {"Warehouse 1", "Warehouse 2", "Warehouse 3"}
    assert int((cleaned["warehouse"] == "Warehouse 1").sum()) == 7  # 6 + 1 typo absorbed
    assert set(cleaned["supplier"].unique()) == {"Supplier A", "Supplier B", "Supplier C", "Supplier D"}
    assert set(cleaned["stage"].unique()) == {"Phase I", "Phase II", "Tier 1", "Tier 2"}
    assert set(cleaned["region"].unique()) == {"Region N", "Region S"}
    assert set(cleaned["balanced_pair"].unique()) == {"North Annex", "South Annex"}
    assert set(cleaned["vendor"].unique()) == {"Acme Corp"}

    # Full end-to-end API upload test mirroring warehouse_messy_data.csv categories + balanced pair (>15% each)
    csv_lines = ["row_id,warehouse,supplier,hub_group,received_date"]
    wh_rows = (
        ["Warehouse 1"] * 8
        + ["Warehoues 1"]
        + ["Warehouse 2"] * 7
        + ["Warehouse 3"] * 6
        + ["Warehouse 1"] * 2
    )
    sup_rows = (["Supplier A", "Supplier B", "Supplier C", "Supplier D"] * 6)
    hub_rows = ["Primayr Hub"] * 10 + ["Primary Hub"] * 14  # both >15% & ratio < 3x -> NEVER collapse balanced categories!
    dates_rows = ["20/12/2022", "25/04/2023", "05/03/2023", "19/06/2023"] * 6
    for idx_r in range(24):
        csv_lines.append(
            f"W{idx_r+1:03d},{wh_rows[idx_r]},{sup_rows[idx_r]},{hub_rows[idx_r]},{dates_rows[idx_r]}"
        )
    raw = ("\n".join(csv_lines) + "\n").encode("utf-8")

    client = TestClient(app)
    sid = client.post("/api/sessions/upload", files={"file": ("warehouse_messy_data.csv", raw, "text/csv")}).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"

    grid = client.get(f"/api/sessions/{sid}/grid?page=1&page_size=50").json()
    rows = grid["rows"]
    assert {r["values"]["warehouse"] for r in rows} == {"Warehouse 1", "Warehouse 2", "Warehouse 3"}
    assert {r["values"]["supplier"] for r in rows} == {"Supplier A", "Supplier B", "Supplier C", "Supplier D"}
    assert {r["values"]["hub_group"] for r in rows} == {"Primary Hub", "Primayr Hub"}
    # Confirm DMY day-first date parsing inside end-to-end warehouse upload
    assert rows[2]["values"]["received_date"] == "2023-03-05"


# 8. Column-Level Day-First (DMY) & Month-First (MDY) Date Order Inference
def test_universal_column_level_dayfirst_and_mdy_date_inference(isolated_env):
    """Verify infer_column_date_order propagates DMY vs MDY cleanly so ambiguous dates (05/03/2023) match the column format."""
    dmy_series = pd.Series(["20/12/2022", "25/04/2023", "05/03/2023", "19-06-2023", "04.07.2023"])
    mdy_series = pd.Series(["12/20/2022", "04/25/2023", "05/03/2023", "06-19-2023", "07.04.2023"])
    assert infer_column_date_order(dmy_series) == "DMY"
    assert infer_column_date_order(mdy_series) == "MDY"

    df = pd.DataFrame({"eu_date": dmy_series, "us_date": mdy_series})
    cleaned, _, _ = execute_operations(
        df,
        [
            PlannedOperation(
                operation="standardize_dates",
                target_columns=["eu_date", "us_date"],
                params={"output_format": "YYYY-MM-DD"},
                reason="Standardize dates with column-level DMY/MDY inference",
            )
        ],
    )
    assert cleaned["eu_date"].tolist() == [
        "2022-12-20",
        "2023-04-25",
        "2023-03-05",
        "2023-06-19",
        "2023-07-04",
    ]
    assert cleaned["us_date"].tolist() == [
        "2022-12-20",
        "2023-04-25",
        "2023-05-03",
        "2023-06-19",
        "2023-07-04",
    ]

    # End-to-end API upload test verifying DD/MM/YYYY column preserves 05/03/2023 -> 2023-03-05
    csv_dmy = (
        "shipment_id,shipped_on\n"
        "S1,20/12/2022\n"
        "S2,25/04/2023\n"
        "S3,05/03/2023\n"
    ).encode("utf-8")
    client = TestClient(app)
    sid = client.post("/api/sessions/upload", files={"file": ("dmy_dates.csv", csv_dmy, "text/csv")}).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"
    grid = client.get(f"/api/sessions/{sid}/grid").json()
    assert [r["values"]["shipped_on"] for r in grid["rows"]] == [
        "2022-12-20",
        "2023-04-25",
        "2023-03-05",
    ]


def test_group_imputation_falls_back_to_global_for_empty_subgroups():
    """Group imputation must fill 100%-missing subgroups using the global column median/mode."""
    df_num = pd.DataFrame(
        {
            "fuel_system": ["dohc", "dohc", "dohc", "dohc", "ohc", "ohc", "ohc", "ohc", "ohc", "4bbl", "4bbl"],
            # Observed values: [3.1, 3.2, 3.3, 3.4] (dohc) + [3.0, 3.0, 3.2, 3.4] (ohc, group median=3.1)
            # Global median of [3.0, 3.0, 3.1, 3.2, 3.2, 3.3, 3.4, 3.4] = 3.2
            "stroke": [3.1, 3.2, 3.3, 3.4, 3.0, 3.0, 3.2, 3.4, None, None, None],
        }
    )
    ctx_num = OperationContext(df_num)
    log_num = _op_impute_missing(
        ctx_num,
        PlannedOperation(
            operation="impute_missing",
            target_columns=["stroke"],
            params={"strategy": "group", "group_by": "fuel_system", "agg": "median"},
            reason="Group median by fuel_system with global fallback",
        ),
    )
    assert log_num.status == "applied"
    assert log_num.affected_count == 3
    assert int(ctx_num.df["stroke"].isna().sum()) == 0
    assert ctx_num.df.at[8, "stroke"] == pytest.approx(3.1)  # ohc intra-group median
    assert ctx_num.df.at[9, "stroke"] == pytest.approx(3.2)  # 4bbl 100%-missing subgroup -> global median
    assert ctx_num.df.at[10, "stroke"] == pytest.approx(3.2)
    assert set(ctx_num.imputed_cells.get("stroke", {}).keys()) == {"8", "9", "10"}

    # Categorical group imputation: intra-group mode + global mode fallback for 100%-missing subgroups
    df_cat = pd.DataFrame(
        {
            "body_style": [
                "sedan", "sedan", "sedan", "sedan", "sedan", "sedan",
                "wagon", "wagon", "wagon", "wagon",
                "convertible", "convertible",
            ],
            # sedan -> 'two' (6x); wagon -> 'four' (3x + 1 None -> intra-group 'four');
            # convertible -> all None (falls back to global mode 'two')
            "num_of_doors": [
                "two", "two", "two", "two", "two", "two",
                "four", "four", "four", None,
                None, None,
            ],
        }
    )
    ctx_cat = OperationContext(df_cat)
    log_cat = _op_impute_missing(
        ctx_cat,
        PlannedOperation(
            operation="impute_missing",
            target_columns=["num_of_doors"],
            params={"method": "group", "group_by": "body_style"},
            reason="Group mode by body_style with global fallback",
        ),
    )
    assert log_cat.status == "applied"
    assert log_cat.affected_count == 3
    assert int(ctx_cat.df["num_of_doors"].isna().sum()) == 0
    assert ctx_cat.df.at[9, "num_of_doors"] == "four"   # wagon intra-group mode
    assert ctx_cat.df.at[10, "num_of_doors"] == "two"   # convertible 100%-missing -> global mode
    assert ctx_cat.df.at[11, "num_of_doors"] == "two"
    assert set(ctx_cat.imputed_cells.get("num_of_doors", {}).keys()) == {"9", "10", "11"}


def test_short_technical_codes_protected_from_fuzzy_merging():
    """Short single-token codes (<=6 chars) stay distinct while identical normalized variants & long typos unify."""
    df = pd.DataFrame(
        {
            "engine_type": ["dohc"] * 12 + ["dohcv"] + ["ohc"] * 10 + ["ohcf"],      # len = 24
            "protocol": ["http"] * 22 + ["https"] * 2,                               # len = 24
            "currency_code": ["usd"] * 18 + ["usdt"] + ["USD"] * 5,                  # len = 24
            "country": ["USA"] * 20 + ["U.S.A."] * 4,                                # len = 24
            "department": ["Engineering"] * 22 + ["Enginering"] * 2,                 # len = 24
        }
    )
    cleaned, logs, _ = execute_operations(
        df,
        [
            PlannedOperation(
                operation="canonicalize_fuzzy_categories",
                target_columns=["engine_type", "protocol", "currency_code", "country", "department"],
                params={"threshold": 88.0},
                reason="Safe canonicalization protecting short technical codes",
            )
        ],
    )
    assert {"dohc", "dohcv", "ohc", "ohcf"}.issubset(set(cleaned["engine_type"]))
    assert {"http", "https"} == set(cleaned["protocol"])
    assert "usdt" in set(cleaned["currency_code"])
    assert cleaned["currency_code"].str.lower().nunique() == 2  # usd/USD unified, usdt distinct
    assert cleaned["country"].nunique() == 1                    # USA & U.S.A. unified
    assert cleaned["department"].unique().tolist() == ["Engineering"]


def test_short_uppercase_acronyms_preserved_in_case_and_category_normalization():
    """Short 2-4 char all-caps acronyms stay uppercase while normal words Title Case cleanly."""
    df_case = pd.DataFrame(
        {
            "Department": ["finance", "marketing", "HR", "IT", "QA", "PR", "VP", "CEO", "R&D", "USA", "UK", "EU"],
            "Full_Name": ["  alice  ", "BOB SMITH", "carol jones", "diana prince"] * 3,
        }
    )
    cleaned_case, _, _ = execute_operations(
        df_case,
        [
            PlannedOperation(
                operation="normalize_case",
                target_columns=["Department", "Full_Name"],
                params={"style": "title", "only_uniform_case": True},
                reason="Title case with acronym protection",
            )
        ],
    )
    assert cleaned_case["Department"].tolist() == [
        "Finance", "Marketing", "HR", "IT", "QA", "PR", "VP", "CEO", "R&D", "USA", "UK", "EU"
    ]
    assert cleaned_case["Full_Name"].tolist()[:3] == ["Alice", "Bob Smith", "Carol Jones"]

    df_cat = pd.DataFrame(
        {
            "Department": [
                "HR", "HR", "IT", "IT", "it",
                "finance", "FINANCE", "marketing", "R&D", "QA", "CEO", "CFO", "CTO", "UAE",
            ]
        }
    )
    cleaned_cat, _, _ = execute_operations(
        df_cat,
        [
            PlannedOperation(
                operation="standardize_categories",
                target_columns=["Department"],
                reason="Unify category casing without corrupting acronyms",
            )
        ],
    )
    vals = cleaned_cat["Department"].tolist()
    assert vals[0:5] == ["HR", "HR", "IT", "IT", "IT"]
    assert vals[5:9] == ["Finance", "Finance", "Marketing", "R&D"]
    assert vals[9:] == ["QA", "CEO", "CFO", "CTO", "UAE"]


def test_midnight_zero_dates_formatted_without_time_component():
    """Date/datetime columns at 100% 00:00:00 strip midnight time components to clean YYYY-MM-DD."""
    df = pd.DataFrame(
        {
            "hire_str": ["2010-08-06 00:00:00", "2015-03-23 00:00:00", "2021-03-13T00:00:00", None],
            "hire_dt": pd.to_datetime(["2010-08-06 00:00:00", "2015-03-23 00:00:00", "2021-03-13 00:00:00", None]),
            "event_ts": ["2010-08-06 14:30:00", "2015-03-23 09:15:00", "2021-03-13 00:00:00", None],
        }
    )
    cleaned, logs, _ = execute_operations(
        df,
        [
            PlannedOperation(
                operation="standardize_dates",
                target_columns=["hire_str", "hire_dt"],
                params={"output_format": "YYYY-MM-DDTHH:MM:SS"},
                reason="Normalize dates and drop midnight-zero time part",
            ),
            PlannedOperation(
                operation="standardize_dates",
                target_columns=["event_ts"],
                params={"output_format": "YYYY-MM-DDTHH:MM:SS"},
                reason="Preserve non-midnight timestamps when time component requested",
            ),
        ],
    )
    assert cleaned["hire_str"].iloc[:3].tolist() == ["2010-08-06", "2015-03-23", "2021-03-13"]
    assert pd.isna(cleaned["hire_str"].iloc[3])
    assert cleaned["hire_dt"].iloc[:3].tolist() == ["2010-08-06", "2015-03-23", "2021-03-13"]
    assert pd.isna(cleaned["hire_dt"].iloc[3])
    assert not pd.api.types.is_datetime64_any_dtype(cleaned["hire_dt"])
    # Non-midnight timestamps keep time when datetime format was explicitly requested
    assert cleaned["event_ts"].iloc[0] == "2010-08-06T14:30:00"


def test_multisheet_xlsx_prefers_raw_source_over_wider_derived_sheet(isolated_env, tmp_path: Path):
    """Multi-sheet XLSX selects Raw_Data over a wider derived Workbook tab while preserving other tabs on export."""
    wb = openpyxl.Workbook()
    ws_raw = wb.active
    ws_raw.title = "Raw_Data"
    ws_raw.append(["Full_Name", "Department", "Hire_Date", "Hire_Date_Excel", "Salary"])
    for idx in range(25):
        dept = ["HR", "IT", "it", "finance", "Finance", "marketing", "Marketing", "LEGAL"][idx % 8]
        name = ["  alice smith  ", "BOB JONES", "carol davis", "  dave brown"][idx % 4]
        dt_val = ["2010-08-06 00:00:00", "15/02/2021", "2020-05-01", "March 5, 2022"][idx % 4]
        dt_excel = datetime(2010 + (idx % 5), 8, 6, 0, 0)
        sal = ["$60,000", "75000", "$80,000", "65000"][idx % 4]
        ws_raw.append([name, dept, dt_val, dt_excel, sal])

    # Derived wider tab (8 columns vs 5 in Raw_Data, already cleaned + extra derived columns)
    ws_wb = wb.create_sheet(title="Workbook")
    ws_wb.append(["Emp_ID", "Full Name", "Department", "Hire Date", "Day", "Month", "Year", "Salary"])
    for idx in range(25):
        ws_wb.append([f"E{idx+1:03d}", "Alice Smith", "Finance", datetime(2010, 8, 6, 0, 0), "Fri", "Aug", 2010, 60000])

    # Small documentation/guide tab
    ws_guide = wb.create_sheet(title="Data_Issues_Guide")
    ws_guide.append(["Column", "Issue Type", "Description"])
    ws_guide.append(["Full_Name", "Whitespace", "Leading/trailing spaces"])

    xlsx_path = tmp_path / "dirty_multisheet.xlsx"
    wb.save(xlsx_path)
    wb.close()

    assert _select_primary_xlsx_sheet(xlsx_path, ["Raw_Data", "Workbook", "Data_Issues_Guide"]) == "Raw_Data"
    # Even without 'Raw' in the name, a messier source sheet wins over a wider clean derived sheet of equal rows
    wb2 = openpyxl.Workbook()
    ws_src = wb2.active
    ws_src.title = "Orders_Input"
    ws_src.append(["Customer", "Region", "Order_Date", "Amount"])
    for idx in range(25):
        ws_src.append(["  alice  ", ["HR", "IT", "finance", "marketing"][idx % 4], "2010-08-06 00:00:00", "$1,250"])
    ws_clean = wb2.create_sheet(title="Orders_Formatted")
    ws_clean.append(["ID", "Customer", "Region", "Order_Date", "Day", "Month", "Year", "Amount"])
    for idx in range(25):
        ws_clean.append([idx + 1, "Alice", "Finance", datetime(2010, 8, 6, 0, 0), "Fri", "Aug", 2010, 1250])
    xlsx_path2 = tmp_path / "unnamed_raw.xlsx"
    wb2.save(xlsx_path2)
    wb2.close()
    assert _select_primary_xlsx_sheet(xlsx_path2, ["Orders_Input", "Orders_Formatted"]) == "Orders_Input"

    # End-to-end upload + export verifies Raw_Data is cleaned and Workbook + Data_Issues_Guide are preserved
    client = TestClient(app)
    sid = client.post(
        "/api/sessions/upload",
        files={"file": ("dirty_dataset_cleaning.xlsx", xlsx_path.read_bytes(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    ).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"

    ov = client.get(f"/api/sessions/{sid}").json()
    assert ov["summary"]["sheet_name"] == "Raw_Data"
    assert [c["column"] for c in ov["column_disposition"]] == ["Full_Name", "Department", "Hire_Date", "Hire_Date_Excel", "Salary"]

    grid = client.get(f"/api/sessions/{sid}/grid?page=1&page_size=50").json()
    depts = {r["values"]["Department"] for r in grid["rows"]}
    assert {"HR", "IT", "Finance", "Marketing", "Legal"} == depts
    for r in grid["rows"]:
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(r["values"]["Hire_Date"]))
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(r["values"]["Hire_Date_Excel"]))

    exp = client.get(f"/api/sessions/{sid}/export")
    assert exp.status_code == 200
    out_wb = openpyxl.load_workbook(io.BytesIO(exp.content), read_only=True, data_only=True)
    assert out_wb.sheetnames == ["Raw_Data", "Workbook", "Data_Issues_Guide"]
    wb_rows = list(out_wb["Workbook"].iter_rows(values_only=True))
    guide_rows = list(out_wb["Data_Issues_Guide"].iter_rows(values_only=True))
    out_wb.close()
    assert len(wb_rows) == 26  # Header + 25 rows preserved untouched
    assert wb_rows[0][0] == "Emp_ID"
    assert len(guide_rows) == 2
    assert guide_rows[1][0] == "Full_Name"



