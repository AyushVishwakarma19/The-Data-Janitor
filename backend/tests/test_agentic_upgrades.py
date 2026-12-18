"""Test suite for agentic upgrades: smart ingestion, rapidfuzz, entities, 2-pass reflection & pandera proof."""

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
from app.main import app
from app.models import CleaningPlan, DatasetProfile, PlannedOperation
from app.operations import execute_operations
from app.orchestrator import SessionManager
from app.profiler import profile_dataframe, read_dataset_file


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    storage_dir = tmp_path / "storage"
    db_path = storage_dir / "upgrade_test.db"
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


def test_smart_encoding_delimiter_and_ftfy_mojibake_repair(isolated_env, tmp_path: Path):
    """Verify semicolon delimiter detection, charset recovery, ftfy mojibake repair, and audit logging."""
    raw_text = (
        "customer_name;city;note\n"
        "JosÃ© GarcÃ­a;MÃ¼nchen;Itâ€™s paid\n"
        "CafÃ© Owner;ZÃ¼rich;All good\n"
    )
    client = TestClient(app)
    sid = client.post(
        "/api/sessions/upload",
        files={"file": ("eu_sales.csv", raw_text.encode("utf-8"), "text/csv")},
    ).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"

    grid = client.get(f"/api/sessions/{sid}/grid").json()
    assert grid["rows"][0]["values"]["customer_name"] == "José García"
    assert grid["rows"][0]["values"]["city"] == "München"
    assert grid["rows"][0]["values"]["note"] == "It's paid"
    assert grid["rows"][1]["values"]["customer_name"] == "Café Owner"

    ov = client.get(f"/api/sessions/{sid}").json()
    assert any(l["operation"] == "repair_mojibake_ftfy" and l["affected_count"] > 0 for l in ov["operation_logs"])


def test_header_offset_and_summary_footer_detection(isolated_env):
    """Verify banner metadata rows are skipped, Total/Grand Total footers stripped, while valid rows stay intact."""
    csv_text = (
        "Quarterly Revenue Report,,,\n"
        "Exported: 2026-12-14,,,\n"
        "title,region,amount,status\n"
        "Total Recall,North,$1200,yes\n"
        "Alpha Movie,South,$800,yes\n"
        "Beta Movie,East,$500,no\n"
        "Subtotal,,$2500,\n"
        "Grand Total,,$2500,\n"
    ).encode("utf-8")

    client = TestClient(app)
    sid = client.post("/api/sessions/upload", files={"file": ("bi_export.csv", csv_text, "text/csv")}).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"

    ov = client.get(f"/api/sessions/{sid}").json()
    assert ov["after_quality"]["row_count"] == 3
    grid = client.get(f"/api/sessions/{sid}/grid").json()
    assert grid["rows"][0]["values"]["title"] == "Total Recall"
    op_names = [l["operation"] for l in ov["operation_logs"]]
    assert "detect_header_offset" in op_names
    assert "strip_summary_footer" in op_names


def test_multisheet_xlsx_skips_readme_selects_data_table_and_preserves_notes(isolated_env):
    """Verify primary data sheet selection when README/Notes sheet precedes data table."""
    wb = openpyxl.Workbook()
    readme = wb.active
    readme.title = "README"
    readme.append(["Export Documentation"])
    readme.append(["Prepared for Finance Team"])

    data_ws = wb.create_sheet("Orders")
    data_ws.append(["order_id", "customer", "amount", "paid"])
    data_ws.append(["O-1", "Alice", "$100", "yes"])
    data_ws.append(["O-2", "Bob", "$250", "no"])

    buf = io.BytesIO()
    wb.save(buf)

    client = TestClient(app)
    sid = client.post(
        "/api/sessions/upload",
        files={
            "file": (
                "workbook.xlsx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    ).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"

    ov = client.get(f"/api/sessions/{sid}").json()
    assert ov["summary"]["sheet_name"] == "Orders"
    assert ov["after_quality"]["row_count"] == 2

    exp = client.get(f"/api/sessions/{sid}/export")
    wb_out = openpyxl.load_workbook(io.BytesIO(exp.content))
    assert "README" in wb_out.sheetnames
    assert wb_out["README"].cell(1, 1).value == "Export Documentation"
    assert wb_out["Orders"].cell(2, 3).value == 100


def test_domain_sentinels_and_pattern_signatures():
    """Verify sentinel detection (-999, 999999, 0000-00-00) and regex signature extraction."""
    df = pd.DataFrame(
        {
            "email": ["alice@example.com", "bob@corp.org", "carol@uni.edu", "dave@site.net", "eve@org.io"],
            "phone": ["+1 415-555-2671", "(212) 555-0199", "+44 20 7946 0958", "+1 650-555-0144", "+1 312-555-0111"],
            "country": ["USA", "United States", "UK", "DE", "France"],
            "score": ["80", "85", "-999", "90", "88"],
            "signup_date": ["2024-01-01", "2024-02-01", "0000-00-00", "2024-03-01", "2024-04-01"],
        }
    )
    prof = profile_dataframe(df)
    cmap = {c.name: c for c in prof.columns}
    assert "email" in cmap["email"].pattern_signatures
    assert "phone" in cmap["phone"].pattern_signatures
    assert cmap["phone"].is_protected_id is False
    assert "country_code" in cmap["country"].pattern_signatures
    assert "-999" in cmap["score"].sentinel_placeholders
    assert "0000-00-00" in cmap["signup_date"].sentinel_placeholders

    cleaned, _, _ = execute_operations(
        df,
        [PlannedOperation(operation="standardize_missing_tokens", target_columns=["score", "signup_date"], reason="Clear sentinels")],
    )
    assert pd.isna(cleaned.at[2, "score"])
    assert pd.isna(cleaned.at[2, "signup_date"])


def test_rapidfuzz_canonicalization_and_antonym_guard():
    """Verify rapidfuzz collapses company variants cleanly without merging Male/Female."""
    df = pd.DataFrame(
        {
            "vendor": ["Acme Corp", "Acme Corp", "Acme Corp", "ACME Corp.", "Acme Corporation", "Beta Ltd", "Beta Ltd", "Beta Limited"],
            "gender": ["Male", "Female", "Male", "Female", "Male", "Female", "Male", "Female"],
        }
    )
    cleaned, logs, _ = execute_operations(
        df,
        [
            PlannedOperation(
                operation="canonicalize_fuzzy_categories",
                target_columns=["vendor", "gender"],
                params={"threshold": 88.0},
                reason="Cluster near-duplicate vendors",
            )
        ],
    )
    assert set(cleaned["vendor"].unique()) == {"Acme Corp", "Beta Ltd"}
    assert set(cleaned["gender"].unique()) == {"Male", "Female"}
    assert logs[0].selected_method == "rapidfuzz_cluster"
    assert logs[0].affected_count == 3


def test_entity_standardization_dateparser_and_cross_column_rules():
    """Verify pycountry, phonenumbers, dateparser/Excel serials, and date-order cross-column flags."""
    df = pd.DataFrame(
        {
            "country": ["USA", "U.S.A.", "UK", "Germany", "Atlantis99"],
            "phone": ["+1 415-555-2671", "2125550199", "+44 20 7946 0958", "+49 30 123456", "not-a-phone"],
            "start_date": ["2024-01-10", "45292", "15 de marzo de 2024", "2024-05-01", "2024-06-10"],
            "end_date": ["2024-02-01", "2024-01-15", "2024-04-01", "2024-04-01", "2024-07-01"],
        }
    )
    cleaned, _, flags = execute_operations(
        df,
        [
            PlannedOperation(operation="standardize_entities", target_columns=["country", "phone"], reason="Standardize geo & phones"),
            PlannedOperation(operation="standardize_dates", target_columns=["start_date", "end_date"], params={"output_format": "YYYY-MM-DD"}, reason="Parse dates"),
            PlannedOperation(operation="validate_cross_column_rules", target_columns=[], reason="Validate date ordering"),
        ],
    )
    assert cleaned.at[0, "country"] == "United States"
    assert cleaned.at[1, "country"] == "United States"
    assert cleaned.at[2, "country"] == "United Kingdom"
    assert cleaned.at[0, "phone"] == "+14155552671"
    assert cleaned.at[1, "start_date"] == "2024-01-01"  # Excel serial 45292 -> 2024-01-01
    assert cleaned.at[2, "start_date"] == "2024-03-15"  # Spanish dateparser
    assert cleaned.at[4, "phone"] == "not-a-phone"
    assert any(f.issue_type == "invalid_phone_value" for f in flags)
    assert any(f.issue_type == "invalid_country_value" for f in flags)
    assert any(f.issue_type == "cross_column_rule" and f.row_index == 3 for f in flags)


def test_two_pass_reflection_loop_pandera_proof_and_report(isolated_env, monkeypatch: pytest.MonkeyPatch):
    """Verify Pass 1 + Reflection Pass 2 catches newly exposed duplicates, emits Pandera proof & downloads."""
    mgr, _, test_settings = isolated_env
    test_settings.groq_api_key = "mock-2pass-key"
    mgr.ai = AIOrchestrator(test_settings)

    # Mock Pass 1: deliberately ONLY run trim_whitespace & canonicalize_fuzzy_categories (no dedup in Pass 1!)
    async def mock_pass1(profile: DatasetProfile) -> CleaningPlan:
        return CleaningPlan(
            domain="Vendor Ledger",
            dataset_summary="Vendors requiring two-pass reflection.",
            operations=[
                PlannedOperation(
                    operation="trim_whitespace",
                    target_columns=["vendor", "city"],
                    safety_tier="SAFE_AUTOMATIC",
                    reason="Trim spaces",
                ),
                PlannedOperation(
                    operation="canonicalize_fuzzy_categories",
                    target_columns=["vendor"],
                    params={"threshold": 88.0},
                    safety_tier="SAFE_AUTOMATIC",
                    reason="Canonicalize vendor names",
                ),
            ],
        )

    async def mock_pass2(profile: DatasetProfile, residual_diagnostics, pass1_logs) -> CleaningPlan:
        return CleaningPlan(
            domain="Vendor Ledger",
            dataset_summary="Pass 2 duplicate repair.",
            operations=[
                PlannedOperation(
                    operation="remove_exact_duplicates",
                    target_columns=[],
                    safety_tier="SAFE_AUTOMATIC",
                    reason="Reflection Pass: remove newly exposed exact duplicates",
                )
            ],
        )

    assert mgr.ai.provider is not None
    monkeypatch.setattr(mgr.ai.provider, "generate_cleaning_plan", mock_pass1)
    monkeypatch.setattr(mgr.ai.provider, "generate_reflection_plan", mock_pass2)

    csv_unique_raw = (
        "vendor,city,amount\n"
        "Acme Corp,NYC,100\n"
        "Acme Corp , NYC,100\n"
        "Acme Corp,NYC ,100\n"
        "ACME Corp.,NYC,100\n"
        "Beta Inc,LA,200\n"
    ).encode("utf-8")

    client = TestClient(app)
    sid = client.post("/api/sessions/upload", files={"file": ("vendors.csv", csv_unique_raw, "text/csv")}).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"

    ov = client.get(f"/api/sessions/{sid}").json()
    # Before Pass 1: 0 exact duplicates. After Pass 1 trim + rapidfuzz merge: 3 exposed exact duplicates removed in Reflection Pass 2!
    assert ov["before_quality"]["duplicate_rows"] == 0
    assert ov["after_quality"]["duplicate_rows"] == 0
    assert ov["after_quality"]["row_count"] == 2
    assert any("[Reflection Pass]" in l["validation_result"] for l in ov["operation_logs"])

    # Pandera schema verification proof & consolidated ready_to_export outcome
    vproof = ov["verification_proof"]
    assert vproof["schema_valid"] is True
    assert vproof["checks_passed"] == vproof["checks_total"]
    assert ov["summary"]["cleaning_status"] == "ready_to_export"

    # Zero snapshot disk bloat
    assert not (mgr.session_dir(sid) / "history").exists()

    # Report endpoint works in both .md and .json
    r_md = client.get(f"/api/sessions/{sid}/report?format=md")
    assert r_md.status_code == 200 and "Pandera Schema Verification Proof" in r_md.text
    r_js = client.get(f"/api/sessions/{sid}/report?format=json")
    assert r_js.status_code == 200 and r_js.json()["verification_proof"]["schema_valid"] is True


def test_hr_written_numbers_name_titlecase_joining_date_and_dummy_contacts(isolated_env):
    import re
    import pandas as pd
    from app.profiler import parse_numeric_series

    # Direct verification of written-out English number parser before imputation
    raw_nums = pd.Series(
        ["thirty", "twenty-five", "SIXTY THOUSAND", "one hundred twenty thousand", "2.5 million", "unknown", "N/A"]
    )
    parsed = parse_numeric_series(raw_nums)
    assert float(parsed.iloc[0]) == 30.0
    assert float(parsed.iloc[1]) == 25.0
    assert float(parsed.iloc[2]) == 60000.0
    assert float(parsed.iloc[3]) == 120000.0
    assert float(parsed.iloc[4]) == 2_500_000.0
    assert pd.isna(parsed.iloc[5]) and pd.isna(parsed.iloc[6])

    # End-to-end HR CSV with >=25 non-null values so median imputation activates on genuine N/A cells
    # Ages (29 non-null -> group/global median 35, right-skewed, |r| < 0.2 vs Salary)
    even_ages = ["thirty", "35", 68, 26, 52, 28, 44, 31, 40, 32, 38, 34, 36, 34, 35]
    odd_ages = ["twenty-five", "N/A", 65, 27, 55, 29, 45, 31, 39, 33, 37, 34, 36, 35, 35]
    ages = [x for pair in zip(even_ages, odd_ages) for x in pair]
    # Salaries (29 non-null -> group/global median 65000, right-skewed, |r| < 0.2 vs Age)
    even_sals = ["SIXTY THOUSAND", "N/A", 65000, 68000, 64000, 75000, 62000, 95000, 58000, 140000, 56000, 180000, 52000, 220000, 65000]
    odd_sals = [55000, "one hundred twenty thousand", 65000, 67000, 64800, 72000, 64500, 82000, 63000, 110000, 61000, 250000, 57000, 53000, 65000]
    salaries = [x for pair in zip(even_sals, odd_sals) for x in pair]
    names = [
        "  alice  ", "BOB SMITH", "charlie brown", "diana prince",
        "evan wright", "fiona clark", "GEORGE HALL", "hannah king",
        "ian scott", "julia adams", "kevin baker", "laura green",
        "mason hill", "nora young", "oliver allen", "paula nelson",
        "quinn carter", "rachel mitchell", "sam perez", "tina roberts",
        "uma turner", "victor phillips", "wendy campbell", "xander parker",
        "yara evans", "zane edwards", "amy collins", "brian stewart",
        "claire morris", "derek rogers",
    ]
    joining_dates = [
        "15/02/2021", "2020.05.01", "15th Jan 2020", "05-Mar-2021",
        "March 5, 2022", "2021-06-15", "2019-11-20", "2022-01-10",
    ] + [f"2021-0{(i % 9) + 1}-12" for i in range(22)]
    emails = [
        "email@example.com", "user@domain.com", "name@company.org", "diana@acme-real.com",
    ] + [f"emp{i:03d}@acme-real.com" for i in range(5, 31)]
    phones = [
        "123-456-7890", "098-765-4321", "555-555-5555", "+1 415-555-2671",
    ] + [f"+1 415-555-01{i:02d}" for i in range(10, 36)]

    rows = ["Employee ID,Name,Age,Salary,Joining Date,Department,Email,Phone Number"]
    for i in range(30):
        dept = "engineering" if i % 2 == 0 else "Operations"
        rows.append(
            f"HR{i+1:03d},{names[i]},{ages[i]},{salaries[i]},\"{joining_dates[i]}\",{dept},{emails[i]},{phones[i]}"
        )
    hr_csv = ("\n".join(rows) + "\n").encode("utf-8")

    client = TestClient(app)
    sid = client.post("/api/sessions/upload", files={"file": ("messy_HR_data.csv", hr_csv, "text/csv")}).json()["session_id"]
    st = _wait(client, sid)
    assert st["status"] == "completed"

    grid = client.get(f"/api/sessions/{sid}/grid?page=1&page_size=50").json()
    grid_rows = grid["rows"]
    assert len(grid_rows) == 30

    # 1. Written numbers parsed as observed values (NEVER imputed to median 35 / 65000)
    r0, r1, r2, r3 = grid_rows[0], grid_rows[1], grid_rows[2], grid_rows[3]
    assert r0["values"]["Age"] == 30 and "Age" not in r0["imputed_columns"]
    assert r1["values"]["Age"] == 25 and "Age" not in r1["imputed_columns"]
    assert r0["values"]["Salary"] == 60000 and "Salary" not in r0["imputed_columns"]
    assert r3["values"]["Salary"] == 120000 and "Salary" not in r3["imputed_columns"]

    # Truly missing N/A cells ARE imputed (median 35 and 65000) and marked imputed
    assert r3["values"]["Age"] == 35 and "Age" in r3["imputed_columns"]
    assert r2["values"]["Salary"] == 65000 and "Salary" in r2["imputed_columns"]

    # 2. Person-name Title Case normalization
    assert r0["values"]["Name"] == "Alice"
    assert r1["values"]["Name"] == "Bob Smith"
    assert r2["values"]["Name"] == "Charlie Brown"
    assert r3["values"]["Name"] == "Diana Prince"

    # 3. Joining Date standardized to ISO YYYY-MM-DD
    assert r0["values"]["Joining Date"] == "2021-02-15"
    assert r1["values"]["Joining Date"] == "2020-05-01"
    assert r2["values"]["Joining Date"] == "2020-01-15"
    assert r3["values"]["Joining Date"] == "2021-03-05"
    for r in grid_rows:
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(r["values"]["Joining Date"]))

    # 4. Dummy contact placeholders left untouched & flagged FLAG_ONLY
    assert r0["values"]["Email"] == "email@example.com"
    assert r1["values"]["Email"] == "user@domain.com"
    assert r2["values"]["Email"] == "name@company.org"
    assert r0["values"]["Phone Number"] == "123-456-7890"
    assert r1["values"]["Phone Number"] == "098-765-4321"
    assert r2["values"]["Phone Number"] == "555-555-5555"
    assert r3["values"]["Phone Number"] == "+14155552671"  # valid phone still E.164 formatted

    ov = client.get(f"/api/sessions/{sid}").json()
    dummy_flags = [f for f in ov["flagged_issues"] if f["issue_type"] == "dummy_contact_placeholder"]
    flagged_vals = {str(f["original_value"]) for f in dummy_flags}
    assert {
        "email@example.com",
        "user@domain.com",
        "name@company.org",
        "123-456-7890",
        "098-765-4321",
        "555-555-5555",
    }.issubset(flagged_vals)
    assert "diana@acme-real.com" not in flagged_vals
    assert "+1 415-555-2671" not in flagged_vals
    assert any(
        l["operation"] == "validate_cross_column_rules" and "FLAG_ONLY" in l["validation_result"]
        for l in ov["operation_logs"]
    )
