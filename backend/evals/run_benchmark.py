"""Standalone reproducible multi-domain evaluation harness for The Data Janitor.

Runs the full SessionManager cleaning pipeline end-to-end across 6 diverse messy
datasets (HR, Financial, E-Commerce/CRM, Warehouse Ops, Multi-Sheet BI Excel, and
a 15%-Masked Ground-Truth Imputation benchmark), prints a formatted summary table,
and saves detailed metrics to backend/evals/benchmark_report.json.

Usage:
    cd backend && python evals/run_benchmark.py
"""

from __future__ import annotations

import asyncio
import io
import json
import math
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import openpyxl
import pandas as pd

EVALS_DIR = Path(__file__).resolve().parent
BACKEND_DIR = EVALS_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings
from app.database import Database
from app.orchestrator import SessionManager
from app.profiler import MISSING_TOKENS, is_core_missing_token


def _is_originally_missing(val: Any) -> bool:
    if val is None:
        return True
    try:
        if pd.isna(val):
            return True
    except (TypeError, ValueError):
        pass
    s = str(val).strip().lower()
    return s == "" or s in MISSING_TOKENS or is_core_missing_token(s)


def _check_imputed_never_overwrote_observed(
    orig_df: pd.DataFrame,
    imputed_map: Dict[str, Dict[str, str]],
) -> int:
    """Count any imputed cell that originally held a non-missing observed value (must be 0)."""
    violations = 0
    idx_lookup = {str(idx): idx for idx in orig_df.index}
    for col, rows_dict in imputed_map.items():
        if col not in orig_df.columns:
            continue
        for row_lbl in rows_dict:
            orig_idx = idx_lookup.get(str(row_lbl))
            if orig_idx is None:
                continue
            if not _is_originally_missing(orig_df.at[orig_idx, col]):
                violations += 1
    return violations


def _build_hr_dataset() -> Tuple[str, bytes, Dict[str, Any]]:
    """1. HR Workforce Table: number words, mixed dates, dummy contacts, lowercase names, acronyms."""
    even_ages = ["thirty", "35", 68, 26, 52, 28, 44, 31, 40, 32, 38, 34, 36, 34, 35]
    odd_ages = ["twenty-five", "N/A", 65, 27, 55, 29, 45, 31, 39, 33, 37, 34, 36, 35, 35]
    ages = [x for pair in zip(even_ages, odd_ages) for x in pair]

    even_sals = [
        "SIXTY THOUSAND", "N/A", 65000, 68000, 64000, 75000, 62000, 95000,
        58000, 140000, 56000, 180000, 52000, 220000, 65000,
    ]
    odd_sals = [
        55000, "one hundred twenty thousand", 65000, 67000, 64800, 72000, 64500, 82000,
        63000, 110000, 61000, 250000, 57000, 53000, 65000,
    ]
    salaries = [x for pair in zip(even_sals, odd_sals) for x in pair]

    names = [
        "  alice johnson ", "bob smith", "charlie brown", "diana prince",
        "evan wright", "fiona clark", "george hall", "hannah king",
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
    depts = ["HR", "hr", "IT", "it", "finance", "FINANCE", "marketing", "Marketing"]

    lines = ["Employee ID,Name,Department,Age,Salary,Joining Date,Email,Phone Number"]
    for i in range(30):
        lines.append(
            f"HR{i+1:03d},{names[i]},{depts[i % len(depts)]},{ages[i]},{salaries[i]},\"{joining_dates[i]}\",{emails[i]},{phones[i]}"
        )
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    return "hr_workforce.csv", raw, {"expected_rows": 30}


def _verify_hr(
    cleaned_df: pd.DataFrame, orig_df: pd.DataFrame, imputed_map: Dict[str, Dict[str, str]],
    flags: List[Dict[str, Any]], logs: List[Dict[str, Any]], meta: Dict[str, Any]
) -> Tuple[bool, int, List[str]]:
    notes: List[str] = []
    assert len(cleaned_df) == 30, f"Expected 30 rows, got {len(cleaned_df)}"
    assert int(cleaned_df.at[0, "Age"]) == 30 and "0" not in imputed_map.get("Age", {})
    assert int(cleaned_df.at[1, "Age"]) == 25 and "1" not in imputed_map.get("Age", {})
    assert float(cleaned_df.at[0, "Salary"]) == 60000.0 and "0" not in imputed_map.get("Salary", {})
    assert float(cleaned_df.at[3, "Salary"]) == 120000.0 and "3" not in imputed_map.get("Salary", {})
    assert "3" in imputed_map.get("Age", {})
    assert "2" in imputed_map.get("Salary", {})
    assert cleaned_df.at[0, "Name"] == "Alice Johnson"
    assert cleaned_df.at[1, "Name"] == "Bob Smith"
    assert {"HR", "IT", "Finance", "Marketing"} == set(cleaned_df["Department"].unique())
    for val in cleaned_df["Joining Date"]:
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(val)), f"Bad date {val}"
    assert cleaned_df.at[0, "Email"] == "email@example.com"
    assert cleaned_df.at[0, "Phone Number"] == "123-456-7890"
    assert any(f.get("issue_type") == "dummy_contact_placeholder" for f in flags)
    imp_viol = _check_imputed_never_overwrote_observed(orig_df, imputed_map)
    notes.append("Written words parsed (30, 60000), acronyms preserved (HR/IT), dummy contacts flagged")
    return imp_viol == 0, imp_viol, notes


def _build_financial_dataset() -> Tuple[str, bytes, Dict[str, Any]]:
    """2. Financial & Accounting Ledger: parens negs, $2.5M, #DIV/0!, mixed currencies, skewed salaries."""
    lines = ["tx_id,net_amount,salary,margin_pct,quantity,unit_price,mixed_fx"]
    for i in range(1, 56):
        if i == 1:
            amt = '"(1,250.00)"'
            sal = '"$48,000"'
            fx = '"$100"'
        elif i == 2:
            amt = '"$2.5M"'
            sal = '"$2,500,000"'
            fx = '"€200"'
        elif i == 3:
            amt = "#DIV/0!"
            sal = "N/A"
            fx = '"$300"'
        elif i == 4:
            amt = "1000"
            sal = '"$52,000"'
            fx = '"USD 400"'
        elif i == 55:
            lines.append(f"TX{i:03d},500000,900000,99.0%,1,950000,\"$100\"")
            continue
        else:
            amt = f'"{1000 + (i % 7) * 150}"'
            sal = f'"{50000 + (i % 6) * 2500}"'
            fx = '"$100"'
        margin = f"{12.0 + (i % 5) * 2.5:.1f}%"
        qty = 5 + (i % 6)
        uprice = 100 + (i % 6) * 20
        lines.append(f"TX{i:03d},{amt},{sal},{margin},{qty},{uprice},{fx}")
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    return "financial_ledger.csv", raw, {"expected_rows": 55}


def _verify_financial(
    cleaned_df: pd.DataFrame, orig_df: pd.DataFrame, imputed_map: Dict[str, Dict[str, str]],
    flags: List[Dict[str, Any]], logs: List[Dict[str, Any]], meta: Dict[str, Any]
) -> Tuple[bool, int, List[str]]:
    notes: List[str] = []
    assert len(cleaned_df) == 55
    assert math.isclose(float(cleaned_df.at[0, "net_amount"]), -1250.0, rel_tol=1e-6)
    assert math.isclose(float(cleaned_df.at[1, "net_amount"]), 2_500_000.0, rel_tol=1e-6)
    assert "2" in imputed_map.get("net_amount", {})
    assert float(cleaned_df.at[2, "net_amount"]) < 5000.0
    assert "2" in imputed_map.get("salary", {})
    assert float(cleaned_df.at[2, "salary"]) < 100_000.0
    assert cleaned_df.at[0, "mixed_fx"] == "$100"
    assert cleaned_df.at[1, "mixed_fx"] == "€200"
    assert any(f.get("column") == "mixed_fx" for f in flags)
    assert any(f.get("issue_type") == "multivariate_anomaly" for f in flags)
    imp_viol = _check_imputed_never_overwrote_observed(orig_df, imputed_map)
    notes.append("Accounting parens & $2.5M parsed, #DIV/0! -> median imputed, mixed FX preserved")
    return imp_viol == 0, imp_viol, notes


def _build_ecommerce_dataset() -> Tuple[str, bytes, Dict[str, Any]]:
    """3. E-Commerce & CRM Export: cleanco suffixes, leading-zero ZIPs, invalid emails, exact dups, date-order violation."""
    vendors = [
        "Acme Inc.", "Acme Inc.", "Acme Inc.", "ACME Corp", "Acme Corporation",
        "Beta Ltd", "Beta Ltd", "Beta Limited",
    ]
    zips = ["02139", "02139-1234", "10001", "94107", "07001", "02139", "10001", "94107"]
    emails = [
        "alice@shop.io", "bob@@invalid", "not-an-email", "carol@store.com",
        "", "dave@retail.org", "eve@site.net", "frank@site.net",
    ]
    lines = ["order_id,vendor,zip_code,customer_email,order_date,ship_date,review_text,amount"]
    rows_body: List[str] = []
    for i in range(20):
        v = vendors[i % len(vendors)]
        z = zips[i % len(zips)]
        em = emails[i % len(emails)] if i < 8 else f"cust{i}@shop.io"
        odate = f"2025-01-{(i % 20) + 1:02d}"
        # Inject date-order violation on row 3 (ship_date precedes order_date)
        sdate = "2024-12-15" if i == 3 else ("" if i == 1 else f"2025-02-{(i % 20) + 1:02d}")
        rev = "" if i == 4 else f"Great fast delivery and sturdy packaging order note number {i+1}!"
        amt = f"${50 + i * 5}.00"
        row_str = f"ORD-{i+1:03d},{v},{z},{em},{odate},{sdate},{rev},{amt}"
        rows_body.append(row_str)
    # Add 2 exact duplicate rows
    rows_body.append(rows_body[0])
    rows_body.append(rows_body[2])
    raw = ("\n".join(lines + rows_body) + "\n").encode("utf-8")
    return "ecommerce_crm.csv", raw, {"expected_rows": 20}


def _verify_ecommerce(
    cleaned_df: pd.DataFrame, orig_df: pd.DataFrame, imputed_map: Dict[str, Dict[str, str]],
    flags: List[Dict[str, Any]], logs: List[Dict[str, Any]], meta: Dict[str, Any]
) -> Tuple[bool, int, List[str]]:
    notes: List[str] = []
    assert len(cleaned_df) == 20, f"Expected 20 deduplicated rows, got {len(cleaned_df)}"
    assert set(cleaned_df["vendor"].unique()) == {"Acme Inc.", "Beta Ltd"}
    assert str(cleaned_df.iloc[0]["zip_code"]) == "02139"
    assert str(cleaned_df.iloc[1]["zip_code"]) == "02139-1234"
    assert cleaned_df.iloc[1]["customer_email"] == "bob@@invalid"
    assert cleaned_df.iloc[2]["customer_email"] == "not-an-email"
    assert pd.isna(cleaned_df.iloc[1]["ship_date"])
    assert pd.isna(cleaned_df.iloc[4]["review_text"])
    assert any(f.get("issue_type") == "invalid_email_value" for f in flags)
    assert any(f.get("issue_type") == "cross_column_rule" and f.get("column") == "ship_date" for f in flags)
    imp_viol = _check_imputed_never_overwrote_observed(orig_df, imputed_map)
    notes.append("cleanco+rapidfuzz unified vendors, 2 exact dups removed, ZIPs & date-order flags intact")
    return imp_viol == 0, imp_viol, notes


def _build_warehouse_dataset() -> Tuple[str, bytes, Dict[str, Any]]:
    """4. Warehouse & Inventory Ops: Warehouse 1/2/3, Supplier A/B/C/D, DD/MM/YYYY dates, written quantities."""
    wh_rows = (
        ["Warehouse 1"] * 8
        + ["Warehoues 1"]  # minor typo -> merges into Warehouse 1
        + ["Warehouse 2"] * 7
        + ["Warehouse 3"] * 6
        + ["Warehouse 1"] * 2
    )
    sup_rows = ["Supplier A", "Supplier B", "Supplier C", "Supplier D"] * 6
    dates_rows = ["20/12/2022", "25/04/2023", "05/03/2023", "19/06/2023"] * 6
    qtys = ["twenty-five", "forty", "one hundred", "75", "120", "15"] * 4

    lines = ["shipment_id,warehouse,supplier,quantity,received_date"]
    for i in range(24):
        lines.append(f"WH{i+1:03d},{wh_rows[i]},{sup_rows[i]},{qtys[i]},{dates_rows[i]}")
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    return "warehouse_ops.csv", raw, {"expected_rows": 24}


def _verify_warehouse(
    cleaned_df: pd.DataFrame, orig_df: pd.DataFrame, imputed_map: Dict[str, Dict[str, str]],
    flags: List[Dict[str, Any]], logs: List[Dict[str, Any]], meta: Dict[str, Any]
) -> Tuple[bool, int, List[str]]:
    notes: List[str] = []
    assert len(cleaned_df) == 24
    assert set(cleaned_df["warehouse"].unique()) == {"Warehouse 1", "Warehouse 2", "Warehouse 3"}
    assert set(cleaned_df["supplier"].unique()) == {"Supplier A", "Supplier B", "Supplier C", "Supplier D"}
    assert cleaned_df.at[2, "received_date"] == "2023-03-05"  # DMY inferred!
    assert int(cleaned_df.at[0, "quantity"]) == 25
    assert int(cleaned_df.at[1, "quantity"]) == 40
    assert int(cleaned_df.at[2, "quantity"]) == 100
    imp_viol = _check_imputed_never_overwrote_observed(orig_df, imputed_map)
    notes.append("Enumerated Warehouse 1/2/3 & Supplier A-D preserved, DMY dates & word quantities parsed")
    return imp_viol == 0, imp_viol, notes


def _build_bi_multisheet_xlsx() -> Tuple[str, bytes, Dict[str, Any]]:
    """5. BI Multi-Sheet Excel Workbook: Raw_Data + Workbook + Notes, banner, Grand Total footer, HR/IT, 00:00:00."""
    wb = openpyxl.Workbook()
    ws_raw = wb.active
    ws_raw.title = "Raw_Data"
    ws_raw.append(["# Enterprise BI Export — Confidential"])
    ws_raw.append(["Generated: 2026-12-14"])
    ws_raw.append(["Emp_ID", "Full_Name", "Department", "Hire_Date", "Hire_Date_Excel", "Salary"])
    for idx in range(24):
        dept = ["HR", "IT", "it", "finance", "Finance", "marketing", "Marketing", "LEGAL"][idx % 8]
        name = ["  alice smith  ", "BOB JONES", "carol davis", "  dave brown"][idx % 4]
        dt_str = ["2010-08-06 00:00:00", "2015-03-23 00:00:00", "2020-05-01 00:00:00", "2021-03-13T00:00:00"][idx % 4]
        dt_excel = datetime(2010 + (idx % 5), 8, 6, 0, 0)
        sal = ["$60,000", "75000", "$80,000", "65000"][idx % 4]
        ws_raw.append([f"E{idx+1:03d}", name, dept, dt_str, dt_excel, sal])
    ws_raw.append(["Grand Total", None, None, None, None, "$1,680,000"])

    # Wider derived sheet with identical row count
    ws_wb = wb.create_sheet("Workbook")
    ws_wb.append(["Emp_ID", "Full Name", "Department", "Hire Date", "Day", "Month", "Year", "Salary"])
    for idx in range(24):
        ws_wb.append([f"E{idx+1:03d}", "Alice Smith", "Finance", datetime(2010, 8, 6, 0, 0), "Fri", "Aug", 2010, 60000])

    ws_notes = wb.create_sheet("Notes")
    ws_notes.append(["Tab", "Description"])
    ws_notes.append(["Raw_Data", "Unprocessed source extract"])

    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return "bi_multisheet_report.xlsx", buf.getvalue(), {"expected_rows": 24, "expected_sheet": "Raw_Data"}


def _verify_bi_multisheet(
    cleaned_df: pd.DataFrame, orig_df: pd.DataFrame, imputed_map: Dict[str, Dict[str, str]],
    flags: List[Dict[str, Any]], logs: List[Dict[str, Any]], meta: Dict[str, Any]
) -> Tuple[bool, int, List[str]]:
    notes: List[str] = []
    assert meta.get("sheet_name") == "Raw_Data", f"Expected Raw_Data sheet, got {meta.get('sheet_name')}"
    assert len(cleaned_df) == 24
    assert {"HR", "IT", "Finance", "Marketing", "Legal"} == set(cleaned_df["Department"].unique())
    for col in ("Hire_Date", "Hire_Date_Excel"):
        for val in cleaned_df[col]:
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(val)), f"Expected YYYY-MM-DD, got {val}"
    op_names = {l.get("operation") for l in logs}
    assert "detect_header_offset" in op_names
    assert "strip_summary_footer" in op_names
    imp_viol = _check_imputed_never_overwrote_observed(orig_df, imputed_map)
    notes.append("Raw_Data selected over Workbook, banners & footer stripped, HR/IT & YYYY-MM-DD clean")
    return imp_viol == 0, imp_viol, notes


def _build_masked_ground_truth_dataset() -> Tuple[str, bytes, Dict[str, Any]]:
    """6. Masked Ground-Truth Imputation Benchmark: 15% masked on correlated numeric dataset."""
    rng = np.random.default_rng(42)
    n = 100
    feature_a = np.round(np.linspace(10.0, 100.0, n), 2)
    feature_b = np.round(2.0 * feature_a + rng.normal(0.0, 1.5, n), 2)
    target_true = np.round(3.5 * feature_a + 1.2 * feature_b + 20.0 + rng.normal(0.0, 2.0, n), 2)

    gt_df = pd.DataFrame(
        {
            "record_id": [f"REC-{i+1:03d}" for i in range(n)],
            "feature_a": feature_a,
            "feature_b": feature_b,
            "target_metric": target_true,
        }
    )

    mask_indices = sorted(int(i) for i in rng.choice(n, size=15, replace=False))
    masked_df = gt_df.copy()
    masked_df.loc[mask_indices, "target_metric"] = np.nan

    raw = masked_df.to_csv(index=False).encode("utf-8")
    return "masked_ground_truth.csv", raw, {
        "gt_df": gt_df,
        "mask_indices": mask_indices,
        "masked_col": "target_metric",
    }


def _verify_masked_ground_truth(
    cleaned_df: pd.DataFrame, orig_df: pd.DataFrame, imputed_map: Dict[str, Dict[str, str]],
    flags: List[Dict[str, Any]], logs: List[Dict[str, Any]], meta: Dict[str, Any]
) -> Tuple[bool, int, List[str]]:
    gt_df: pd.DataFrame = meta["gt_df"]
    mask_indices: List[int] = meta["mask_indices"]
    masked_col: str = meta["masked_col"]
    mask_set = set(mask_indices)

    assert len(cleaned_df) == len(gt_df)
    # 1. Exact 0% observed-value mutation check across ALL unmasked cells
    mutated_observed = 0
    total_observed = 0
    for col in gt_df.columns:
        for r_idx in range(len(gt_df)):
            if col == masked_col and r_idx in mask_set:
                continue
            total_observed += 1
            gt_val = gt_df.at[r_idx, col]
            cl_val = cleaned_df.at[r_idx, col]
            if isinstance(gt_val, (int, float, np.integer, np.floating)):
                if pd.isna(cl_val) or not math.isclose(float(cl_val), float(gt_val), rel_tol=1e-9, abs_tol=1e-9):
                    mutated_observed += 1
            elif str(cl_val) != str(gt_val):
                mutated_observed += 1

    # 2. Compute exact MAE & RMSE on the 15% masked cells
    preds = cleaned_df.loc[mask_indices, masked_col].astype(float).to_numpy()
    truths = gt_df.loc[mask_indices, masked_col].astype(float).to_numpy()
    assert not np.isnan(preds).any(), "All masked cells should be imputed"
    mae = round(float(np.mean(np.abs(preds - truths))), 4)
    rmse = round(float(np.sqrt(np.mean((preds - truths) ** 2))), 4)

    imp_viol = _check_imputed_never_overwrote_observed(orig_df, imputed_map)
    total_violations = mutated_observed + imp_viol
    meta["masked_imputation_mae"] = mae
    meta["masked_imputation_rmse"] = rmse
    meta["total_observed_cells"] = total_observed
    meta["mutated_observed_cells"] = total_violations
    notes = [
        f"Masked 15/100 cells recovered via {set(imputed_map.get(masked_col, {}).values())}; "
        f"MAE={mae:.4f}, RMSE={rmse:.4f}, observed mutations={total_violations}/{total_observed}"
    ]
    return total_violations == 0, total_violations, notes


async def run_all_benchmarks(report_path: Path | None = None) -> Dict[str, Any]:
    """Execute the 6-dataset benchmark suite end-to-end through SessionManager."""
    if report_path is None:
        report_path = EVALS_DIR / "benchmark_report.json"

    specs: List[Tuple[str, Callable[[], Tuple[str, bytes, Dict[str, Any]]], Callable[..., Tuple[bool, int, List[str]]]]] = [
        ("1. HR Workforce Table", _build_hr_dataset, _verify_hr),
        ("2. Financial & Accounting Ledger", _build_financial_dataset, _verify_financial),
        ("3. E-Commerce & CRM Export", _build_ecommerce_dataset, _verify_ecommerce),
        ("4. Warehouse & Inventory Ops", _build_warehouse_dataset, _verify_warehouse),
        ("5. BI Multi-Sheet Excel Workbook", _build_bi_multisheet_xlsx, _verify_bi_multisheet),
        ("6. Masked Ground-Truth Imputation", _build_masked_ground_truth_dataset, _verify_masked_ground_truth),
    ]

    dataset_results: List[Dict[str, Any]] = []
    masked_mae: float | None = None
    masked_rmse: float | None = None

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        cfg = Settings(
            ai_provider="fallback",
            groq_api_key="",
            ai_api_key="",
            gemini_api_key="",
            openrouter_api_key="",
            storage_dir=str(tmp_path / "storage"),
            database_path=str(tmp_path / "eval_janitor.db"),
            max_file_size_mb=25,
            max_rows=100000,
        )
        db = Database(cfg.resolved_database_path)
        mgr = SessionManager(cfg, db)

        for label, builder, verifier in specs:
            fname, raw_bytes, meta = builder()
            sid = mgr.initialize_upload(fname, raw_bytes)
            await mgr.run_cleaning_pipeline(sid)

            sess = db.get_session(sid)
            assert sess is not None and sess["status"] == "completed", f"{label} failed: {sess}"
            meta["sheet_name"] = sess.get("sheet_name")

            cleaned_df, orig_df = mgr._load_working_and_original(sid)
            imputed_map = mgr._load_imputed_cells(sid)
            flags = db.get_flagged_issues(sid)
            logs = db.get_operation_logs(sid)
            vproof = json.loads(sess.get("verification_proof_json") or "{}")
            telemetry = json.loads(sess.get("telemetry_json") or "{}")

            pres_ok, viol_cnt, notes = verifier(cleaned_df, orig_df, imputed_map, flags, logs, meta)
            total_obs_est = int(meta.get("total_observed_cells") or max(1, int(orig_df.notna().sum().sum())))
            obs_pres_pct = round(max(0.0, (total_obs_est - viol_cnt) / total_obs_est * 100.0), 4)

            q_before = float(sess["quality_score_before"])
            q_after = float(sess["quality_score_after"])
            q_lift = round(q_after - q_before, 2)
            runtime_ms = float(telemetry.get("total_duration_ms") or 0.0)
            pandera_valid = bool(vproof.get("schema_valid", False))
            checks_passed = int(vproof.get("checks_passed") or 0)
            checks_total = int(vproof.get("checks_total") or 0)

            if "masked_imputation_mae" in meta:
                masked_mae = float(meta["masked_imputation_mae"])
                masked_rmse = float(meta["masked_imputation_rmse"])

            dataset_results.append(
                {
                    "benchmark": label,
                    "filename": fname,
                    "sheet_name": sess.get("sheet_name"),
                    "rows_before": int(sess["original_rows"]),
                    "rows_after": int(sess["cleaned_rows"]),
                    "quality_score_before": q_before,
                    "quality_score_after": q_after,
                    "quality_lift": q_lift,
                    "observed_value_preservation_pct": obs_pres_pct if pres_ok else 0.0,
                    "observed_value_mutations": viol_cnt,
                    "pandera_valid": pandera_valid,
                    "pandera_checks_passed": checks_passed,
                    "pandera_checks_total": checks_total,
                    "runtime_ms": runtime_ms,
                    "telemetry": telemetry,
                    "notes": notes,
                }
            )

    n_ds = len(dataset_results)
    mean_before = round(sum(r["quality_score_before"] for r in dataset_results) / n_ds, 2)
    mean_after = round(sum(r["quality_score_after"] for r in dataset_results) / n_ds, 2)
    mean_lift = round(mean_after - mean_before, 2)
    obs_pres_rate = round(sum(r["observed_value_preservation_pct"] for r in dataset_results) / n_ds, 2)
    pandera_pass_rate = round(
        sum(1 for r in dataset_results if r["pandera_valid"]) / n_ds * 100.0, 2
    )
    mean_runtime_ms = round(sum(r["runtime_ms"] for r in dataset_results) / n_ds, 2)
    all_passed = (
        obs_pres_rate == 100.0
        and pandera_pass_rate == 100.0
        and all(r["observed_value_mutations"] == 0 for r in dataset_results)
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "aggregate": {
            "total_datasets": n_ds,
            "mean_quality_score_before": mean_before,
            "mean_quality_score_after": mean_after,
            "mean_quality_lift": mean_lift,
            "observed_value_preservation_rate_pct": obs_pres_rate,
            "observed_value_mutation_rate_pct": round(100.0 - obs_pres_rate, 4),
            "pandera_contract_pass_rate_pct": pandera_pass_rate,
            "masked_imputation_mae": masked_mae,
            "masked_imputation_rmse": masked_rmse,
            "mean_runtime_ms": mean_runtime_ms,
            "all_passed": all_passed,
        },
        "datasets": dataset_results,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _print_summary(report: Dict[str, Any]) -> None:
    agg = report["aggregate"]
    print("\n=== The Data Janitor — Multi-Domain Evaluation Benchmark ===")
    header = (
        f"{'Dataset':<36} {'Rows':>10} {'Before':>7} {'After':>7} {'Lift':>7} "
        f"{'ObsPres%':>9} {'Pandera':>9} {'Time(ms)':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in report["datasets"]:
        rows_lbl = f"{r['rows_before']}->{r['rows_after']}"
        pandera_lbl = f"{r['pandera_checks_passed']}/{r['pandera_checks_total']}"
        print(
            f"{r['benchmark']:<36} {rows_lbl:>10} "
            f"{r['quality_score_before']:>7.1f} {r['quality_score_after']:>7.1f} "
            f"{r['quality_lift']:>+7.1f} {r['observed_value_preservation_pct']:>8.1f}% "
            f"{pandera_lbl:>9} {r['runtime_ms']:>9.1f}"
        )
    print("-" * len(header))
    print(f"Mean Quality Score : {agg['mean_quality_score_before']:.2f} -> {agg['mean_quality_score_after']:.2f} ({agg['mean_quality_lift']:+.2f})")
    print(f"Observed Preserved : {agg['observed_value_preservation_rate_pct']:.1f}% (Mutation Rate: {agg['observed_value_mutation_rate_pct']:.2f}%)")
    print(f"Pandera Pass Rate  : {agg['pandera_contract_pass_rate_pct']:.1f}%")
    if agg["masked_imputation_mae"] is not None:
        print(f"Masked Imputation  : MAE = {agg['masked_imputation_mae']:.4f} | RMSE = {agg['masked_imputation_rmse']:.4f}")
    print(f"Mean Runtime       : {agg['mean_runtime_ms']:.2f} ms")
    print(f"Report Saved       : {EVALS_DIR / 'benchmark_report.json'}")


def main() -> int:
    report = asyncio.run(run_all_benchmarks())
    _print_summary(report)
    return 0 if report["aggregate"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
