"""Tests for Batch 2 interactive editing, delta undo/redo, flag dismissal, and abbreviation queue."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.database import Database
from app.main import app
from app.orchestrator import SessionManager
from app.profiler import detect_abbreviation_suggestions


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    storage_dir = tmp_path / "storage"
    db_path = storage_dir / "batch2_test.db"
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


def test_detect_abbreviation_suggestions_precision_and_guards():
    df = pd.DataFrame(
        {
            "emp_id": [f"EMP-{i}" for i in range(1, 13)],
            "department": [
                "Engineering",
                "Engineering",
                "Engineering",
                "eng",
                "eng",
                "Marketing",
                "Marketing",
                "Mktg",
                "Human Resources",
                "HR",
                "Operations",
                "Ops",
            ],
            "region": [
                "Sales",
                "Sales",
                "Sales Ops",
                "Sales Ops",
                "Sales",
                "Sales Ops",
                "Sales",
                "Sales Ops",
                "Sales",
                "Sales Ops",
                "Sales",
                "Sales Ops",
            ],
        }
    )
    suggestions = detect_abbreviation_suggestions(df, protected_columns={"emp_id"})
    pairs = {(s["column"], s["short_value"], s["canonical_value"]) for s in suggestions}

    assert ("department", "eng", "Engineering") in pairs
    assert ("department", "Mktg", "Marketing") in pairs
    assert ("department", "HR", "Human Resources") in pairs
    assert ("department", "Ops", "Operations") in pairs
    # "Sales" must not be flagged as an abbreviation of multi-word "Sales Ops"
    assert not any(s["column"] == "region" for s in suggestions)
    # Protected ID columns must never be suggested
    assert not any(s["column"] == "emp_id" for s in suggestions)


def test_manual_operations_delta_undo_redo_and_pandera_refresh(isolated_env):
    mgr, db, settings = isolated_env
    rows = [
        "id,name,department,salary,age",
        "1,Alice Smith,Engineering,90000,31",
        "2,Bob Jones,eng,85000,29",
        "3,Carol Lee,Engineering,92000,34",
        "4,David Kim,Marketing,78000,28",
        "5,Elena Ruiz,Mktg,80000,30",
        "6,Frank Wu,Engineering,,33",
        "7,Grace Park,Marketing,79000,27",
        "8,Henry Adams,Engineering,95000,38",
        "9,Iris Chen,Marketing,81000,32",
        "10,Jack Patel,Engineering,88000,29",
        "11,Karen Diaz,Marketing,77000,26",
        "12,Leo Brooks,Engineering,91000,35",
        "13,Mia Foster,Marketing,82000,31",
        "14,Noah Scott,Engineering,89000,30",
        "15,Olivia Reed,Marketing,76000,25",
        "16,Paul Ward,Engineering,93000,37",
        "17,Quinn Hayes,Marketing,83000,33",
        "18,Rita Flores,Engineering,94000,36",
        "19,Sam Cooper,Marketing,84000,34",
        "20,Tina Morris,Engineering,96000,39",
        "21,Uma Rogers,Marketing,75000,24",
        "22,Victor Price,Engineering,97000,40",
        "23,Wendy James,Marketing,85000,35",
        "24,Xavier Bell,Engineering,98000,41",
        "25,Yara Rivera,Marketing,86000,36",
        "26,Zane Howard,Engineering,99000,42",
        "27,Amy Morgan,Marketing,79500,28",
    ]
    csv_bytes = ("\n".join(rows)).encode("utf-8")

    with TestClient(app) as client:
        up = client.post(
            "/api/sessions/upload",
            files={"file": ("staff.csv", csv_bytes, "text/csv")},
        )
        assert up.status_code == 200
        sid = up.json()["session_id"]
        st = _wait(client, sid)
        assert st["status"] == "completed"

        ov0 = client.get(f"/api/sessions/{sid}").json()
        assert ov0["undo_count"] == 0
        assert ov0["redo_count"] == 0

        # Check empty undo/redo return 400
        assert client.post(f"/api/sessions/{sid}/undo").status_code == 400
        assert client.post(f"/api/sessions/{sid}/redo").status_code == 400

        # Check abbreviation suggestions preserved without auto-mutating
        abbr_pairs = {(a["short_value"], a["canonical_value"]) for a in ov0["abbreviation_suggestions"]}
        assert ("eng", "Engineering") in abbr_pairs
        assert ("Mktg", "Marketing") in abbr_pairs

        # 1. Single cell edit (row 0 salary -> 105000)
        grid_before = client.get(f"/api/sessions/{sid}/grid?page=1&page_size=50").json()
        orig_row0_salary = grid_before["rows"][0]["values"]["salary"]

        r_edit = client.post(
            f"/api/sessions/{sid}/operations",
            json={"op": "set_cell_value", "column": "salary", "row_index": 0, "value": "105000"},
        )
        assert r_edit.status_code == 200
        ov1 = r_edit.json()
        assert ov1["undo_count"] == 1
        assert ov1["redo_count"] == 0
        assert ov1["operation_logs"][-1]["selected_method"] == "manual_edit"
        assert ov1["operation_logs"][-1]["operation"] == "set_cell_value"
        assert ov1["verification_proof"]["schema_valid"] is True

        # Ensure undo uses lightweight SQLite delta storage on top of Parquet artifacts (no extra snapshot bloat)
        s_files = Path(settings.resolved_storage_dir) / "sessions" / sid
        pq_files = list(s_files.glob("*.parquet"))
        assert {p.name for p in pq_files} == {"original.parquet", "working.parquet"}
        assert list(s_files.glob("*.pkl")) == []

        grid_after_edit = client.get(f"/api/sessions/{sid}/grid?page=1&page_size=50").json()
        assert float(grid_after_edit["rows"][0]["values"]["salary"]) == 105000.0

        # 2. Undo reverts cell + clears manual log + increments redo_count
        r_undo = client.post(f"/api/sessions/{sid}/undo")
        assert r_undo.status_code == 200
        ov_undo = r_undo.json()
        assert ov_undo["undo_count"] == 0
        assert ov_undo["redo_count"] == 1
        assert len(ov_undo["operation_logs"]) == len(ov0["operation_logs"])
        grid_after_undo = client.get(f"/api/sessions/{sid}/grid?page=1&page_size=50").json()
        assert grid_after_undo["rows"][0]["values"]["salary"] == orig_row0_salary

        # 3. Redo reapplies exact edit
        r_redo = client.post(f"/api/sessions/{sid}/redo")
        assert r_redo.status_code == 200
        ov_redo = r_redo.json()
        assert ov_redo["undo_count"] == 1
        assert ov_redo["redo_count"] == 0
        grid_after_redo = client.get(f"/api/sessions/{sid}/grid?page=1&page_size=50").json()
        assert float(grid_after_redo["rows"][0]["values"]["salary"]) == 105000.0

        # 4. Approve abbreviation ("eng" -> "Engineering") via replace_values + Dismiss ("Mktg" -> "Marketing")
        mktg_sug = next(a for a in ov_redo["abbreviation_suggestions"] if a["short_value"] == "Mktg")
        r_dismiss_abbr = client.post(
            f"/api/sessions/{sid}/abbreviations/dismiss",
            json={"suggestion_id": mktg_sug["id"]},
        )
        assert r_dismiss_abbr.status_code == 200
        assert not any(a["short_value"] == "Mktg" for a in r_dismiss_abbr.json()["abbreviation_suggestions"])

        r_merge = client.post(
            f"/api/sessions/{sid}/operations",
            json={"op": "replace_values", "column": "department", "old_value": "eng", "new_value": "Engineering"},
        )
        assert r_merge.status_code == 200
        ov_merged = r_merge.json()
        assert ov_merged["undo_count"] == 2
        assert not any(a["short_value"] == "eng" for a in ov_merged["abbreviation_suggestions"])

        grid_merged = client.get(f"/api/sessions/{sid}/grid?page=1&page_size=50").json()
        assert grid_merged["rows"][1]["values"]["department"] == "Engineering"

        # Undo merge brings "eng" back into grid & abbreviation suggestions
        ov_unmerged = client.post(f"/api/sessions/{sid}/undo").json()
        assert any(a["short_value"] == "eng" for a in ov_unmerged["abbreviation_suggestions"])

        # 5. Rename column & Delete row + Undo/Redo both
        ov_renamed = client.post(
            f"/api/sessions/{sid}/operations",
            json={"op": "rename_column", "column": "department", "new_name": "team"},
        ).json()
        assert any(c["column"] == "team" for c in ov_renamed["column_disposition"])
        ov_unrenamed = client.post(f"/api/sessions/{sid}/undo").json()
        assert any(c["column"] == "department" for c in ov_unrenamed["column_disposition"])

        r_deleted = client.post(
            f"/api/sessions/{sid}/operations",
            json={"op": "delete_rows", "row_indices": [1]},
        )
        assert r_deleted.status_code == 200
        ov_deleted = r_deleted.json()
        assert ov_deleted["summary"]["cleaned_rows"] == 26
        ov_undeleted = client.post(f"/api/sessions/{sid}/undo").json()
        assert ov_undeleted["summary"]["cleaned_rows"] == 27
        grid_restored = client.get(f"/api/sessions/{sid}/grid?page=1&page_size=50").json()
        assert grid_restored["rows"][1]["values"]["name"] == "Bob Jones"

        # Redo deletion cleanly
        r_redeleted = client.post(f"/api/sessions/{sid}/redo")
        assert r_redeleted.status_code == 200
        assert r_redeleted.json()["summary"]["cleaned_rows"] == 26


def test_edit_resolves_only_the_changed_cell_flag_and_undo_restores_it(isolated_env):
    # Deduplication puts input row 22 at working row 20.
    raw = "sku,quantity,unit_price\n" + "".join(
        f"SKU-{i},{-4 if i == 20 else 100 + i},{5254.55 if i == 2 else 20 + i}\n"
        for i in [1, 2, 1, 2, *range(3, 26)]
    )
    with TestClient(app) as client:
        upload = client.post(
            "/api/sessions/upload", files={"file": ("warehouse_inventory.csv", raw.encode(), "text/csv")}
        )
        sid = upload.json()["session_id"]
        assert _wait(client, sid)["status"] == "completed"
        path = f"/api/sessions/{sid}"
        original = client.get(path).json()["flagged_issues"]
        assert len(original) == 2
        quantity = next(f for f in original if f["column"] == "quantity")
        price = next(f for f in original if f["column"] == "unit_price")
        edit = {"op": "set_cell_value", "row_index": 19, "column": "quantity", "value": "-4.0"}
        assert client.post(path + "/operations", json=edit).json()["flagged_issues"] == original

        def check(overview, expected_flags, expected_quantity):
            assert overview["flagged_issues"] == expected_flags
            assert overview["verification_proof"]["residual_issues_count"] == len(expected_flags)
            assert overview["export_summary"]["issues_flagged"] == len(expected_flags)
            grid = client.get(path + "/grid").json()
            assert grid["filter_counts"]["flagged"] == len(expected_flags)
            row = grid["rows"][19]
            assert row["values"]["quantity"] == expected_quantity
            assert row["original_values"]["quantity"] == "-4"
            assert "quantity" in row["changed_columns"]
            assert ("quantity" in row["flagged_columns"]) == (quantity in expected_flags)

        edit["value"] = "7"
        check(client.post(path + "/operations", json=edit).json(), [price], 7)
        check(client.post(path + "/undo").json(), original, -4)
        check(client.post(path + "/redo").json(), [price], 7)
        # Undo must not bring back a different flag dismissed after the edit.
        assert client.post(f"{path}/flags/{price['id']}/dismiss").status_code == 200
        check(client.post(path + "/undo").json(), [quantity], -4)
        assert client.post(path + "/flags/dismiss-all").status_code == 200
        check(client.post(path + "/redo").json(), [], 7)
        check(client.post(path + "/undo").json(), [], -4)


def test_dismiss_flag_preserves_data_and_updates_contract(isolated_env):
    rows = [
        "emp_id,salary",
        "101,50000",
        "102,52000",
        "103,51000",
        "104,49500",
        "105,53000",
        "106,50500",
        "107,51500",
        "108,52500",
        "109,50000",
        "110,9900000",
    ]
    csv_bytes = ("\n".join(rows)).encode("utf-8")

    with TestClient(app) as client:
        up = client.post(
            "/api/sessions/upload",
            files={"file": ("outliers.csv", csv_bytes, "text/csv")},
        )
        sid = up.json()["session_id"]
        st = _wait(client, sid)
        assert st["status"] == "completed"

        ov0 = client.get(f"/api/sessions/{sid}").json()
        assert len(ov0["flagged_issues"]) >= 1
        target_flag = next(f for f in ov0["flagged_issues"] if f["row_index"] is not None)
        flag_id = target_flag["id"]
        initial_count = len(ov0["flagged_issues"])

        r_dis = client.post(f"/api/sessions/{sid}/flags/{flag_id}/dismiss")
        assert r_dis.status_code == 200
        ov1 = r_dis.json()
        assert len(ov1["flagged_issues"]) == initial_count - 1
        assert all(f["id"] != flag_id for f in ov1["flagged_issues"])

        # Underlying extreme cell value remains completely intact
        grid = client.get(f"/api/sessions/{sid}/grid?page=1&page_size=50").json()
        assert float(grid["rows"][-1]["values"]["salary"]) == 9900000.0
