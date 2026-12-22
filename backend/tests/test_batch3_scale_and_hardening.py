"""Tests for Batch 3: Parquet/DuckDB scale, vectorized ops, SSE stream, multi-sheet XLSX, recipes, and security/TTL."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

import httpx
import openpyxl
import pandas as pd
import pytest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

from app.ai_provider import AIOrchestrator
from app.config import Settings
from app.database import Database
from app.main import app
from app.models import ManualOperationRequest, PlannedOperation, StatQueryPlan
from app.operations import execute_operations
from app.orchestrator import SessionManager, _save_dataframe


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    storage_dir = tmp_path / "storage"
    db_path = storage_dir / "batch3_test.db"
    test_settings = Settings(
        groq_api_key="",
        ai_api_key="",
        gemini_api_key="",
        openrouter_api_key="",
        storage_dir=str(storage_dir),
        database_path=str(db_path),
        max_upload_mb=100,
        max_rows=500_000,
        session_retention_hours=72,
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


def test_settings_defaults_and_cors_no_wildcard():
    fresh = Settings(_env_file=None)
    assert fresh.max_upload_mb == 100
    assert fresh.max_file_size_mb == 100
    assert fresh.max_rows == 500_000
    assert fresh.session_retention_hours == 72
    assert fresh.api_access_token is None

    cors_mw = next((m for m in app.user_middleware if m.cls is CORSMiddleware), None)
    assert cors_mw is not None
    assert "*" not in (cors_mw.kwargs.get("allow_origins") or [])


@pytest.mark.parametrize("use_pickle", [False, True], ids=["default", "pickle"])
def test_grid_diff_survives_deletion_paging_and_rename(isolated_env, monkeypatch, use_pickle):
    mgr, _, _ = isolated_env
    if use_pickle:
        monkeypatch.setattr("app.orchestrator.HAS_PARQUET", False)
    raw = "record_id,active,amount,person\n" + "".join(
        f"R-{i:03},{'?' if i == 101 else 'False.' if i % 3 == 0 else 'True.'},{1000 + i},"
        + ('"  Ada  "' if i == 101 else f"Person {i}") + "\n"
        for i in range(102)
    )
    sid = mgr.initialize_upload("diff.csv", raw.encode())
    asyncio.run(mgr.run_cleaning_pipeline(sid))
    mgr.apply_manual_operation(sid, ManualOperationRequest(op="delete_rows", row_indices=[0]))
    for old, new in [("person", "full name"), ("full name", "recipient"), ("active", "status")]:
        mgr.apply_manual_operation(sid, ManualOperationRequest(op="rename_column", column=old, new_name=new))

    # A cache rebuild must recover the same column history from the sheet's active logs.
    (mgr.session_dir(sid) / "grid_meta.json").unlink()
    page = mgr.query_grid(sid, page=2, filter_mode="changed")
    assert page.renamed_columns == {"recipient": "person", "status": "active"}
    assert page.filtered_rows == page.filter_counts["changed"] == 101
    assert page.matched_columns["amount"] == 101
    assert page.matched_columns["recipient"] == 1
    assert page.matched_columns["status"] == 100
    row, = page.rows
    assert row.row_index == 100
    assert row.original_values == {"record_id": "R-101", "status": "?", "amount": "1101", "recipient": "  Ada  "}
    assert row.values == {"record_id": "R-101", "status": True, "amount": 1101, "recipient": "Ada"}
    assert row.imputed_columns == {"status": "mode"}
    assert "amount" in row.changed_columns and "recipient" in row.changed_columns
    assert mgr.query_grid(sid, sort_by="record_id", sort_dir="desc").rows[0] == row
    assert mgr.query_grid(sid, filter_mode="changed", filter_col="recipient").rows == [row]
    assert mgr.query_grid(sid, filter_mode="imputed", filter_col="status").rows == [row]
    assert mgr.query_grid(sid, filter_mode="changed", filter_col="status").filtered_rows == 100

    # Search must scope both the ribbon and column chips on both storage paths.
    for mode in ("all", "changed", "imputed", "missing", "flagged"):
        result = mgr.query_grid(sid, page=2, search="R-101", filter_mode=mode)
        assert result.filter_counts["all"] == result.filter_counts["imputed"] == 1
        assert result.filter_counts[mode] == result.filtered_rows == len(result.rows)
        assert result.page == 1
        for column, count in result.matched_columns.items():
            focused = mgr.query_grid(sid, search="R-101", filter_mode=mode, filter_col=column)
            assert count == focused.filtered_rows == 1

    mgr.undo_manual_operation(sid)
    restored = mgr.query_grid(sid, page=2).rows[0]
    assert restored.original_values["active"] == "?" and restored.imputed_columns == {"active": "mode"}
    mgr.redo_manual_operation(sid)
    assert mgr.query_grid(sid, page=2).rows == [row]
    mgr.apply_manual_operation(sid, ManualOperationRequest(op="set_cell_value", column="recipient", row_index=100, value=None))
    cleared = mgr.query_grid(sid, page=2).rows[0]
    assert cleared.original_values["recipient"] == "  Ada  " and cleared.values["recipient"] is None
    assert "recipient" in cleared.changed_columns


def test_parquet_storage_disk_grid_meta_and_duckdb_100k_query(isolated_env):
    mgr, db, settings = isolated_env
    assert not hasattr(mgr, "_grid_profile_cache")

    n = 100_000
    orig_df = pd.DataFrame(
        {
            "id": [f"R-{i:06d}" for i in range(n)],
            "dept": ["Eng" if i % 3 == 0 else ("Sales" if i % 3 == 1 else "Marketing") for i in range(n)],
            "amount": [str(1000 + (i % 500)) if i % 50 != 0 else None for i in range(n)],
        }
    )
    work_df = orig_df.copy()
    work_df["amount"] = pd.to_numeric(work_df["amount"], errors="coerce")
    imputed_map = {"amount": {}}
    missing_mask = work_df["amount"].isna()
    work_df.loc[missing_mask, "amount"] = 1250.0
    for lbl in work_df.index[missing_mask].tolist():
        imputed_map["amount"][str(lbl)] = "median"

    sid = "scale100k01"
    sdir = mgr.session_dir(sid)
    db.create_session(
        {
            "session_id": sid,
            "dataset_name": "big100k.csv",
            "original_format": "csv",
            "sheet_name": None,
            "upload_date": datetime.now(timezone.utc).isoformat(),
            "status": "completed",
            "stage_index": 7,
            "stage_name": "Completed",
            "progress_pct": 100,
            "original_rows": n,
            "original_cols": 3,
            "ai_mode": "fallback",
            "ai_provider": "fallback",
            "ai_model": "deterministic",
            "ai_notice": "",
        }
    )
    _save_dataframe(orig_df, sdir, "original")
    wpath = _save_dataframe(work_df, sdir, "working")
    mgr._save_imputed_cells(sid, imputed_map)
    flags = [
        {
            "id": "flg1",
            "row_index": 1,
            "column": "amount",
            "issue_type": "statistical_outlier",
            "original_value": 1001,
            "message": "Outlier",
            "severity": "info",
            "category": "kept_as_is",
            "plain_english": "Kept as is.",
        }
    ]
    db.replace_flagged_issues(sid, flags)

    t0 = time.perf_counter()
    res_all = mgr.query_grid(sid, page=2, page_size=50, sort_by="amount", sort_dir="desc")
    assert res_all.total_rows == n
    assert len(res_all.rows) == 50
    assert (sdir / "grid_meta.json").exists()

    # Check filter modes & aliases ("modified" / "estimated") via DuckDB
    res_imp = mgr.query_grid(sid, filter_mode="estimated", page=1, page_size=50)
    assert res_imp.filtered_rows == n // 50

    res_mod = mgr.query_grid(sid, filter_mode="modified", page=1, page_size=50, search="Sales")
    assert res_mod.filtered_rows > 0
    assert all("Sales" in str(r.values["dept"]) for r in res_mod.rows)

    res_flg = mgr.query_grid(sid, filter_mode="flagged", page=1, page_size=50)
    assert res_flg.filtered_rows == 1
    assert res_flg.rows[0].row_index == 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 10_000.0
    assert wpath.name == "working.parquet"


def test_vectorized_operation_handlers_parity():
    df = pd.DataFrame(
        {
            "name": ["  alice   johnson ", "BOB SMITH", "R&D Lead", "  carol\nwhite\t "],
            "dept": ["hr", "HR", "it", "engineering"],
            "year": ["(2021)", "(2010–2022)", "(2019– )", "TBD"],
            "email": ["Alice@Shop.IO ", "bad@@email", "user@domain.com", None],
            "country": ["USA", "united kingdom", "Germany", "Atlantis"],
            "phone": ["+1 415-555-2671", "020 7946 0958", "123-456-7890", "invalid"],
        }
    )
    ops = [
        PlannedOperation(operation="trim_whitespace", target_columns=["name"], reason="trim"),
        PlannedOperation(
            operation="normalize_case",
            target_columns=["name"],
            params={"style": "title", "only_uniform_case": True},
            reason="case",
        ),
        PlannedOperation(
            operation="normalize_case",
            target_columns=["dept"],
            params={"style": "title"},
            reason="dept case",
        ),
        PlannedOperation(operation="extract_year_range", target_columns=["year"], reason="years"),
        PlannedOperation(
            operation="standardize_entities",
            target_columns=["email"],
            params={"entity_type": "email"},
            reason="email",
        ),
        PlannedOperation(
            operation="standardize_entities",
            target_columns=["country"],
            params={"entity_type": "country"},
            reason="country",
        ),
        PlannedOperation(
            operation="standardize_entities",
            target_columns=["phone"],
            params={"entity_type": "phone"},
            reason="phone",
        ),
    ]
    out_df, logs, flags = execute_operations(df, ops)

    assert out_df.at[0, "name"] == "Alice Johnson"
    assert out_df.at[1, "name"] == "Bob Smith"
    assert out_df.at[2, "name"] == "R&D Lead"  # mixed-case preserved under only_uniform_case
    assert out_df.at[3, "name"] == "Carol White"

    assert out_df.at[0, "dept"] == "Hr"
    assert out_df.at[1, "dept"] == "HR"  # short acronym kept
    assert out_df.at[3, "dept"] == "Engineering"

    assert list(out_df["year"]) == ["2021", "2010-2022", "2019-?", "TBD"]
    assert out_df.at[0, "email"].lower() == "alice@shop.io"
    assert out_df.at[1, "email"] == "bad@@email"
    assert out_df.at[2, "email"] == "user@domain.com"

    assert out_df.at[0, "country"] == "United States"
    assert out_df.at[1, "country"] == "United Kingdom"
    assert out_df.at[3, "country"] == "Atlantis"

    assert out_df.at[0, "phone"] == "+14155552671"
    assert out_df.at[1, "phone"] == "+442079460958"
    assert out_df.at[2, "phone"] == "123-456-7890"  # dummy phone untouched

    issue_types = {f.issue_type for f in flags}
    assert {"unparseable_year_range", "invalid_email_value", "invalid_country_value", "invalid_phone_value"} <= issue_types


def test_sse_stream_and_multi_sheet_xlsx_inspection_cleaning_export(isolated_env):
    wb = openpyxl.Workbook()
    readme = wb.active
    readme.title = "README"
    readme.append(["Instructions", "Do not modify"])

    ws_orders = wb.create_sheet("Orders")
    ws_orders.append(["order_id", "customer", "amount", "department"])
    ws_orders.append(["O-1", "  alice smith  ", "$1,200", "sales"])
    ws_orders.append(["O-2", "bob jones", "$800", "eng"])
    ws_orders.append(["O-1", "  alice smith  ", "$1,200", "sales"])

    ws_returns = wb.create_sheet("Returns")
    ws_returns.append(["return_id", "reason", "refund"])
    ws_returns.append(["R-1", "  damaged box ", "$50"])
    ws_returns.append(["R-2", "wrong size", "$75"])

    buf = io.BytesIO()
    wb.save(buf)
    xlsx_bytes = buf.getvalue()

    with TestClient(app) as client:
        # 1. Inspect workbook lists Orders & Returns and filters guide README
        insp = client.post(
            "/api/inspect-workbook",
            files={
                "file": (
                    "multi_ops.xlsx",
                    xlsx_bytes,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        assert insp.status_code == 200
        insp_data = insp.json()
        assert insp_data["is_xlsx"] is True
        names = [s["sheet_name"] for s in insp_data["sheets"]]
        assert names == ["Orders", "Returns"]
        assert insp_data["sheets"][0]["preview_columns"] == ["order_id", "customer", "amount", "department"]

        # 2. Upload via /api/upload with both selected worksheets
        up = client.post(
            "/api/upload",
            files={
                "file": (
                    "multi_ops.xlsx",
                    xlsx_bytes,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
            data={"sheets": json.dumps(["Orders", "Returns"])},
        )
        assert up.status_code == 200
        sid = up.json()["session_id"]
        st = _wait(client, sid)
        assert st["status"] == "completed"

        # 3. Verify SSE stream returns valid terminal SSE frame cleanly
        with client.stream("GET", f"/api/sessions/{sid}/stream") as sse_resp:
            assert sse_resp.status_code == 200
            assert "text/event-stream" in sse_resp.headers["content-type"]
            body = "".join(sse_resp.iter_text())
            assert "data: " in body
            events = [
                json.loads(line[len("data: "):])
                for line in body.splitlines()
                if line.startswith("data: ")
            ]
            assert events[-1]["status"] == "completed"
            assert events[-1]["progress"] == 100

        # 4. Verify sheet switching across Overview & Grid + isolated per-sheet manual edits
        ov_orders = client.get(f"/api/sessions/{sid}").json()
        assert ov_orders["cleaned_sheets"] == ["Orders", "Returns"]
        assert ov_orders["active_sheet"] == "Orders"

        ov_returns = client.get(f"/api/sessions/{sid}?sheet=Returns").json()
        assert ov_returns["active_sheet"] == "Returns"
        assert ov_returns["summary"]["sheet_name"] == "Returns"
        assert ov_returns["summary"]["cleaned_rows"] == 2
        assert ov_returns["summary"]["cleaned_cols"] == 3

        grid_returns = client.get(f"/api/sessions/{sid}/grid?sheet=Returns").json()
        assert [c["name"] for c in grid_returns["columns"]] == ["return_id", "reason", "refund"]
        assert grid_returns["rows"][0]["values"]["reason"] == "damaged box"

        edit_r = client.post(
            f"/api/sessions/{sid}/operations?sheet=Returns",
            json={"op": "set_cell_value", "column": "reason", "row_index": 0, "value": "broken seal"},
        )
        assert edit_r.status_code == 200
        assert edit_r.json()["undo_count"] == 1

        # Dismissing a sheet's row and column flags must leave other sheets and cell values intact.
        _, db, _ = isolated_env
        issue = {"column": "reason", "issue_type": "needs_review", "message": "Review this value"}
        db.replace_flagged_issues(sid, [dict(issue, id="order", column="customer", row_index=0)])
        db.replace_flagged_issues(
            sid, [dict(issue, id="row", row_index=0), dict(issue, id="column", row_index=None)],
            sheet_name="Returns",
        )
        path = f"/api/sessions/{sid}"
        assert len(client.get(f"{path}?sheet=Returns").json()["flagged_issues"]) == 2
        dismissed = client.post(f"{path}/flags/dismiss-all?sheet=Returns")
        assert dismissed.status_code == 200
        result = dismissed.json()
        assert result["active_sheet"] == "Returns"
        assert result["flagged_issues"] == []
        assert result["verification_proof"]["residual_issues_count"] == 0
        assert result["export_summary"]["issues_flagged"] == 0
        assert client.get(f"{path}/grid?sheet=Returns&filter_mode=flagged").json()["filtered_rows"] == 0
        assert [f["id"] for f in client.get(path).json()["flagged_issues"]] == ["order"]

        # 5. Export multi-sheet XLSX keeps Orders cleaned, Returns cleaned (+ manual edit), AND README intact
        exp_xlsx = client.get(f"/api/sessions/{sid}/export?format=xlsx")
        assert exp_xlsx.status_code == 200
        wb_out = openpyxl.load_workbook(io.BytesIO(exp_xlsx.content))
        assert wb_out.sheetnames == ["README", "Orders", "Returns"]
        assert wb_out["README"].cell(1, 1).value == "Instructions"
        assert len(list(wb_out["Orders"].iter_rows())) == 3  # header + 2 deduped orders
        assert wb_out["Returns"].cell(2, 2).value == "broken seal"


def test_recipe_export_safety_gated_replay_and_parquet_json_exports(isolated_env):
    csv_text = (
        "emp_id,full_name,department,salary,active\n"
        "E1,  alice smith ,sales,\"$50,000\",yes\n"
        "E2,bob jones,SALES,\"$60,000\",no\n"
        "E3,  carol lee ,Sales,\"$70,000\",yes\n"
    ).encode("utf-8")

    with TestClient(app) as client:
        up = client.post("/api/sessions/upload", files={"file": ("src.csv", csv_text, "text/csv")})
        sid = up.json()["session_id"]
        assert _wait(client, sid)["status"] == "completed"

        # 1. Parquet & JSON downloads
        r_pq = client.get(f"/api/sessions/{sid}/export?format=parquet")
        assert r_pq.status_code == 200
        df_pq = pd.read_parquet(io.BytesIO(r_pq.content))
        assert list(df_pq["full_name"]) == ["Alice Smith", "Bob Jones", "Carol Lee"]

        r_js = client.get(f"/api/sessions/{sid}/export?format=json")
        assert r_js.status_code == 200
        records = json.loads(r_js.content.decode("utf-8"))
        assert len(records) == 3
        assert records[0]["full_name"] == "Alice Smith"

        # 2. Download Recipe & inject an unsafe operation to confirm 5-tier gate holds it
        r_rec = client.get(f"/api/sessions/{sid}/recipe")
        assert r_rec.status_code == 200
        recipe = json.loads(r_rec.content.decode("utf-8"))
        assert recipe["schema_version"] == "1.0"
        assert len(recipe["operations"]) >= 1

        recipe["operations"].append(
            {
                "operation": "delete_rows",
                "target_columns": ["*"],
                "params": {"row_indices": [0]},
                "safety_tier": "SAFE_AUTOMATIC",
                "reason": "Unsafe injected step",
                "risk_level": "safe",
            }
        )

        csv_new = (
            "emp_id,full_name,department,salary,active\n"
            "E9,  david kim ,sales,\"$80,000\",Y\n"
            "E10,elena ruiz,SALES,\"$90,000\",N\n"
        ).encode("utf-8")

        up2 = client.post(
            "/api/sessions/upload",
            files={
                "file": ("weekly.csv", csv_new, "text/csv"),
                "recipe_file": ("recipe.json", json.dumps(recipe).encode("utf-8"), "application/json"),
            },
        )
        assert up2.status_code == 200
        sid2 = up2.json()["session_id"]
        assert _wait(client, sid2)["status"] == "completed"

        ov2 = client.get(f"/api/sessions/{sid2}").json()
        current_rules = client.get(f"/api/sessions/{sid2}/recipe").json()
        assert current_rules["dataset_name"] == "weekly.csv"
        assert not any(op["operation"] == "delete_rows" for op in current_rules["operations"])
        assert ov2["summary"]["cleaned_rows"] == 2  # delete_rows was blocked cleanly
        assert any(f["issue_type"] == "safety_destructive" for f in ov2["flagged_issues"])
        grid2 = client.get(f"/api/sessions/{sid2}/grid").json()
        assert grid2["rows"][0]["values"]["full_name"] == "David Kim"


def test_anonymous_browser_session_isolation(isolated_env):
    mgr, db, settings = isolated_env
    alice = {"X-Client-ID": "browser-a"}
    bob = {"X-Client-ID": "browser-b"}
    files = {"file": ("sample.csv", b"id,name\n001,Alice\n002,Bob\n", "text/csv")}

    with TestClient(app) as client:
        preflight = client.options("/api/sessions", headers={
            "Origin": settings.cors_origin_list[0],
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "X-Client-ID",
        })
        assert preflight.status_code == 200
        assert "x-client-id" in preflight.headers["access-control-allow-headers"].lower()

        sid = client.post("/api/sessions/upload", files=files, headers=alice).json()["session_id"]
        path = f"/api/sessions/{sid}"
        assert db.get_session(sid, "browser-a") is not None
        assert db.get_session(sid, "browser-b") is None
        assert db.get_session(sid) is None
        assert client.get(path + "/status", headers=alice).json()["status"] == "completed"
        assert client.get("/api/metrics", headers=bob).json()["total_sessions"] == 0
        assert client.get("/api/sessions").json() == []
        assert client.get("/api/metrics").json()["total_sessions"] == 0

        other_sid = client.post("/api/upload", files=files, headers=bob).json()["session_id"]
        for headers, expected in ((alice, sid), (bob, other_sid)):
            history = client.get("/api/sessions", headers=headers).json()
            assert [row["session_id"] for row in history] == [expected]
            assert "client_id" not in history[0]
            assert client.get("/api/metrics", headers=headers).json()["total_datasets_cleaned"] == 1

        # The query fallback is limited to native browser links and never overrides a header.
        for suffix in ("", "/status", "/grid"):
            assert client.get(path + suffix, headers=alice).status_code == 200
            assert client.get(path + suffix, headers=bob).status_code == 404
            assert client.get(path + suffix, params={"client_id": "browser-a"}).status_code == 404
        for suffix in ("/stream", "/export", "/report", "/recipe"):
            url = path + suffix
            params = {"client_id": "browser-a"}
            assert client.get(url, params=params).status_code == 200
            assert client.get(url, params={"client_id": "browser-b"}).status_code == 404
            assert client.get(url, headers=bob, params=params).status_code == 404
            assert client.get(url).status_code == 404

        for suffix, payload in (
            ("/operations", {"op": "delete_rows", "row_indices": [0]}),
            ("/undo", None),
            ("/redo", None),
            ("/flags/unknown/dismiss", None),
            ("/flags/dismiss-all", None),
            ("/abbreviations/dismiss", {"suggestion_id": "example"}),
            ("/chat", {"question": "What changed?"}),
        ):
            response = client.post(path + suffix, headers=bob, json=payload)
            assert response.status_code == 404
            assert response.json() == {"detail": "Session not found."}

        assert client.delete(path, headers=bob).status_code == 404
        assert client.get(path + "/grid", headers=alice).json()["total_rows"] == 2
        assert client.delete(path, headers=alice).status_code == 200
        assert client.get("/api/sessions", headers=alice).json() == []
        assert client.get("/api/metrics", headers=alice).json()["total_sessions"] == 0
        assert client.get(f"/api/sessions/{other_sid}", headers=bob).status_code == 200

        db.update_session(other_sid, upload_date=(datetime.now(timezone.utc) - timedelta(hours=80)).isoformat())
        assert mgr.cleanup_expired_sessions(retention_hours=72) == 1
        assert db.get_session(other_sid, "browser-b") is None


def test_upload_rejects_bad_rules_and_explains_limits_before_queueing(isolated_env):
    _, _, settings = isolated_env
    settings.max_rows = 2
    settings.max_file_size_mb = 1
    with TestClient(app) as client:
        for route in ("/api/upload", "/api/sessions/upload"):
            file = ("people.csv", b"name,age\nAda,23\nBill,27\n")
            for bad in (b"", b"  ", b"{", b"{}", b"\xff\xfe", b'{"operations":42}'):
                res = client.post(route, files={"file": file, "recipe_file": ("rules.json", bad)})
                assert res.status_code == 400 and "Export Rules" in res.json()["detail"]
            rules = {"operations": [{"operation": "trim_whitespace", "target_columns": ["unrelated"]}]}
            res = client.post(route, files={"file": file}, data={"recipe": json.dumps(rules)})
            assert res.status_code == 400 and "unrelated" in res.json()["detail"]
            for content, hint in (
                (b"", "empty"), (b"name,age\n", "empty"),
                (b"x" * (1024**2 + 1), "1 MB"), (file[1] + b"Cora,31\n", "2 row"),
            ):
                res = client.post(route, files={"file": (file[0], content)})
                assert res.status_code == 400 and hint in res.json()["detail"]
        assert client.get("/api/sessions").json() == []
        rules["operations"][0]["target_columns"] = ["NAME", "unrelated"]
        valid = json.dumps(rules).encode("utf-8-sig")
        res = client.post("/api/upload", files={"file": file, "recipe_file": ("rules.json", valid)})
        path = "/api/sessions/" + res.json()["session_id"]
        assert client.get(path).json()["summary"]["status"] == "completed"
        assert any(
            entry["status"] == "skipped" and "unrelated" in entry["validation_result"]
            for entry in client.get(path).json()["operation_logs"]
        )
        assert client.get(path + "/recipe").json()["operations"][0]["target_columns"] == ["name"]


def test_random_samples_are_fresh_and_independent(isolated_env):
    with TestClient(app) as client:
        ids, formats = set(), set()
        for _ in range(2):
            response = client.get("/api/sample-datasets/random")
            assert response.headers["cache-control"] == "no-store"
            sample = response.json()
            fmt = Path(sample["filename"]).suffix
            formats.add(fmt)
            raw = base64.b64decode(sample["content"]) if fmt == ".xlsx" else sample["content"].encode()
            sid = client.post("/api/upload", files={"file": (sample["filename"], raw)}).json()["session_id"]
            ids.add(sid)
            path = f"/api/sessions/{sid}"
            overview = client.get(path).json()
            assert overview["summary"]["status"] == "completed"
            assert overview["summary"]["dataset_name"] == sample["filename"]
            assert overview["undo_count"] == 0 and not overview["chat_messages"]
            client.post(path + "/chat", json={"question": "What changed?"}).raise_for_status()
        assert len(ids) == 2 and formats == {".csv", ".xlsx"}


def test_secondary_sheet_flags_chat_undo_and_downloads(isolated_env):
    _, db, _ = isolated_env
    stream = io.BytesIO()
    wb = openpyxl.Workbook()
    main = wb.active
    main.title = "Main"
    main.append(["sku", "name"])
    main.append(["A-1", "Main value"])
    sheet = wb.create_sheet("Sales ")
    sheet.append(["record_id", "region", "name"])
    for i in range(12):
        sheet.append([f"R-{i:02}", "North", f"Item {i}"])
    wb.create_sheet("Cover")["A1"] = "Keep this"
    wb.save(stream)
    with TestClient(app) as client:
        files = {"file": ("売上.xlsx", stream.getvalue())}
        assert client.post("/api/upload", files=files, data={"sheets": "[]"}).status_code == 400
        sid = client.post("/api/upload", files=files, data={"sheets": '["Main", "Sales "]'}).json()["session_id"]
        path = f"/api/sessions/{sid}"
        query = {"sheet": "Sales "}
        issue = {"column": "name", "issue_type": "needs_review", "message": "Check this"}
        db.replace_flagged_issues(sid, [dict(issue, id="primary", row_index=0)])
        db.replace_flagged_issues(sid, [
            dict(issue, id="one", row_index=10), dict(issue, id="two", row_index=11),
            dict(issue, id="three", row_index=11, column="region"),
        ], sheet_name="Sales ")
        assert client.post(path + "/flags/primary/dismiss", params=query).status_code == 404
        assert client.post(path + "/flags/two/dismiss").status_code == 404

        def post(route, **data):
            response = client.post(path + route, params=query, json=data)
            response.raise_for_status()
            return response.json()

        def grid(**filters):
            return client.get(path + "/grid", params={**query, **filters}).json()

        renamed = post("/operations", op="rename_column", column="name", new_name="Review, name")
        assert renamed["flagged_issues"][0]["column"] == "Review, name"
        assert grid(filter_mode="flagged")["filter_counts"]["flagged"] == 2
        assert grid(filter_mode="flagged", search="R-11")["matched_columns"] == {"region": 1, "Review, name": 1}
        assert post("/undo")["flagged_issues"][0]["column"] == "name"
        post("/redo")
        edited = post("/operations", op="set_cell_value", column="Review, name", row_index=10, value="Revised")
        assert "What changed in Review, name?" in edited["suggested_questions"]
        assert "Why was 1 row flagged?" in edited["suggested_questions"]
        answer = post("/chat", question="What changed in Review, name?")
        assert answer["stats_result"]["actual_value_mappings"] == [{"before": "Item 10", "after": "Revised", "count": 1}]
        assert post("/chat", question="Why was 1 row flagged?")["stats_result"]["total_flags"] == 2
        assert client.get(path).json()["chat_messages"] == []
        assert len(client.get(path, params=query).json()["chat_messages"]) == 4
        post("/operations", op="rename_column", column="Review, name", new_name="Reviewed")
        audit = post("/chat", question="What changed in Reviewed?")["stats_result"]
        assert [op["operation"] for op in audit["operations"]][-3:] == [
            "rename_column", "set_cell_value", "rename_column"
        ]
        post("/undo")
        assert post("/flags/three/dismiss")["export_summary"]["issues_flagged"] == 1
        assert grid(filter_mode="flagged")["matched_columns"] == {"Review, name": 1}
        # The remaining flag belongs to the whole header "Review, name", not to "name".
        post("/operations", op="rename_column", column="region", new_name="name")
        assert post("/chat", question="What changed in name?")["stats_result"]["flagged_count"] == 0
        post("/undo")
        assert len(client.get(path + "/report", params={**query, "format": "json"}).json()["flagged_issues"]) == 1
        clean = post("/flags/dismiss-all")
        assert not any("flagged" in q for q in clean["suggested_questions"])
        assert not grid()["rows"][11]["flagged_columns"]
        assert post("/chat", question="Is this dataset ready to export & use?")["stats_result"]["flagged_count"] == 0
        assert [f["id"] for f in client.get(path).json()["flagged_issues"]] == ["primary"]
        md = client.get(path + "/report", params=query).text
        assert "`3` columns" in md and "No active flags remain on this sheet." in md
        assert "Revised" in md and "Review, name" in md
        proof = client.get(path + "/report", params={**query, "format": "json"}).json()
        assert proof["verification_proof"]["residual_issues_count"] == 0
        assert proof["flagged_issues"] == [] and proof["operation_logs"][-1]["after_samples"] == ["Revised"]
        rules = client.get(path + "/recipe", params=query)
        assert "cleaning_rules.json" in rules.headers["Content-Disposition"]
        assert rules.json()["source_columns"] == ["record_id", "region", "name"]
        assert "Revised" not in rules.text

        def download(fmt):
            return io.BytesIO(client.get(path + "/export", params={**query, "format": fmt}).content)

        for frame in (pd.read_csv(download("csv")), pd.read_parquet(download("parquet")), pd.read_json(download("json"))):
            assert frame.columns.tolist() == ["record_id", "region", "Review, name"]
            assert frame.at[10, "Review, name"] == "Revised"
        output = openpyxl.load_workbook(download("xlsx"))
        assert output["Sales "]["C1"].value == "Review, name" and output["Sales "]["C12"].value == "Revised"
        assert output["Main"]["B2"].value == "Main value" and output["Cover"]["A1"].value == "Keep this"
        output.close()


@pytest.mark.parametrize("failure", ["429", "timeout", "offline"])
def test_assistant_provider_failure_uses_current_local_counts(isolated_env, monkeypatch, failure):
    mgr, _, settings = isolated_env
    sid = mgr.initialize_upload("items.csv", b"item_id,name\nX1,Apple\nX2,Orange\n")
    asyncio.run(mgr.run_cleaning_pipeline(sid))
    settings.groq_api_key = "mock"
    mgr.ai = AIOrchestrator(settings)

    async def fail(*args):
        if failure == "429":
            req = httpx.Request("POST", "https://example.invalid")
            httpx.Response(429, request=req).raise_for_status()
        if failure == "timeout":
            raise httpx.ReadTimeout("timed out")
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(mgr.ai.provider, "parse_stat_query", fail)
    answer = asyncio.run(mgr.ask_assistant(sid, "Is this dataset ready to export & use?"))
    assert answer.ai_mode == "fallback"
    assert {"429": "rate limit", "timeout": "timed out", "offline": "network error"}[failure] in answer.ai_notice
    assert answer.stats_result["flagged_count"] == 0

    async def parse(*args):
        return StatQueryPlan(metric="readiness_check")

    monkeypatch.setattr(mgr.ai.provider, "parse_stat_query", parse)
    monkeypatch.setattr(mgr.ai.provider, "format_stat_answer", fail)
    local = asyncio.run(mgr.ask_assistant(sid, "Is this dataset ready to export & use?"))
    assert local.ai_mode == "fallback" and local.ai_notice == answer.ai_notice
    assert local.answer == answer.answer and local.stats_result == answer.stats_result


def test_manual_types_history_and_dismissal_survive_replay(isolated_env):
    mgr, db, _ = isolated_env
    sid = mgr.initialize_upload(
        "stock.csv", b"record_id,qty,active\nA-100,2,True.\nA-101,4,False.\nA-102,2,True.\n"
    )
    asyncio.run(mgr.run_cleaning_pipeline(sid))

    def edit(op, column, **params):
        return mgr.apply_manual_operation(sid, ManualOperationRequest(op=op, column=column, **params))

    def values(col):
        return [row.values[col] for row in mgr.query_grid(sid).rows]

    edit("set_cell_value", "active", row_index=0, value="false")
    assert values("active") == [False, False, True]
    mgr.undo_manual_operation(sid)
    assert values("active") == [True, False, True]
    mgr.redo_manual_operation(sid)
    assert values("active") == [False, False, True]
    mgr.undo_manual_operation(sid)
    edit("replace_values", "qty", old_value=2, new_value="2.5")
    assert values("qty") == [2.5, 4, 2.5]
    mgr.undo_manual_operation(sid)
    assert values("qty") == [2, 4, 2]
    edit("set_cell_value", "qty", row_index=1, value="pending")
    assert values("qty") == [2, "pending", 2]
    mgr.undo_manual_operation(sid)
    assert values("qty") == [2, 4, 2]
    renamed = edit("rename_column", "record_id", new_name="Code")
    assert "Code" in renamed.protected_columns
    assert "record_id" in mgr.undo_manual_operation(sid).protected_columns
    duplicate = edit("replace_values", "record_id", old_value="A-102", new_value="A-100")
    assert duplicate.after_quality["duplicate_rows"] == 1
    readiness = asyncio.run(mgr.ask_assistant(sid, "Is this dataset ready to export & use?"))
    assert not readiness.stats_result["bi_ready"] and "1 exact duplicate" in readiness.answer
    mgr.undo_manual_operation(sid)
    issue = dict(id="late", column="qty", row_index=2, issue_type="needs_review", message="Check")
    db.replace_flagged_issues(sid, [issue])
    edit("delete_rows", None, row_indices=[0])
    with TestClient(app) as client:
        assert client.get("/api/sessions").json()[0]["detailed_status"] == "cleaned_with_unresolved_issues"
        mgr.dismiss_flag(sid, "late")
        assert client.get("/api/sessions").json()[0]["detailed_status"] == "cleaned_successfully"
        assert not mgr.undo_manual_operation(sid).flagged_issues
        assert not mgr.redo_manual_operation(sid).flagged_issues
        db.replace_flagged_issues(sid, [dict(issue, id=str(i), row_index=None) for i in range(201)])
        proof = client.get(f"/api/sessions/{sid}/report?format=json").json()
        assert len(proof["flagged_issues"]) == proof["export_summary"]["issues_flagged"] == 201


def test_api_token_auth_and_session_retention_ttl(isolated_env):
    mgr, db, settings = isolated_env

    # 1. Auth enforcement when api_access_token is set vs unset
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200

        settings.api_access_token = "secret-batch3-token"
        assert client.get("/api/health").status_code == 401
        assert client.get("/api/sessions", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert (
            client.get("/api/sessions", headers={"Authorization": "Bearer secret-batch3-token"}).status_code
            == 200
        )
        assert client.get("/api/health", headers={"X-API-Key": "secret-batch3-token"}).status_code == 200

    settings.api_access_token = None

    # 2. Retention TTL deletes stale sessions & disk dirs while keeping fresh ones
    old_sid = "oldsession01"
    fresh_sid = "newsession02"
    old_ts = (datetime.now(timezone.utc) - timedelta(hours=80)).isoformat()
    fresh_ts = (datetime.now(timezone.utc) - timedelta(hours=10)).isoformat()

    for sid, ts in ((old_sid, old_ts), (fresh_sid, fresh_ts)):
        sdir = mgr.session_dir(sid)
        (sdir / "marker.txt").write_text("x", encoding="utf-8")
        db.create_session(
            {
                "session_id": sid,
                "dataset_name": f"{sid}.csv",
                "original_format": "csv",
                "sheet_name": None,
                "upload_date": ts,
                "status": "completed",
                "stage_index": 7,
                "stage_name": "Completed",
                "progress_pct": 100,
                "original_rows": 1,
                "original_cols": 1,
                "ai_mode": "fallback",
                "ai_provider": "fallback",
                "ai_model": "deterministic",
                "ai_notice": "",
            }
        )

    removed = mgr.cleanup_expired_sessions(retention_hours=72)
    assert removed == 1
    assert db.get_session(old_sid) is None
    assert not (Path(settings.resolved_storage_dir) / "sessions" / old_sid).exists()
    assert db.get_session(fresh_sid) is not None
    assert (Path(settings.resolved_storage_dir) / "sessions" / fresh_sid).exists()
