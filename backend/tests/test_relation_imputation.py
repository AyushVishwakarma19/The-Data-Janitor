"""Boolean normalization, observed-only recovery and per-cell imputation provenance."""

import asyncio
import json

import numpy as np
import pandas as pd
import pytest

from app.config import Settings
from app.database import Database
from app.models import PlannedOperation
from app.operations import execute_operations
from app.orchestrator import SessionManager
from app.profiler import infer_column_type


def impute(column, strategy="mode", **params):
    return PlannedOperation(
        operation="impute_missing", target_columns=[column], params={"strategy": strategy, **params}
    )


def test_punctuated_boolean_inference_matches_standardization():
    tokens = [" True. ", "False.", "YES;", "no,", "y!", " n. ", "1,", "0!", "T.", "F;"]
    df = pd.DataFrame({"Churn?": tokens, "Binary": ["1.", "0;"] * 5})
    for name in df:
        assert infer_column_type(df[name], name)[0] == "boolean"
    assert infer_column_type(pd.Series([0, 1, 0]), "Count")[0] == "number"
    result, logs, flags = execute_operations(
        df, [PlannedOperation(operation="standardize_booleans", target_columns=list(df))]
    )
    assert not flags and logs[0].affected_count == 20
    for name in df:
        assert str(result[name].dtype) == "boolean"
        assert result[name].tolist() == [True, False] * 5

    ambiguous = pd.DataFrame({"Flag": ["yes?", "True-ish", "no."]})
    result, _, flags = execute_operations(
        ambiguous, [PlannedOperation(operation="standardize_booleans", target_columns=["Flag"])]
    )
    assert result["Flag"].tolist() == ["yes?", "True-ish", False]
    assert len(flags) == 2


def test_pipeline_persists_rule_mode_and_linear_methods(tmp_path):
    cfg = Settings(
        _env_file=None, ai_provider="fallback", ai_api_key="", groq_api_key="",
        gemini_api_key="", openrouter_api_key="", storage_dir=str(tmp_path / "data"),
        database_path=str(tmp_path / "db.sqlite"),
    )
    db = Database(cfg.resolved_database_path)
    mgr = SessionManager(cfg, db)
    mins = np.arange(40) + 10.5
    df = pd.DataFrame({
        "VMail Plan": ["yes"] * 10 + ["no"] * 27 + ["?", "", None],
        "VMail Message": [3] * 10 + [0] * 27 + [7, 0, 0],
        "Int'l Plan": ["no"] * 35 + ["yes"] * 4 + ["?"],
        "Churn?": ["True.", "False."] * 20,
        "Minutes": mins,
        "Charge": np.round(0.18 * mins, 2),
    })
    df.loc[7, "Charge"] = np.nan
    sid = mgr.initialize_upload("plans.csv", df.to_csv(index=False).encode())
    asyncio.run(mgr.run_cleaning_pipeline(sid))
    session = db.get_session(sid)
    assert session["status"] == "completed", session.get("error_message")
    assert json.loads(session["verification_proof_json"])["schema_valid"]
    cleaned, original = mgr._load_working_and_original(sid)
    assert original.at[0, "Churn?"] == "True."
    assert cleaned["Churn?"].tolist() == [True, False] * 20
    assert cleaned["VMail Plan"].tolist() == [True] * 10 + [False] * 27 + [True, False, False]
    assert not cleaned.at[39, "Int'l Plan"]
    assert cleaned.at[7, "Charge"] == 3.15
    methods = mgr._load_imputed_cells(sid)
    assert methods["VMail Plan"] == {"37": "cross_column_rule", "38": "mode", "39": "mode"}
    assert methods["Int'l Plan"] == {"39": "mode"}
    assert methods["Charge"] == {"7": "linear_relation"}
    logs = [row for row in db.get_operation_logs(sid) if row["operation"] == "impute_missing"]
    assert sum(row["affected_count"] for row in logs) == 5
    plan_log = next(row for row in logs if row["affected_column"] == "VMail Plan")
    assert "10/10" in plan_log["validation_result"]
    assert "cross_column_rule" in plan_log["after_samples"][0]


@pytest.mark.parametrize("true_count, expected", [(99, "cross_column_rule"), (98, "mode")])
def test_rule_confidence_is_conditional_on_positive_counts(true_count, expected):
    df = pd.DataFrame({
        "Count": [2] * 100 + [0] * 200 + [3],
        "Enabled": pd.array([True] * true_count + [False] * (300 - true_count) + [None], dtype="boolean"),
    })
    result, logs, _ = execute_operations(df, [impute("Enabled")])
    assert result.attrs["imputed_cells"]["Enabled"] == {"300": expected}
    assert bool(result.at[300, "Enabled"]) == (expected == "cross_column_rule")
    assert logs[0].selected_method == expected


def test_boolean_rule_does_not_learn_from_estimates_or_guess_on_ties():
    df = pd.DataFrame({
        "Active": pd.array([True] * 4 + [False] * 4 + [None] * 3, dtype="boolean"),
        "Events": [1, 2, 4, 3, 0, 0, 0, 0, 5, 1, 0],
        "customer_id": [1, 2, 4, 3, 0, 0, 0, 0, 5, 1, 2],
    })
    result, logs, _ = execute_operations(df, [impute("Active")], imputed_cells={"Events": {"9": "mean"}})
    assert logs[0].affected_count == 1
    assert result.attrs["imputed_cells"]["Active"] == {"8": "cross_column_rule"}
    assert result.loc[[9, 10], "Active"].isna().all()


def test_mode_requires_clear_dominance_and_respects_missingness_and_contact_guards():
    df = pd.DataFrame({
        "Plan": pd.array([True] * 4 + [False] * 3 + [None] * 3, dtype="boolean"),
        "Flag": pd.array([True] * 6 + [None] * 4, dtype="boolean"),
        "CustomerEmail": ["user@example.org"] * 9 + [None],
    })
    result, logs, flags = execute_operations(df, [impute(name) for name in df])
    pd.testing.assert_frame_equal(result, df)
    assert not result.attrs["imputed_cells"]
    assert "no clear observed boolean mode" in logs[0].validation_result
    assert {f.issue_type for f in flags} == {"high_missingness", "protected_imputation_skipped"}


@pytest.mark.parametrize("strategy", ["mean", "median", "knn", "auto"])
def test_linear_charges_and_inverse_minutes_have_low_masked_error(strategy):
    mins = np.random.default_rng(12).integers(1, 3500, size=200) / 10
    hidden = [4, 12, 29, 45, 53, 77, 86, 108, 141, 198]
    for rate, target, precision in [(0.17, "Charge", 2), (0.085, "Minutes", 1)]:
        df = pd.DataFrame({"Minutes": mins, "Charge": (mins * rate).round(2)})
        truth = df.loc[hidden, target].copy()
        df.loc[hidden, target] = np.nan
        result, logs, _ = execute_operations(df, [impute(target, strategy)])
        assert logs[0].selected_method == "linear_relation"
        assert logs[0].affected_count == len(hidden)
        assert result.attrs["imputed_cells"][target] == {str(i): "linear_relation" for i in hidden}
        predicted = result.loc[hidden, target]
        assert predicted.equals(predicted.round(precision))
        assert (predicted - truth).abs().mean() <= (0.01 if precision == 2 else 0.03)
        pd.testing.assert_series_equal(result.loc[df[target].notna(), target], df[target].dropna())


def test_negative_slope_and_intercept_with_partial_predictor_and_fallback():
    df = pd.DataFrame({
        "X": pd.array([*range(30), 40, None, 31], dtype="Int64"),
        "Y": pd.array([100 - 2 * i for i in range(30)] + [None] * 3, dtype="Int64"),
    }, index=range(100, 133))
    result, logs, _ = execute_operations(df, [impute("Y", "mean")], imputed_cells={"X": {"132": "mode"}})
    assert result["Y"].tail(3).tolist() == [20, 71, 71]
    assert logs[0].affected_count == 3
    assert result.attrs["imputed_cells"]["Y"] == {"130": "linear_relation", "131": "mean", "132": "mean"}
    assert "30 observed pairs" in logs[0].validation_result


def test_linear_fit_rejects_weak_sparse_protected_and_insufficient_evidence():
    df = pd.DataFrame({
        "Identifier": np.arange(31),
        "Sparse": [None] * 5 + list(range(5, 31)),
        "Weak": np.arange(31) % 5,
        "Constant": 2,
        "TooFew": [None] + list(range(1, 31)),
        "Value": [*range(30), None],
    })
    result, logs, _ = execute_operations(df, [impute("Value", "median")], protected_columns={"Identifier"})
    assert logs[0].selected_method == "median"
    assert result.attrs["imputed_cells"]["Value"] == {"30": "median"}


def test_strongest_observed_predictor_is_selected_per_row_across_passes():
    x = np.arange(102, dtype=float)
    df = pd.DataFrame({"Noisy": x + np.sin(x), "Exact": x, "Value": 2 * x + 1})
    df.loc[101, "Exact"] = np.nan
    df.loc[[100, 101], "Value"] = np.nan
    first, _, _ = execute_operations(df, [impute("Exact", "constant", value=1000)])
    result, logs, _ = execute_operations(first, [impute("Value", "median")])
    assert result.at[100, "Value"] == 201
    assert abs(result.at[101, "Value"] - 203) <= 2
    assert logs[0].validation_result.count("100 observed pairs, 1 filled") == 2
    assert result.attrs["imputed_cells"] == {
        "Exact": {"101": "constant"},
        "Value": {"100": "linear_relation", "101": "linear_relation"},
    }
