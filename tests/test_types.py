"""Tests for the types check: numbers stored as text, mixed-type columns,
case/whitespace variant categories, and row-identifier features."""

from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import pytest

import synthetic
from ml_xray.lint import Linter, Severity
from ml_xray.lint.base import LintContext
from ml_xray.lint.checks.types import TypesCheck, normalize_level, parse_number


def _run(df: pd.DataFrame, target: str | None = None, task: str | None = None):
    return TypesCheck().run(LintContext(df=df, target=target, task=task))


def _kind(findings, kind, column=None):
    return [
        f
        for f in findings
        if f.detail.get("kind") == kind and (column is None or f.column == column)
    ]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("1,234", 1234.0),
        ("$5.00", 5.0),
        ("-$5", -5.0),
        ("$-5", -5.0),
        ("(1,234.5)", -1234.5),
        ("12%", 12.0),
        ("1e5", 1e5),
        (" 7 ", 7.0),
        (".5", 0.5),
        ("05", 5.0),
        ("nan", None),
        ("inf", None),
        ("", None),
        ("   ", None),
        ("1,23", None),
        ("1,2345", None),
        ("abc", None),
        ("1.2.3", None),
        ("$", None),
    ],
)
def test_parse_number(text, expected):
    assert parse_number(text) == expected


def test_normalize_level():
    assert normalize_level("  New   York ") == "new york"
    assert normalize_level("EU") == normalize_level("eu") == normalize_level(" Eu\t")


@pytest.mark.parametrize(
    "seed_builder",
    [
        synthetic.clean_classification,
        synthetic.with_drift,
        synthetic.with_duplicates,
        synthetic.with_imbalance,
        synthetic.with_label_noise,
        synthetic.with_outliers_and_nulls,
    ],
)
def test_clean_synthetic_datasets_have_no_findings(seed_builder):
    planted = seed_builder()
    assert _run(planted.df, target=planted.target) == []


# -- numeric_as_text ---------------------------------------------------------


def test_numeric_text_feature_flagged_with_unparseable_examples():
    rng = np.random.default_rng(0)
    amounts = [f"${v:,.2f}" for v in rng.uniform(10, 5000, 200)]
    amounts[3] = "N/A"
    df = pd.DataFrame({"amount": amounts, "y": rng.integers(0, 2, 200)})
    (f,) = _kind(_run(df, target="y"), "numeric_as_text", "amount")
    assert f.severity is Severity.WARN
    assert f.detail["parse_fraction"] == pytest.approx(199 / 200)
    assert f.detail["unparseable_examples"] == {"N/A": 1}
    assert f.detail["n_unparseable_rows"] == 1


def test_numeric_text_below_threshold_not_flagged():
    vals = [str(i) for i in range(90)] + ["unknown"] * 10
    df = pd.DataFrame({"v": vals})
    assert _kind(_run(df), "numeric_as_text") == []


def test_numeric_text_regression_target_is_error():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x": rng.normal(size=300)})
    df["price"] = [f"{v:.2f}" for v in rng.uniform(1, 1000, 300)]
    (f,) = _kind(_run(df, target="price"), "numeric_as_text", "price")
    assert f.severity is Severity.ERROR
    assert f.detail["is_target"] is True
    assert "classification" in f.message


def test_numeric_text_code_like_columns_are_info():
    rng = np.random.default_rng(2)
    zips = [f"{z:05d}" for z in rng.integers(1000, 99999, 200)]
    grades = [str(g) for g in rng.integers(1, 4, 200)]
    df = pd.DataFrame({"zip": zips, "grade": grades})
    findings = _run(df)
    (z,) = _kind(findings, "numeric_as_text", "zip")
    (g,) = _kind(findings, "numeric_as_text", "grade")
    assert z.severity is Severity.INFO and z.detail["leading_zeros"] is True
    assert g.severity is Severity.INFO and g.detail["n_unique"] == 3


def test_numeric_text_from_csv_round_trip():
    csv = "qty,y\n" + "\n".join(f'"{i * 1000:,}",{i % 2}' for i in range(1, 60))
    df = pd.read_csv(io.StringIO(csv))
    assert not pd.api.types.is_numeric_dtype(df["qty"])
    assert _kind(_run(df, target="y"), "numeric_as_text", "qty")


# -- mixed_types -------------------------------------------------------------


def test_mixed_types_flagged_and_not_double_reported():
    vals = pd.Series([1, "2", 3.0, "4", 5, 6, "7", 8, 9, 10] * 3, dtype=object)
    df = pd.DataFrame({"m": vals})
    findings = _run(df)
    (f,) = _kind(findings, "mixed_types", "m")
    assert f.severity is Severity.WARN
    assert set(f.detail["type_counts"]) == {"number", "str"}
    assert f.detail["strings_all_numeric"] is True
    assert _kind(findings, "numeric_as_text", "m") == []
    json.dumps(f.to_dict())  # examples must be JSON-serializable


def test_mixed_types_with_bool_and_numpy_scalars():
    vals = pd.Series([np.int64(1), True, "x", np.float64(2.5), None] * 4, dtype=object)
    (f,) = _kind(_run(pd.DataFrame({"m": vals})), "mixed_types", "m")
    assert set(f.detail["type_counts"]) == {"number", "bool", "str"}
    json.dumps(f.to_dict())


def test_pure_string_object_column_not_mixed():
    df = pd.DataFrame({"c": pd.Series(["a", "b", "c"] * 10, dtype=object)})
    assert _kind(_run(df), "mixed_types") == []


# -- inconsistent_levels --------------------------------------------------


def test_inconsistent_feature_levels_flagged():
    region = ["EU"] * 50 + ["eu"] * 5 + [" EU "] * 3 + ["US"] * 40 + ["Us"] * 2
    df = pd.DataFrame({"region": region})
    (f,) = _kind(_run(df), "inconsistent_levels", "region")
    assert f.severity is Severity.WARN
    assert f.detail["n_groups"] == 2
    assert f.detail["groups"]["eu"] == {"EU": 50, "eu": 5, " EU ": 3}
    assert f.detail["n_rows_minority_spelling"] == 10


def test_inconsistent_target_classes_is_error():
    rng = np.random.default_rng(3)
    y = rng.choice(["yes", "no"], 200).tolist()
    y[:7] = ["Yes"] * 7
    df = pd.DataFrame({"x": rng.normal(size=200), "y": y})
    (f,) = _kind(_run(df, target="y"), "inconsistent_levels", "y")
    assert f.severity is Severity.ERROR
    assert "class" in f.message


def test_categorical_dtype_levels_checked():
    df = pd.DataFrame({"c": pd.Categorical(["Red", "red", "Blue"] * 10)})
    assert _kind(_run(df), "inconsistent_levels", "c")


def test_distinct_levels_not_flagged():
    df = pd.DataFrame({"c": ["a", "b", "ab", "a b"] * 10})
    assert _kind(_run(df), "inconsistent_levels") == []


# -- identifier --------------------------------------------------------------


def test_row_index_column_flagged():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"Unnamed: 0": np.arange(100), "x": rng.normal(size=100)})
    df = df.sample(frac=1, random_state=0).reset_index(drop=True)  # order doesn't matter
    (f,) = _kind(_run(df), "identifier", "Unnamed: 0")
    assert f.severity is Severity.WARN
    assert "consecutive" in f.detail["reason"]


def test_id_named_unique_ints_and_strings_flagged():
    rng = np.random.default_rng(5)
    df = pd.DataFrame(
        {
            "customer_id": rng.choice(10**9, 100, replace=False),
            "uuid": [f"u-{i:x}{rng.integers(1e6)}" for i in range(100)],
        }
    )
    findings = _run(df)
    assert _kind(findings, "identifier", "customer_id")
    assert _kind(findings, "identifier", "uuid")


def test_non_identifiers_not_flagged():
    rng = np.random.default_rng(6)
    df = pd.DataFrame(
        {
            "income": rng.choice(10**6, 100, replace=False),  # unique ints, not id-named
            "x": rng.normal(size=100),  # unique floats
            "paid": rng.integers(0, 2, 100),
            "y": np.arange(100),  # target is never an identifier finding
        }
    )
    assert _kind(_run(df, target="y"), "identifier") == []


def test_small_frames_skip_identifier():
    df = pd.DataFrame({"row_id": np.arange(10)})
    assert _kind(_run(df), "identifier") == []


# -- integration -------------------------------------------------------------


def test_linter_runs_types_check_and_target_error_fails_gate():
    rng = np.random.default_rng(7)
    y = rng.choice(["cat", "dog"], 300).tolist()
    y[:10] = ["Cat"] * 10
    df = pd.DataFrame({"x1": rng.normal(size=300), "x2": rng.normal(size=300), "y": y})
    report = Linter(target="y").run(df)
    types = [f for f in report if f.check == "types"]
    assert any(f.detail["kind"] == "inconsistent_levels" for f in types)
    assert bool(report) is False


def test_empty_and_all_null_columns_are_skipped():
    df = pd.DataFrame({"a": [None] * 30, "b": pd.Series([], dtype=object).reindex(range(30))})
    assert _run(df) == []
