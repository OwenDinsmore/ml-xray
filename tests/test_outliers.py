"""Tests for the outliers check: planted numeric outliers, a high-null column, a
constant column, and out-of-declared-range values must all be flagged."""

from __future__ import annotations

import numpy as np
import pandas as pd

import synthetic
from ml_xray.lint import Severity
from ml_xray.lint.base import LintContext
from ml_xray.lint.checks.outliers import OutliersCheck


def test_numeric_outliers_identify_rows():
    planted = synthetic.with_outliers_and_nulls()
    ctx = LintContext(df=planted.df, target=planted.target)
    findings = OutliersCheck().run(ctx)
    outliers = [f for f in findings if f.detail.get("kind") == "numeric_outlier"]
    assert any(f.column == "val" for f in outliers)
    val_finding = next(f for f in outliers if f.column == "val")
    assert set(planted.rows).issubset(set(val_finding.rows))


def test_high_null_column_flagged():
    planted = synthetic.with_outliers_and_nulls()
    ctx = LintContext(df=planted.df, target=planted.target)
    findings = OutliersCheck().run(ctx)
    high_null = [f for f in findings if f.detail.get("kind") == "high_null"]
    assert any(f.column == "mostly_null" for f in high_null)


def test_constant_column_flagged():
    planted = synthetic.with_outliers_and_nulls()
    ctx = LintContext(df=planted.df, target=planted.target)
    findings = OutliersCheck().run(ctx)
    constant = [f for f in findings if f.detail.get("kind") == "constant"]
    assert any(f.column == "constant" for f in constant)


def test_out_of_declared_range():
    df = pd.DataFrame({"age": [25, 30, -5, 250, 40], "y": [0, 1, 0, 1, 0]})
    ctx = LintContext(df=df, target="y")
    findings = OutliersCheck(ranges={"age": (0, 120)}).run(ctx)
    oob = [f for f in findings if f.detail.get("kind") == "out_of_range"]
    assert oob and oob[0].severity is Severity.ERROR
    assert set(oob[0].rows) == {2, 3}


def test_clean_numeric_has_no_outliers():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=500), "y": rng.integers(0, 2, 500)})
    ctx = LintContext(df=df, target="y")
    findings = OutliersCheck().run(ctx)
    outliers = [f for f in findings if f.detail.get("kind") == "numeric_outlier"]
    # A clean Gaussian yields at most a negligible number of robust-z outliers.
    total = sum(f.detail["n_outliers"] for f in outliers)
    assert total <= 5


def _kind(findings, kind):
    return [f for f in findings if f.detail.get("kind") == kind]


def test_infinite_values_flagged_with_rows():
    rng = np.random.default_rng(1)
    x = rng.normal(size=50)
    x[[3, 7]] = np.inf
    x[11] = -np.inf
    df = pd.DataFrame({"x": x, "y": rng.integers(0, 2, 50)})
    findings = OutliersCheck().run(LintContext(df=df, target="y"))
    inf = _kind(findings, "non_finite")
    assert len(inf) == 1 and inf[0].column == "x"
    assert inf[0].severity is Severity.ERROR
    assert inf[0].rows == [3, 7, 11]
    assert inf[0].detail["n_pos_inf"] == 2 and inf[0].detail["n_neg_inf"] == 1


def test_infinite_target_not_reported_and_nan_not_infinite():
    df = pd.DataFrame({"x": [1.0, np.nan, 2.0, 3.0], "y": [np.inf, 0.0, 1.0, 2.0]})
    findings = OutliersCheck().run(LintContext(df=df, target="y"))
    assert _kind(findings, "non_finite") == []


def test_placeholder_strings_flagged():
    city = ["NYC", "LA", "N/A", " ", "null", "SF", "?", "None", "LA", "NYC"]
    df = pd.DataFrame({"city": city, "y": [0, 1] * 5})
    findings = OutliersCheck().run(LintContext(df=df, target="y"))
    dn = _kind(findings, "disguised_null")
    assert len(dn) == 1 and dn[0].column == "city"
    assert dn[0].rows == [2, 3, 4, 6, 7]
    assert dn[0].detail["n_disguised"] == 5
    assert dn[0].detail["tokens"]["N/A"] == 1


def test_placeholder_strings_work_with_string_and_categorical_dtypes():
    vals = ["a", "NA", "b", "", "a"]
    for dtype in ("string", "category"):
        df = pd.DataFrame({"c": pd.Series(vals, dtype=dtype), "y": [0, 1, 0, 1, 0]})
        dn = _kind(OutliersCheck().run(LintContext(df=df, target="y")), "disguised_null")
        assert dn and dn[0].rows == [1, 3], dtype


def test_real_nulls_and_normal_strings_are_not_placeholders():
    df = pd.DataFrame({"c": ["a", None, "nancy", "Nan-tucket", np.nan], "y": [0, 1, 0, 1, 0]})
    findings = OutliersCheck().run(LintContext(df=df, target="y"))
    assert _kind(findings, "disguised_null") == []


def test_numeric_sentinel_flagged():
    rng = np.random.default_rng(2)
    age = rng.integers(18, 90, 200).astype(float)
    age[[5, 50, 100, 150]] = -999
    df = pd.DataFrame({"age": age, "y": rng.integers(0, 2, 200)})
    dn = _kind(OutliersCheck().run(LintContext(df=df, target="y")), "disguised_null")
    assert len(dn) == 1 and dn[0].column == "age"
    assert dn[0].rows == [5, 50, 100, 150]
    assert dn[0].detail["sentinels"] == {"-999": 4}


def test_sentinel_inside_data_range_is_not_flagged():
    # 99 appears often but is a legitimate value inside the column's range.
    score = np.array([99.0] * 10 + list(range(0, 150)))
    df = pd.DataFrame({"score": score, "y": np.arange(score.size) % 2})
    assert _kind(OutliersCheck().run(LintContext(df=df, target="y")), "disguised_null") == []


def test_rare_sentinel_below_min_count_not_flagged():
    vals = np.arange(100, dtype=float)
    vals[0] = 9999
    df = pd.DataFrame({"v": vals, "y": np.arange(100) % 2})
    assert _kind(OutliersCheck().run(LintContext(df=df, target="y")), "disguised_null") == []


def test_nullable_integer_column_with_sentinel():
    vals = pd.array([1, 2, 3, None, 9999, 9999, 9999, 4, 5, 6], dtype="Int64")
    df = pd.DataFrame({"v": vals, "y": [0, 1] * 5})
    dn = _kind(OutliersCheck().run(LintContext(df=df, target="y")), "disguised_null")
    assert dn and dn[0].rows == [4, 5, 6]
    assert _kind(OutliersCheck().run(LintContext(df=df, target="y")), "non_finite") == []
