"""Tests for the missingness check: target-predictive (MNAR) missingness, missing
rate shift across splits, co-missing column groups, and missing target values."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import synthetic
from ml_xray.lint import Linter, MissingnessCheck, Severity
from ml_xray.lint.base import LintContext


def _kind(findings, kind):
    return [f for f in findings if f.detail.get("kind") == kind]


def _run(df, target="y", split=None, task=None, **kw):
    ctx = LintContext(df=df, target=target, split=split, task=task)
    return MissingnessCheck(**kw).run(ctx)


def _mnar_classification(n=1000, seed=0, rate_pos=0.35, rate_neg=0.05):
    rng = np.random.default_rng(seed)
    df = synthetic.clean_classification(n=n, seed=seed).df
    p = np.where(df["y"] == 1, rate_pos, rate_neg)
    df.loc[rng.random(n) < p, "x1"] = np.nan
    return df


# --------------------------------------------------------- informative missingness
def test_mnar_classification_flagged_as_warn():
    df = _mnar_classification()
    found = _kind(_run(df), "informative_missingness")
    assert [f.column for f in found] == ["x1"]
    f = found[0]
    assert f.severity is Severity.WARN
    assert f.detail["top_class"] == "1"
    assert f.detail["top_rate_missing"] > 0.8
    assert 0.1 <= f.detail["effect_size"] < 0.5
    assert f.detail["pvalue"] < 0.01
    assert "indicator" in f.message


def test_missingness_that_determines_target_is_error():
    # A follow-up field only recorded for positives: a classic leak.
    df = synthetic.clean_classification(n=600, seed=3).df
    df["cancel_reason"] = np.where(df["y"] == 1, "price", None)
    found = _kind(_run(df), "informative_missingness")
    assert [f.column for f in found] == ["cancel_reason"]
    assert found[0].severity is Severity.ERROR
    assert found[0].detail["effect_size"] == pytest.approx(1.0)
    assert "leakage" in found[0].message


def test_minority_class_leak_detected_despite_small_missing_fraction():
    # Missing on 5% of rows, all of them class 1: Cramer's V would be small,
    # the class-distribution distance is not.
    rng = np.random.default_rng(1)
    n = 1000
    y = (rng.random(n) < 0.5).astype(int)
    x = rng.normal(size=n)
    pos = np.flatnonzero(y == 1)
    x[rng.choice(pos, 50, replace=False)] = np.nan
    df = pd.DataFrame({"x": x, "y": y})
    found = _kind(_run(df), "informative_missingness")
    assert found and found[0].severity is Severity.ERROR
    assert found[0].detail["top_rate_missing"] == pytest.approx(1.0)


@pytest.mark.parametrize("seed", range(5))
def test_random_missingness_not_flagged(seed):
    rng = np.random.default_rng(seed)
    df = synthetic.clean_classification(n=1000, seed=seed).df
    df.loc[rng.random(1000) < 0.2, "x2"] = np.nan
    df.loc[rng.random(1000) < 0.3, "cat"] = None
    assert _kind(_run(df), "informative_missingness") == []


def test_mnar_regression_flagged_and_random_not():
    rng = np.random.default_rng(7)
    n = 800
    x = rng.normal(size=n)
    y = 3 * x + rng.normal(size=n)
    income = rng.normal(50, 10, n)
    income_mnar = income.copy()
    # High earners decline to report.
    income_mnar[(y > np.quantile(y, 0.7)) & (rng.random(n) < 0.6)] = np.nan
    income_mcar = income.copy()
    income_mcar[rng.random(n) < 0.2] = np.nan
    df = pd.DataFrame({"x": x, "income": income_mnar, "noise": income_mcar, "y": y})
    found = _kind(_run(df, task="regression"), "informative_missingness")
    assert [f.column for f in found] == ["income"]
    f = found[0]
    assert f.detail["effect_measure"] == "rank_biserial"
    assert f.detail["rank_biserial"] > 0.2
    assert f.detail["median_missing"] > f.detail["median_present"]


def test_too_few_missing_rows_not_tested():
    df = synthetic.clean_classification(n=500, seed=0).df
    df.loc[df.index[df["y"] == 1][:9], "x1"] = np.nan
    assert _kind(_run(df), "informative_missingness") == []
    # ...unless the caller lowers min_group.
    assert _kind(_run(df, min_group=5), "informative_missingness")


def test_no_target_skips_target_findings():
    df = _mnar_classification()
    findings = _run(df, target=None)
    assert _kind(findings, "informative_missingness") == []
    assert _kind(findings, "missing_target") == []


# ------------------------------------------------------------------ missing target
def test_missing_target_warns_with_positional_rows():
    df = synthetic.clean_classification(n=200, seed=0).df.astype({"y": "float"})
    df.index = df.index + 1000  # non-default index: rows must stay positional
    df.iloc[[3, 50, 120], df.columns.get_loc("y")] = np.nan
    found = _kind(_run(df), "missing_target")
    assert len(found) == 1
    assert found[0].severity is Severity.WARN
    assert found[0].rows == [3, 50, 120]
    assert found[0].detail["n_missing"] == 3


def test_unlabeled_test_split_is_info():
    df = synthetic.clean_classification(n=300, seed=0).df.astype({"y": "float"})
    split = pd.Series(["train"] * 200 + ["test"] * 100)
    df.loc[200:, "y"] = np.nan
    found = _kind(_run(df, split=split), "missing_target")
    assert found[0].severity is Severity.INFO
    assert found[0].detail["unlabeled_splits"] == ["test"]
    # A missing label in the training split is still a warning.
    df.loc[5, "y"] = np.nan
    found = _kind(_run(df, split=split), "missing_target")
    assert found[0].severity is Severity.WARN


def test_rows_with_missing_target_excluded_from_informative_test():
    df = synthetic.clean_classification(n=400, seed=0).df.astype({"y": "float"})
    df.loc[:49, "y"] = np.nan
    df.loc[:49, "x1"] = np.nan  # only missing where the label is missing
    assert _kind(_run(df), "informative_missingness") == []


# ----------------------------------------------------------------- split shift
def _split_df(test_missing_rate, train_missing_rate=0.0, seed=0):
    rng = np.random.default_rng(seed)
    df = synthetic.clean_classification(n=600, seed=seed).df
    split = pd.Series(["train"] * 400 + ["test"] * 200)
    is_test = (split == "test").to_numpy()
    rate = np.where(is_test, test_missing_rate, train_missing_rate)
    df.loc[rng.random(600) < rate, "x2"] = np.nan
    return df, split


def test_missing_rate_shift_across_splits_warns():
    df, split = _split_df(0.4)
    found = _kind(_run(df, split=split), "split_missingness")
    assert [f.column for f in found] == ["x2"]
    f = found[0]
    assert f.severity is Severity.WARN
    assert f.detail["reference_split"] == "train"
    assert f.detail["comparison_split"] == "test"
    assert f.detail["missing_rate_reference"] == 0.0
    assert f.detail["rate_difference"] > 0.3


def test_feature_absent_from_a_split_is_error():
    df, split = _split_df(1.0)
    found = _kind(_run(df, split=split), "split_missingness")
    assert found and found[0].severity is Severity.ERROR


def test_equal_missing_rates_across_splits_not_flagged():
    df, split = _split_df(0.2, train_missing_rate=0.2)
    assert _kind(_run(df, split=split), "split_missingness") == []


# ------------------------------------------------------------------- co-missing
def test_co_missing_columns_grouped():
    rng = np.random.default_rng(0)
    df = synthetic.clean_classification(n=300, seed=0).df
    df["a"] = rng.normal(size=300)
    df["b"] = rng.normal(size=300)
    joined = rng.random(300) < 0.15
    df.loc[joined, ["a", "b", "cat"]] = np.nan
    df.loc[rng.random(300) < 0.15, "x2"] = np.nan  # independent pattern
    found = _kind(_run(df), "co_missing")
    assert len(found) == 1
    f = found[0]
    assert f.severity is Severity.INFO
    assert sorted(f.detail["columns"]) == ["a", "b", "cat"]
    assert f.rows == np.flatnonzero(joined).tolist()


def test_target_and_fully_missing_columns_not_grouped():
    df = synthetic.clean_classification(n=200, seed=0).df.astype({"y": "float"})
    df["empty1"] = np.nan
    df["empty2"] = np.nan
    df.loc[:19, ["x1", "y"]] = np.nan
    assert _kind(_run(df), "co_missing") == []


# ---------------------------------------------------------------- integration
def test_clean_data_has_no_findings():
    df = synthetic.clean_classification(n=600).df
    split = pd.Series(["train"] * 400 + ["test"] * 200)
    assert _run(df, split=split) == []


def test_registered_and_run_by_linter():
    df = _mnar_classification()
    report = Linter(target="y").run(df)
    assert "missingness" in report.meta["checks"]
    assert any(f.check == "missingness" for f in report)


@pytest.mark.parametrize("kwargs", [{"alpha": 0.0}, {"alpha": 1.5}, {"min_group": 0}])
def test_invalid_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        MissingnessCheck(**kwargs)
