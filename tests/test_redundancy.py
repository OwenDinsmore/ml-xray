"""Tests for the redundancy check: duplicated columns, one-to-one relabellings,
highly correlated pairs, and multicollinearity must be flagged once each; clean
independent features must not be."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import synthetic
from ml_xray import Linter
from ml_xray.lint import Severity
from ml_xray.lint.base import LintContext, get_registry
from ml_xray.lint.checks.redundancy import RedundancyCheck


def _run(df: pd.DataFrame, target: str | None = "y", **kwargs) -> list:
    return RedundancyCheck(**kwargs).run(LintContext(df=df, target=target))


def _kind(findings: list, kind: str) -> list:
    return [f for f in findings if f.detail.get("kind") == kind]


def _base(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": rng.normal(size=n),
            "cat": rng.choice(["x", "y", "z"], size=n),
            "y": rng.integers(0, 2, n),
        }
    )


def test_registered_and_runs_by_default():
    assert "redundancy" in get_registry()
    df = _base()
    df["a_dup"] = df["a"]
    report = Linter(target="y").run(df)
    assert any(f.check == "redundancy" for f in report)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_independent_features_not_flagged(seed):
    assert _run(_base(seed=seed)) == []


@pytest.mark.parametrize(
    "planted",
    [
        synthetic.clean_classification(),
        synthetic.with_imbalance(),
        synthetic.with_outliers_and_nulls(),
        synthetic.with_drift(),
    ],
)
def test_existing_fixtures_have_no_redundancy(planted):
    assert _run(planted.df, planted.target) == []


def test_duplicate_columns_grouped_once():
    df = _base()
    df["a_again"] = df["a"]
    df["a_third"] = df["a"]
    df["cat_copy"] = df["cat"]
    findings = _run(df)
    dups = _kind(findings, "duplicate_columns")
    groups = sorted(sorted(f.detail["columns"]) for f in dups)
    assert groups == [["a", "a_again", "a_third"], ["cat", "cat_copy"]]
    assert all(f.severity is Severity.WARN for f in dups)
    # The copies are not re-reported as perfectly correlated / relabelled pairs.
    assert _kind(findings, "high_correlation") == []
    assert _kind(findings, "one_to_one") == []


def test_duplicate_columns_respect_missing_values():
    df = _base()
    df.loc[::7, "a"] = np.nan
    df["a_same_nans"] = df["a"]
    df["a_filled"] = df["a"].fillna(0.0)
    dups = _kind(_run(df), "duplicate_columns")
    assert len(dups) == 1
    assert sorted(dups[0].detail["columns"]) == ["a", "a_same_nans"]


def test_target_copy_is_not_a_feature_redundancy():
    # Feature/target redundancy is the leakage check's job.
    df = _base()
    df["y_copy"] = df["y"]
    assert _run(df) == []


def test_one_to_one_relabelling():
    df = _base()
    df["cat_name"] = df["cat"].map({"x": "Xylophone", "y": "Yak", "z": "Zebra"})
    df["cat_code"] = df["cat"].map({"x": 0, "y": 1, "z": 2})
    findings = _run(df)
    bij = _kind(findings, "one_to_one")
    assert len(bij) == 1
    f = bij[0]
    assert f.severity is Severity.WARN
    assert sorted(f.detail["columns"]) == ["cat", "cat_code", "cat_name"]
    assert f.detail["n_levels"] == 3
    assert ["x", "Xylophone"] in f.detail["example_mapping"]
    json.dumps(f.to_dict())


def test_many_to_one_is_not_a_relabelling():
    # A coarsening (city -> country) loses information; it is not redundant.
    rng = np.random.default_rng(3)
    city = rng.choice(["paris", "lyon", "tokyo", "osaka"], size=300)
    country = pd.Series(city).map({"paris": "FR", "lyon": "FR", "tokyo": "JP", "osaka": "JP"})
    df = pd.DataFrame({"city": city, "country": country, "y": rng.integers(0, 2, 300)})
    assert _kind(_run(df), "one_to_one") == []


def test_missingness_is_part_of_the_mapping():
    df = _base()
    code = df["cat"].map({"x": "X", "y": "Y", "z": "Z"})
    df["code_nan_same"] = code.where(df["cat"] != "z")  # NaN exactly where cat == "z"
    df["code_nan_random"] = code.where(np.arange(len(df)) % 5 != 0)
    bij = _kind(_run(df), "one_to_one")
    assert len(bij) == 1
    assert sorted(bij[0].detail["columns"]) == ["cat", "code_nan_same"]


def test_id_like_columns_not_reported_as_relabelling():
    df = _base()
    df["row_id"] = np.arange(len(df))
    df["uuid"] = [f"row-{i:05d}" for i in range(len(df))]
    findings = _run(df)
    assert _kind(findings, "one_to_one") == []


def test_high_correlation_linear_and_monotone():
    df = _base()
    rng = np.random.default_rng(9)
    df["a_inches"] = df["a"] / 2.54
    df["b_exp"] = np.exp(3 * df["b"])  # monotone, far from linear
    df["c_noisy"] = df["c"] + rng.normal(0, 0.2, len(df))  # r ~ 0.98
    findings = _kind(_run(df), "high_correlation")
    by_pair = {frozenset(f.detail["columns"]): f for f in findings}
    assert set(by_pair) == {
        frozenset({"a", "a_inches"}),
        frozenset({"b", "b_exp"}),
        frozenset({"c", "c_noisy"}),
    }
    assert by_pair[frozenset({"a", "a_inches"})].severity is Severity.WARN
    mono = by_pair[frozenset({"b", "b_exp"})]
    assert mono.detail["spearman"] == pytest.approx(1.0)
    assert abs(mono.detail["pearson"]) < 0.95
    assert "monotonically" in mono.message
    noisy = by_pair[frozenset({"c", "c_noisy"})]
    assert noisy.severity is Severity.INFO
    assert 0.95 <= noisy.detail["pearson"] < 0.99


def test_negative_correlation_counts():
    df = _base()
    df["neg_a"] = -3 * df["a"] + 1
    findings = _kind(_run(df), "high_correlation")
    assert len(findings) == 1
    assert findings[0].detail["pearson"] == pytest.approx(-1.0)


def test_correlated_cluster_not_reported_pairwise_three_times():
    df = _base()
    df["a2"] = 2 * df["a"]
    df["a3"] = np.exp(df["a"])
    findings = _kind(_run(df), "high_correlation")
    pairs = {frozenset(f.detail["columns"]) for f in findings}
    assert pairs == {frozenset({"a", "a2"}), frozenset({"a", "a3"})}


def test_correlation_ignores_non_finite_and_needs_min_rows():
    df = _base(n=400)
    df["a_copyish"] = df["a"] * 10
    df.loc[0, "a_copyish"] = np.inf
    findings = _kind(_run(df), "high_correlation")
    assert len(findings) == 1 and findings[0].detail["n"] == 399

    small = _base(n=12)
    small["a_lin"] = small["a"] * 3
    assert _kind(_run(small, min_rows=20), "high_correlation") == []


def test_multicollinearity_sum_of_features_reported_once():
    df = _base(n=500)
    rng = np.random.default_rng(4)
    df["total"] = df["a"] + df["b"] + df["c"] + rng.normal(0, 1e-3, len(df))
    findings = _run(df)
    # No single pair is highly correlated (each |r| ~ 0.58)...
    assert _kind(findings, "high_correlation") == []
    mc = _kind(findings, "multicollinearity")
    # ...but the dependency is found, and reported once rather than four times.
    assert len(mc) == 1
    f = mc[0]
    assert f.severity is Severity.WARN
    assert f.detail["r2"] > 0.999
    involved = {f.column} | {t["column"] for t in f.detail["top_contributors"]}
    assert involved == {"a", "b", "c", "total"}
    json.dumps(f.to_dict())


def test_exact_linear_combination_has_null_vif():
    df = _base(n=300)
    df["diff"] = df["a"] - 2 * df["b"]
    mc = _kind(_run(df), "multicollinearity")
    assert len(mc) == 1
    assert mc[0].detail["vif"] is None or mc[0].detail["vif"] > 1e6
    assert "inf" in mc[0].message or mc[0].detail["vif"] is not None


def test_moderate_multicollinearity_is_info():
    df = _base(n=2000, seed=5)
    rng = np.random.default_rng(55)
    # R^2 ~ 0.95 on a+b -> VIF ~ 20: worth knowing, not alarming.
    df["mix"] = df["a"] + df["b"] + rng.normal(0, 0.33, len(df))
    mc = _kind(_run(df), "multicollinearity")
    assert len(mc) == 1
    assert mc[0].severity is Severity.INFO
    assert 10 <= mc[0].detail["vif"] < 1000


def test_constant_and_unhashable_columns_are_tolerated():
    df = _base(n=100)
    df["const"] = 1.0
    df["const2"] = 1.0
    df["lists"] = [[i % 3] for i in range(len(df))]
    df["lists_copy"] = df["lists"]
    findings = _run(df)
    # Constant columns are the imbalance/outliers checks' business.
    assert not any("const" in f.detail.get("columns", [f.column]) for f in findings)
    dups = _kind(findings, "duplicate_columns")
    assert [sorted(f.detail["columns"]) for f in dups] == [["lists", "lists_copy"]]


def test_works_without_target_and_on_tiny_frames():
    df = _base().drop(columns="y")
    df["b_twice"] = df["b"] * 2
    assert len(_kind(_run(df, target=None), "high_correlation")) == 1
    assert _run(pd.DataFrame({"only": [1, 2, 3]}), target=None) == []
    assert _run(pd.DataFrame(columns=["a", "b"]), target=None) == []


def test_invalid_thresholds_raise():
    with pytest.raises(ValueError):
        RedundancyCheck(corr_threshold=0.99, corr_warn=0.9)
    with pytest.raises(ValueError):
        RedundancyCheck(vif_threshold=1.0)
