"""Tests for the temporal (time-order / look-ahead leakage) check."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml_xray import Linter
from ml_xray.lint import TemporalCheck
from ml_xray.lint.base import LintContext, get_registry
from ml_xray.lint.checks.drift import DriftCheck
from ml_xray.lint.checks.temporal import as_datetime, is_timeline, lookahead_fraction

N = 1000


def _trending(n: int = N, seed: int = 0, trend: float = 1.5) -> pd.DataFrame:
    """Daily rows whose positive rate rises over time (trend=0: stationary)."""
    rng = np.random.default_rng(seed)
    date = pd.date_range("2022-01-01", periods=n, freq="D")
    x = rng.normal(size=n)
    y = ((x + np.linspace(-trend, trend, n) + rng.normal(scale=0.5, size=n)) > 0).astype(int)
    return pd.DataFrame({"date": date, "x": x, "y": y})


def _forward(n: int = N, cut: int = 800) -> pd.Series:
    return pd.Series(np.where(np.arange(n) < cut, "train", "test"))


def _run(df, split=None, target="y", task="classification", **kw):
    ctx = LintContext(df=df, target=target, split=split, task=task)
    return TemporalCheck(**kw).run(ctx)


def _kinds(findings):
    return [f.detail["kind"] for f in findings]


# --------------------------------------------------------------- helpers
def test_lookahead_fraction_bounds_and_ties():
    assert lookahead_fraction(np.arange(10), np.arange(10, 20)) == 0.0
    assert lookahead_fraction(np.arange(10, 20), np.arange(10)) == 1.0
    assert lookahead_fraction(np.ones(4), np.ones(6)) == 0.5  # ties count half
    assert np.isnan(lookahead_fraction(np.array([]), np.arange(3)))


def test_lookahead_matches_bruteforce():
    rng = np.random.default_rng(3)
    a, b = rng.integers(0, 20, 50).astype(float), rng.integers(0, 20, 40).astype(float)
    brute = ((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (
        len(a) * len(b)
    )
    assert lookahead_fraction(a, b) == pytest.approx(brute)


@pytest.mark.parametrize(
    "values",
    [
        ["2024-01-31", "2024-02-01", None, "2024-03-15"],
        ["01/31/2024", "02/01/2024", "03/15/2024"],
        ["Jan 31, 2024", "Feb 1, 2024", "Mar 15, 2024"],
        ["2024-01-31T10:00:00Z", "2024-02-01T11:30:00+01:00", "2024-03-15 08:00"],
    ],
)
def test_as_datetime_parses_date_strings(values):
    t = as_datetime(pd.Series(values, dtype=object))
    assert t is not None
    assert t.notna().sum() == sum(v is not None for v in values)


@pytest.mark.parametrize(
    "s",
    [
        pd.Series(["12", "13", "2024", "7"]),  # numeric strings
        pd.Series(["red", "green", "blue"]),
        pd.Series([2020, 2021, 2022]),  # integer years are not dates
        pd.Series([1.7e9, 1.8e9]),  # epochs are not dates
        pd.Series([None, None], dtype=object),
    ],
)
def test_as_datetime_rejects_non_dates(s):
    assert as_datetime(s) is None


def test_as_datetime_accepts_tz_aware():
    s = pd.Series(pd.date_range("2024-01-01", periods=6, freq="h", tz="America/New_York"))
    t = as_datetime(s)
    assert t is not None and str(t.dt.tz) == "UTC"
    assert is_timeline(s)
    assert not is_timeline(s.iloc[:3])  # too few distinct values to order rows


# --------------------------------------------------------------- split findings
def test_random_split_with_trend_warns_interleaved():
    df = _trending()
    split = pd.Series(np.random.default_rng(1).choice(["train", "test"], N, p=[0.8, 0.2]))
    (f,) = _run(df, split)
    assert f.detail["kind"] == "interleaved_split"
    assert f.severity.name == "WARN"
    assert f.column == "date"
    assert 0.4 < f.detail["lookahead_fraction"] < 0.6
    assert f.detail["target_trend"]["method"] == "cramers_v"


def test_random_split_without_trend_is_info():
    df = _trending(trend=0.0)
    split = pd.Series(np.random.default_rng(2).choice(["train", "test"], N))
    (f,) = _run(df, split)
    assert f.detail["kind"] == "interleaved_split"
    assert f.severity.name == "INFO"
    assert "target_trend" not in f.detail


def test_forward_split_reports_only_extrapolation_info():
    (f,) = _run(_trending(), _forward())
    assert f.detail["kind"] == "out_of_range_time"
    assert f.severity.name == "INFO"
    assert f.detail["lookahead_fraction"] == 0.0
    assert f.detail["reference_range"][1] < f.detail["comparison_range"][0]


def test_backward_split_warns():
    split = pd.Series(np.where(np.arange(N) >= 200, "train", "test"))
    (f,) = _run(_trending(), split)
    assert f.detail["kind"] == "eval_before_train"
    assert f.severity.name == "WARN"
    assert f.detail["lookahead_fraction"] == pytest.approx(1.0)


def test_boundary_leak_lists_the_stray_train_rows():
    split = _forward()
    planted = list(range(850, 860))
    split.iloc[planted] = "train"
    (f,) = _run(_trending(), split)
    assert f.detail["kind"] == "split_overlap"
    assert f.detail["boundary_rows_split"] == "train"
    assert f.rows == planted


def test_boundary_leak_blames_a_single_stray_test_row_not_the_train_set():
    split = _forward()
    split.iloc[5] = "test"  # one test row from the very start of the timeline
    (f,) = _run(_trending(), split)
    assert f.detail["kind"] == "split_overlap"
    assert f.detail["boundary_rows_split"] == "test"
    assert f.rows == [5]


def test_boundary_ties_alone_are_not_flagged():
    # Two rows per day; the split boundary falls inside one day.
    df = _trending(n=400)
    df["date"] = np.repeat(pd.date_range("2022-01-01", periods=200, freq="D"), 2)
    split = pd.Series(np.where(np.arange(400) < 301, "train", "test"))
    assert _kinds(_run(df, split)) == []


def test_every_comparison_split_is_checked_against_train():
    # valid is a random sample of the first 800 days, test a clean forward split.
    rng = np.random.default_rng(8)
    first = rng.choice(["train", "valid"], 800, p=[0.75, 0.25])
    split = pd.Series(np.concatenate([first, ["test"] * 200]))
    findings = _run(_trending(), split)
    by_split = {f.detail["comparison_split"]: f.detail["kind"] for f in findings}
    assert by_split["valid"] == "interleaved_split"
    assert by_split["test"] == "out_of_range_time"


def test_string_dates_and_non_default_index():
    df = _trending()
    df["date"] = df["date"].dt.strftime("%m/%d/%Y")
    df.index = np.arange(N) * 3 + 100
    split = pd.Series(np.random.default_rng(4).choice(["train", "test"], N), index=df.index)
    (f,) = _run(df, split)
    assert f.detail["kind"] == "interleaved_split"


def test_nat_rows_are_ignored():
    df = _trending()
    df.loc[::10, "date"] = pd.NaT
    (f,) = _run(df, _forward())
    assert f.detail["kind"] == "out_of_range_time"
    assert f.detail["n_reference"] == 720


# --------------------------------------------------------------- no-split trend
def test_target_trend_without_split_classification():
    (f,) = _run(_trending())
    assert f.detail["kind"] == "target_time_trend"
    assert f.severity.name == "INFO"
    assert f.detail["p_value"] < 1e-3
    assert abs(f.detail["first_period_rate"] - f.detail["last_period_rate"]) > 0.4


def test_target_trend_regression():
    rng = np.random.default_rng(5)
    df = pd.DataFrame(
        {"date": pd.date_range("2020-01-01", periods=500, freq="D"), "y": np.arange(500.0)}
    )
    df["y"] += rng.normal(scale=100, size=500)
    (f,) = _run(df, task="regression")
    assert f.detail["method"] == "spearman" and f.detail["effect"] > 0.5


def test_stationary_target_no_split_is_silent():
    assert _run(_trending(trend=0.0)) == []
    assert _run(_trending(), target=None) == []


def test_columns_argument_restricts_analysis():
    df = _trending()
    df["signup"] = df["date"] - pd.Timedelta(days=30)
    assert {f.column for f in _run(df)} == {"date", "signup"}
    assert {f.column for f in _run(df, columns=["signup"])} == {"signup"}


def test_target_column_is_never_analysed():
    df = _trending()
    ctx = LintContext(df=df, target="date", split=_forward())
    assert TemporalCheck().run(ctx) == []


# --------------------------------------------------------------- integration
def test_registered_and_runs_in_default_linter():
    assert "temporal" in get_registry()
    df = _trending()
    split = pd.Series(np.random.default_rng(6).choice(["train", "test"], N))
    report = Linter(target="y").run(df, split=split)
    temporal = [f for f in report if f.check == "temporal"]
    assert [f.detail["kind"] for f in temporal] == ["interleaved_split"]
    json.dumps(report.to_dict(), default=str)


def test_drift_no_longer_treats_timestamps_as_categories():
    # Random split: every timestamp is unique, so categorical JSD was ~1 (ERROR).
    df = _trending()
    split = pd.Series(np.random.default_rng(7).choice(["train", "test"], N))
    ctx = LintContext(df=df, target="y", split=split, task="classification")
    assert [f for f in DriftCheck().run(ctx) if f.column == "date"] == []
    # Low-cardinality date-like columns are still compared as categories.
    df["month"] = np.where(np.arange(N) < 500, "2024-01", "2024-02")
    ctx = LintContext(df=df, target="y", split=_forward(cut=500), task="classification")
    assert [f.column for f in DriftCheck().run(ctx) if f.column == "month"] == ["month"]
