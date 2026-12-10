"""Tests for the leakage check: correlated leak, deterministic leak, cross-split
overlap. The clean dataset must not trigger a false positive."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import synthetic
from ml_xray.lint import Severity
from ml_xray.lint.base import LintContext
from ml_xray.lint.checks.leakage import LeakageCheck


def _leakage_findings(planted):
    ctx = LintContext(df=planted.df, target=planted.target, split=planted.split)
    return LeakageCheck().run(ctx)


def test_numeric_leak_flagged_as_error():
    planted = synthetic.with_leaked_column()
    findings = _leakage_findings(planted)
    leak = [f for f in findings if f.column == "leak"]
    assert leak, "expected the leaked column to be flagged"
    assert leak[0].severity is Severity.ERROR
    assert leak[0].detail["abs_correlation"] > 0.99


def test_deterministic_leak_flagged():
    planted = synthetic.with_deterministic_leak()
    findings = _leakage_findings(planted)
    leak = [f for f in findings if f.column == "leak_cat"]
    assert leak, "expected the deterministic predictor to be flagged"
    assert leak[0].severity is Severity.ERROR
    assert leak[0].detail["kind"] == "deterministic_predictor"


def test_cross_split_overlap_identifies_rows():
    planted = synthetic.with_train_test_overlap(dup=40)
    findings = _leakage_findings(planted)
    overlap = [f for f in findings if f.detail.get("kind") == "cross_split_overlap"]
    assert overlap, "expected cross-split overlap to be flagged"
    finding = overlap[0]
    assert finding.severity is Severity.ERROR
    # Every planted duplicate row must be caught (recall == 1 on planted rows).
    planted_rows = set(planted.rows)
    assert planted_rows.issubset(set(finding.rows))


def test_clean_dataset_has_no_leakage():
    planted = synthetic.clean_classification()
    findings = _leakage_findings(planted)
    assert findings == []


def _run(df, target="y"):
    return LeakageCheck().run(LintContext(df=df, target=target))


def test_imbalanced_target_does_not_make_unrelated_columns_look_pure():
    # With a 1% minority class every feature value is >= 99% "pure" by chance;
    # chance-corrected purity must not report that as leakage.
    rng = np.random.default_rng(0)
    for seed_rate in (0.002, 0.005, 0.01, 0.02):
        n = 2000
        y = (rng.random(n) < seed_rate).astype(int)
        df = pd.DataFrame(
            {
                "region": rng.choice(list("abcdefgh"), n),
                "code": rng.integers(0, 30, n),
                "y": y,
            }
        )
        assert _run(df) == []


def test_imbalanced_target_still_flags_a_real_leak():
    rng = np.random.default_rng(1)
    n = 2000
    y = (rng.random(n) < 0.02).astype(int)
    df = pd.DataFrame(
        {"status": np.where(y == 1, "charged_back", rng.choice(["ok", "pending"], n)), "y": y}
    )
    findings = [f for f in _run(df) if f.column == "status"]
    assert findings and findings[0].severity is Severity.ERROR
    detail = findings[0].detail
    assert detail["kind"] == "deterministic_predictor"
    assert detail["error_reduction"] == pytest.approx(1.0)
    assert detail["baseline_purity"] == pytest.approx(1 - y.mean())


def test_singleton_values_are_ignored_by_purity():
    # 85% of rows carry a unique code (trivially "pure"); the repeated codes are
    # random w.r.t. the label, so the column must not be flagged.
    rng = np.random.default_rng(2)
    n = 1000
    codes = np.concatenate([np.arange(850), np.repeat(np.arange(850, 925), 2)])
    df = pd.DataFrame({"code": codes.astype(str), "y": rng.integers(0, 2, n)})
    assert _run(df) == []


def test_integer_coded_feature_with_integer_label_is_checked_for_purity():
    # Linear correlation misses this non-monotone but exact mapping.
    rng = np.random.default_rng(3)
    z = rng.integers(0, 10, 1000)
    df = pd.DataFrame({"code": z, "y": np.isin(z, [1, 4, 7]).astype(int)})
    findings = _run(df)
    assert [f.detail["kind"] for f in findings] == ["deterministic_predictor"]
    assert findings[0].severity is Severity.ERROR


@pytest.mark.parametrize("labels", [(0, 1), ("no", "yes"), (False, True)])
def test_threshold_separable_numeric_feature_flagged(labels):
    rng = np.random.default_rng(4)
    n = 1000
    is_pos = rng.random(n) < 0.3
    # Non-linear but perfectly separating: days until churn, negative if retained.
    days = np.where(is_pos, rng.exponential(30, n), -rng.exponential(1, n) ** 3)
    y = np.where(is_pos, labels[1], labels[0])
    df = pd.DataFrame({"days": days, "y": y})
    findings = [f for f in _run(df) if f.column == "days"]
    assert len(findings) == 1
    finding = findings[0]
    assert finding.severity is Severity.ERROR
    assert finding.detail["kind"] in {"threshold_separability", "numeric_corr"}
    if finding.detail["kind"] == "threshold_separability":
        assert finding.detail["separation"] == pytest.approx(1.0)


def test_threshold_separability_reports_auc_when_correlation_misses():
    rng = np.random.default_rng(5)
    n = 1000
    is_pos = rng.random(n) < 0.5
    # Heavy-tailed positive side keeps the Pearson correlation well below 0.95.
    x = np.where(is_pos, 1 + rng.pareto(0.8, n), -rng.random(n))
    df = pd.DataFrame({"x": x, "y": is_pos.astype(int)})
    findings = _run(df)
    assert len(findings) == 1
    assert findings[0].detail["kind"] == "threshold_separability"
    assert findings[0].detail["auc"] == pytest.approx(1.0)


def test_strong_but_imperfect_numeric_feature_not_flagged():
    rng = np.random.default_rng(6)
    n = 2000
    x = rng.normal(0, 1, n)
    y = (x + rng.normal(0, 0.3, n) > 0).astype(int)  # AUC ~0.96
    assert _run(pd.DataFrame({"x": x, "y": y})) == []


def test_threshold_separability_needs_enough_minority_rows():
    rng = np.random.default_rng(7)
    n = 500
    y = np.zeros(n, dtype=int)
    y[:5] = 1
    x = rng.normal(0, 1, n)
    x[:5] += 10  # separable, but 5 positives is too few to call it leakage
    x = x + rng.pareto(0.5, n) * (y == 0)  # break the linear correlation
    findings = [f for f in _run(pd.DataFrame({"x": x, "y": y})) if f.column == "x"]
    assert all(f.detail["kind"] != "threshold_separability" for f in findings)


def test_regression_target_uses_correlation_only():
    rng = np.random.default_rng(8)
    n = 600
    x = rng.normal(0, 1, n)
    df = pd.DataFrame({"x": x, "y": x**3 + rng.normal(0, 5, n)})
    findings = _run(df)
    assert all(f.detail["kind"] == "numeric_corr" for f in findings)
