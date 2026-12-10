"""Tests for the drift check: a shifted test-split feature must be flagged while
a stable feature is not."""

from __future__ import annotations

import numpy as np
import pandas as pd

import synthetic
from ml_xray.lint import Severity
from ml_xray.lint.base import LintContext
from ml_xray.lint.checks.drift import DriftCheck, psi, psi_test


def test_drifted_column_flagged_not_stable():
    planted = synthetic.with_drift()
    ctx = LintContext(df=planted.df, target=planted.target, split=planted.split)
    findings = DriftCheck().run(ctx)

    flagged = {f.column for f in findings}
    assert "drifted" in flagged
    assert "stable" not in flagged

    drifted = next(f for f in findings if f.column == "drifted")
    assert drifted.severity is Severity.ERROR
    assert drifted.detail["psi"] > 0.25
    assert drifted.detail["ks_pvalue"] < 0.05


def test_no_drift_without_split():
    planted = synthetic.with_drift()
    ctx = LintContext(df=planted.df, target=planted.target, split=None)
    assert DriftCheck().run(ctx) == []


def test_psi_zero_for_identical_samples():
    rng = np.random.default_rng(0)
    x = rng.normal(size=1000)
    assert psi(x, x) < 1e-6


def test_psi_positive_for_shifted_samples():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 1000)
    b = rng.normal(3, 1, 1000)
    assert psi(a, b) > 0.25


# --- small-sample honesty: PSI / JSD thresholds are gated on significance ---


def _run(x, n_ref):
    df = pd.DataFrame({"x": x})
    split = pd.Series(["train"] * n_ref + ["test"] * (len(x) - n_ref))
    return DriftCheck().run(LintContext(df=df, split=split))


def test_psi_test_matches_psi_and_reports_pvalue():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 500), rng.normal(0, 1, 500)
    value, p = psi_test(a, b)
    assert value == psi(a, b)
    assert 0.0 <= p <= 1.0 and p > 0.05
    _, p_shift = psi_test(a, rng.normal(1, 1, 500))
    assert p_shift < 1e-6


def test_psi_test_degenerate_inputs():
    assert psi_test(np.array([]), np.array([1.0, 2.0])) == (0.0, 1.0)
    assert psi_test(np.ones(50), np.ones(50)) == (0.0, 1.0)


def test_small_sample_noise_rarely_flagged():
    # 150 train vs 50 test rows from the SAME distribution: raw PSI is ~0.24 on
    # average here, so the ungated check flagged >90% of columns.
    rng = np.random.default_rng(7)
    trials, flagged, errors = 60, 0, 0
    for _ in range(trials):
        findings = _run(rng.normal(size=200), 150)
        flagged += bool(findings)
        errors += any(f.severity is Severity.ERROR for f in findings)
    assert flagged / trials <= 0.2
    assert errors / trials <= 0.1


def test_small_sample_categorical_noise_not_flagged():
    rng = np.random.default_rng(3)
    trials = 60
    flagged = sum(bool(_run(rng.choice(list("abcdefgh"), 200), 150)) for _ in range(trials))
    assert flagged / trials <= 0.15


def test_small_sample_real_shift_still_error():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(0, 1, 150), rng.normal(2, 1, 50)])
    (finding,) = _run(x, 150)
    assert finding.severity is Severity.ERROR
    assert finding.detail["psi_pvalue"] < 0.05


def test_categorical_shift_reports_chi2_pvalue():
    rng = np.random.default_rng(2)
    ref = rng.choice(["a", "b", "c"], 300, p=[0.6, 0.3, 0.1])
    cur = rng.choice(["a", "b", "c"], 100, p=[0.1, 0.3, 0.6])
    (finding,) = _run(np.concatenate([ref, cur]), 300)
    assert finding.severity is Severity.ERROR
    assert finding.detail["kind"] == "categorical"
    assert finding.detail["chi2_pvalue"] < 1e-6
