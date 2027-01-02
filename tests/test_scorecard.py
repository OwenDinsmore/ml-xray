"""Tests for ml_xray.scorecard."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from ml_xray.scorecard import (
    ScorecardAudit,
    assign_bands,
    band_edges,
    cochran_armitage,
    gini,
    ks_statistic,
    psi,
    wilson_interval,
)


def _logit_data(n, beta=1.5, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(shift, 1, n)
    p = 1 / (1 + np.exp(-(-2 + beta * x)))
    y = (rng.random(n) < p).astype(int)
    return y, x


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def test_gini_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    s = np.round(rng.normal(size=500) + y, 1)  # heavy ties
    assert gini(y, s) == pytest.approx(2 * roc_auc_score(y, s) - 1, abs=1e-12)


def test_ks_matches_scipy():
    y, s = _logit_data(2000, seed=2)
    k, at = ks_statistic(y, s)
    assert k == pytest.approx(ks_2samp(s[y == 1], s[y == 0]).statistic, abs=1e-12)
    assert s.min() <= at <= s.max()


def test_gini_nan_single_class():
    assert np.isnan(gini([0, 0, 0], [1, 2, 3]))
    assert np.isnan(ks_statistic([1, 1], [1, 2])[0])


def test_band_edges_never_split_ties():
    s = np.array([1] * 50 + [2] * 30 + [3] * 20, dtype=float)
    e = band_edges(s, 10)
    b = assign_bands(s, e)
    for v in (1, 2, 3):
        assert len(np.unique(b[s == v])) == 1
    assert len(np.unique(b)) == 3


def test_band_edges_equal_sized_for_continuous():
    s = np.random.default_rng(3).normal(size=10_000)
    b = assign_bands(s, band_edges(s, 10))
    counts = np.bincount(b)
    assert len(counts) == 10
    assert counts.min() >= 990 and counts.max() <= 1010


def test_psi_zero_for_identical_and_known_value():
    e = np.array([0.5, 0.5])
    assert psi(e, e).sum() == pytest.approx(0)
    a = np.array([0.6, 0.4])
    expected = 0.1 * np.log(0.6 / 0.5) + (-0.1) * np.log(0.4 / 0.5)
    assert psi(e, a).sum() == pytest.approx(expected)


def test_cochran_armitage_direction():
    n = np.array([100, 100, 100, 100])
    z_up, p_up = cochran_armitage(np.array([5, 10, 15, 20]), n)
    z_dn, p_dn = cochran_armitage(np.array([20, 15, 10, 5]), n)
    assert z_up > 0 and p_up < 0.001
    assert z_dn == pytest.approx(-z_up) and p_dn > 0.99


def test_wilson_contains_rate():
    lo, hi = wilson_interval(np.array([0, 5, 50]), np.array([10, 50, 50]))
    assert lo[0] == 0 and hi[2] == 1
    assert lo[1] < 0.1 < hi[1]


# --------------------------------------------------------------------------- #
# audit
# --------------------------------------------------------------------------- #


def test_good_score_passes():
    y, s = _logit_data(5000)
    r = ScorecardAudit(n_boot=100).fit(y, s)
    assert r.gini_ci[0] < r.gini < r.gini_ci[1]
    assert r.gini > 0.4
    assert r.ks_ci[0] < r.ks < r.ks_ci[1]
    assert len(r.gains) == 10
    # event rate increases with band, capture is cumulative from the top
    assert r.gains["event_rate"].iloc[-1] > r.gains["event_rate"].iloc[0]
    assert r.gains["capture_events"].iloc[0] == pytest.approx(1.0)
    assert r.gains["capture_population"].iloc[0] == pytest.approx(1.0)
    assert r.gains["n"].sum() == 5000
    assert r.gains["ks"].max() <= r.ks + 1e-12
    assert r.trend_z > 5
    assert not r.reversals["significant"].any()
    assert r.verdict.startswith("pass")


def test_points_scorecard_direction():
    y, s = _logit_data(3000, seed=4)
    pts = 600 - 50 * s  # high points = low risk
    a = ScorecardAudit(n_boot=50).fit(y, s)
    b = ScorecardAudit(n_boot=50, higher_is_riskier=False).fit(y, pts)
    assert b.gini == pytest.approx(a.gini)
    assert b.ks == pytest.approx(a.ks)
    # band 1 is the least risky band: highest points
    assert b.gains["score_min"].iloc[0] > b.gains["score_max"].iloc[-1]
    wrong = ScorecardAudit(n_boot=50).fit(y, pts)
    assert any(f.kind == "inverted" for f in wrong.findings)
    assert wrong.verdict.startswith("fail")


def test_random_score_flagged_weak():
    rng = np.random.default_rng(5)
    y = (rng.random(3000) < 0.1).astype(int)
    r = ScorecardAudit(n_boot=100).fit(y, rng.normal(size=3000))
    kinds = {f.kind for f in r.findings}
    assert "weak_separation" in kinds or "no_trend" in kinds
    assert not r.verdict.startswith("pass")


def test_planted_reversal_detected():
    rng = np.random.default_rng(6)
    n = 20_000
    s = rng.uniform(0, 1, n)
    rate = 0.02 + 0.2 * s
    # band 8 (0.7-0.8) has a collapsed event rate
    rate[(s > 0.7) & (s <= 0.8)] = 0.02
    y = (rng.random(n) < rate).astype(int)
    r = ScorecardAudit(n_boot=50).fit(y, s)
    sig = r.reversals[r.reversals["significant"]]
    assert len(sig) >= 1
    assert 8 in set(sig["higher_band"]) or 9 in set(sig["lower_band"])
    assert any(f.kind == "rank_reversal" for f in r.findings)


def test_noise_reversals_not_significant():
    fp = 0
    for seed in range(10):
        y, s = _logit_data(2000, beta=0.6, seed=100 + seed)
        r = ScorecardAudit(n_boot=20).fit(y, s)
        fp += int(r.reversals["significant"].any()) if len(r.reversals) else 0
    assert fp <= 2


def test_population_shift_flagged():
    y0, s0 = _logit_data(5000, seed=7)
    y1, s1 = _logit_data(5000, shift=0.6, seed=8)
    r = ScorecardAudit(n_boot=50).fit(y1, s1, reference_score=s0)
    assert r.psi > 0.25
    assert r.psi_pvalue < 1e-6
    assert r.stability["reference_share"].sum() == pytest.approx(1)
    assert r.stability["psi"].sum() == pytest.approx(r.psi)
    f = [f for f in r.findings if f.kind == "population_shift"]
    assert f and f[0].severity == "error"


def test_same_population_no_shift():
    y0, s0 = _logit_data(5000, seed=9)
    y1, s1 = _logit_data(5000, seed=10)
    r = ScorecardAudit(n_boot=50).fit(y1, s1, reference_score=s0, reference_y=y0)
    assert r.psi < 0.02
    assert not any(f.kind in ("population_shift", "gini_decay") for f in r.findings)
    assert r.gini_drop_ci[0] < 0 < r.gini_drop_ci[1]


def test_small_sample_psi_not_confirmed():
    rng = np.random.default_rng(11)
    s0 = rng.normal(size=5000)
    s1 = rng.normal(size=60)
    y1 = np.r_[np.ones(12), np.zeros(48)].astype(int)
    r = ScorecardAudit(n_boot=50).fit(y1, s1, reference_score=s0)
    if r.psi >= 0.1:
        assert r.psi_pvalue > 0.05
        assert any(f.kind == "psi_not_significant" for f in r.findings)
    assert not any(f.kind == "population_shift" for f in r.findings)


def test_gini_decay_flagged():
    y0, s0 = _logit_data(6000, beta=2.0, seed=12)
    y1, s1 = _logit_data(6000, beta=0.8, seed=13)
    r = ScorecardAudit(n_boot=100).fit(y1, s1, reference_score=s0, reference_y=y0)
    assert r.reference_gini > r.gini
    assert r.gini_drop_ci[0] > 0
    assert r.relative_gini_drop > 0.25
    f = [f for f in r.findings if f.kind == "gini_decay"]
    assert f and f[0].severity == "error"


def test_periods():
    ys, ss, ps = [], [], []
    for i, shift in enumerate([0, 0, 0, 0.8]):
        y, s = _logit_data(2000, shift=shift, seed=20 + i)
        ys.append(y)
        ss.append(s)
        ps += [f"2026-0{i + 1}"] * 2000
    ys.append(np.array([0, 1]))
    ss.append(np.array([0.0, 1.0]))
    ps += ["2026-05"] * 2
    r = ScorecardAudit(n_boot=40).fit(np.concatenate(ys), np.concatenate(ss), periods=ps)
    bp = r.by_period
    assert list(bp["period"]) == ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05"]
    assert bp.loc[0, "psi"] == pytest.approx(0)
    assert not bp.loc[4, "tested"] and np.isnan(bp.loc[4, "gini"])
    f = [f for f in r.findings if f.kind == "period_shift"]
    assert f and f[0].details["periods"] == ["2026-04"]


def test_period_gini_gap():
    y1, s1 = _logit_data(4000, beta=2.5, seed=30)
    y2, s2 = _logit_data(4000, beta=0.5, seed=31)
    per = pd.Series(["a"] * 4000 + ["b"] * 4000)
    r = ScorecardAudit(n_boot=60).fit(np.r_[y1, y2], np.r_[s1, s2], periods=per)
    assert any(f.kind == "period_gini_gap" for f in r.findings)


def test_coarse_score_info():
    rng = np.random.default_rng(14)
    s = rng.integers(0, 4, 3000).astype(float)
    y = (rng.random(3000) < 0.05 + 0.1 * s).astype(int)
    r = ScorecardAudit(n_boot=40).fit(y, s)
    assert len(r.gains) == 4
    assert any(f.kind == "coarse_score" for f in r.findings)


def test_summary_and_json():
    y0, s0 = _logit_data(2000, seed=15)
    y1, s1 = _logit_data(2000, seed=16)
    r = ScorecardAudit(n_boot=30).fit(
        y1, s1, reference_score=s0, reference_y=y0, periods=np.repeat([1, 2], 1000)
    )
    txt = r.summary()
    assert "Gini" in txt and "PSI" in txt and "Verdict" in txt
    d = json.loads(r.to_json())
    assert d["n"] == 2000 and len(d["gains"]) == 10 and len(d["by_period"]) == 2


@pytest.mark.parametrize(
    "kwargs, args, exc",
    [
        ({}, ([0, 1, 2], [0.1, 0.2, 0.3]), "binary"),
        ({}, ([0, 0, 0], [0.1, 0.2, 0.3]), "both"),
        ({}, ([0, 1], [0.1, np.nan]), "NaN"),
        ({}, ([0, 1], [0.1]), "lengths"),
        ({"n_bands": 1}, None, "n_bands"),
        ({"n_boot": 5}, None, "n_boot"),
    ],
)
def test_validation(kwargs, args, exc):
    with pytest.raises(ValueError, match=exc):
        a = ScorecardAudit(**kwargs)
        a.fit(*args)


def test_reference_y_without_reference_score():
    y, s = _logit_data(500)
    with pytest.raises(ValueError, match="reference_score"):
        ScorecardAudit(n_boot=20).fit(y, s, reference_y=y)
