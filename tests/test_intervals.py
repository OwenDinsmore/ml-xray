"""Tests for ml_xray.intervals (prediction-interval diagnostics + conformal repair)."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from ml_xray.intervals import (
    ConformalAdjuster,
    IntervalAnalysis,
    conformal_margin,
    interval_score,
)

Z90 = norm.ppf(0.95)


def _hetero(n=4000, seed=0, scale_err=1.0, shift=0.0):
    """y = x + N(0, sigma(x)); sigma grows with x. Bands use sigma*scale_err."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 4, n)
    sigma = 0.5 + x
    y = x + rng.normal(0, sigma)
    centre = x + shift
    lo = centre - Z90 * sigma * scale_err
    hi = centre + Z90 * sigma * scale_err
    return x, y, lo, hi, centre


def test_calibrated_adaptive_intervals_raise_no_findings():
    x, y, lo, hi, c = _hetero()
    r = IntervalAnalysis(0.9).fit(y, lo, hi, y_pred=c, features=pd.DataFrame({"x": x})).report()
    assert abs(r.coverage - 0.9) < 0.02
    assert r.coverage_ci[0] < 0.9 < r.coverage_ci[1]
    assert r.calibrated, r.findings
    assert bool(r) is True
    assert r.adaptivity > 0.2  # width tracks error
    assert r.under_covering() == []
    assert abs(r.conformal_margin) < 0.2


def test_constant_width_band_undercovers_where_noise_is_large():
    x, y, _, _, c = _hetero(seed=1)
    half = np.quantile(np.abs(y - c), 0.9)  # globally calibrated, not adaptive
    r = (
        IntervalAnalysis(0.9)
        .fit(y, c - half, c + half, y_pred=c, features=pd.DataFrame({"x": x}))
        .report()
    )
    assert abs(r.coverage - 0.9) < 0.02  # marginal coverage is fine...
    bad = r.under_covering()
    assert bad, "conditional failure should be found"
    assert {s.group for s in bad} >= {"x"}
    worst = bad[0]
    assert worst.coverage < 0.8
    # ...and the worst x bin is the noisy top one.
    assert worst.level.endswith("inf)") or worst.level.endswith("inf]")
    assert math.isnan(r.adaptivity)  # constant width
    assert any("slice(s) under-cover" in f for f in r.findings)


def test_too_narrow_bands_flagged_and_repaired_out_of_fold():
    x, y, lo, hi, c = _hetero(seed=2, scale_err=0.6)
    r = IntervalAnalysis(0.9).fit(y, lo, hi, y_pred=c).report()
    assert r.coverage < 0.8
    assert r.coverage_p_value < 1e-6
    assert any("under-cover" in f for f in r.findings)
    assert r.conformal_margin > 0
    assert abs(r.adjusted_coverage_oof - 0.9) < 0.02
    assert r.adjusted_mean_width > r.mean_width


def test_too_wide_bands_flagged_as_over_coverage_and_narrowed():
    x, y, lo, hi, c = _hetero(seed=3, scale_err=2.0)
    r = IntervalAnalysis(0.9).fit(y, lo, hi).report()
    assert r.coverage > 0.97
    assert any("over-cover" in f for f in r.findings)
    assert r.conformal_margin < 0
    assert r.adjusted_mean_width < r.mean_width
    assert r.adjusted_coverage_oof >= 0.88


def test_shifted_band_reports_lopsided_misses():
    x, y, lo, hi, c = _hetero(seed=4, shift=-0.6)
    r = IntervalAnalysis(0.9).fit(y, lo, hi).report()
    assert r.n_above > 3 * r.n_below
    assert r.miss_balance_p_value < 1e-6
    assert any("lopsided" in f and "above upper" in f for f in r.findings)


def test_coverage_counts_and_boundaries_inclusive():
    y = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    lo = np.array([0.0, 0.0, 2.5, 3.5, 0.0])
    hi = np.array([1.0, 1.0, 3.0, 4.0, 3.9])
    r = IntervalAnalysis(0.8, min_support=1, n_folds=2).fit(y, lo, hi).report()
    # 0 in [0,1], 1 in [0,1]; 2 < 2.5 (below); 3 < 3.5 (below); 4 > 3.9 (above)
    assert r.coverage == pytest.approx(2 / 5)
    assert (r.n_below, r.n_above) == (2, 1)
    assert r.mean_width == pytest.approx(np.mean(hi - lo))


def test_interval_score_matches_definition():
    y = np.array([0.0, 5.0, -2.0])
    lo = np.array([-1.0, 0.0, 0.0])
    hi = np.array([1.0, 2.0, 1.0])
    s = interval_score(y, lo, hi, alpha=0.1)
    assert s == pytest.approx([2.0, 2.0 + 20 * 3.0, 1.0 + 20 * 2.0])
    with pytest.raises(ValueError):
        interval_score(y, lo, hi, alpha=1.5)


def test_conformal_margin_finite_sample_quantile():
    # Scores max(lo - y, y - hi) for zero-width bands at 0 are |y|.
    y = np.arange(1, 20, dtype=float)  # n = 19
    zeros = np.zeros_like(y)
    # k = ceil(20 * 0.9) = 18 -> 18th smallest |y| = 18
    assert conformal_margin(y, zeros, zeros, 0.9) == 18.0
    # too few rows for 99%: ceil(20 * .99) = 20 > 19
    assert conformal_margin(y, zeros, zeros, 0.99) == math.inf


def test_conformal_adjuster_gives_nominal_coverage_on_fresh_data():
    _, y1, lo1, hi1, _ = _hetero(n=3000, seed=10, scale_err=0.5)
    _, y2, lo2, hi2, _ = _hetero(n=20000, seed=11, scale_err=0.5)
    adj = ConformalAdjuster(0.9).fit(y1, lo1, hi1)
    assert adj.margin_ > 0 and adj.n_calibration_ == 3000
    a_lo, a_hi = adj.transform(lo2, hi2)
    cov = np.mean((y2 >= a_lo) & (y2 <= a_hi))
    assert 0.89 <= cov <= 0.92


def test_conformal_adjuster_negative_margin_never_inverts_band():
    adj = ConformalAdjuster(0.9)
    adj.margin_ = -5.0
    lo, hi = adj.transform(np.array([0.0, -1.0]), np.array([2.0, 20.0]))
    assert np.all(lo <= hi)
    assert lo[0] == hi[0] == 1.0  # clamped at the midpoint
    assert (lo[1], hi[1]) == (4.0, 15.0)
    with pytest.raises(RuntimeError):
        ConformalAdjuster().transform([0.0], [1.0])


def test_crossed_quantiles_sorted_or_raised():
    rng = np.random.default_rng(5)
    y = rng.normal(size=200)
    lo = np.full(200, -1.645)
    hi = np.full(200, 1.645)
    lo[:7], hi[:7] = hi[:7].copy(), lo[:7].copy()
    r = IntervalAnalysis(0.9).fit(y, lo, hi).report()
    assert r.n_crossed == 7
    assert any("quantile crossing" in f for f in r.findings)
    with pytest.raises(ValueError, match="quantile crossing"):
        IntervalAnalysis(0.9, on_crossing="raise").fit(y, lo, hi)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"coverage": 1.0}, "coverage"),
        ({"coverage": 0.0}, "coverage"),
        ({"n_bins": 1}, "n_bins"),
        ({"n_folds": 1}, "n_folds"),
        ({"on_crossing": "drop"}, "on_crossing"),
    ],
)
def test_bad_parameters(kwargs, match):
    with pytest.raises(ValueError, match=match):
        IntervalAnalysis(**kwargs)


def test_bad_inputs():
    a = IntervalAnalysis()
    with pytest.raises(ValueError, match="same length"):
        a.fit([1, 2], [0, 0, 0], [3, 3])
    with pytest.raises(ValueError, match="non-finite"):
        a.fit([1, np.nan], [0, 0], [3, 3])
    with pytest.raises(ValueError, match="no rows"):
        a.fit([], [], [])
    with pytest.raises(ValueError, match="y_pred"):
        a.fit([1, 2], [0, 0], [3, 3], y_pred=[1])
    with pytest.raises(ValueError, match="features"):
        a.fit([1, 2], [0, 0], [3, 3], features=pd.DataFrame({"x": [1]}))
    with pytest.raises(RuntimeError):
        IntervalAnalysis().report()


def test_categorical_feature_slices_and_small_slices_skipped():
    rng = np.random.default_rng(6)
    n = 3000
    region = rng.choice(["north", "south", "tiny"], size=n, p=[0.5, 0.49, 0.01])
    sigma = np.where(region == "south", 2.0, 1.0)
    y = rng.normal(0, sigma)
    half = Z90 * 1.0  # band sized for the north
    feats = pd.DataFrame({"region": region})
    r = (
        IntervalAnalysis(0.9, min_support=50)
        .fit(y, -half * np.ones(n), half * np.ones(n), features=feats)
        .report()
    )
    levels = {s.level for s in r.slices if s.group == "region"}
    # 'tiny' (~30 rows) is pooled into __other__ and then skipped for support
    assert "north" in levels and "south" in levels and "tiny" not in levels
    bad = r.under_covering()
    assert bad[0].group == "region" and bad[0].level == "south"
    north = next(s for s in r.slices if s.level == "north")
    assert not north.significant


def test_exports_frame_dict_json_html_summary(tmp_path):
    x, y, lo, hi, c = _hetero(n=1000, seed=7, scale_err=0.7)
    r = IntervalAnalysis(0.9).fit(y, lo, hi, y_pred=c, features=pd.DataFrame({"x": x})).report()
    frame = r.to_frame()
    assert list(frame.columns)[:4] == ["group", "level", "n", "coverage"]
    assert len(frame) == len(r.slices) > 0
    d = r.to_dict()
    json.dumps(d)  # JSON-safe (no NaN/inf objects that break strict parsers)
    path = tmp_path / "iv.json"
    r.to_json(str(path))
    assert json.loads(path.read_text())["n"] == 1000
    html = r.to_html(str(tmp_path / "iv.html"))
    assert "Prediction intervals" in html and "<table>" in html
    text = r.summary()
    assert "nominal coverage 90%" in text and "under-cover" in text


def test_infinite_margin_is_json_safe():
    y = np.arange(10, dtype=float)
    r = IntervalAnalysis(0.95, min_support=1).fit(y, y - 1, y + 1).report()
    assert r.conformal_margin == math.inf
    assert r.to_dict()["conformal_margin"] is None
    assert math.isnan(r.adjusted_coverage_oof)
    json.dumps(r.to_dict(), allow_nan=False)
