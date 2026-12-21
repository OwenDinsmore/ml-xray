"""Tests for ml_xray.residuals."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ml_xray.residuals import (
    ResidualAnalysis,
    bh_qvalues,
    breusch_pagan,
    durbin_watson,
    ljung_box,
    mincer_zarnowitz,
)


def _checks(report) -> set[str]:
    return {f.check for f in report.findings}


def _clean(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.choice(list("xyz"), n),
            "c": rng.uniform(0, 10, n),
        }
    )
    pred = 2 * X["a"].to_numpy() + 0.1 * X["c"].to_numpy()
    y = pred + rng.normal(size=n)
    return X, y, pred


# --------------------------------------------------------------------------
# Helpers vs reference computations
# --------------------------------------------------------------------------


def test_bh_qvalues_matches_reference():
    p = np.array([0.01, 0.04, 0.03, 0.005, np.nan])
    q = bh_qvalues(p)
    # Manual BH: sorted p = .005,.01,.03,.04 ; m=4
    # raw = .02, .02, .04, .04 -> monotone -> same
    assert np.isnan(q[4])
    np.testing.assert_allclose(q[:4], [0.02, 0.04, 0.04, 0.02])
    assert bh_qvalues([]).size == 0


def test_bh_qvalues_monotone_and_capped():
    p = np.array([0.9, 0.8, 0.95, 0.001])
    q = bh_qvalues(p)
    assert np.all(q <= 1)
    assert np.all(q >= p)


def test_durbin_watson_formula():
    r = np.array([1.0, -1.0, 1.0, -1.0])
    # diffs all magnitude 2 -> 3*4 / 4 = 3
    assert durbin_watson(r) == pytest.approx(3.0)
    assert np.isnan(durbin_watson(np.zeros(5)))


def test_ljung_box_matches_manual():
    rng = np.random.default_rng(1)
    r = rng.normal(size=200)
    q, p, h = ljung_box(r, lags=5)
    c = r - r.mean()
    rho = [np.sum(c[k:] * c[:-k]) / np.sum(c**2) for k in range(1, 6)]
    expected = 200 * 202 * sum(rk**2 / (200 - k) for k, rk in enumerate(rho, start=1))
    assert h == 5
    assert q == pytest.approx(expected)
    assert p == pytest.approx(stats.chi2.sf(expected, 5))


def test_ljung_box_caps_lags_and_handles_tiny():
    q, p, h = ljung_box(np.arange(12.0), lags=10)
    assert h == 3
    q, p, h = ljung_box(np.arange(3.0), lags=10)
    assert h == 0 and np.isnan(q)


def test_breusch_pagan_matches_manual_lm():
    rng = np.random.default_rng(2)
    z = rng.uniform(1, 3, 500)
    r = rng.normal(size=500) * z
    lm, p, k = breusch_pagan(r, z)
    u = r**2
    design = np.column_stack([np.ones(500), z])
    coef, *_ = np.linalg.lstsq(design, u, rcond=None)
    r2 = 1 - np.sum((u - design @ coef) ** 2) / np.sum((u - u.mean()) ** 2)
    assert k == 1
    assert lm == pytest.approx(500 * r2)
    assert p < 1e-6


def test_breusch_pagan_drops_constant_regressor():
    rng = np.random.default_rng(3)
    lm, p, k = breusch_pagan(rng.normal(size=100), np.ones(100))
    assert k == 0 and np.isnan(p)


def test_mincer_zarnowitz_recovers_slope():
    rng = np.random.default_rng(4)
    p = rng.normal(size=1000)
    y = 0.5 + 0.7 * p + 0.1 * rng.normal(size=1000)
    mz = mincer_zarnowitz(y, p)
    assert mz["slope"] == pytest.approx(0.7, abs=0.02)
    assert mz["intercept"] == pytest.approx(0.5, abs=0.02)
    assert mz["p_value"] < 1e-10
    # Same slope as scipy's linregress, and same SE.
    lr = stats.linregress(p, y)
    assert mz["slope"] == pytest.approx(lr.slope)
    assert mz["slope_se"] == pytest.approx(lr.stderr)


def test_mincer_zarnowitz_perfect_and_constant():
    p = np.arange(10.0)
    assert mincer_zarnowitz(p, p)["p_value"] == 1.0
    assert mincer_zarnowitz(2 * p, p)["p_value"] < 1e-10
    assert np.isnan(mincer_zarnowitz(p, np.ones(10))["slope"])


# --------------------------------------------------------------------------
# Analysis behaviour
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_well_specified_model_has_no_warnings(seed):
    X, y, pred = _clean(seed=seed)
    rep = ResidualAnalysis(y, pred, X, order=np.arange(len(y))).run()
    assert rep.ok, rep.summary()
    assert rep.autocorrelation is not None


def test_bias_detected_and_direction():
    X, y, pred = _clean()
    rep = ResidualAnalysis(y, pred - 0.5, X).run()
    assert "bias" in _checks(rep)
    f = next(f for f in rep.findings if f.check == "bias")
    assert "under-predicts" in f.message
    assert rep.bias["ci_low"] < 0.5 < rep.bias["ci_high"]
    # A uniform shift is not curvature.
    assert "nonlinearity" not in _checks(rep)


def test_tiny_bias_on_huge_sample_not_flagged():
    rng = np.random.default_rng(5)
    n = 200_000
    pred = rng.normal(size=n)
    y = pred + rng.normal(size=n) + 0.02  # significant, but 0.02 SD
    rep = ResidualAnalysis(y, pred).run()
    assert rep.bias["p_value"] < 0.05
    assert "bias" not in _checks(rep)


def test_overspread_predictions_flag_scale_with_oof_gain():
    X, y, pred = _clean()
    rep = ResidualAnalysis(y, 1.5 * pred, X).run()
    assert "scale" in _checks(rep)
    assert rep.scale["slope"] < 1
    assert rep.scale["oof_mse_gain"] > 0.05
    assert "shrink" in next(f for f in rep.findings if f.check == "scale").message
    assert "nonlinearity" not in _checks(rep)


def test_compressed_predictions_flag_scale():
    X, y, pred = _clean()
    rep = ResidualAnalysis(y, 0.5 * pred, X).run()
    f = next(f for f in rep.findings if f.check == "scale")
    assert "compressed" in f.message


def test_curvature_detected_beyond_linear():
    rng = np.random.default_rng(6)
    n = 3000
    pred = rng.uniform(0, 3, n)
    y = pred**2 / 1.5 + 0.2 * rng.normal(size=n)
    rep = ResidualAnalysis(y, pred).run()
    assert "nonlinearity" in _checks(rep)
    assert {"curvature_residual", "curvature_q_value"} <= set(rep.by_prediction.columns)
    assert rep.by_prediction["n"].sum() == n


def test_heteroscedasticity_direction():
    rng = np.random.default_rng(7)
    n = 3000
    pred = rng.uniform(1, 10, n)
    y = pred + rng.normal(size=n) * pred * 0.3
    rep = ResidualAnalysis(y, pred).run()
    f = next(f for f in rep.findings if f.check == "heteroscedasticity")
    assert "grows" in f.message
    assert rep.heteroscedasticity["spread_ratio"] > 2


def test_heavy_tails_flagged():
    rng = np.random.default_rng(8)
    n = 2000
    pred = rng.normal(size=n)
    noise = rng.normal(scale=0.5, size=n)
    noise[:15] = 25.0  # a handful of rows dominate the squared error
    rep = ResidualAnalysis(pred + noise, pred).run()
    assert "heavy_tails" in _checks(rep)
    assert rep.distribution["top1pct_sse_share"] > 0.5
    assert rep.distribution["n_beyond_3sigma"] >= 15


def test_skew_info_for_lognormal_errors():
    rng = np.random.default_rng(9)
    n = 3000
    pred = rng.normal(size=n)
    e = rng.exponential(size=n) - 1
    rep = ResidualAnalysis(pred + e, pred).run()
    assert "skew" in _checks(rep) or "heavy_tails" in _checks(rep)
    assert rep.distribution["skew"] > 1


def test_autocorrelation_only_with_order():
    rng = np.random.default_rng(10)
    n = 1000
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.7 * e[t - 1] + rng.normal()
    pred = rng.normal(size=n)
    shuffle = rng.permutation(n)
    # Rows arrive shuffled; `order` restores time order.
    y, p, t = (pred + e)[shuffle], pred[shuffle], np.arange(n)[shuffle]
    rep = ResidualAnalysis(y, p, order=t).run()
    assert "autocorrelation" in _checks(rep)
    assert rep.autocorrelation["lag1"] == pytest.approx(0.7, abs=0.08)
    assert rep.autocorrelation["durbin_watson"] < 1
    assert ResidualAnalysis(y, p).run().autocorrelation is None


def test_order_accepts_timestamps():
    X, y, pred = _clean(n=300)
    ts = pd.date_range("2024-01-01", periods=300, freq="D")
    rep = ResidualAnalysis(y, pred, order=ts).run()
    assert rep.autocorrelation is not None


def test_numeric_feature_u_shape_detected():
    rng = np.random.default_rng(11)
    n = 2000
    x = rng.uniform(-2, 2, n)
    y = x**2 + 0.3 * rng.normal(size=n)
    pred = np.full(n, (x**2).mean())
    rep = ResidualAnalysis(y, pred, pd.DataFrame({"x": x, "z": rng.normal(size=n)})).run()
    fx = next(f for f in rep.features if f.feature == "x")
    fz = next(f for f in rep.features if f.feature == "z")
    # Monotone correlation misses it; the bin test does not.
    assert abs(fx.spearman) < 0.1
    assert fx.flagged_bias and fx.worst_mean < 0
    assert not fz.flagged_bias
    assert "feature_bias" in _checks(rep)


def test_categorical_feature_and_rare_pooling():
    rng = np.random.default_rng(12)
    n = 2000
    cat = rng.choice(["a", "b", "c"], n, p=[0.5, 0.45, 0.05])
    cat[:5] = "rare"
    pred = rng.normal(size=n)
    y = pred + rng.normal(size=n) + np.where(cat == "c", 1.0, 0.0)
    rep = ResidualAnalysis(y, pred, pd.DataFrame({"cat": cat}), min_support=20).run()
    f = rep.features[0]
    assert f.kind == "categorical"
    assert f.worst_group == "c"
    assert f.flagged_bias
    rep2 = ResidualAnalysis(y, pred, pd.DataFrame({"cat": cat}), min_support=20).run()
    assert rep2.features[0].worst_group != "rare"


def test_low_cardinality_numeric_treated_as_categorical():
    X, y, pred = _clean(n=500)
    X["flag"] = (np.arange(500) % 2).astype(int)
    rep = ResidualAnalysis(y, pred, X).run()
    assert next(f for f in rep.features if f.feature == "flag").kind == "categorical"


def test_feature_spread_flag():
    rng = np.random.default_rng(13)
    n = 3000
    seg = rng.choice(["calm", "wild"], n)
    pred = rng.normal(size=n)
    y = pred + rng.normal(size=n) * np.where(seg == "wild", 3.0, 1.0)
    rep = ResidualAnalysis(y, pred, pd.DataFrame({"seg": seg})).run()
    assert rep.features[0].flagged_spread
    assert rep.features[0].spread_ratio > 2
    assert not rep.features[0].flagged_bias


def test_missing_values_in_features_get_own_bin():
    X, y, pred = _clean(n=600)
    X.loc[:49, "a"] = np.nan
    X.loc[:49, "b"] = None
    rep = ResidualAnalysis(y, pred, X).run()
    assert all(np.isfinite(f.p_value) for f in rep.features if f.feature in ("a", "b"))


def test_constant_predictions_do_not_crash():
    rng = np.random.default_rng(14)
    y = rng.normal(size=200)
    rep = ResidualAnalysis(y, np.zeros(200)).run()
    assert np.isnan(rep.scale["slope"])
    assert len(rep.by_prediction) == 1
    json.loads(rep.to_json())


def test_perfect_predictions():
    y = np.linspace(0, 1, 50)
    rep = ResidualAnalysis(y, y, pd.DataFrame({"g": ["a", "b"] * 25})).run()
    assert rep.rmse == 0
    assert rep.ok


# --------------------------------------------------------------------------
# Output and validation
# --------------------------------------------------------------------------


def test_outputs_serialise():
    X, y, pred = _clean(n=500)
    rep = ResidualAnalysis(y, 1.5 * pred, X, order=np.arange(500)).run()
    d = json.loads(rep.to_json())
    assert d["n"] == 500 and d["ok"] is False
    assert {"bias", "scale", "features", "findings", "by_prediction"} <= set(d)
    ff = rep.feature_frame()
    assert list(ff["feature"])[0] in {"a", "c", "b"}
    assert len(rep.findings_frame()) == len(rep.findings)
    assert "Residual diagnostics" in rep.summary()


def test_html_escapes_feature_names():
    rng = np.random.default_rng(15)
    n = 1000
    g = rng.choice(["<b>x</b>", "y"], n)
    pred = rng.normal(size=n)
    y = pred + rng.normal(size=n) + np.where(g == "y", 1.0, 0.0)
    rep = ResidualAnalysis(y, pred, pd.DataFrame({"<script>": g})).run()
    out = rep.to_html()
    assert "<script>" not in out
    assert "&lt;script&gt;" in out
    assert out.startswith("<section")


def test_feature_frame_empty_without_X():
    X, y, pred = _clean(n=100)
    rep = ResidualAnalysis(y, pred).run()
    assert rep.feature_frame().empty
    assert "Feature dependence" not in rep.to_html()


@pytest.mark.parametrize(
    "kwargs, msg",
    [
        ({"y_true": [1.0] * 5, "y_pred": [1.0] * 5}, "at least 10"),
        ({"y_true": [1.0] * 10, "y_pred": [1.0] * 11}, "same length"),
        ({"y_true": [np.nan] + [1.0] * 10, "y_pred": [1.0] * 11}, "non-finite"),
        ({"y_true": [1.0] * 10, "y_pred": [1.0] * 10, "alpha": 0}, "alpha"),
        ({"y_true": [1.0] * 10, "y_pred": [1.0] * 10, "n_bins": 1}, "n_bins"),
        ({"y_true": [1.0] * 10, "y_pred": [1.0] * 10, "order": [1, 2]}, "order"),
        ({"y_true": [1.0] * 10, "y_pred": [1.0] * 10, "X": pd.DataFrame({"a": [1]})}, "rows"),
    ],
)
def test_input_validation(kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        ResidualAnalysis(**kwargs)


def test_duplicate_columns_rejected():
    X = pd.DataFrame(np.zeros((10, 2)), columns=["a", "a"])
    with pytest.raises(ValueError, match="duplicate"):
        ResidualAnalysis(np.arange(10.0), np.arange(10.0), X)


def test_index_misaligned_dataframe_is_positional():
    X, y, pred = _clean(n=400)
    X.index = np.arange(1000, 1400)
    rep = ResidualAnalysis(y, pred, X).run()
    assert len(rep.features) == 3


def test_datetime_feature_binned_as_numeric():
    X, y, pred = _clean(n=500)
    X["when"] = pd.date_range("2024-01-01", periods=500, freq="h")
    X.loc[3, "when"] = pd.NaT
    rep = ResidualAnalysis(y, pred + np.linspace(-1, 1, 500), X).run()
    f = next(f for f in rep.features if f.feature == "when")
    assert f.kind == "numeric"
    assert f.flagged_bias
