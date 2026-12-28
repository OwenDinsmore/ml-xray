"""Tests for ml_xray.propensity (overlap / balance audit of given propensity scores)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml_xray.propensity import (
    PropensityAudit,
    crump_alpha,
    effective_sample_size,
    ipw_weights,
    standardized_mean_difference,
)


def _confounded(n: int = 3000, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "age": rng.normal(size=n),
            "income": rng.normal(size=n),
            "region": rng.choice(["north", "south", "west"], n),
        }
    )
    lin = 0.8 * X["age"] - 0.6 * X["income"] + 0.5 * (X["region"] == "north")
    e = 1 / (1 + np.exp(-lin.to_numpy()))
    t = (rng.random(n) < e).astype(int)
    return X, t, e


def _fast(**kw):
    kw.setdefault("n_bootstrap", 200)
    kw.setdefault("n_null", 300)
    return PropensityAudit(**kw)


# --------------------------------------------------------------- primitives


def test_ipw_weights_by_estimand():
    t = np.array([1, 1, 0, 0])
    e = np.array([0.5, 0.25, 0.5, 0.75])
    np.testing.assert_allclose(ipw_weights(t, e, "ATE"), [2, 4, 2, 4])
    np.testing.assert_allclose(ipw_weights(t, e, "ATT"), [1, 1, 1, 3])
    np.testing.assert_allclose(ipw_weights(t, e, "ATC"), [1, 3, 1, 1])
    np.testing.assert_allclose(ipw_weights(t, e, "ato"), [0.5, 0.75, 0.5, 0.75])
    with pytest.raises(ValueError):
        ipw_weights(t, e, "LATE")


def test_effective_sample_size():
    assert effective_sample_size(np.ones(10)) == pytest.approx(10)
    assert effective_sample_size([1, 0, 0, 0]) == pytest.approx(1)
    assert effective_sample_size([3, 1]) == pytest.approx(16 / 10)


def test_smd_hand_computed_and_weighted():
    x = np.array([1.0, 2.0, 3.0, 0.0, 1.0, 2.0])
    t = np.array([1, 1, 1, 0, 0, 0])
    # equal population variances 2/3 -> pooled sd sqrt(2/3); mean diff 1
    assert standardized_mean_difference(x, t) == pytest.approx(1 / np.sqrt(2 / 3))
    # weighting the treated toward x=1 removes the difference in means
    w = np.array([1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    assert standardized_mean_difference(x, t, w) == pytest.approx(0.0)
    two = standardized_mean_difference(np.c_[x, -x], t)
    np.testing.assert_allclose(two, [1 / np.sqrt(2 / 3), -1 / np.sqrt(2 / 3)])


def test_crump_alpha_no_trim_for_moderate_scores():
    e = np.random.default_rng(0).uniform(0.3, 0.7, 500)
    assert crump_alpha(e) == 0.0


def test_crump_alpha_trims_extremes_and_satisfies_condition():
    rng = np.random.default_rng(1)
    e = np.clip(rng.beta(0.6, 0.6, 5000), 1e-4, 1 - 1e-4)
    a = crump_alpha(e)
    assert 0.02 < a < 0.2
    g = 1 / (e * (1 - e))
    gamma = 1 / (a * (1 - a))
    # defining fixed point: gamma = 2 E[g | g <= gamma]
    assert gamma == pytest.approx(2 * g[g <= gamma].mean(), rel=0.02)


# --------------------------------------------------------------------- audit


def test_true_propensity_balances_covariates():
    X, t, e = _confounded()
    rep = _fast().fit(X, t, e)
    assert set(rep.balance.index) == {
        "age",
        "income",
        "region=north",
        "region=south",
        "region=west",
    }
    assert rep.balance["smd_raw"].abs().max() > 0.3
    assert rep.max_abs_smd < 0.1
    assert rep.imbalanced() == []
    assert not rep.balance["worsened"].any()
    assert (rep.balance["smd_lo"] <= rep.balance["smd_weighted"]).all()
    assert (rep.balance["smd_weighted"] <= rep.balance["smd_hi"]).all()
    assert rep.ok and bool(rep)
    kinds = {f.kind for f in rep.findings}
    assert "weights_dont_normalize" not in kinds
    assert "imbalanced" not in kinds and "weighting_worsened" not in kinds


def test_omitted_confounder_flagged():
    X, t, _ = _confounded(seed=2)
    e_bad = 1 / (1 + np.exp(-0.8 * X["age"].to_numpy()))  # ignores income and region
    rep = _fast().fit(X, t, e_bad)
    assert "income" in rep.imbalanced()
    assert not rep.ok
    assert any(
        f.kind in {"imbalanced", "weighting_worsened"} and f.covariate == "income"
        for f in rep.findings
    )
    # weighting still moves age most of the way (only income/region were omitted)
    assert abs(rep.balance.loc["age", "smd_weighted"]) < abs(rep.balance.loc["age", "smd_raw"])


def test_overcorrected_scores_worsen_balance():
    X, t, e = _confounded(seed=3)
    lin = np.log(e / (1 - e))
    e_over = 1 / (1 + np.exp(-3 * lin))  # far too confident -> overshoots
    rep = _fast().fit(X, t, e_over)
    assert rep.balance["worsened"].any()
    assert any(f.kind == "weighting_worsened" for f in rep.findings)


def test_squeezed_scores_miscalibrated():
    X, t, e = _confounded(seed=4)
    e_sq = 0.5 + 0.4 * (e - 0.5)
    rep = _fast().fit(X, t, e_sq)
    assert rep.calibration_stats["ece_p"] < 0.01
    assert any(f.kind == "miscalibrated" for f in rep.findings)
    assert rep.calibration["n"].sum() == len(t)


def test_calibration_null_rarely_rejects_true_scores():
    rejections = 0
    for s in range(20):
        X, t, e = _confounded(n=800, seed=100 + s)
        rep = PropensityAudit(n_bootstrap=2, n_null=200, random_state=s).fit(X, t, e)
        rejections += rep.calibration_stats["ece_p"] < 0.05
    assert rejections <= 4


def test_horvitz_thompson_check_catches_shifted_scores():
    X, t, e = _confounded(seed=5)
    rep = _fast().fit(X, t, np.clip(e * 0.7, 1e-3, None))
    assert rep.calibration_stats["ht_treated_mean"] > 1.2
    assert any(f.kind == "weights_dont_normalize" for f in rep.findings)


def test_positivity_and_extreme_weights():
    rng = np.random.default_rng(6)
    n = 3000
    x = rng.normal(size=n)
    e = 1 / (1 + np.exp(-4 * x))
    t = (rng.random(n) < e).astype(int)
    rep = _fast().fit(pd.DataFrame({"x": x}), t, e)
    ov = rep.overlap
    assert ov["crump_alpha"] > 0.03
    assert ov["crump_trim_treated"] > 0 and ov["crump_trim_control"] > 0
    assert ov["overlap_coefficient"] < 0.5
    kinds = {f.kind for f in rep.findings}
    assert "crump_trim" in kinds
    assert kinds & {"positivity", "extreme_weights", "low_ess"}
    assert rep.weights["ess_treated_frac"] < 0.6


def test_att_weights_leave_treated_ess_whole():
    X, t, e = _confounded(seed=7)
    rep = _fast(estimand="ATT").fit(X, t, e)
    assert rep.weights["ess_treated"] == pytest.approx((t == 1).sum())
    assert rep.max_abs_smd < 0.12
    ato = _fast(estimand="ATO").fit(X, t, e)
    # overlap weights balance means exactly for logistic-fitted scores; for true
    # scores they are still near balanced
    assert ato.max_abs_smd < 0.1


def test_variance_ratio_flag():
    rng = np.random.default_rng(8)
    n = 4000
    t = rng.integers(0, 2, n)
    x = np.where(t == 1, rng.normal(0, 2.0, n), rng.normal(0, 1.0, n))
    e = np.full(n, t.mean())
    rep = _fast().fit(np.c_[x], t, e)
    assert rep.balance.loc["x0", "vr_weighted"] > 3
    assert any(f.kind == "variance_ratio" for f in rep.findings)
    # binary covariates get no variance ratio
    rep2 = _fast().fit(pd.DataFrame({"flag": rng.integers(0, 2, n).astype(bool)}), t, e)
    assert np.isnan(rep2.balance.loc["flag", "vr_weighted"])


def test_input_validation():
    X, t, e = _confounded(n=200)
    with pytest.raises(ValueError, match="strictly"):
        _fast().fit(X, t, np.where(e > 0.9, 1.0, e))
    with pytest.raises(ValueError, match="same length"):
        _fast().fit(X, t[:-1], e[:-1])
    with pytest.raises(ValueError, match="binary"):
        _fast().fit(X, t * 2 + 1, e)
    with pytest.raises(ValueError, match="binary"):
        _fast().fit(X, np.ones_like(t), e)
    with pytest.raises(ValueError, match="estimand"):
        PropensityAudit(estimand="LATE")
    with pytest.raises(ValueError, match="missing"):
        Xm = X.copy()
        Xm.loc[0, "age"] = np.nan
        _fast().fit(Xm, t, e)
    rep = _fast().fit(X, t.astype(bool), e, columns=["age"])
    assert list(rep.balance.index) == ["age"]


def test_exports_and_plot():
    X, t, e = _confounded(n=600)
    rep = _fast().fit(X.to_numpy()[:, :2].astype(float), t, e)
    d = json.loads(rep.to_json())
    assert d["estimand"] == "ATE" and len(d["balance"]) == 2
    assert {"overlap", "weights", "calibration_stats", "findings"} <= set(d)
    md = rep.to_markdown()
    assert "| covariate |" in md and "x0" in md
    assert "Propensity audit" in rep.summary()
    plt = pytest.importorskip("matplotlib.pyplot")
    import matplotlib

    matplotlib.use("Agg")
    assert rep.plot() is not None
    assert rep.plot(kind="overlap") is not None
    with pytest.raises(ValueError):
        rep.plot(kind="pie")
    plt.close("all")


def test_deterministic_with_seed():
    X, t, e = _confounded(n=500)
    a = _fast(random_state=3).fit(X, t, e)
    b = _fast(random_state=3).fit(X, t, e)
    pd.testing.assert_frame_equal(a.balance, b.balance)
    assert a.calibration_stats == b.calibration_stats
