import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score

from ml_xray.sites import (
    SiteEval,
    delong_auc,
    meta_regression,
    random_effects,
    site_metric,
)

# BCG vaccine trials (Colditz et al. 1994), the metafor reference data set.
BCG = np.array(
    [
        [4, 119, 11, 128],
        [6, 300, 29, 274],
        [3, 228, 11, 209],
        [62, 13536, 248, 12619],
        [33, 5036, 47, 5761],
        [180, 1361, 372, 1079],
        [8, 2537, 10, 619],
        [505, 87886, 499, 87892],
        [29, 7470, 45, 7232],
        [17, 1699, 65, 1600],
        [186, 50448, 141, 27197],
        [5, 2493, 3, 2338],
        [27, 16886, 29, 17825],
    ],
    dtype=float,
)
BCG_ABLAT = np.array([44, 55, 42, 52, 13, 44, 19, 13, 27, 42, 18, 33, 33], dtype=float)


def _bcg():
    a, b, c, d = BCG.T
    yi = np.log((a / (a + b)) / (c / (c + d)))
    vi = 1 / a - 1 / (a + b) + 1 / c - 1 / (c + d)
    return yi, vi


def _sites(n_sites=12, n=400, shift=None, seed=0):
    """Binary outcome, score = signal + noise; ``shift[s]`` scales the signal."""
    rng = np.random.default_rng(seed)
    ys, ss, gs = [], [], []
    for s in range(n_sites):
        y = rng.random(n) < 0.3
        strength = 1.0 if shift is None else shift.get(s, 1.0)
        score = strength * y + rng.normal(size=n)
        ys.append(y.astype(int))
        ss.append(score)
        gs.append(np.full(n, f"s{s:02d}"))
    return np.concatenate(ys), np.concatenate(ss), np.concatenate(gs)


# --------------------------------------------------------------------------- #
# Primitives
# --------------------------------------------------------------------------- #


def test_random_effects_matches_metafor_reml():
    yi, vi = _bcg()
    r = random_effects(yi, vi, method="reml", hksj=False)
    assert r["mu"] == pytest.approx(-0.7145, abs=5e-4)
    assert r["se"] == pytest.approx(0.1798, abs=5e-4)
    assert r["tau2"] == pytest.approx(0.3132, abs=5e-4)
    assert r["tau2_ci"][0] == pytest.approx(0.1197, abs=5e-4)
    assert r["tau2_ci"][1] == pytest.approx(1.1115, abs=5e-4)
    assert r["i2"] == pytest.approx(0.9222, abs=5e-4)
    assert r["i2_ci"][0] == pytest.approx(0.8192, abs=5e-4)
    assert r["i2_ci"][1] == pytest.approx(0.9768, abs=5e-4)
    assert r["q"] == pytest.approx(152.2330, abs=1e-3)
    assert r["q_df"] == 12


def test_random_effects_matches_metafor_dl_and_pi_formula():
    yi, vi = _bcg()
    r = random_effects(yi, vi, method="dl", hksj=False)
    assert r["mu"] == pytest.approx(-0.7141, abs=5e-4)
    assert r["tau2"] == pytest.approx(0.3088, abs=5e-4)
    half = student_t.ppf(0.975, 11) * math.sqrt(r["tau2"] + r["se_z"] ** 2)
    assert r["pi"][0] == pytest.approx(r["mu"] - half)
    assert r["pi"][1] == pytest.approx(r["mu"] + half)


def test_hksj_uses_t_and_rescaled_variance():
    yi, vi = _bcg()
    r = random_effects(yi, vi, method="reml", hksj=True)
    w = 1 / (vi + r["tau2"])
    q = np.sum(w * (yi - r["mu"]) ** 2) / 12
    assert r["se"] == pytest.approx(r["se_z"] * math.sqrt(q))
    assert r["ci"][1] - r["mu"] == pytest.approx(student_t.ppf(0.975, 12) * r["se"])


def test_fixed_and_homogeneous_give_zero_tau2():
    theta = np.array([0.1, 0.1, 0.1, 0.1])
    r = random_effects(theta, np.full(4, 0.01), method="reml")
    assert r["tau2"] == 0
    assert r["i2"] == 0
    assert r["tau2_ci"][0] == 0
    f = random_effects(*_bcg(), method="fixed", hksj=False)
    assert f["tau2"] == 0


def test_meta_regression_bcg_latitude():
    # metafor rma(yi, vi, mods = ~ablat, method="DL"): slope -0.0292, tau2 0.0633
    yi, vi = _bcg()
    mr = meta_regression(yi, vi, BCG_ABLAT)
    assert mr["slope"] == pytest.approx(-0.0292, abs=1e-3)
    assert mr["tau2_resid"] == pytest.approx(0.0633, abs=2e-3)
    assert mr["p"] < 0.01
    assert 0.6 < mr["r2"] <= 1


def test_random_effects_validation():
    with pytest.raises(ValueError):
        random_effects([0.1], [0.1])
    with pytest.raises(ValueError):
        random_effects([0.1, 0.2], [0.1, 0.0])
    with pytest.raises(ValueError):
        random_effects([0.1, 0.2], [0.1, 0.1], method="bayes")


def test_delong_matches_sklearn_and_bootstrap():
    rng = np.random.default_rng(1)
    y = rng.random(600) < 0.4
    s = y * 0.8 + rng.normal(size=600)
    s = np.round(s, 1)  # ties
    auc, var = delong_auc(y, s)
    assert auc == pytest.approx(roc_auc_score(y, s))
    boots = []
    for _ in range(600):
        idx = rng.integers(0, 600, 600)
        boots.append(roc_auc_score(y[idx], s[idx]))
    assert math.sqrt(var) == pytest.approx(np.std(boots), rel=0.15)
    with pytest.raises(ValueError):
        delong_auc(np.ones(5), np.arange(5))


def test_site_metric_values():
    y = np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 0])
    p = np.array([0.2, 0.7, 0.6, 0.3, 0.4, 0.5, 0.1, 0.9, 0.8, 0.2])
    oe = site_metric(y, p, "oe")
    assert oe["estimate"] == pytest.approx(5 / p.sum())
    assert oe["var"] == pytest.approx((1 - 0.5) / 5)
    br = site_metric(y, p, "brier")
    assert br["estimate"] == pytest.approx(np.mean((y - p) ** 2))
    acc = site_metric(y, (p > 0.5).astype(int), "accuracy")
    assert acc["estimate"] == pytest.approx(np.mean(y == (p > 0.5)))
    perfect = site_metric(y, y, "accuracy")
    assert perfect["estimate"] == 1 and np.isfinite(perfect["theta"])
    with pytest.raises(ValueError):
        site_metric(y, p, "f1")


def test_calibration_slope_recovers_known_slope():
    rng = np.random.default_rng(2)
    lp = rng.normal(0, 1.5, 20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-0.6 * lp))).astype(float)
    r = site_metric(y, 1 / (1 + np.exp(-lp)), "cal_slope")
    assert r["estimate"] == pytest.approx(0.6, abs=0.04)
    assert 0 < math.sqrt(r["var"]) < 0.03


# --------------------------------------------------------------------------- #
# SiteEval
# --------------------------------------------------------------------------- #


def test_homogeneous_sites_are_quiet():
    y, s, g = _sites(seed=3)
    rep = SiteEval(metric="auc").fit(y, s, g)
    assert rep.pooled["k"] == 12
    assert rep.pooled["q_p"] > 0.01
    assert not rep.sites["outlier"].any()
    assert rep.pooled["ci"][0] < rep.pooled["estimate"] < rep.pooled["ci"][1]
    assert rep.pooled["pi"][0] <= rep.pooled["ci"][0]
    assert rep.pooled["estimate"] == pytest.approx(rep.pooled["pooled_rows"], abs=0.02)
    assert rep.sites["weight"].sum() == pytest.approx(1)
    assert not any(f.kind in ("heterogeneous", "outlier_site") for f in rep.findings)


def test_q_test_false_positive_rate_near_alpha():
    hits = 0
    reps = 60
    for seed in range(reps):
        y, s, g = _sites(n_sites=8, n=200, seed=100 + seed)
        hits += SiteEval(metric="auc").fit(y, s, g).pooled["q_p"] < 0.05
    assert hits / reps < 0.15


def test_outlier_site_is_flagged_and_heterogeneity_found():
    y, s, g = _sites(shift={4: 0.0}, seed=4)  # site 4: useless scores
    rep = SiteEval(metric="auc", acceptable=(0.7, None)).fit(y, s, g)
    kinds = [f.kind for f in rep.findings]
    assert "heterogeneous" in kinds
    out = rep.sites[rep.sites["outlier"]]["site"].tolist()
    assert out == ["s04"]
    row = rep.sites.set_index("site").loc["s04"]
    assert row["estimate"] < 0.6 and row["resid_z"] < -3
    assert row["outside_acceptable"]
    assert row["loo_pooled"] > rep.pooled["estimate"]
    assert rep.pooled["prob_outside"] is not None
    assert not rep.ok


def test_new_site_risk_with_spread_sites():
    shift = {i: v for i, v in enumerate(np.linspace(0.2, 1.6, 12))}
    y, s, g = _sites(shift=shift, seed=5)
    rep = SiteEval(metric="auc", acceptable=(0.7, None)).fit(y, s, g)
    assert rep.pooled["i2"] > 0.7
    assert rep.pooled["prob_outside"] > 0.2
    assert "new_site_risk" in [f.kind for f in rep.findings]
    # spread sites have a wide prediction interval around the pooled estimate
    assert rep.pooled["pi"][1] - rep.pooled["pi"][0] > 0.15


def test_prob_outside_matches_t_predictive():
    shift = {i: v for i, v in enumerate(np.linspace(0.4, 1.4, 10))}
    y, s, g = _sites(n_sites=10, shift=shift, seed=6)
    rep = SiteEval(metric="auc", acceptable=(0.7, 0.8)).fit(y, s, g)
    p = rep.pooled
    re = random_effects(rep.sites["theta"], rep.sites["se"] ** 2, method="reml")
    sd = math.sqrt(re["tau2"] + re["se_z"] ** 2)
    lo = (math.log(0.7 / 0.3) - re["mu"]) / sd
    hi = (math.log(0.8 / 0.2) - re["mu"]) / sd
    expected = student_t.cdf(lo, 8) + student_t.sf(hi, 8)
    assert p["prob_outside"] == pytest.approx(expected)


def test_site_covariate_explains_heterogeneity():
    strengths = np.linspace(0.3, 1.5, 12)
    shift = dict(enumerate(strengths))
    y, s, g = _sites(shift=shift, seed=7)
    cov = pd.DataFrame(
        {"quality": strengths, "noise": np.random.default_rng(0).normal(size=12)},
        index=[f"s{i:02d}" for i in range(12)],
    )
    rep = SiteEval(metric="auc").fit(y, s, g, site_covariates=cov)
    c = rep.covariates.set_index("covariate")
    assert c.loc["quality", "slope"] > 0 and c.loc["quality", "q"] < 0.05
    assert c.loc["quality", "r2"] > 0.5
    assert "site_covariate" in [f.kind for f in rep.findings]


def test_oe_metric_detects_miscalibrated_site():
    rng = np.random.default_rng(8)
    ys, ps, gs = [], [], []
    for s in range(10):
        p = rng.uniform(0.05, 0.5, 500)
        true = np.clip(p * (2.0 if s == 0 else 1.0), 0, 1)
        ys.append((rng.random(500) < true).astype(int))
        ps.append(p)
        gs.append(np.full(500, s))
    y, p, g = map(np.concatenate, (ys, ps, gs))
    rep = SiteEval(metric="oe", acceptable=(0.8, 1.25)).fit(y, p, g)
    row = rep.sites.set_index("site").loc[0]
    assert row["estimate"] > 1.6 and row["outlier"]
    assert rep.sites["ci_lo"].lt(rep.sites["estimate"]).all()


def test_mae_and_accuracy_metrics_run():
    rng = np.random.default_rng(9)
    g = np.repeat(np.arange(6), 100)
    y = rng.normal(size=600)
    pred = y + rng.normal(scale=np.where(g == 5, 3.0, 1.0))
    rep = SiteEval(metric="mae").fit(y, pred, g)
    assert "events" not in rep.sites.columns
    assert rep.sites.set_index("site").loc[5, "outlier"]
    yl = rng.integers(0, 3, 600)
    pl = np.where(rng.random(600) < 0.8, yl, (yl + 1) % 3)
    rep2 = SiteEval(metric="accuracy").fit(yl, pl, g)
    assert rep2.pooled["estimate"] == pytest.approx(0.8, abs=0.05)


def test_exclusions_and_few_sites():
    y, s, g = _sites(n_sites=3, n=100, seed=10)
    y = np.concatenate([y, np.zeros(50, int), [0, 1] * 5])
    s = np.concatenate([s, np.zeros(60)])
    g = np.concatenate([g, np.full(50, "allneg"), np.full(10, "tiny")])
    rep = SiteEval(metric="auc").fit(y, s, g)
    assert set(rep.excluded["site"]) == {"allneg", "tiny"}
    kinds = [f.kind for f in rep.findings]
    assert "excluded_sites" in kinds and "few_sites" in kinds
    with pytest.raises(ValueError, match="analysable"):
        SiteEval(metric="auc").fit(y[-60:], s[-60:], g[-60:])


def test_input_validation():
    with pytest.raises(ValueError):
        SiteEval(metric="f1")
    with pytest.raises(ValueError):
        SiteEval(acceptable=(None, None))
    with pytest.raises(ValueError):
        SiteEval(acceptable=(0.9, 0.8))
    with pytest.raises(ValueError):
        SiteEval().fit([0, 1], [0.1], ["a", "b"])
    with pytest.raises(ValueError, match="binary"):
        SiteEval(metric="auc").fit([0, 2] * 30, np.zeros(60), ["a"] * 60)
    with pytest.raises(ValueError, match="probabilities"):
        SiteEval(metric="brier").fit([0, 1] * 30, np.full(60, 1.5), ["a"] * 60)


def test_exports_and_plots():
    y, s, g = _sites(shift={2: 0.0}, seed=11)
    rep = SiteEval(metric="auc", acceptable=(0.7, None)).fit(y, s, g)
    d = json.loads(rep.to_json())
    assert d["pooled"]["k"] == 12 and "weights" not in d["pooled"]
    assert any(f["kind"] == "outlier_site" for f in d["findings"])
    md = rep.to_markdown()
    assert "prediction interval" in md and "s02" in md
    assert "SiteEval[auc]" in rep.summary()
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    assert rep.plot("forest") is not None
    assert rep.plot("funnel") is not None
    with pytest.raises(ValueError):
        rep.plot("pie")
