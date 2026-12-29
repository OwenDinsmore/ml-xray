import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import nbinom, poisson

from ml_xray.counts import (
    CountEval,
    count_deviance,
    count_log_score,
    randomized_pit,
)


def _data(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    mu = np.exp(0.4 + 0.6 * x)
    return rng, x, mu


def _ev(**kw):
    kw.setdefault("n_bootstrap", 200)
    kw.setdefault("n_simulations", 300)
    return CountEval(**kw)


# --------------------------------------------------------------------------- #
# primitives
# --------------------------------------------------------------------------- #


def test_log_score_matches_scipy():
    y = np.array([0, 1, 3, 7, 12])
    mu = np.array([0.5, 1.2, 2.0, 6.0, 4.0])
    np.testing.assert_allclose(count_log_score(y, mu), poisson.logpmf(y, mu))
    a = 0.4
    r = 1 / a
    np.testing.assert_allclose(
        count_log_score(y, mu, "negbin", a), nbinom.logpmf(y, r, r / (r + mu))
    )


def test_deviance_is_twice_loglik_gap_and_zero_at_saturation():
    y = np.array([0, 1, 3, 7, 12], dtype=float)
    mu = np.array([0.5, 1.2, 2.0, 6.0, 4.0])
    sat = np.where(y > 0, y, 1e-300)
    for fam, a in [("poisson", None), ("negbin", 0.3)]:
        d = count_deviance(y, mu, fam, a)
        gap = 2 * (count_log_score(y, sat, fam, a) - count_log_score(y, mu, fam, a))
        np.testing.assert_allclose(d, gap, rtol=1e-6, atol=1e-6)
        assert np.allclose(count_deviance(y[1:], y[1:], fam, a), 0)


def test_randomized_pit_uniform_under_model():
    rng, _, mu = _data(20000, 3)
    u = randomized_pit(rng.poisson(mu), mu)
    assert u.min() >= 0 and u.max() <= 1
    hist = np.histogram(u, bins=10, range=(0, 1))[0] / u.size
    assert np.all(np.abs(hist - 0.1) < 0.01)


# --------------------------------------------------------------------------- #
# evaluator
# --------------------------------------------------------------------------- #


def test_well_specified_poisson_is_clean():
    rng, x, mu = _data(seed=21)
    rep = _ev().fit(rng.poisson(mu), mu)
    assert rep.ok
    blocking = {"overdispersion", "zero_inflation", "calibration_in_the_large", "no_skill"}
    assert not blocking & set(rep.codes())
    assert rep.metric("d2") > 0.1
    assert 0.9 < rep.dispersion["pearson_dispersion"] < 1.1
    assert abs(rep.calibration["slope"] - 1) < 0.1
    # rootogram expected frequencies sum to n
    assert rep.rootogram["expected"].sum() == pytest.approx(rep.n)
    assert rep.rootogram["observed"].sum() == rep.n


def test_overdispersion_detected_with_alpha_hat():
    rng, x, mu = _data(seed=1)
    a = 0.5
    y = rng.poisson(rng.gamma(1 / a, a * mu))
    rep = _ev().fit(y, mu)
    assert "overdispersion" in rep.codes()
    assert rep.dispersion["alpha_hat"] == pytest.approx(a, rel=0.3)
    # the excess zeros are explained by the NB2 fit, not flagged as inflation
    assert "zero_inflation" not in rep.codes()
    # declaring the right NB2 alpha clears it
    rep_nb = _ev().fit(y, mu, family="negbin", dispersion=a)
    assert "overdispersion" not in rep_nb.codes()
    assert rep_nb.metric("log_score") > rep.metric("log_score")


def test_underdispersion_detected():
    rng, x, mu = _data(seed=2)
    y = np.round(mu + rng.normal(0, 0.2, mu.size)).clip(0)
    rep = _ev().fit(y, mu)
    assert "underdispersion" in rep.codes()


def test_zero_inflation_beyond_overdispersion():
    rng, x, mu = _data(seed=4)
    mu = mu + 2
    y = np.where(rng.random(mu.size) < 0.25, 0, rng.poisson(mu))
    rep = _ev().fit(y, mu)
    assert "zero_inflation" in rep.codes()
    assert rep.zeros["ratio"] > 2
    assert rep.rootogram.iloc[0]["sqrt_gap"] > 0


def test_calibration_in_the_large_and_slope():
    rng, x, mu = _data(seed=5)
    y = rng.poisson(mu)
    high = _ev().fit(y, mu * 1.3)
    assert "calibration_in_the_large" in high.codes()
    assert high.calibration["oe_ratio"] < 0.85
    assert high.bins["flag"].any()
    # predictions too spread out: true log-mean is half as steep
    spread = np.exp(0.4 + 1.2 * x)
    rep = _ev().fit(rng.poisson(mu), spread)
    assert "calibration_slope" in rep.codes()
    assert rep.calibration["slope"] == pytest.approx(0.5, abs=0.08)


def test_calibration_slope_false_positive_rate_negbin():
    hits = 0
    for s in range(40):
        rng, x, mu = _data(600, 100 + s)
        y = rng.poisson(rng.gamma(1 / 0.7, 0.7 * mu))
        rep = CountEval(n_bootstrap=20, n_simulations=50, random_state=s).fit(
            y, mu, family="negbin", dispersion=0.7
        )
        hits += rep.calibration["slope_p_value"] < 0.05
    assert hits <= 6


def test_no_skill_constant_predictions():
    rng, x, mu = _data(seed=6)
    y = rng.poisson(np.full(mu.size, 2.0))
    rep = _ev().fit(y, mu)
    assert "no_skill" in rep.codes()
    assert not rep.ok
    assert rep.metric("d2") < 0


def test_group_gap_relative_to_overall():
    rng, x, mu = _data(seed=7)
    g = np.where(rng.random(mu.size) < 0.3, "north", "south")
    true_mu = np.where(g == "north", mu * 1.5, mu)
    rep = _ev().fit(rng.poisson(true_mu), mu, groups=g)
    gr = rep.groups.set_index("group")
    assert gr.loc["north", "gap_flag"]
    assert gr.loc["north", "oe_ratio"] > 1.3
    assert "group_gap" in rep.codes()


def test_small_groups_not_tested():
    rng, x, mu = _data(200, 8)
    g = np.array(["tiny"] * 5 + ["big"] * 195)
    rep = _ev(min_group_size=20).fit(rng.poisson(mu), mu, groups=g)
    assert np.isnan(rep.groups.set_index("group").loc["tiny", "p_value"])


def test_candidate_comparison():
    rng, x, mu = _data(seed=9)
    y = rng.poisson(mu)
    rep = _ev().fit(y, mu * 0.7, candidate=mu)
    c = rep.comparison
    assert c["diff"] > 0 and c["ci_low"] > 0
    assert "candidate_better" in rep.codes()
    rep2 = _ev().fit(y, mu, candidate=mu * 0.7)
    assert "candidate_worse" in rep2.codes()


def test_negbin_fit_dispersion_uses_moment_estimate():
    rng, x, mu = _data(seed=10)
    y = rng.poisson(rng.gamma(2, mu / 2))
    rep = _ev().fit(y, mu, family="negbin", dispersion="fit")
    assert "overdispersion" not in rep.codes()


def test_exports_and_summary():
    rng, x, mu = _data(500, 11)
    rep = _ev().fit(rng.poisson(mu), mu, groups=np.where(x > 0, "a", "b"), candidate=mu * 1.05)
    d = json.loads(rep.to_json())
    assert d["n"] == 500 and "rootogram" in d and "findings" in d
    assert "CountEval (poisson)" in rep.summary()
    assert "| count | observed | expected |" in rep.to_markdown()
    assert isinstance(rep.worst(3), pd.DataFrame) and len(rep.worst(3)) == 3
    assert rep.pit["observed"].sum() == pytest.approx(1)


def test_plots():
    plt = pytest.importorskip("matplotlib.pyplot")
    rng, x, mu = _data(300, 12)
    rep = _ev().fit(rng.poisson(mu), mu)
    for kind in ("rootogram", "pit", "bins"):
        rep.plot(kind)
    with pytest.raises(ValueError):
        rep.plot("nope")
    plt.close("all")


@pytest.mark.parametrize(
    "y,mu,kw",
    [
        ([1, 2], [1.0], {}),
        ([1.5, 2], [1.0, 1.0], {}),
        ([-1, 2], [1.0, 1.0], {}),
        ([1, 2], [0.0, 1.0], {}),
        ([1, 2], [1.0, np.nan], {}),
        ([1, 2], [1.0, 1.0], {"family": "negbin"}),
        ([1, 2], [1.0, 1.0], {"family": "zip"}),
        ([1, 2], [1.0, 1.0], {"dispersion": 0.3}),
        ([1, 2], [1.0, 1.0], {"family": "negbin", "dispersion": -1}),
        ([1, 2], [1.0, 1.0], {"family": "negbin", "dispersion": "moments"}),
        ([1, 2], [1.0, 1.0], {"groups": ["a"]}),
    ],
)
def test_validation(y, mu, kw):
    with pytest.raises(ValueError):
        CountEval(n_bootstrap=5, n_simulations=5).fit(y, mu, **kw)
