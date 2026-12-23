import json

import numpy as np
import pandas as pd
import pytest

from ml_xray.uplift import UpliftDiagnostics, uplift_curve


def _rct(n=6000, seed=0, assign=None):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "x0": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "seg": rng.choice(list("abc"), n),
        }
    )
    tau = 0.5 * X["x0"].to_numpy()
    if assign is None:
        e = np.full(n, 0.5)
    else:
        e = assign(X)
    t = (rng.uniform(size=n) < e).astype(int)
    y = X["x1"].to_numpy() + tau * t + rng.normal(size=n)
    return X, tau, t, y, e


def _fast(**kw):
    kw.setdefault("n_bootstrap", 100)
    kw.setdefault("n_permutations", 100)
    return UpliftDiagnostics(**kw)


# ---- curve -----------------------------------------------------------------


def test_curve_hand_example():
    c = uplift_curve([1, 0, 1, 0], [1, 0, 0, 0], [4, 3, 2, 1])
    assert c["fraction"].tolist() == [0, 0.25, 0.5, 0.75, 1.0]
    # k=1 has no control yet -> uplift 0
    assert c["uplift"].tolist() == pytest.approx([0, 0, 1.0, 0.5, 0.5])
    assert c["gain"].tolist() == pytest.approx([0, 0, 0.5, 0.375, 0.5])
    assert c["qini"].tolist() == pytest.approx([0, 0, 0.5, 0.5, 0.5])


def test_hand_example_areas():
    r = UpliftDiagnostics(n_bootstrap=0, n_permutations=0, n_bins=2).fit(
        [1, 0, 1, 0], [1, 0, 0, 0], [4, 3, 2, 1]
    )
    assert r.ate == pytest.approx(0.5)
    assert r.auuc == pytest.approx(0.28125)
    assert r.auuc_random == pytest.approx(0.25)
    assert r.auuc_excess == pytest.approx(0.03125)
    assert np.isnan(r.permutation_p_value)
    assert np.isnan(r.ate_ci[0])


def test_curve_ties_form_one_block_and_constant_score_is_random():
    c = uplift_curve([1, 0, 1, 0, 1, 0], [1, 0, 1, 1, 0, 0], [2, 2, 1, 1, 1, 1])
    assert c["n_targeted"].tolist() == [0, 2, 6]
    _, _, t, y, _ = _rct(n=500)
    r = UpliftDiagnostics(n_bootstrap=0, n_permutations=0).fit(t, y, np.ones(500))
    assert r.auuc_excess == pytest.approx(0.0, abs=1e-12)
    assert r.qini_coefficient == pytest.approx(0.0, abs=1e-12)
    assert len(r.bins) == 1


def test_curves_end_at_ate():
    _, tau, t, y, _ = _rct(n=2000, seed=3)
    c = uplift_curve(t, y, tau)
    ate = y[t == 1].mean() - y[t == 0].mean()
    assert c["gain"].iloc[-1] == pytest.approx(ate)
    assert c["qini"].iloc[-1] == pytest.approx(ate)


# ---- end to end ------------------------------------------------------------


def test_true_effect_is_informative_calibrated_and_ok():
    X, tau, t, y, _ = _rct()
    r = _fast().fit(t, y, tau, X=X, propensity=0.5)
    assert r.permutation_p_value < 0.05
    assert r.auuc_excess > 0 and r.auuc_excess_ci[0] > 0
    assert r.qini_ci[0] > 0
    assert r.calibration["p_value"] > 0.05
    assert r.calibration["slope_ci"][0] < 1 < r.calibration["slope_ci"][1]
    assert r.ranking["top_minus_bottom_p"] < 1e-6
    assert r.ranking["bin_rank_corr"] > 0.9
    assert r.balance["score_treatment_p"] > 0.05
    assert r.ok, r.summary()
    kinds = {f.kind for f in r.findings}
    # half the population has tau < 0, so the bottom bins are harmed
    assert "negative_segment" in kinds
    assert r.bins["negative"].iloc[-1] and not r.bins["negative"].iloc[0]
    assert len(r.bins) == 10 and r.bins["bin"].tolist() == list(range(1, 11))
    assert r.bins["mean_predicted"].is_monotonic_decreasing


def test_noise_score_is_uninformative():
    _, _, t, y, _ = _rct(seed=1)
    s = np.random.default_rng(9).normal(size=t.size)
    r = _fast(score_scale="rank").fit(t, y, s)
    assert r.calibration is None
    assert not r.ok
    assert "uninformative" in {f.kind for f in r.findings}


def test_flipped_sign_is_inverted():
    _, tau, t, y, _ = _rct(seed=2)
    r = _fast(score_scale="rank").fit(t, y, -tau)
    kinds = {f.kind for f in r.findings}
    assert "inverted" in kinds and "uninformative" not in kinds
    assert r.inverted_p_value < 0.05


def test_exaggerated_effects_flag_miscalibration_but_rank_well():
    _, tau, t, y, _ = _rct(seed=4)
    r = _fast().fit(t, y, 3 * tau)
    kinds = {f.kind for f in r.findings}
    assert {"miscalibrated", "overconfident"} <= kinds
    assert "uninformative" not in kinds
    assert r.calibration["slope"] == pytest.approx(1 / 3, abs=0.1)
    # ranking metrics are scale-free
    r2 = _fast().fit(t, y, tau)
    assert r.auuc_excess == pytest.approx(r2.auuc_excess)


def test_compressed_effects_flag_underconfident():
    _, tau, t, y, _ = _rct(n=20000, seed=5)
    r = _fast(n_permutations=20, n_bootstrap=20).fit(t, y, tau / 4)
    assert "underconfident" in {f.kind for f in r.findings}


def test_confounded_assignment_is_caught():
    X, tau, t, y, e = _rct(seed=6, assign=lambda X: 1 / (1 + np.exp(-1.5 * X["x0"])))
    r = _fast().fit(t, y, tau, X=X)
    kinds = {f.kind for f in r.findings}
    assert "treatment_dependence" in kinds and not r.ok
    assert "covariate_imbalance" in kinds
    smd = r.balance["smd"]
    assert smd["feature"].iloc[0] == "x0"
    # with the known propensities the IPW evaluation is valid again
    r2 = _fast().fit(t, y, tau, X=X, propensity=e)
    assert r2.weighted
    assert r2.balance["score_treatment_auc"] is None
    assert abs(r2.balance["smd"].set_index("feature").loc["x0", "smd"]) < 0.1
    assert "treatment_dependence" not in {f.kind for f in r2.findings}
    assert r2.ate == pytest.approx(0.0, abs=0.12)
    assert r2.permutation_p_value < 0.05


def test_propensity_mismatch_and_extreme_weights():
    _, tau, t, y, _ = _rct(n=3000, seed=7)
    r = _fast(n_permutations=10, n_bootstrap=0).fit(t, y, tau, propensity=0.3)
    assert "propensity_mismatch" in {f.kind for f in r.findings}
    e = np.full(t.size, 0.5)
    e[:10] = 0.001
    r2 = _fast(n_permutations=10, n_bootstrap=0).fit(t, y, tau, propensity=e)
    f = [x for x in r2.findings if x.kind == "extreme_propensity"]
    assert f and r2.balance["effective_n"] < t.size


def test_constant_per_row_propensity_is_not_weighted():
    _, tau, t, y, _ = _rct(n=1000, seed=8)
    r = _fast(n_permutations=0, n_bootstrap=0).fit(t, y, tau, propensity=np.full(1000, 0.5))
    assert not r.weighted and r.balance["propensity"] == 0.5


def test_policy_respects_cost():
    _, tau, t, y, _ = _rct(seed=10)
    free = _fast(n_permutations=0, n_bootstrap=0).fit(t, y, tau)
    assert 0.3 < free.policy["best_fraction"] < 0.8  # stop before the harmed half
    assert free.policy["best_net_gain"] > free.policy["treat_all_net_gain"]
    pricey = _fast(n_permutations=0, n_bootstrap=0, cost=10.0).fit(t, y, tau)
    assert pricey.policy["best_fraction"] == 0.0
    assert pricey.policy["best_threshold"] is None
    assert pricey.policy["best_net_gain"] == 0.0


def test_low_power_bins_warned():
    _, tau, t, y, _ = _rct(n=300, seed=11)
    r = _fast(n_permutations=20, n_bootstrap=0).fit(t, y, tau)
    assert "low_power" in {f.kind for f in r.findings}


def test_deterministic_with_seed():
    _, tau, t, y, _ = _rct(n=1500, seed=12)
    a = _fast(seed=3).fit(t, y, tau)
    b = _fast(seed=3).fit(t, y, tau)
    assert a.auuc_excess_ci == b.auuc_excess_ci
    assert a.permutation_p_value == b.permutation_p_value


def test_bool_treatment_and_series_inputs():
    _, tau, t, y, _ = _rct(n=800, seed=13)
    r = _fast(n_permutations=0, n_bootstrap=0).fit(pd.Series(t.astype(bool)), pd.Series(y), tau)
    assert r.n_treated == int(t.sum())


# ---- exports ---------------------------------------------------------------


def test_json_html_summary(tmp_path):
    X, tau, t, y, _ = _rct(n=2000, seed=14)
    r = _fast(n_permutations=20, n_bootstrap=20).fit(t, y, tau, X=X, propensity=0.5)
    d = json.loads(r.to_json(str(tmp_path / "u.json")))
    assert d["ok"] == r.ok
    assert len(d["bins"]) == len(r.bins)
    assert d["curve"][0]["threshold"] is None
    assert isinstance(d["balance"]["smd"], list)
    assert (tmp_path / "u.json").exists()
    html = r.to_html(str(tmp_path / "u.html"))
    assert "Uplift model" in html and "<polyline" in html and "<table>" in html
    s = r.summary()
    assert "AUUC" in s and ("OK" in s.splitlines()[-1])


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(treatment=[0, 1, 2], outcome=[1, 2, 3], uplift=[1, 2, 3]), "binary"),
        (dict(treatment=[1, 1, 1], outcome=[1, 2, 3], uplift=[1, 2, 3]), "both"),
        (dict(treatment=[0, 1], outcome=[1, 2, 3], uplift=[1, 2, 3]), "length"),
        (dict(treatment=[0, 1, 0], outcome=[1, np.nan, 3], uplift=[1, 2, 3]), "outcome"),
        (dict(treatment=[0, 1, 0], outcome=[1, 2, 3], uplift=[1, np.inf, 3]), "uplift"),
        (
            dict(treatment=[0, 1, 0], outcome=[1, 2, 3], uplift=[1, 2, 3], propensity=1.0),
            "propensity",
        ),
        (
            dict(treatment=[0, 1, 0], outcome=[1, 2, 3], uplift=[1, 2, 3], propensity=[0.5, 0]),
            "propensity",
        ),
    ],
)
def test_validation(kwargs, match):
    t = kwargs.pop("treatment")
    y = kwargs.pop("outcome")
    s = kwargs.pop("uplift")
    with pytest.raises(ValueError, match=match):
        UpliftDiagnostics().fit(t, y, s, **kwargs)


def test_bad_params():
    with pytest.raises(ValueError):
        UpliftDiagnostics(score_scale="prob")
    with pytest.raises(ValueError):
        UpliftDiagnostics(top_fraction=0)
