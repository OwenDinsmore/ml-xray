"""Tests for ml_xray.offpolicy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import genpareto

from ml_xray.offpolicy import OffPolicyEval, effective_sample_size, pareto_khat


def _bandit(n=8000, k=4, seed=0, logging=None):
    """Contextual bandit with known per-action Bernoulli reward rates."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    true = np.column_stack([0.2 + 0.1 * x, 0.3 - 0.1 * x, 0.25 + 0 * x, 0.1 + 0.2 * x][:k]).clip(
        0.01, 0.99
    )
    mu = np.full((n, k), 1.0 / k) if logging is None else logging(x)
    u = rng.random(n)
    a = (mu.cumsum(axis=1) < u[:, None]).sum(axis=1).clip(0, k - 1)
    r = rng.binomial(1, true[np.arange(n), a]).astype(float)
    best = true.argmax(axis=1)
    pi = np.full((n, k), 0.1 / (k - 1))
    pi[np.arange(n), best] = 0.9
    return dict(x=x, true=true, mu=mu, a=a, r=r, pi=pi)


def _kinds(rep):
    return {f["kind"] for f in rep.findings}


def test_estimates_cover_true_value_and_detect_lift():
    d = _bandit()
    truth = (d["pi"] * d["true"]).sum(axis=1).mean()
    rep = (
        OffPolicyEval(n_bootstrap=300)
        .fit(d["a"], d["r"], logging_proba=d["mu"], target_proba=d["pi"], reward_hat=d["true"])
        .report()
    )
    est = rep.estimates
    assert est.loc["logged", "value"] == pytest.approx(d["r"].mean())
    for name in ("ips", "snips", "dr", "sndr", "dm"):
        assert est.loc[name, "lo"] <= truth <= est.loc[name, "hi"], name
    # DR with the true reward model has a tighter CI than IPS.
    assert est.loc["dr", "se"] < est.loc["ips", "se"]
    assert rep.summary["recommended"] == "dr"
    assert "policy_wins" in _kinds(rep)
    assert rep.weights["ess_share"] > 0.2
    assert rep.summary["unsupported_mass"] == 0


def test_estimators_match_manual_formulas():
    d = _bandit(n=500, seed=3)
    q = d["true"] + 0.05
    rep = (
        OffPolicyEval(n_bootstrap=0, clip=2.0)
        .fit(d["a"], d["r"], logging_proba=d["mu"], target_proba=d["pi"], reward_hat=q)
        .report()
    )
    rows = np.arange(500)
    p = d["mu"][rows, d["a"]]
    w = d["pi"][rows, d["a"]] / p
    dm = (d["pi"] * q).sum(axis=1)
    res = d["r"] - q[rows, d["a"]]
    est = rep.estimates["value"]
    assert est["ips"] == pytest.approx((w * d["r"]).mean())
    assert est["snips"] == pytest.approx((w * d["r"]).sum() / w.sum())
    assert est["clipped_ips"] == pytest.approx((np.minimum(w, 2.0) * d["r"]).mean())
    assert est["dm"] == pytest.approx(dm.mean())
    assert est["dr"] == pytest.approx((dm + w * res).mean())
    assert est["sndr"] == pytest.approx(dm.mean() + (w * res).sum() / w.sum())
    assert np.isnan(rep.estimates.loc["ips", "lo"])
    assert rep.weights["ess"] == pytest.approx(effective_sample_size(w))


def test_target_equal_to_logging_policy_has_unit_weights_and_no_lift():
    d = _bandit(n=3000)
    rep = OffPolicyEval(n_bootstrap=200).fit(d["a"], d["r"], d["mu"][:, 0], d["mu"]).report()
    assert rep.weights["mean"] == pytest.approx(1.0)
    assert rep.weights["ess_share"] == pytest.approx(1.0)
    assert rep.estimates.loc["ips", "value"] == pytest.approx(d["r"].mean())
    assert rep.summary["lift"] == pytest.approx(0.0)
    assert _kinds(rep) == {"no_detectable_lift"}
    assert rep.summary["recommended"] == "snips"


def test_target_actions_equivalent_to_one_hot_proba():
    d = _bandit(n=2000)
    ta = d["true"].argmax(axis=1)
    one_hot = np.eye(4)[ta]
    kw = dict(propensities=np.full(2000, 0.25))
    r1 = OffPolicyEval(n_bootstrap=50).fit(d["a"], d["r"], target_actions=ta, **kw).report()
    r2 = OffPolicyEval(n_bootstrap=50).fit(d["a"], d["r"], target_proba=one_hot, **kw).report()
    pd.testing.assert_frame_equal(r1.estimates, r2.estimates)
    assert r1.summary["match_rate"] == pytest.approx((ta == d["a"]).mean())


def test_support_gap_flagged():
    def logging(x):
        mu = np.tile([0.5, 0.0, 0.25, 0.25], (x.size, 1))
        return mu

    d = _bandit(n=3000, logging=logging)
    rep = (
        OffPolicyEval(n_bootstrap=100)
        .fit(d["a"], d["r"], logging_proba=d["mu"], target_proba=d["pi"])
        .report()
    )
    expected = d["pi"][:, 1].mean()
    assert rep.summary["unsupported_mass"] == pytest.approx(expected)
    assert "support_gap" in _kinds(rep)
    assert "weights_not_unit_mean" in _kinds(rep)
    assert rep.by_action.loc[1, "n_logged"] == 0
    assert np.isnan(rep.by_action.loc[1, "mean_weight"])


def test_miscalibrated_propensities_flag_weight_mean():
    d = _bandit(n=4000)
    wrong = np.full(4000, 0.5)  # true propensity is 0.25
    rep = OffPolicyEval(n_bootstrap=200).fit(d["a"], d["r"], wrong, d["pi"]).report()
    assert rep.weights["mean"] == pytest.approx(0.5, abs=0.05)
    assert "weights_not_unit_mean" in _kinds(rep)


def test_heavy_tailed_weights_and_tiny_propensities():
    rng = np.random.default_rng(5)
    n = 5000
    a = rng.integers(0, 2, n)
    r = rng.binomial(1, 0.3, n).astype(float)
    # Logged propensities of the taken action are sometimes minute.
    p = np.clip(rng.pareto(0.8, n) + 1.0, 1, None) ** -1.0
    p = np.minimum(p, 1.0)
    pi = np.zeros((n, 2))
    pi[np.arange(n), a] = 1.0
    rep = OffPolicyEval(n_bootstrap=100).fit(a, r, p, pi).report()
    kinds = _kinds(rep)
    assert rep.weights["khat"] > 0.7
    assert "heavy_tailed_weights" in kinds
    assert "tiny_propensities" in kinds
    assert "low_ess" in kinds
    assert rep.findings[0]["severity"] == "error"
    assert rep.weights["clipped_share"] > 0


def test_biased_reward_model_flags_dm():
    d = _bandit(n=6000)
    truth = (d["pi"] * d["true"]).sum(axis=1).mean()
    q = d["true"] + 0.1
    rep = (
        OffPolicyEval(n_bootstrap=300)
        .fit(d["a"], d["r"], logging_proba=d["mu"], target_proba=d["pi"], reward_hat=q)
        .report()
    )
    kinds = _kinds(rep)
    assert {"reward_model_bias", "dm_dr_disagree"} <= kinds
    assert rep.summary["reward_model"]["mean_residual"] == pytest.approx(-0.1, abs=0.02)
    est = rep.estimates
    assert est.loc["dr", "lo"] <= truth <= est.loc["dr", "hi"]
    assert not (est.loc["dm", "lo"] <= truth <= est.loc["dm", "hi"])


def test_group_that_loses_is_flagged():
    rng = np.random.default_rng(2)
    n = 8000
    g = np.where(rng.random(n) < 0.5, "a", "b")
    rate = np.where(g[:, None] == "a", [0.2, 0.5], [0.4, 0.3])
    a = rng.integers(0, 2, n)
    r = rng.binomial(1, rate[np.arange(n), a]).astype(float)
    pi = np.tile([0.1, 0.9], (n, 1))  # good for a (+0.12), bad for b (-0.04)
    rep = (
        OffPolicyEval(n_bootstrap=300)
        .fit(a, r, np.full(n, 0.5), pi, groups=g, reward_hat=rate)
        .report()
    )
    bg = rep.by_group
    assert bg.loc["a", "lift"] > 0 > bg.loc["b", "lift"]
    assert bg.loc["b", "lift_hi"] < 0
    assert any(f["kind"] == "group_loses" and f["subject"] == "b" for f in rep.findings)
    assert bg["n"].sum() == n


def test_string_actions_and_dataframe_columns():
    d = _bandit(n=1500)
    names = ["red", "green", "blue", "gold"]
    acts = np.array(names)[d["a"]]
    pi = pd.DataFrame(d["pi"], columns=names)
    mu = pd.DataFrame(d["mu"], columns=names)[["gold", "blue", "red", "green"]]
    rep = OffPolicyEval(n_bootstrap=0).fit(acts, d["r"], logging_proba=mu, target_proba=pi).report()
    ref = (
        OffPolicyEval(n_bootstrap=0)
        .fit(d["a"], d["r"], logging_proba=d["mu"], target_proba=d["pi"])
        .report()
    )
    assert rep.estimates.loc["snips", "value"] == pytest.approx(ref.estimates.loc["snips", "value"])
    assert set(rep.by_action.index) == set(names)


def test_bootstrap_is_seeded():
    d = _bandit(n=1000)
    r1 = OffPolicyEval(n_bootstrap=50, random_state=7).fit(d["a"], d["r"], d["mu"][:, 0], d["pi"])
    r2 = OffPolicyEval(n_bootstrap=50, random_state=7).fit(d["a"], d["r"], d["mu"][:, 0], d["pi"])
    pd.testing.assert_frame_equal(r1.report().estimates, r2.report().estimates)


def test_markdown_and_frame():
    d = _bandit(n=1000)
    rep = (
        OffPolicyEval(n_bootstrap=50)
        .fit(d["a"], d["r"], logging_proba=d["mu"], target_proba=d["pi"], groups=d["x"] > 0)
        .report()
    )
    md = rep.to_markdown()
    assert md.startswith("## Off-policy evaluation")
    assert "| snips |" in md and "| group |" in md
    assert list(rep.to_frame().columns) == ["kind", "severity", "subject", "value", "message"]


@pytest.mark.parametrize("shape", [0.0, 0.5, 0.9])
def test_pareto_khat_recovers_shape(shape):
    ks = [pareto_khat(genpareto.rvs(shape, size=100_000, random_state=s)) for s in range(5)]
    assert np.mean(ks) == pytest.approx(shape, abs=0.12)


def test_pareto_khat_degenerate():
    assert np.isnan(pareto_khat(np.ones(1000)))
    assert np.isnan(pareto_khat(np.arange(5.0)))
    assert effective_sample_size(np.ones(10)) == pytest.approx(10)
    assert effective_sample_size(np.zeros(10)) == 0


@pytest.mark.parametrize(
    "kwargs, msg",
    [
        (dict(propensities=[0.5, 0.0, 0.5]), "propensities"),
        (dict(propensities=[0.5, 0.5, 0.5], target_proba=[[1, 0], [0.5, 0.6], [0, 1]]), "sum"),
        (dict(propensities=[0.5, 0.5]), "length"),
        (dict(), "logging propensities"),
    ],
)
def test_validation(kwargs, msg):
    base = dict(target_proba=[[1, 0], [0, 1], [0.5, 0.5]])
    base.update(kwargs)
    with pytest.raises(ValueError, match=msg):
        OffPolicyEval().fit([0, 1, 1], [1.0, 0.0, 1.0], **base)


def test_validation_misc():
    with pytest.raises(ValueError, match="target policy"):
        OffPolicyEval().fit([0, 1], [1.0, 0.0], [0.5, 0.5])
    with pytest.raises(ValueError, match="not a known action"):
        OffPolicyEval().fit([0, 5], [1.0, 0.0], [0.5, 0.5], [[1, 0], [0, 1]])
    with pytest.raises(ValueError, match="shape"):
        OffPolicyEval().fit(
            [0, 1], [1.0, 0.0], [0.5, 0.5], [[1, 0, 0], [0, 1, 0]], reward_hat=[[1, 0], [0, 1]]
        )
    with pytest.raises(ValueError, match="clip"):
        OffPolicyEval(clip=-1)
    with pytest.raises(RuntimeError):
        OffPolicyEval().report()
