from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

from ml_xray.deferral import (
    DeferralAudit,
    deferral_curve,
    mcnemar_exact,
    oracle_curve,
    routing_auc,
)


def _team(n=3000, seed=0, human_good_when_unsure=True):
    """Binary task: model is confident and right on easy rows, unsure on hard rows."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    hard = rng.random(n) < 0.3
    model_right = np.where(hard, rng.random(n) < 0.55, rng.random(n) < 0.95)
    p_right = np.where(hard, rng.uniform(0.5, 0.65, n), rng.uniform(0.8, 1.0, n))
    proba = np.where(y == 1, p_right, 1 - p_right)
    proba = np.where(model_right, proba, 1 - proba)
    if human_good_when_unsure:
        human_right = np.where(hard, rng.random(n) < 0.9, rng.random(n) < 0.85)
    else:
        human_right = rng.random(n) < 0.6
    human = np.where(human_right, y, 1 - y)
    return y, human, proba, hard


# ------------------------------------------------------------------ helpers


def test_mcnemar_matches_binomtest():
    m = np.array([1, 1, 1, 0, 0, 1, 0, 1], bool)
    h = np.array([1, 0, 0, 1, 0, 0, 0, 1], bool)
    # model-only = 3, human-only = 1
    assert mcnemar_exact(m, h) == pytest.approx(binomtest(1, 4, 0.5).pvalue)
    assert mcnemar_exact(m, m) == 1.0


def test_deferral_curve_exact_small_case():
    m = np.array([0, 1, 1, 1], bool)
    h = np.array([1, 0, 1, 1], bool)
    conf = np.array([0.1, 0.2, 0.9, 0.8])
    rates = np.array([0.0, 0.25, 0.5, 1.0])
    team = deferral_curve(m, h, conf, rates)
    # 0: model 3/4; 25%: defer row0 -> 4/4; 50%: defer rows 0,1 -> 3/4; all: human 3/4
    np.testing.assert_allclose(team, [0.75, 1.0, 0.75, 0.75])
    np.testing.assert_allclose(oracle_curve(m, h, rates), [0.75, 1.0, 1.0, 1.0])


def test_deferral_curve_endpoints_and_oracle_bound():
    y, human, proba, _ = _team(500, seed=1)
    m = (proba >= 0.5) == y
    h = human == y
    conf = np.maximum(proba, 1 - proba)
    rates = np.linspace(0, 1, 11)
    team = deferral_curve(m, h, conf, rates)
    assert team[0] == pytest.approx(m.mean())
    assert team[-1] == pytest.approx(h.mean())
    assert np.all(team <= oracle_curve(m, h, rates) + 1e-12)


def test_ties_are_not_broken_by_row_order():
    # All confidences tied: model-right rows first would bias a stable sort.
    m = np.array([1] * 50 + [0] * 50, bool)
    h = ~m
    conf = np.ones(100)
    vals = [
        deferral_curve(m, h, conf, np.array([0.5]), np.random.default_rng(s))[0] for s in range(200)
    ]
    assert np.mean(vals) == pytest.approx(0.5, abs=0.02)


def test_routing_auc_direction():
    m = np.array([1, 1, 1, 0, 0, 0], bool)
    h = ~m
    conf = np.array([0.9, 0.8, 0.85, 0.1, 0.2, 0.3])  # human wins are low-confidence
    auc, p, nd = routing_auc(m, h, conf)
    assert auc == pytest.approx(1.0)
    assert nd == 6 and p < 0.1
    auc2, _, _ = routing_auc(m, h, -conf)
    assert auc2 == pytest.approx(0.0)
    assert np.isnan(routing_auc(m, m, conf)[0])


# ------------------------------------------------------------------ audit


def test_complementary_team_defers_hard_cases():
    y, human, proba, hard = _team()
    rep = DeferralAudit(n_boot=200).fit(y, human, model_proba=proba)
    assert rep.oracle_accuracy > max(rep.model_accuracy, rep.human_accuracy)
    assert rep.routing_auc > 0.7 and rep.routing_pvalue < 1e-6
    p = rep.policy
    assert p["available"]
    assert p["gain_ci"][0] > 0
    assert 0.15 < p["defer_rate"] < 0.45  # roughly the 30% hard rows
    kinds = {f.kind for f in rep.findings}
    assert "deferral_helps" in kinds
    assert rep.verdict.startswith("defer")
    # the team curve beats random deferral somewhere in the middle
    mid = rep.curve[(rep.curve.defer_rate > 0.2) & (rep.curve.defer_rate < 0.4)]
    assert (mid["team"] > mid["random"]).all()
    assert (rep.curve["team_lo"] <= rep.curve["team"] + 1e-12).all()
    assert (rep.curve["team_hi"] >= rep.curve["team"] - 1e-12).all()


def test_weak_human_means_no_deferral():
    y, human, proba, _ = _team(human_good_when_unsure=False, seed=3)
    rep = DeferralAudit(n_boot=200).fit(y, human, model_proba=proba)
    assert rep.policy["best_single"] == "model"
    assert rep.policy["gain_ci"][0] <= 0
    assert "deferral_helps" not in {f.kind for f in rep.findings}
    assert rep.verdict == "no deferral: use the model alone"
    assert "model_better" in {f.kind for f in rep.findings}


def test_defer_cost_shrinks_deferral():
    y, human, proba, _ = _team(seed=4)
    cheap = DeferralAudit(n_boot=50).fit(y, human, model_proba=proba)
    dear = DeferralAudit(n_boot=50, defer_cost=0.3).fit(y, human, model_proba=proba)
    assert dear.policy["defer_rate"] < cheap.policy["defer_rate"]
    np.testing.assert_allclose(
        dear.curve["utility"], dear.curve["team"] - 0.3 * dear.curve["defer_rate"]
    )


def test_cross_fitted_gain_is_not_in_sample_max():
    # Pure-noise confidence: in-sample max of the curve is optimistic, cross-fit should not be.
    rng = np.random.default_rng(5)
    n = 2000
    y = rng.integers(0, 2, n)
    model = np.where(rng.random(n) < 0.8, y, 1 - y)
    human = np.where(rng.random(n) < 0.8, y, 1 - y)
    conf = rng.random(n)
    rep = DeferralAudit(n_boot=200).fit(y, human, model, confidence=conf)
    in_sample_gain = rep.curve["team"].max() - max(rep.model_accuracy, rep.human_accuracy)
    assert in_sample_gain > 0
    assert rep.policy["gain"] < in_sample_gain
    assert rep.policy["gain_ci"][0] < 0 < rep.policy["gain_ci"][1] + 0.01
    assert "confidence_uninformative" in {f.kind for f in rep.findings}


def test_agreement_table_and_no_headroom():
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0] * 10)
    model = y.copy()
    model[:16] = 1 - model[:16]
    rep = DeferralAudit(n_boot=20).fit(y, model.copy(), model)  # identical mistakes
    t = rep.agreement.set_index("cell")["n"]
    assert t["both_wrong"] == 16 and t["both_right"] == 64
    assert t["model_only"] == 0 and t["human_only"] == 0
    assert t.sum() == rep.n
    assert rep.oracle_accuracy == pytest.approx(0.8)
    assert "no_headroom" in {f.kind for f in rep.findings}
    assert not rep.policy["available"]
    assert "team" not in rep.curve.columns
    assert rep.verdict.startswith("no headroom")


def test_groups_flag_reversal():
    rng = np.random.default_rng(6)
    n = 4000
    y = rng.integers(0, 2, n)
    g = np.where(rng.random(n) < 0.25, "night", "day")
    model_acc = np.where(g == "night", 0.6, 0.92)
    human_acc = np.where(g == "night", 0.85, 0.8)
    model = np.where(rng.random(n) < model_acc, y, 1 - y)
    human = np.where(rng.random(n) < human_acc, y, 1 - y)
    rep = DeferralAudit(n_boot=50).fit(
        y, human, model, confidence=rng.random(n), groups=pd.Series(g)
    )
    bg = rep.by_group.set_index("group")
    assert bg.loc["night", "better"] == "human"
    assert bg.loc["day", "better"] == "model"
    assert {"defer_rate", "team_accuracy", "pvalue_adj"} <= set(bg.columns)
    rev = [f for f in rep.findings if f.kind == "group_reversal"]
    assert len(rev) == 1 and rev[0].details["group"] == "night"


def test_reliance_rates():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    model = np.array([1, 1, 0, 0, 0, 0, 1, 1])  # wrong on rows 2,3,6,7
    human = np.array([1, 0, 0, 1, 0, 0, 1, 0])
    rep = DeferralAudit(n_boot=20, advised=True).fit(y, human, model)
    r = rep.reliance
    # model wrong rows 2,3,6,7 -> human agreed on 2,6 -> 0.5
    assert r["over_reliance"] == pytest.approx(0.5)
    # model right rows 0,1,4,5 -> human disagreed on 1 -> 0.25
    assert r["under_reliance"] == pytest.approx(0.25)
    # disagreements rows 1,3,7 -> human right on 3,7
    assert r["override_success"] == pytest.approx(2 / 3)
    assert r["agreement"] == pytest.approx(5 / 8)


def test_over_reliance_finding_only_when_advised():
    rng = np.random.default_rng(7)
    n = 1000
    y = rng.integers(0, 2, n)
    model = np.where(rng.random(n) < 0.8, y, 1 - y)
    human = np.where(rng.random(n) < 0.9, model, 1 - model)  # mostly copies the model
    adv = DeferralAudit(n_boot=20, advised=True).fit(y, human, model)
    assert "over_reliance" in {f.kind for f in adv.findings}
    plain = DeferralAudit(n_boot=20).fit(y, human, model)
    assert "over_reliance" not in {f.kind for f in plain.findings}


def test_multiclass_proba_with_classes():
    rng = np.random.default_rng(8)
    n = 600
    classes = np.array(["a", "b", "c"])
    y = classes[rng.integers(0, 3, n)]
    proba = rng.dirichlet(np.ones(3), n)
    human = y.copy()
    rep = DeferralAudit(n_boot=20).fit(y, human, model_proba=proba, classes=classes)
    assert rep.human_accuracy == 1.0
    assert rep.model_accuracy == pytest.approx(np.mean(classes[proba.argmax(1)] == y))
    assert rep.policy["best_single"] == "human"


def test_summary_and_json_roundtrip():
    y, human, proba, _ = _team(800, seed=9)
    g = np.where(np.arange(800) % 2, "x", "y")
    rep = DeferralAudit(n_boot=30, advised=True).fit(y, human, model_proba=proba, groups=g)
    s = rep.summary()
    assert "Deferral audit" in s and "Verdict" in s and "cross-fitted" in s
    d = json.loads(rep.to_json())
    assert d["n"] == 800
    assert len(d["curve"]) == 21
    assert d["policy"]["available"] is True
    assert {"agreement", "by_group", "reliance", "findings"} <= set(d)


def test_deterministic_with_seed():
    y, human, proba, _ = _team(500, seed=10)
    a = DeferralAudit(n_boot=30, random_state=1).fit(y, human, model_proba=proba)
    b = DeferralAudit(n_boot=30, random_state=1).fit(y, human, model_proba=proba)
    assert a.to_json() == b.to_json()


@pytest.mark.parametrize(
    "kwargs",
    [{"n_rates": 1}, {"defer_cost": -0.1}, {"n_folds": 1}, {"n_boot": 0}, {"alpha": 1.5}],
)
def test_bad_params(kwargs):
    with pytest.raises(ValueError):
        DeferralAudit(**kwargs)


def test_bad_inputs():
    a = DeferralAudit(n_boot=5)
    y = np.array([0, 1, 1, 0])
    with pytest.raises(ValueError, match="required"):
        a.fit(y, y)
    with pytest.raises(ValueError, match="not both"):
        a.fit(y, y, y, model_proba=np.full(4, 0.5))
    with pytest.raises(ValueError, match="length"):
        a.fit(y, y[:3], y)
    with pytest.raises(ValueError, match="confidence"):
        a.fit(y, y, y, confidence=[0.1, np.nan, 0.2, 0.3])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        a.fit(y, y, model_proba=np.array([0.1, 1.2, 0.3, 0.4]))
    with pytest.raises(ValueError, match="classes"):
        a.fit(y, y, model_proba=np.full((4, 3), 1 / 3), classes=[0, 1])
    with pytest.raises(ValueError, match="no rows"):
        a.fit([], [], [])
    with pytest.raises(ValueError, match="groups"):
        a.fit(y, y, y, groups=[1, 2])
