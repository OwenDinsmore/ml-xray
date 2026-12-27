"""Tests for ml_xray.pairwise (Bradley-Terry ratings and judge diagnostics)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ml_xray.lint.base import Severity
from ml_xray.pairwise import ELO_SCALE, PairwiseEval, bradley_terry, normalize_outcomes


def _battles(strength, n, gamma=0.0, seed=0, tie_band=0.0):
    rng = np.random.default_rng(seed)
    k = len(strength)
    names = np.array([f"m{i}" for i in range(k)])
    i = rng.integers(0, k, n)
    j = (i + rng.integers(1, k, n)) % k
    p = 1 / (1 + np.exp(-(np.asarray(strength)[i] - np.asarray(strength)[j] + gamma)))
    u = rng.random(n)
    w = np.where(u < p, "a", "b").astype(object)
    if tie_band:
        w[np.abs(u - p) < tie_band] = "tie"
    return names[i], names[j], w


def _checks(report, severity=None):
    return [f for f in report.findings if severity is None or f.severity == severity]


# --------------------------------------------------------------------------- #
def test_recovers_strengths_and_order():
    true = np.array([1.2, 0.6, 0.0, -0.6, -1.2])
    a, b, w = _battles(true, 20000, seed=1)
    r = PairwiseEval(n_boot=100, scale="logit").fit(a, b, w).report()
    assert list(r.models.index) == ["m0", "m1", "m2", "m3", "m4"]
    est = r.models.loc[[f"m{i}" for i in range(5)], "rating"].to_numpy()
    assert np.allclose(est, true - true.mean(), atol=0.08)
    assert np.isclose(r.models["rating"].sum(), 0.0, atol=1e-6)
    assert (r.models["ci_low"] < r.models["rating"]).all()
    assert (r.models["ci_high"] > r.models["rating"]).all()
    assert r.models.iloc[0]["p_best"] == 1.0
    assert (r.models["rank_low"] == r.models["rank"]).all()
    # model SEs match bootstrap spread
    assert np.allclose(
        r.models["se"], (r.models["ci_high"] - r.models["ci_low"]) / (2 * 1.96), rtol=0.4
    )
    assert not _checks(r, Severity.ERROR)


def test_elo_scale_and_base():
    a, b, w = _battles([0.5, -0.5], 5000, seed=2)
    logit = PairwiseEval(n_boot=0, scale="logit").fit(a, b, w).report().models["rating"]
    elo = PairwiseEval(n_boot=0, base=1500).fit(a, b, w).report().models["rating"]
    assert np.allclose(elo, logit * ELO_SCALE + 1500)


def test_position_effect_recovered_and_flagged():
    a, b, w = _battles([0.5, 0.0, -0.5, 0.2], 20000, gamma=0.4, seed=3)
    r = PairwiseEval(n_boot=20).fit(a, b, w).report()
    assert abs(r.position["effect"] - 0.4) < 0.06
    assert r.position["p_value"] < 1e-6
    assert r.position["first_slot_win_prob"] > 0.58
    assert any("position bias" in f.message for f in r.findings)


def test_no_position_effect_not_flagged():
    a, b, w = _battles([0.5, 0.0, -0.5], 6000, gamma=0.0, seed=4)
    r = PairwiseEval(n_boot=20).fit(a, b, w).report()
    assert r.position["p_value"] > 0.01
    assert not any("position bias" in f.message for f in r.findings)
    off = PairwiseEval(n_boot=0, position_effect=False).fit(a, b, w).report()
    assert "effect" not in off.position


def test_position_confound_is_separated_from_strength():
    # equal models, every verdict tilted toward slot A: the tilt goes into the
    # position effect, not into the ratings
    rng = np.random.default_rng(5)
    true = {"x": 0.0, "y": 0.0, "z": 0.0}
    rows = []
    for _ in range(9000):
        m1, m2 = rng.choice(list(true), 2, replace=False)
        p = 1 / (1 + np.exp(-(true[m1] - true[m2] + 0.5)))
        rows.append((m1, m2, "a" if rng.random() < p else "b"))
    a, b, w = map(np.array, zip(*rows))
    r = PairwiseEval(n_boot=0, scale="logit").fit(a, b, w).report()
    assert np.allclose(r.models["rating"], 0.0, atol=0.08)
    assert abs(r.position["effect"] - 0.5) < 0.08


def test_disconnected_graph_error():
    a = np.array(["a", "b"] * 50 + ["c", "d"] * 50)
    b = np.array(["b", "a"] * 50 + ["d", "c"] * 50)
    w = np.array(["a", "b", "a", "a"] * 50)
    r = PairwiseEval(n_boot=10).fit(a, b, w).report()
    assert len(r.components) == 2
    assert sorted(map(sorted, r.components)) == [["a", "b"], ["c", "d"]]
    errs = _checks(r, Severity.ERROR)
    assert errs and "disconnected" in errs[0].message
    assert r.models["component"].nunique() == 2


def test_intransitive_triad_detected_and_misfit():
    rng = np.random.default_rng(6)
    edges = [("rock", "scissors"), ("scissors", "paper"), ("paper", "rock")]
    a, b, w = [], [], []
    for win, lose in edges:
        for _ in range(300):
            if rng.random() < 0.5:
                a.append(win), b.append(lose), w.append("a" if rng.random() < 0.8 else "b")
            else:
                a.append(lose), b.append(win), w.append("b" if rng.random() < 0.8 else "a")
    r = PairwiseEval(n_boot=20).fit(a, b, w).report()
    assert len(r.triads) == 1
    t = r.triads.iloc[0]
    assert {t.a, t.b, t.c} == {"rock", "paper", "scissors"}
    assert t.p_value < 1e-6
    assert any("intransitive" in f.message for f in r.findings)
    # a single rating can't explain an 80/20 cycle: all pairs misfit
    assert (r.pairs["q_value"] < 0.001).all()
    assert any("don't fit a single rating" in f.message for f in r.findings)


def test_transitive_data_has_no_triads():
    a, b, w = _battles([1.0, 0.0, -1.0, -2.0], 8000, seed=7)
    r = PairwiseEval(n_boot=10).fit(a, b, w).report()
    assert r.triads.empty
    assert (r.pairs["q_value"] > 0.01).all()


def test_ties_count_half_and_tie_rate():
    a = np.array(["p", "q"] * 100)
    b = np.array(["q", "p"] * 100)
    w = np.array(["tie"] * 200)
    r = PairwiseEval(n_boot=10).fit(a, b, w).report()
    assert np.allclose(r.models["rating"], 1000.0, atol=1e-6)
    assert np.allclose(r.models["tie_rate"], 1.0)
    assert np.allclose(r.win_matrix.loc["p", "q"], 0.5)
    assert r.count_matrix.loc["p", "q"] == 200


def test_undefeated_model_stays_finite():
    a = np.array(["champ"] * 60 + ["x"] * 60)
    b = np.array(["x"] * 60 + ["y"] * 60)
    w = np.array(["a"] * 60 + ["a"] * 30 + ["b"] * 30)
    r = PairwiseEval(n_boot=20).fit(a, b, w).report()
    assert np.isfinite(r.models["rating"]).all()
    assert r.models.index[0] == "champ"


def test_order_swap_consistency():
    rng = np.random.default_rng(8)
    rows_good, rows_slot = [], []
    for item in range(60):
        m1, m2 = ("u", "v") if rng.random() < 0.5 else ("v", "w")
        better = m1
        # a consistent judge: same winner in both orders
        rows_good += [(item, m1, m2, "a" if better == m1 else "b")]
        rows_good += [(item, m2, m1, "b" if better == m1 else "a")]
        # a slot-following judge: always picks the first slot
        rows_slot += [(item, m1, m2, "a"), (item, m2, m1, "a")]
    it, a, b, w = map(np.array, zip(*rows_good))
    good = PairwiseEval(n_boot=0).fit(a, b, w, item=it).report()
    assert good.consistency["n_pairs"] == 60
    assert good.consistency["consistent_rate"] == 1.0
    it, a, b, w = map(np.array, zip(*rows_slot))
    slot = PairwiseEval(n_boot=0).fit(a, b, w, item=it).report()
    assert slot.consistency["consistent_rate"] == 0.0
    assert slot.consistency["same_slot_share"] == 1.0
    assert any("order is swapped" in f.message for f in slot.findings)


def test_inter_judge_agreement_and_outlier_judge():
    rng = np.random.default_rng(9)
    rows = []
    for item in range(120):
        m1, m2 = rng.choice(["a1", "a2", "a3", "a4"], 2, replace=False)
        truth = rng.choice(["a", "b"])
        for jd in ["h1", "h2", "h3", "h4"]:
            rows.append((item, jd, m1, m2, truth))
        rows.append((item, "noisy", m1, m2, rng.choice(["a", "b", "tie"])))
    it, jd, a, b, w = map(np.array, zip(*rows))
    r = PairwiseEval(n_boot=0).fit(a, b, w, item=it, judge=jd).report()
    assert r.agreement["n_items"] == 120
    assert r.agreement["n_judges"] == 5
    assert 0.5 < r.agreement["fleiss_kappa"] < 0.95
    j = r.judges.set_index("judge")
    assert (j.loc[["h1", "h2", "h3", "h4"], "loo_agreement"] == 1.0).all()
    assert j.loc["noisy", "loo_agreement"] < 0.6
    assert any("judge noisy" in f.message for f in r.findings)

    clean = [row for row in rows if row[1] != "noisy"]
    it, jd, a, b, w = map(np.array, zip(*clean))
    r2 = PairwiseEval(n_boot=0).fit(a, b, w, item=it, judge=jd).report()
    assert r2.agreement["fleiss_kappa"] == pytest.approx(1.0)
    assert r2.agreement["raw_agreement"] == pytest.approx(1.0)


def test_item_clustered_bootstrap_is_wider_for_repeated_items():
    a0, b0, w0 = _battles([0.3, 0.0, -0.3], 600, seed=10)
    # every battle repeated 10 times on the same item: no new evidence
    a, b, w = np.repeat(a0, 10), np.repeat(b0, 10), np.repeat(w0, 10)
    item = np.repeat(np.arange(600), 10)
    rows = PairwiseEval(n_boot=200).fit(a, b, w).report().models
    clus = PairwiseEval(n_boot=200).fit(a, b, w, item=item).report().models
    width_rows = (rows["ci_high"] - rows["ci_low"]).mean()
    width_clus = (clus["ci_high"] - clus["ci_low"]).mean()
    assert width_clus > 2.5 * width_rows


def test_leader_not_clear_info():
    a, b, w = _battles([0.02, 0.0, -1.0], 1500, seed=11)
    r = PairwiseEval(n_boot=100).fit(a, b, w).report()
    assert r.models.iloc[0]["p_best"] < 0.95
    assert r.models.iloc[0]["rank_high"] >= 2
    assert any("not clearly best" in f.message for f in r.findings)
    assert 0 < r.p_stronger.iloc[0, 1] < 1


def test_normalize_outcomes_aliases():
    s = normalize_outcomes(
        ["a", "B", "tie", "tie (bothbad)", "model_a", 1, 0.5, "0", "zeta", None, "foo", "draw"],
        model_a=["x"] * 8 + ["zeta", "x", "x", "x"],
        model_b=["y"] * 12,
    )
    expected = [1, 0, 0.5, 0.5, 1, 1, 0.5, 0, 1, np.nan, np.nan, 0.5]
    assert np.allclose(s, expected, equal_nan=True)


def test_drops_bad_rows_and_validates():
    a = ["m1", "m1", "m2", "m3", "m1"]
    b = ["m2", "m1", "m3", "m1", "m3"]
    w = ["a", "a", "?", "b", "m3"]
    r = PairwiseEval(n_boot=0, min_model_battles=5).fit(a, b, w).report()
    assert r.n_battles == 3 and r.n_dropped == 2
    assert any("fewer than 5 battles" in f.message for f in r.findings)
    with pytest.raises(ValueError):
        PairwiseEval().fit(["a"], ["b", "c"], ["a"])
    with pytest.raises(ValueError):
        PairwiseEval().fit(["a", "a"], ["a", "a"], ["a", "b"])
    with pytest.raises(ValueError):
        PairwiseEval().fit(["a"], ["b"], ["a"], item=[1, 2])
    with pytest.raises(ValueError):
        PairwiseEval(scale="glicko")
    with pytest.raises(RuntimeError):
        PairwiseEval().report()


def test_bradley_terry_helper_matches_evaluator():
    a, b, w = _battles([0.4, 0.1, -0.5], 3000, gamma=0.2, seed=12)
    bt = bradley_terry(a, b, w)
    ev = PairwiseEval(n_boot=0).fit(a, b, w).report().models
    assert np.allclose(bt.loc[ev.index, "rating"], ev["rating"])
    assert np.allclose(bt.loc[ev.index, "se"], ev["se"])
    assert bt.attrs["position_effect"] == pytest.approx(0.2, abs=0.1)


def test_reproducible_and_serialisable():
    a, b, w = _battles([0.4, 0.0, -0.4], 2000, seed=13, tie_band=0.05)
    item = np.arange(2000) % 400
    judge = np.where(np.arange(2000) % 2, "j1", "j2")
    r1 = PairwiseEval(n_boot=30, random_state=7).fit(a, b, w, item=item, judge=judge).report()
    r2 = PairwiseEval(n_boot=30, random_state=7).fit(a, b, w, item=item, judge=judge).report()
    assert r1.models.equals(r2.models)
    d = json.loads(json.dumps(r1.to_dict()))
    assert d["n_battles"] == 2000 and len(d["models"]) == 3
    md = r1.to_markdown()
    assert "## Pairwise evaluation" in md and "| 1 |" in md
    assert "leader" in r1.summary()
    assert (r1.models["tie_rate"] > 0).all()
    np.testing.assert_allclose(
        r1.models[["win_rate", "tie_rate", "loss_rate"]].sum(axis=1), 1.0, atol=1e-12
    )


def test_scales_to_many_battles():
    import time

    a, b, w = _battles(np.linspace(1, -1, 30), 200_000, seed=14)
    t0 = time.perf_counter()
    r = PairwiseEval(n_boot=50).fit(a, b, w).report()
    assert time.perf_counter() - t0 < 30
    assert len(r.models) == 30
    assert r.models.index[0] == "m0"
