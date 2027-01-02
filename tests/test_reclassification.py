"""Tests for ml_xray.reclassification (DeLong / NRI / IDI / reclassification calibration)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from ml_xray.reclassification import (
    Reclassification,
    delong_test,
    idi,
    nri,
    risk_categories,
)


def _data(n: int = 4000, seed: int = 0):
    """Baseline uses x1 only; the candidate adds an informative x2 (true model)."""
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y = (rng.random(n) < expit(-2 + x1 + 0.8 * x2)).astype(int)
    po = expit(-1.9 + 0.9 * x1)
    pn = expit(-2 + x1 + 0.8 * x2)
    return y, po, pn, rng


def _kinds(report):
    return {f.kind for f in report.findings}


# --------------------------------------------------------------------------- #
# Closed-form helpers
# --------------------------------------------------------------------------- #


def test_delong_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    a = np.round(rng.random(300) + 0.3 * y, 1)  # heavy ties
    b = np.round(rng.random(300) + 0.6 * y, 2)
    r = delong_test(y, a, b)
    assert r["auc_a"] == pytest.approx(roc_auc_score(y, a), abs=1e-12)
    assert r["auc_b"] == pytest.approx(roc_auc_score(y, b), abs=1e-12)
    assert r["diff"] == pytest.approx(r["auc_b"] - r["auc_a"])
    assert r["lo"] < r["diff"] < r["hi"]


def test_delong_variance_matches_bootstrap():
    y, po, pn, rng = _data(n=1500, seed=2)
    r = delong_test(y, po, pn)
    diffs = []
    for _ in range(400):
        i = rng.integers(0, len(y), len(y))
        diffs.append(roc_auc_score(y[i], pn[i]) - roc_auc_score(y[i], po[i]))
    assert r["se_diff"] == pytest.approx(np.std(diffs), rel=0.15)
    # Single-AUC SE too.
    a_boot = [
        roc_auc_score(y[i], po[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(300))
    ]
    assert r["se_a"] == pytest.approx(np.std(a_boot), rel=0.15)


def test_delong_identical_scores_have_zero_difference():
    y, po, _, _ = _data(n=500)
    r = delong_test(y, po, po)
    assert r["diff"] == 0 and r["se_diff"] == pytest.approx(0, abs=1e-12)
    assert r["p_value"] == 1.0


def test_delong_null_rejection_rate_near_alpha():
    # Two exchangeable noisy readings of the same signal: equal true AUC.
    rng = np.random.default_rng(3)
    rej = 0
    sims = 300
    for _ in range(sims):
        n = 300
        s = rng.normal(size=n)
        y = (rng.random(n) < expit(s)).astype(int)
        a = s + rng.normal(size=n)
        b = s + rng.normal(size=n)
        rej += delong_test(y, a, b)["p_value"] < 0.05
    assert 0.02 <= rej / sims <= 0.09


def test_delong_needs_both_classes():
    with pytest.raises(ValueError):
        delong_test([1, 1, 1, 0], [0.1, 0.2, 0.3, 0.4], [0.2, 0.3, 0.4, 0.5])


def test_risk_categories_boundaries():
    cat = risk_categories([0.0, 0.049, 0.05, 0.19, 0.2, 0.9], (0.05, 0.2))
    assert cat.tolist() == [0, 0, 1, 1, 2, 2]


def test_nri_hand_computed():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0])
    po = np.array([0.10, 0.10, 0.30, 0.30, 0.10, 0.30, 0.30, 0.02, 0.10])
    pn = np.array([0.30, 0.10, 0.10, 0.40, 0.02, 0.10, 0.30, 0.10, 0.12])
    r = nri(y, po, pn, cutoffs=(0.05, 0.2))
    # events: up 1 (0.1->0.3), down 1 (0.3->0.1), same 2 -> 0
    assert r["event"] == pytest.approx(0.0)
    # non-events: down 2 (0.1->0.02, 0.3->0.1), up 1 (0.02->0.1) -> (2-1)/5
    assert r["nonevent"] == pytest.approx(0.2)
    assert r["total"] == pytest.approx(0.2)
    # Pencina variance for the event side: (0.25 + 0.25 - 0) / 4
    assert r["se_event"] == pytest.approx(np.sqrt(0.5 / 4))
    c = nri(y, po, pn)  # continuous: any change counts
    # events: up 2 (0.1->0.3, 0.3->0.4), down 1 -> 1/4
    assert c["event"] == pytest.approx(0.25)
    # non-events: down 2, up 2 (0.02->0.1, 0.1->0.12), same 1 -> 0
    assert c["nonevent"] == pytest.approx(0.0)


def test_idi_hand_computed():
    y = np.array([1, 1, 0, 0])
    po = np.array([0.6, 0.4, 0.4, 0.2])
    pn = np.array([0.8, 0.6, 0.3, 0.1])
    r = idi(y, po, pn)
    assert r["slope_old"] == pytest.approx(0.5 - 0.3)
    assert r["slope_new"] == pytest.approx(0.7 - 0.2)
    assert r["idi"] == pytest.approx(0.3)
    assert r["relative_idi"] == pytest.approx(1.5)


# --------------------------------------------------------------------------- #
# Analyzer
# --------------------------------------------------------------------------- #


def test_informative_candidate_improves():
    y, po, pn, _ = _data()
    rep = Reclassification(n_boot=300).fit(y, po, pn)
    kinds = _kinds(rep)
    assert rep.verdict == "improves"
    assert {"auc_improved", "brier_improved", "log_loss_improved"} <= kinds
    assert {"nri_event_gain", "nri_nonevent_gain"} <= kinds
    assert "nri_without_score_gain" not in kinds
    # The correct (candidate) model is calibrated within cells; the baseline is not.
    assert rep.calibration.loc["candidate", "q_value"] > 0.05
    assert rep.calibration.loc["baseline", "q_value"] < 0.05
    assert (rep.reclassified["closer"] == "candidate").all()
    assert (rep.reclassified["q_candidate"] > 0.05).all()
    # Bootstrap CIs bracket the point estimates.
    t = rep.nri.loc[("categorical", "total")]
    assert t["lo"] < t["estimate"] < t["hi"]
    assert rep.idi["lo"] < rep.idi["idi"] < rep.idi["hi"]


def test_nri_bootstrap_ci_matches_pencina_se():
    y, po, pn, _ = _data(n=3000, seed=5)
    rep = Reclassification(n_boot=600).fit(y, po, pn)
    for kind in ("categorical", "continuous"):
        r = rep.nri.loc[(kind, "total")]
        assert (r["hi"] - r["lo"]) / (2 * 1.96) == pytest.approx(r["se"], rel=0.2)
    width = (rep.idi["hi"] - rep.idi["lo"]) / (2 * 1.96)
    assert width == pytest.approx(rep.idi["se"], rel=0.2)


def test_spread_out_candidate_flags_nri_without_score_gain():
    # Same ranking, probabilities stretched: AUC unchanged, NRI/IDI "improve",
    # proper scores get worse.
    y, po, _, _ = _data()
    stretched = expit(2.5 * logit(po) + 2)
    rep = Reclassification(n_boot=200).fit(y, po, stretched)
    kinds = _kinds(rep)
    assert rep.auc.loc["difference", "estimate"] == pytest.approx(0, abs=1e-12)
    assert "auc_improved" not in kinds and "auc_worse" not in kinds
    assert "nri_without_score_gain" in kinds
    assert {"brier_worse", "log_loss_worse"} <= kinds
    assert rep.verdict == "worse"
    cand = [
        f
        for f in rep.findings
        if f.kind == "reclassified_miscalibrated" and f.details["model"] == "candidate"
    ]
    assert cand, "candidate should be wrong on the rows it moved"


def test_nri_only_verdict_for_mild_stretch():
    # A mild stretch keeps the ranking (AUC identical) and earns continuous NRI
    # on both sides, while neither proper score moves significantly.
    y, po, _, _ = _data()
    nudged = expit(1.15 * logit(po) + 0.25)
    rep = Reclassification(cutoffs=None, n_boot=100).fit(y, po, nudged)
    assert rep.auc.loc["difference", "estimate"] == pytest.approx(0, abs=1e-12)
    assert {"nri_event_gain", "nri_nonevent_gain", "nri_without_score_gain"} <= _kinds(rep)
    assert rep.verdict == "nri_only"


def test_equal_models_no_findings():
    y, po, _, _ = _data(n=1000)
    rep = Reclassification(n_boot=100).fit(y, po, po.copy())
    assert rep.verdict == "no_difference"
    assert not [f for f in rep.findings if f.kind.startswith(("auc", "nri", "brier", "log"))]
    assert rep.reclassified.empty  # nobody moved


def test_tables_are_consistent():
    y, po, pn, _ = _data(n=2000)
    rep = Reclassification(cutoffs=(0.1, 0.3), n_boot=50).fit(y, po, pn)
    ev, ne, al = rep.tables["events"], rep.tables["nonevents"], rep.tables["all"]
    assert ev.to_numpy().sum() == y.sum()
    assert ne.to_numpy().sum() == (1 - y).sum()
    assert (ev + ne).equals(al)
    assert list(ev.index) == ["<0.1", "0.1-0.3", ">=0.3"]
    assert rep.cells["n"].sum() == len(y)
    expected = np.bincount(risk_categories(po, (0.1, 0.3)), minlength=3)
    assert al.sum(axis=1).tolist() == expected.tolist()
    # Categorical event NRI equals the table's upper minus lower triangle share.
    t = ev.to_numpy()
    up, down = np.triu(t, 1).sum(), np.tril(t, -1).sum()
    est = rep.nri.loc[("categorical", "event"), "estimate"]
    assert est == pytest.approx((up - down) / y.sum())


def test_group_where_candidate_is_worse():
    y, po, pn, rng = _data()
    g = np.where(rng.random(len(y)) < 0.5, "a", "b")
    bad = pn.copy()
    m = g == "b"
    bad[m] = rng.permutation(pn[m])  # candidate is noise in group b
    rep = Reclassification(n_boot=100).fit(y, po, bad, groups=g)
    flagged = [f.details["group"] for f in rep.findings if f.kind == "group_auc_worse"]
    assert flagged == ["b"]
    assert rep.groups.loc["a", "diff"] > 0


def test_small_groups_skipped():
    y, po, pn, _ = _data(n=1000)
    g = np.array(["big"] * 990 + ["tiny"] * 10)
    rep = Reclassification(n_boot=50).fit(y, po, pn, groups=g)
    assert list(rep.groups.index) == ["big"]


def test_no_cutoffs_continuous_only():
    y, po, pn, _ = _data(n=1000)
    rep = Reclassification(cutoffs=None, n_boot=50).fit(y, po, pn)
    assert set(rep.nri["kind"]) == {"continuous"}
    assert rep.tables == {} and rep.cells.empty and rep.calibration.empty
    assert "NRI continuous" in rep.summary()


def test_pos_label_bool_and_two_column_proba():
    y, po, pn, _ = _data(n=800)
    labels = np.where(y == 1, "sick", "well")
    a = Reclassification(n_boot=50).fit(y, po, pn)
    b = Reclassification(n_boot=50).fit(
        labels, np.column_stack([1 - po, po]), np.column_stack([1 - pn, pn]), pos_label="sick"
    )
    c = Reclassification(n_boot=50).fit(y.astype(bool), po, pn)
    assert a.auc.equals(b.auc) and a.auc.equals(c.auc)
    assert a.nri["estimate"].equals(b.nri["estimate"])


def test_deterministic_given_seed():
    y, po, pn, _ = _data(n=800)
    a = Reclassification(n_boot=80, random_state=7).fit(y, po, pn)
    b = Reclassification(n_boot=80, random_state=7).fit(y, po, pn)
    assert a.nri.equals(b.nri)


def test_json_and_summary():
    y, po, pn, rng = _data(n=1200)
    g = rng.choice(["x", "y"], len(y))
    rep = Reclassification(n_boot=50).fit(y, po, pn, groups=g)
    d = json.loads(rep.to_json())
    assert d["verdict"] == rep.verdict
    assert {"auc", "nri", "idi", "scores", "tables", "cells", "findings"} <= set(d)
    assert {"kind", "component", "estimate"} <= set(d["nri"][0])
    s = rep.summary()
    assert "DeLong" in s and "NRI categorical" in s and "verdict" in s


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cutoffs": (0.3, 0.1)},
        {"cutoffs": (0.0, 0.5)},
        {"cutoffs": ()},
        {"alpha": 1.5},
        {"n_boot": 0},
    ],
)
def test_bad_params(kwargs):
    with pytest.raises(ValueError):
        Reclassification(**kwargs)


def test_bad_inputs():
    y, po, pn, _ = _data(n=100)
    rc = Reclassification(n_boot=10)
    with pytest.raises(ValueError):
        rc.fit(y, po, pn[:-1])
    with pytest.raises(ValueError):
        rc.fit(y, po, pn * 2)
    with pytest.raises(ValueError):
        rc.fit(y + 1, po, pn)
    with pytest.raises(ValueError):
        rc.fit(np.zeros_like(y), po, pn)
    with pytest.raises(ValueError):
        rc.fit(y, po, pn, groups=np.zeros(5))


def test_plot_smoke():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y, po, pn, _ = _data(n=300)
    rep = Reclassification(n_boot=20).fit(y, po, pn)
    ax = rep.plot(y, po, pn)
    assert ax.get_xlabel() == "baseline risk"
    plt.close("all")
