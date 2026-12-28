"""Tests for ml_xray.decision (decision curve analysis / net benefit)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml_xray.decision import (
    DecisionCurve,
    contiguous_ranges,
    net_benefit,
    treat_all_net_benefit,
)


def _calibrated(n: int = 3000, seed: int = 0, slope: float = 1.5, icpt: float = -1.5):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    lin = icpt + slope * x
    p = 1 / (1 + np.exp(-lin))
    y = (rng.random(n) < p).astype(int)
    return y, p, lin, rng


def _kinds(report, model=None):
    return {f.kind for f in report.findings if model is None or f.model == model}


# --------------------------------------------------------------------------- #
# Closed-form helpers
# --------------------------------------------------------------------------- #


def test_net_benefit_hand_computed():
    y = np.array([1, 1, 0, 0, 0, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.6, 0.7, 0.2, 0.1, 0.3, 0.05, 0.4, 0.15, 0.25])
    # t = 0.5: act on 0.9 (TP), 0.6 (TP), 0.7 (FP) -> 2/10 - 1/10 * 1 = 0.1
    # t = 0.25: act on 0.9, 0.6, 0.7, 0.3, 0.4, 0.25 -> TP 3, FP 3; 3/10 - 3/10 * 1/3 = 0.2
    nb = net_benefit(y, p, [0.5, 0.25])
    np.testing.assert_allclose(nb, [0.1, 0.2])
    np.testing.assert_allclose(treat_all_net_benefit(0.3, [0.5, 0.25]), [0.3 - 0.7, 0.3 - 0.7 / 3])


def test_net_benefit_extremes_match_defaults():
    y, p, _, _ = _calibrated(500)
    t = np.array([0.1, 0.3])
    np.testing.assert_allclose(
        net_benefit(y, np.ones(len(y)), t), treat_all_net_benefit(y.mean(), t)
    )
    np.testing.assert_allclose(net_benefit(y, np.zeros(len(y)), t), 0.0)


def test_contiguous_ranges():
    t = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    assert contiguous_ranges(t, np.array([1, 1, 0, 1, 1], bool)) == [(0.1, 0.2), (0.4, 0.5)]
    assert contiguous_ranges(t, np.zeros(5, bool)) == []
    assert contiguous_ranges(t, np.ones(5, bool)) == [(0.1, 0.5)]


# --------------------------------------------------------------------------- #
# Analyzer
# --------------------------------------------------------------------------- #


def test_curves_match_closed_form_and_defaults():
    y, p, _, _ = _calibrated()
    rep = DecisionCurve(n_bootstrap=200).fit(y, p)
    c = rep.curves
    assert list(c["model"].unique()) == ["model"]
    np.testing.assert_allclose(c["net_benefit"], net_benefit(y, p, rep.curves["threshold"]))
    np.testing.assert_allclose(
        c["treat_all"], treat_all_net_benefit(y.mean(), rep.curves["threshold"])
    )
    assert (c["nb_lo"] <= c["net_benefit"] + 1e-12).all()
    assert (c["nb_hi"] >= c["net_benefit"] - 1e-12).all()
    np.testing.assert_allclose(c["standardized_nb"], c["net_benefit"] / y.mean())
    # Interventions avoided: (NB - NB_all) / odds * 100
    row = rep.at(0.2)
    assert row["interventions_avoided_per_100"] == pytest.approx(
        (row["net_benefit"] - row["treat_all"]) / 0.25 * 100
    )


def test_good_model_useful_noise_model_not():
    y, p, _, rng = _calibrated()
    noise = rng.random(len(y))
    rep = DecisionCurve(threshold_range=(0.05, 0.5), n_bootstrap=300).fit(
        y, {"good": p, "noise": noise}
    )
    assert any(lo <= 0.05 and hi >= 0.5 for lo, hi in rep.useful_ranges("good"))
    assert not rep.harmful_ranges("good")
    assert "not_useful" in _kinds(rep, "noise")
    assert "harmful" in _kinds(rep, "noise")
    ms = rep.model_summary.set_index("model")
    assert ms.loc["good", "p_best"] > 0.99
    assert ms.loc["good", "mean_gain_lo"] > 0 > ms.loc["noise", "mean_gain_hi"]
    cmp = rep.comparison.iloc[0]
    assert cmp["model_a"] == "good" and cmp["mean_diff"] > 0 and cmp["q_value"] < 0.05
    assert "model_better" in _kinds(rep, "good")


# Fixed seeds (deterministic). Over 100 fresh seeds the calibrated model drew
# miscalibrated_cutoff 6% / overstated_benefit 2% of the time at alpha=0.05.
@pytest.mark.parametrize("seed", [0, 1, 3])
def test_calibrated_model_raises_no_calibration_flags(seed):
    y, p, _, _ = _calibrated(seed=seed)
    rep = DecisionCurve(threshold_range=(0.05, 0.6), n_bootstrap=300, random_state=seed).fit(y, p)
    assert "overstated_benefit" not in _kinds(rep)
    assert "miscalibrated_cutoff" not in _kinds(rep)
    assert "harmful" not in _kinds(rep)


def test_overconfident_model_flagged():
    y, p, lin, _ = _calibrated(n=4000, seed=3)
    over = 1 / (1 + np.exp(-(2.5 * lin + 1.0)))  # too extreme and shifted up
    rep = DecisionCurve(threshold_range=(0.02, 0.5), n_bootstrap=300).fit(y, {"over": over})
    kinds = _kinds(rep, "over")
    assert "overstated_benefit" in kinds
    assert "miscalibrated_cutoff" in kinds
    assert "harmful" in kinds  # near t=0.02-0.06 treat-all beats the shifted model
    f = next(f for f in rep.findings if f.kind == "miscalibrated_cutoff")
    # Over-predicting model -> the better cutoff on its score is above t... or below at the
    # low end where it under-acts; either way it differs from t.
    assert f.detail["better_cutoff"] != pytest.approx(f.detail["threshold"])
    gap = rep.curves["calibration_gap"]
    assert (gap[rep.curves["threshold"].between(0.2, 0.5)] < 0).all()


def test_case_control_prevalence_reweighting():
    # Population prevalence ~ 0.1; evaluation set keeps all cases + 1/4 of controls.
    rng = np.random.default_rng(5)
    n = 20000
    x = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(-2.8 + 1.6 * x)))
    y = (rng.random(n) < p).astype(int)
    pop_prev = y.mean()
    t = np.array([0.05, 0.1, 0.2])
    pop_nb = net_benefit(y, p, t)
    keep = (y == 1) | (rng.random(n) < 0.25)
    ys, ps = y[keep], p[keep]
    naive = DecisionCurve(t, n_bootstrap=100, n_folds=0).fit(ys, ps)
    adj = DecisionCurve(t, prevalence=pop_prev, n_bootstrap=100, n_folds=0).fit(ys, ps)
    np.testing.assert_allclose(adj.curves["net_benefit"], pop_nb, atol=0.006)
    assert not np.allclose(naive.curves["net_benefit"], pop_nb, atol=0.006)
    assert adj.prevalence == pytest.approx(pop_prev)
    assert adj.sample_prevalence > pop_prev
    assert adj.curves["expected_nb"].isna().all()
    np.testing.assert_allclose(
        adj.curves["treat_all"], treat_all_net_benefit(pop_prev, t), rtol=1e-10
    )
    assert "re-weighted" in adj.summary()


def test_groups_flag_harm_in_one_group():
    y, p, lin, rng = _calibrated(n=4000, seed=7)
    g = np.where(rng.random(len(y)) < 0.5, "a", "b")
    # In group b the model's scores are reversed -> harmful there only.
    q = p.copy()
    q[g == "b"] = 1 - p[g == "b"]
    rep = DecisionCurve(threshold_range=(0.1, 0.4), n_bootstrap=300).fit(y, q, groups=g)
    assert rep.groups is not None
    assert set(rep.groups["group"]) == {"a", "b"}
    harm = [f for f in rep.findings if f.kind == "group_harm"]
    assert harm and all(f.detail["group"] == "b" for f in harm)
    ga = rep.groups[rep.groups.group == "a"]
    assert (ga["gain"] > 0).all()
    assert len(rep.groups) == 2 * 5  # five key thresholds by default


def test_small_groups_skipped_and_key_thresholds():
    y, p, _, _ = _calibrated(n=1000)
    g = np.array(["big"] * 970 + ["tiny"] * 30)
    rep = DecisionCurve(key_thresholds=[0.1, 0.3], n_bootstrap=100, min_group_size=50).fit(
        y, p, groups=pd.Series(g)
    )
    assert set(rep.groups["group"]) == {"big"}
    assert sorted(rep.groups["threshold"].unique()) == [0.1, 0.3]


def test_input_formats_agree():
    y, p, _, _ = _calibrated(n=800)
    a = DecisionCurve(n_bootstrap=100).fit(y, p)
    b = DecisionCurve(n_bootstrap=100).fit(y, np.column_stack([1 - p, p]))
    c = DecisionCurve(n_bootstrap=100).fit(y, pd.DataFrame({"model": p}))
    d = DecisionCurve(n_bootstrap=100).fit(np.where(y == 1, "yes", "no"), p, pos_label="yes")
    for r in (b, c, d):
        np.testing.assert_allclose(r.curves["net_benefit"], a.curves["net_benefit"])
        np.testing.assert_allclose(r.curves["gain_lo"], a.curves["gain_lo"])


def test_deterministic_given_seed():
    y, p, _, _ = _calibrated(n=800)
    a = DecisionCurve(n_bootstrap=100, random_state=11).fit(y, p)
    b = DecisionCurve(n_bootstrap=100, random_state=11).fit(y, p)
    pd.testing.assert_frame_equal(a.curves, b.curves)


def test_few_events_warning():
    rng = np.random.default_rng(0)
    y = np.zeros(400, int)
    y[:8] = 1
    p = np.clip(rng.random(400) * 0.2 + y * 0.3, 0, 1)
    rep = DecisionCurve(n_bootstrap=100).fit(y, p)
    assert rep.findings[0].kind == "few_events" or "few_events" in _kinds(rep)


def test_outputs_serialise():
    y, p, _, rng = _calibrated(n=1000)
    rep = DecisionCurve(n_bootstrap=100).fit(
        y, {"a": p, "b": rng.random(len(y))}, groups=rng.integers(0, 2, len(y))
    )
    d = json.loads(rep.to_json())
    assert d["n"] == 1000 and len(d["curves"]) == 2 * 99
    assert {"model_summary", "ranges", "comparison", "groups", "findings"} <= set(d)
    md = rep.to_markdown()
    assert md.startswith("## Decision curve analysis") and "| a |" in md
    s = rep.summary()
    assert "a:" in s and "b:" in s


def test_plot_smoke():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    y, p, _, _ = _calibrated(n=500)
    ax = DecisionCurve(n_bootstrap=100).fit(y, p).plot()
    assert ax.get_xlabel() == "threshold probability"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"thresholds": [0.0, 0.5]},
        {"thresholds": [0.5, 1.0]},
        {"thresholds": []},
        {"threshold_range": (0.5, 0.2)},
        {"thresholds": [0.1, 0.2], "threshold_range": (0.5, 0.6)},
        {"prevalence": 1.0},
        {"n_bootstrap": 10},
        {"n_folds": 1},
        {"key_thresholds": [1.5]},
    ],
)
def test_bad_params(kwargs):
    with pytest.raises(ValueError):
        DecisionCurve(**kwargs)


def test_bad_inputs():
    y, p, _, _ = _calibrated(n=200)
    dc = DecisionCurve(n_bootstrap=50)
    with pytest.raises(ValueError, match="rows"):
        dc.fit(y, p[:-1])
    with pytest.raises(ValueError, match="probabilities"):
        dc.fit(y, p * 2)
    with pytest.raises(ValueError, match="non-finite"):
        dc.fit(y, np.where(np.arange(200) == 0, np.nan, p))
    with pytest.raises(ValueError, match="both classes"):
        dc.fit(np.zeros(200), p)
    with pytest.raises(ValueError, match="binary"):
        dc.fit(np.arange(200) % 3, p)
    with pytest.raises(ValueError, match="groups"):
        dc.fit(y, p, groups=np.zeros(10))
