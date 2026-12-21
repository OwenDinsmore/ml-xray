"""Tests for selective prediction (risk-coverage) diagnostics.

The core signals: a confidence that is an exact function of the loss must score
as an oracle (gain 1), a constant or random confidence must score as random
abstention (gain ~0, not significant), a calibrated model's max-probability must
be informative with risk falling as coverage shrinks, tie handling must equal the
average over random tie-breaks, and the guaranteed operating point must hold its
risk bound at the advertised rate on fresh data.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from ml_xray.selective import (
    SelectivePrediction,
    SelectiveResult,
    aurc,
    risk_coverage_curve,
)


def _calibrated(n: int = 3000, seed: int = 0, scale: float = 3.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    p = 1 / (1 + np.exp(-scale * x))
    y = (rng.random(n) < p).astype(int)
    return y, p


# --------------------------------------------------------------------------
# curve maths
# --------------------------------------------------------------------------


def test_aurc_without_ties_matches_direct_definition():
    rng = np.random.default_rng(1)
    loss = rng.random(200)
    conf = rng.random(200)
    order = np.argsort(-conf)
    direct = np.mean(np.cumsum(loss[order]) / np.arange(1, 201))
    assert aurc(loss, conf) == pytest.approx(direct)


def test_aurc_with_ties_equals_average_over_random_tie_breaks():
    rng = np.random.default_rng(2)
    n = 60
    loss = (rng.random(n) < 0.3).astype(float)
    conf = rng.integers(0, 4, n).astype(float)  # heavy ties
    vals = []
    for _ in range(20000):
        jitter = rng.random(n) * 1e-3
        order = np.argsort(-(conf + jitter))
        vals.append(np.mean(np.cumsum(loss[order]) / np.arange(1, n + 1)))
    assert aurc(loss, conf) == pytest.approx(np.mean(vals), abs=2e-3)


def test_constant_confidence_aurc_is_overall_risk():
    loss = np.array([0, 1, 0, 0, 1, 1, 0, 0.0])
    assert aurc(loss, np.ones(8)) == pytest.approx(loss.mean())


def test_risk_coverage_curve_one_point_per_distinct_confidence():
    loss = np.array([1, 0, 0, 1, 0, 0.0])
    conf = np.array([0.9, 0.9, 0.8, 0.5, 0.5, 0.1])
    curve = risk_coverage_curve(loss, conf)
    assert list(curve["threshold"]) == [0.9, 0.8, 0.5, 0.1]
    assert list(curve["n_accepted"]) == [2, 3, 5, 6]
    assert curve["risk"].tolist() == pytest.approx([0.5, 1 / 3, 0.4, 2 / 6])
    assert curve["coverage"].iloc[-1] == 1.0


def test_curve_validation():
    with pytest.raises(ValueError):
        risk_coverage_curve([0, 1], [0.5])
    with pytest.raises(ValueError):
        aurc([0, np.nan], [0.1, 0.2])
    with pytest.raises(ValueError):
        aurc([], [])


# --------------------------------------------------------------------------
# headline scores
# --------------------------------------------------------------------------


def test_oracle_confidence_has_gain_one():
    rng = np.random.default_rng(3)
    y = rng.normal(size=500)
    pred = y + rng.normal(size=500)
    err = np.abs(y - pred)
    res = SelectivePrediction(n_bootstrap=50).fit(y, pred, uncertainty=err)
    assert res.task == "regression"
    assert res.aurc == pytest.approx(res.oracle_aurc)
    assert res.e_aurc == pytest.approx(0.0, abs=1e-12)
    assert res.gain == pytest.approx(1.0)
    assert res.informative and res.ok


def test_constant_confidence_is_random_abstention_and_fails_gate():
    y, p = _calibrated(1000)
    pred = (p >= 0.5).astype(int)
    res = SelectivePrediction(n_bootstrap=50).fit(y, pred, confidence=np.full(1000, 0.7))
    assert res.aurc == pytest.approx(res.overall_risk)
    assert res.gain == pytest.approx(0.0)
    assert not res.informative
    assert not res.ok and not bool(res)
    assert "does not significantly rank errors" in res.issues[0]


def test_random_confidence_rarely_significant():
    hits = 0
    for seed in range(20):
        y, p = _calibrated(800, seed=seed)
        rng = np.random.default_rng(100 + seed)
        res = SelectivePrediction(n_bootstrap=0).fit(
            y, (p >= 0.5).astype(int), confidence=rng.random(800)
        )
        hits += res.informative
    assert hits <= 3


def test_calibrated_model_is_informative_and_risk_falls_with_coverage():
    y, p = _calibrated(4000)
    res = SelectivePrediction(n_bootstrap=200).fit(y, y_proba=p)
    assert isinstance(res, SelectiveResult)
    assert res.task == "classification" and res.loss_name == "zero_one"
    assert res.p_value < 1e-20 and res.statistic > 0.7
    assert res.gain_ci[0] > 0.5
    assert res.aurc_ci[0] <= res.aurc <= res.aurc_ci[1]
    risks = [c.risk for c in res.coverages]
    assert risks == sorted(risks)  # coverages ascending -> risk ascending
    full = res.coverages[-1]
    assert full.coverage == 1.0 and full.risk == pytest.approx(res.overall_risk)
    for c in res.coverages:
        assert c.risk_ci[0] <= c.risk <= c.risk_ci[1]
    assert res.ok, res.issues
    assert res.inversions == []


def test_weak_but_significant_confidence_fails_min_gain():
    y, p = _calibrated(20000, seed=4)
    rng = np.random.default_rng(5)
    conf = np.maximum(p, 1 - p) + rng.normal(scale=0.6, size=p.size)  # mostly noise
    res = SelectivePrediction(n_bootstrap=0, min_gain=0.5).fit(
        y, (p >= 0.5).astype(int), confidence=conf
    )
    assert res.informative
    assert 0 < res.gain < 0.5
    assert any("min_gain" in s for s in res.issues)


def test_perfect_model_passes_gate():
    y = np.array([0, 1, 1, 0, 1, 0, 1, 1])
    res = SelectivePrediction(n_bootstrap=20).fit(y, y, confidence=np.arange(8.0))
    assert res.overall_risk == 0
    assert math.isnan(res.gain)
    assert res.ok


# --------------------------------------------------------------------------
# input resolution
# --------------------------------------------------------------------------


def test_multiclass_proba_with_string_labels():
    rng = np.random.default_rng(6)
    n = 1500
    logits = rng.normal(size=(n, 3)) * 2
    proba = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    labels = np.array(["cat", "dog", "eel"])
    idx = np.array([rng.choice(3, p=row) for row in proba])
    y = labels[idx]
    res = SelectivePrediction(n_bootstrap=0).fit(y, y_proba=proba)
    expected = (labels[proba.argmax(1)] != y).mean()
    assert res.overall_risk == pytest.approx(expected)
    assert res.informative

    # explicit classes in another order
    perm = [2, 0, 1]
    res2 = SelectivePrediction(n_bootstrap=0).fit(y, y_proba=proba[:, perm], classes=labels[perm])
    assert res2.overall_risk == pytest.approx(expected)


def test_binary_1d_proba_derives_predictions_and_confidence():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.2, 0.9, 0.4, 0.6])
    res = SelectivePrediction(n_bootstrap=0).fit(y, y_proba=p)
    assert res.overall_risk == pytest.approx(0.5)
    assert res.curve["threshold"].tolist() == pytest.approx([0.9, 0.8, 0.6])


def test_auto_task_inference():
    y = np.array([0, 1, 2, 1, 0, 2] * 10)
    pred = np.roll(y, 1)
    res = SelectivePrediction(n_bootstrap=0).fit(y, pred, confidence=np.arange(60.0))
    assert res.task == "classification" and res.loss_name == "zero_one"

    yr = np.linspace(0, 1, 60)
    res = SelectivePrediction(n_bootstrap=0).fit(yr, yr + 0.1, confidence=np.arange(60.0))
    assert res.task == "regression" and res.loss_name == "absolute"
    assert res.overall_risk == pytest.approx(0.1)


def test_regression_uncertainty_and_squared_loss():
    rng = np.random.default_rng(7)
    n = 2000
    sigma = rng.uniform(0.1, 3.0, n)
    y = rng.normal(size=n)
    pred = y + rng.normal(scale=sigma)
    res = SelectivePrediction(loss="squared", n_bootstrap=100).fit(y, pred, uncertainty=sigma)
    assert res.loss_name == "squared" and res.test == "spearman"
    assert res.overall_risk == pytest.approx(np.mean((y - pred) ** 2))
    assert res.statistic < -0.3 and res.p_value < 1e-10
    assert res.gain > 0.3
    assert res.coverages[0].risk < 0.3 * res.overall_risk


def test_custom_losses():
    rng = np.random.default_rng(8)
    conf = rng.random(500)
    losses = rng.exponential(scale=1 - conf)
    res = SelectivePrediction(n_bootstrap=0).fit(losses=losses, confidence=conf)
    assert res.loss_name == "custom" and res.task == "custom"
    assert res.overall_risk == pytest.approx(losses.mean())
    assert res.informative


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(y_true=[0, 1], y_pred=[0, 1]), "need one of"),
        (dict(y_true=[0, 1], y_pred=[0, 1], confidence=[1, 2], uncertainty=[1, 2]), "not both"),
        (dict(y_true=[0, 1, 1], y_pred=[0, 1], confidence=[1, 2, 3]), "rows"),
        (dict(y_true=[0, 1], confidence=[1, 2]), "y_pred is required"),
        (dict(y_true=[0, 1], y_pred=[0, 1], confidence=[1, np.nan]), "NaN"),
        (dict(y_true=[0, 1, 2], y_proba=np.ones((3, 2)) / 2), "classes"),
        (dict(losses=[0, -1], confidence=[1, 2]), "non-negative"),
        (dict(y_true=["a", "b"], y_pred=["a", "a"], confidence=[1, 2]), None),
    ],
)
def test_fit_validation(kwargs, match):
    sp = SelectivePrediction(n_bootstrap=0)
    if match is None:
        sp.fit(**kwargs)
        with pytest.raises(ValueError, match="numeric"):
            SelectivePrediction(loss="absolute", n_bootstrap=0).fit(**kwargs)
        return
    with pytest.raises(ValueError, match=match):
        sp.fit(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(task="x"),
        dict(loss="hinge"),
        dict(coverages=[0.0]),
        dict(target_risk=1.0),
        dict(delta=0),
        dict(alpha=1),
        dict(n_bins=1),
        dict(n_bootstrap=-1),
        dict(min_coverage=2),
        dict(ci_level=1),
    ],
)
def test_constructor_validation(kwargs):
    with pytest.raises(ValueError):
        SelectivePrediction(**kwargs)


# --------------------------------------------------------------------------
# guaranteed operating point
# --------------------------------------------------------------------------


def _true_selective_risk(threshold: float, scale: float = 3.0) -> float:
    # population risk of accepting max(p, 1-p) >= threshold for the calibrated model
    x = np.linspace(-8, 8, 400001)
    dens = np.exp(-(x**2) / 2)
    p = 1 / (1 + np.exp(-scale * x))
    conf = np.maximum(p, 1 - p)
    acc = conf >= threshold
    return float((dens[acc] * (1 - conf[acc])).sum() / dens[acc].sum())


def test_operating_point_holds_risk_at_advertised_rate():
    target, delta = 0.06, 0.1
    violations = achieved = 0
    reps = 60
    for seed in range(reps):
        y, p = _calibrated(1500, seed=1000 + seed)
        res = SelectivePrediction(target_risk=target, delta=delta, n_bootstrap=0).fit(y, y_proba=p)
        op = res.operating_point
        assert op.bound == "clopper-pearson"
        if op.achieved:
            achieved += 1
            assert op.risk_bound <= target
            assert op.risk <= op.risk_bound
            violations += _true_selective_risk(op.threshold) > target
    assert achieved >= reps * 0.9
    assert violations / reps <= delta


def test_operating_point_coverage_is_sensible():
    y, p = _calibrated(5000, seed=9)
    res = SelectivePrediction(target_risk=0.05, n_bootstrap=0).fit(y, y_proba=p)
    op = res.operating_point
    assert op.achieved and 0.3 < op.coverage < 0.7
    mask = res.accept_mask(op.threshold)
    assert mask.sum() == op.n_accepted
    assert "target risk 0.05" in res.summary()


def test_unattainable_target_fails_gate():
    y, p = _calibrated(300, seed=10)
    res = SelectivePrediction(target_risk=0.0, n_bootstrap=0).fit(y, y_proba=p)
    op = res.operating_point
    assert not op.achieved and op.coverage == 0 and op.threshold is None
    assert not res.ok
    assert any("target risk" in s for s in res.issues)
    assert "not attainable" in res.summary()


def test_min_coverage_gate():
    y, p = _calibrated(4000, seed=11)
    res = SelectivePrediction(target_risk=0.05, min_coverage=0.9, n_bootstrap=0).fit(y, y_proba=p)
    assert res.operating_point.achieved
    assert res.operating_point.coverage < 0.9
    assert any("min_coverage" in s for s in res.issues)


def test_hoeffding_bound_for_bounded_losses_and_error_for_unbounded():
    rng = np.random.default_rng(12)
    conf = rng.random(3000)
    losses = rng.random(3000) * (1 - conf) * 0.5
    res = SelectivePrediction(target_risk=0.1, n_bootstrap=0).fit(losses=losses, confidence=conf)
    assert res.operating_point.bound == "hoeffding"
    assert res.operating_point.achieved
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        SelectivePrediction(target_risk=0.1, n_bootstrap=0).fit(losses=losses * 10, confidence=conf)


# --------------------------------------------------------------------------
# inversions
# --------------------------------------------------------------------------


def test_planted_confidently_wrong_pocket_is_an_inversion():
    y, p = _calibrated(4000, seed=13)
    pred = (p >= 0.5).astype(int)
    conf = np.maximum(p, 1 - p)
    top = np.argsort(-conf)[:400]  # most confident 10%
    rng = np.random.default_rng(14)
    flip = top[rng.random(400) < 0.5]
    y = y.copy()
    y[flip] = 1 - pred[flip]  # half of the most confident rows are wrong
    res = SelectivePrediction(n_bins=10, n_bootstrap=0).fit(y, pred, confidence=conf)
    inv = res.inversions
    assert inv and inv[-1].index == len(res.bins) - 1
    assert inv[-1].risk > inv[-1].risk_below
    assert not res.ok
    assert any("inversion" in s for s in res.issues)


def test_bins_cover_all_rows_and_respect_ties():
    y, p = _calibrated(1000, seed=15)
    conf = np.round(np.maximum(p, 1 - p), 1)  # few distinct values
    res = SelectivePrediction(n_bins=10, n_bootstrap=0).fit(
        y, (p >= 0.5).astype(int), confidence=conf
    )
    assert sum(b.n for b in res.bins) == 1000
    assert len(res.bins) <= len(np.unique(conf))
    highs = [b.conf_high for b in res.bins]
    lows = [b.conf_low for b in res.bins]
    assert all(h < lo for h, lo in zip(highs[:-1], lows[1:]))
    assert math.isnan(res.bins[0].p_value)


# --------------------------------------------------------------------------
# exports & helpers
# --------------------------------------------------------------------------


def test_threshold_for_coverage_and_accept_mask():
    y, p = _calibrated(1000, seed=16)
    res = SelectivePrediction(n_bootstrap=0).fit(y, y_proba=p)
    th = res.threshold_for_coverage(0.8)
    assert res.accept_mask(th).mean() >= 0.8
    assert res.threshold_for_coverage(1.0) == pytest.approx(np.maximum(p, 1 - p).min())
    with pytest.raises(ValueError):
        res.threshold_for_coverage(0)


def test_frames_dict_json_html(tmp_path):
    y, p = _calibrated(800, seed=17)
    res = SelectivePrediction(target_risk=0.05, n_bootstrap=50).fit(y, y_proba=p)
    curve = res.to_frame()
    assert list(curve.columns) == ["threshold", "n_accepted", "coverage", "risk"]
    cov = res.coverage_frame()
    assert {"coverage", "risk", "risk_low", "risk_high", "threshold"} <= set(cov.columns)
    bins = res.bins_frame()
    assert isinstance(bins, pd.DataFrame) and "inversion" in bins.columns

    d = json.loads(res.to_json())
    assert d["ok"] == res.ok and d["n"] == 800
    assert d["bins"][0]["p_value"] is None  # NaN -> null
    assert d["operating_point"]["bound"] == "clopper-pearson"

    path = tmp_path / "sel.html"
    html = res.to_html(str(path))
    assert path.read_text(encoding="utf-8") == html
    assert "Risk at coverage" in html and "Guaranteed operating point" in html
    assert "<html" in html.lower()


def test_deterministic():
    y, p = _calibrated(600, seed=18)
    a = SelectivePrediction(n_bootstrap=100, random_state=3).fit(y, y_proba=p)
    b = SelectivePrediction(n_bootstrap=100, random_state=3).fit(y, y_proba=p)
    assert a.to_dict() == b.to_dict()


def test_plot_optional():
    pytest.importorskip("matplotlib")
    y, p = _calibrated(300, seed=19)
    fig = SelectivePrediction(n_bootstrap=20).fit(y, y_proba=p).plot()
    assert fig.axes
