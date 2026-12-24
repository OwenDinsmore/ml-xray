"""Tests for anomaly-detection evaluation."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ml_xray.anomaly import (
    AnomalyEvaluation,
    _poisson_binomial_sf,
    find_events,
    point_adjust,
    precision_at_k,
)


def _series(n=2000, n_events=20, length=5, seed=0, signal=3.0):
    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=int)
    starts = rng.choice(np.arange(10, n - 20, 40), n_events, replace=False)
    for s in starts:
        y[s : s + length] = 1
    scores = rng.normal(size=n) + signal * y
    return scores, y


def _codes(report):
    return {f["code"] for f in report.findings}


# -- helpers -----------------------------------------------------------------


def test_find_events_and_point_adjust():
    y = [0, 1, 1, 0, 0, 1, 0, 1, 1, 1]
    assert find_events(y) == [(1, 2), (5, 5), (7, 9)]
    a = [0, 0, 1, 0, 0, 0, 0, 0, 0, 1]
    pa = point_adjust(y, a)
    assert pa.tolist() == [0, 1, 1, 0, 0, 0, 0, 1, 1, 1]


def test_precision_at_k_ties_expected_value():
    y = np.array([1, 0, 1, 0, 0, 0])
    s = np.array([5, 3, 3, 3, 3, 1])
    # top 3: one strictly above (positive) + 2 drawn from 4 tied (1 positive)
    p, n_ge = precision_at_k(y, s, 3)
    assert p == pytest.approx((1 + 2 * 0.25) / 3)
    assert n_ge == 5


def test_poisson_binomial_matches_binomial():
    probs = np.full(12, 0.3)
    from scipy import stats

    for k in range(0, 14):
        assert _poisson_binomial_sf(probs, k) == pytest.approx(stats.binom.sf(k - 1, 12, 0.3))


# -- end to end --------------------------------------------------------------


def test_good_detector():
    s, y = _series(signal=4.0)
    r = AnomalyEvaluation(n_boot=100).fit(s, y)
    assert r.auroc > 0.95
    assert r.ap_ci[0] <= r.average_precision <= r.ap_ci[1]
    assert r.ap_lift > 5
    es = r.event_summary
    assert es["n_events"] == 20
    assert es["event_recall"] >= 0.95
    assert es["event_recall_pvalue"] < 0.05
    assert es["event_recall"] > es["chance_event_recall"]
    assert "no_signal" not in _codes(r)
    assert "events_at_chance" not in _codes(r)
    assert (r.budget_table["precision_lo"] <= r.budget_table["precision"]).all()


def test_random_scores_flagged():
    rng = np.random.default_rng(3)
    _, y = _series()
    s = rng.normal(size=y.size)
    r = AnomalyEvaluation(n_boot=50).fit(s, y)
    codes = _codes(r)
    assert "no_signal" in codes
    assert abs(r.auroc - 0.5) < 0.1
    assert r.ap_lift < 2


def test_point_adjust_inflation_detected():
    # long events + sparse random alerts: point-adjust rewards chance hits
    rng = np.random.default_rng(1)
    n = 5000
    y = np.zeros(n, dtype=int)
    for st in range(100, n - 300, 500):
        y[st : st + 200] = 1
    s = rng.normal(size=n)
    r = AnomalyEvaluation(budget=0.05, n_boot=0).fit(s, y)
    assert r.point["pa_f1"] > r.point["f1"] + 0.3
    assert r.point["random_pa_f1"] > 0.5
    assert "point_adjust_inflated" in _codes(r)
    # random alerts at 5% will hit nearly every 200-step event by chance
    assert r.event_summary["chance_event_recall"] > 0.99


def test_tolerance_and_delay():
    y = np.zeros(100, dtype=int)
    y[20:25] = 1
    y[60:62] = 1
    s = np.zeros(100)
    s[23] = 1.0  # detects event 1 at delay 3
    s[63] = 1.0  # alert 2 steps after event 2 ends
    s[90] = 1.0  # false alert
    strict = AnomalyEvaluation(threshold=0.5, n_boot=0).fit(s, y)
    assert strict.event_summary["n_detected"] == 1
    assert strict.event_summary["false_episodes"] == 2
    assert strict.events.loc[0, "delay_steps"] == 3
    tol = AnomalyEvaluation(threshold=0.5, tolerance=2, n_boot=0).fit(s, y)
    assert tol.event_summary["n_detected"] == 2
    assert tol.event_summary["false_episodes"] == 1
    assert tol.event_summary["median_delay_steps"] == pytest.approx(3.0)
    assert len(strict.missed_events()) == 1


def test_early_window_negative_delay():
    y = np.zeros(50, dtype=int)
    y[20:23] = 1
    s = np.zeros(50)
    s[18] = 1
    r = AnomalyEvaluation(threshold=0.5, early=2, n_boot=0).fit(s, y)
    assert r.event_summary["n_detected"] == 1
    assert r.events.loc[0, "delay_steps"] == -2


def test_time_ordering_and_delay_time():
    y = np.array([0, 1, 1, 0, 0])
    s = np.array([0, 0, 1, 0, 0])
    t = np.array([0, 10, 20, 30, 40])
    perm = np.array([4, 2, 0, 3, 1])
    r = AnomalyEvaluation(threshold=0.5, n_boot=0).fit(s[perm], y[perm], time=t[perm])
    assert r.event_summary["n_events"] == 1
    assert r.events.loc[0, "delay_time"] == 10
    assert r.event_summary["median_delay_time"] == 10


def test_series_split_events_and_noisy_series():
    rng = np.random.default_rng(5)
    parts_s, parts_y, parts_g = [], [], []
    for g in range(8):
        s, y = _series(n=1000, n_events=8, seed=g, signal=5.0)
        if g == 0:
            s = s + (rng.random(s.size) < 0.08) * 6.0  # noisy machine
        parts_s.append(s)
        parts_y.append(y)
        parts_g.append(np.full(s.size, f"m{g}"))
    s, y, g = map(np.concatenate, (parts_s, parts_y, parts_g))
    r = AnomalyEvaluation(threshold=3.0, n_boot=60).fit(s, y, series=g)
    assert r.bootstrap_unit == "series"
    assert r.event_summary["n_events"] == 64
    flagged = r.flagged_series()
    assert list(flagged["series"]) == ["m0"]
    assert "noisy_series" in _codes(r)


def test_events_do_not_cross_series_boundary():
    y = np.array([0, 1, 1, 1, 0])
    g = np.array(["a", "a", "b", "b", "b"])
    r = AnomalyEvaluation(threshold=10, n_boot=0).fit(np.zeros(5), y, series=g)
    assert r.event_summary["n_events"] == 2


def test_auroc_flatters_at_low_prevalence():
    rng = np.random.default_rng(7)
    n = 100_000
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, 100, replace=False)] = 1
    s = rng.normal(size=n) + 2.0 * y
    r = AnomalyEvaluation(n_boot=0, budgets=(100, 1000)).fit(s, y)
    assert r.auroc > 0.9
    assert "auroc_flatters" in _codes(r)


def test_input_validation():
    ev = AnomalyEvaluation(n_boot=0)
    with pytest.raises(ValueError):
        ev.fit([0.1, np.nan], [0, 1])
    with pytest.raises(ValueError):
        ev.fit([0.1, 0.2], [0, 2])
    with pytest.raises(ValueError):
        ev.fit([0.1, 0.2, 0.3], [0, 1])
    with pytest.raises(ValueError):
        AnomalyEvaluation(tolerance=-1)
    r = ev.fit([0.1, 0.2, 0.3], [0, 0, 0])
    assert "single_class" in _codes(r)


def test_exports():
    s, y = _series()
    r = AnomalyEvaluation(n_boot=30).fit(s, y)
    d = json.loads(r.to_json())
    assert d["n_positive"] == int(y.sum())
    assert isinstance(d["budget_table"], list)
    assert "Anomaly evaluation" in r.summary()
    assert "| severity |" in r.to_markdown()
    html = r.to_html()
    assert "<html" in html.lower() and "Budget table" in html
