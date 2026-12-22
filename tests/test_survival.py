import json

import numpy as np
import pytest

from ml_xray.survival import (
    SurvivalDiagnostics,
    concordance_index,
    kaplan_meier,
    uno_c,
)


def _rng(seed=0):
    return np.random.default_rng(seed)


def _simulate(n=400, beta=1.0, cens_rate=0.5, seed=0, informative=0.0):
    """Exponential survival with hazard exp(beta * x); independent exp censoring."""
    rng = _rng(seed)
    x = rng.normal(size=n)
    lam = np.exp(beta * x)
    t_event = rng.exponential(1 / lam)
    lam_c = cens_rate * np.exp(informative * x)
    t_cens = rng.exponential(1 / lam_c)
    time = np.minimum(t_event, t_cens)
    event = (t_event <= t_cens).astype(int)
    return x, lam, time, event


def _true_surv(lam, times):
    return np.exp(-np.outer(lam, times))


def _brute_harrell(time, event, risk):
    num = den = 0.0
    for i in range(len(time)):
        if not event[i]:
            continue
        for j in range(len(time)):
            if time[i] < time[j]:
                den += 1
                if risk[i] > risk[j]:
                    num += 1
                elif risk[i] == risk[j]:
                    num += 0.5
    return num / den


def _brute_uno(time, event, risk, tau):
    gt, gv = kaplan_meier(time, 1 - event)
    num = den = 0.0
    for i in range(len(time)):
        if not event[i] or time[i] >= tau:
            continue
        idx = np.searchsorted(gt, time[i], side="left") - 1
        g = gv[idx] if idx >= 0 else 1.0
        w = 1 / g**2
        for j in range(len(time)):
            if time[i] < time[j]:
                den += w
                num += w * (1.0 if risk[i] > risk[j] else 0.5 if risk[i] == risk[j] else 0.0)
    return num / den


# --------------------------------------------------------------------------- #
def test_kaplan_meier_hand_example():
    t = [1, 2, 2, 3, 4]
    e = [1, 1, 0, 1, 0]
    grid, s = kaplan_meier(t, e)
    assert list(grid) == [1, 2, 3, 4]
    np.testing.assert_allclose(s, [0.8, 0.8 * 3 / 4, 0.8 * 3 / 4 * 1 / 2, 0.8 * 3 / 4 * 1 / 2])


@pytest.mark.parametrize("seed", range(5))
def test_harrell_matches_brute_force_with_ties(seed):
    rng = _rng(seed)
    n = 60
    time = rng.integers(1, 15, n).astype(float)  # tied times
    event = rng.integers(0, 2, n)
    risk = rng.integers(0, 6, n).astype(float)  # tied risks
    assert concordance_index(time, event, risk) == pytest.approx(_brute_harrell(time, event, risk))


@pytest.mark.parametrize("seed", range(3))
def test_uno_matches_brute_force(seed):
    rng = _rng(10 + seed)
    n = 70
    time = rng.integers(1, 20, n).astype(float)
    event = rng.integers(0, 2, n)
    risk = rng.normal(size=n)
    tau = 15.0
    assert uno_c(time, event, risk, tau=tau) == pytest.approx(_brute_uno(time, event, risk, tau))


def test_perfect_and_reversed_ranking():
    time = np.arange(1, 21, dtype=float)
    event = np.ones(20, dtype=int)
    assert concordance_index(time, event, -time) == 1.0
    assert concordance_index(time, event, time) == 0.0
    assert concordance_index(time, event, np.zeros(20)) == 0.5


def test_good_model_passes():
    x, lam, time, event = _simulate(n=500, seed=1)
    times = np.quantile(time[event == 1], [0.25, 0.5, 0.75])
    rep = SurvivalDiagnostics(n_boot=60).fit(
        time, event, risk=x, surv_prob=_true_surv(lam, times), times=times
    )
    h = rep.discrimination["harrell_c"]
    assert h["estimate"] > 0.65
    assert h["ci_low"] < h["estimate"] < h["ci_high"]
    assert h["p_value"] < 1e-6
    assert rep.discrimination["uno_c"]["estimate"] > 0.65
    tm = rep.time_metrics
    assert (tm["skill"] > 0).all()
    assert (tm["brier"] < tm["brier_km"]).all()
    assert rep.integrated_brier < rep.integrated_brier_km
    kinds = {f.kind for f in rep.findings}
    assert "miscalibrated" not in kinds
    assert "no_discrimination" not in kinds
    assert not rep.censoring["informative"]
    assert rep.ok


def test_random_risk_flagged():
    _, _, time, event = _simulate(n=300, seed=2)
    noise = _rng(99).normal(size=len(time))
    rep = SurvivalDiagnostics(n_boot=60).fit(time, event, risk=noise)
    assert {f.kind for f in rep.findings} >= {"no_discrimination"}
    assert not rep.ok


def test_reversed_risk_flagged():
    x, _, time, event = _simulate(n=300, seed=3)
    rep = SurvivalDiagnostics(n_boot=60).fit(time, event, risk=-x)
    kinds = {f.kind for f in rep.findings}
    assert "reversed_risk" in kinds and "no_discrimination" in kinds


def test_miscalibration_detected_but_ranking_kept():
    x, lam, time, event = _simulate(n=600, seed=4)
    times = np.quantile(time[event == 1], [0.5])
    # same ordering, hazard overstated 3x -> event probabilities too high
    sp = _true_surv(3 * lam, times)
    rep = SurvivalDiagnostics(n_boot=60).fit(time, event, surv_prob=sp, times=times)
    kinds = {f.kind for f in rep.findings}
    assert "miscalibrated" in kinds
    assert rep.discrimination["harrell_c"]["estimate"] > 0.65  # risk derived from surv_prob
    row = rep.time_metrics.iloc[0]
    assert row["mean_pred_event"] > row["km_event"] + 0.1
    assert not rep.ok


def test_constant_km_prediction_has_zero_skill():
    _, _, time, event = _simulate(n=300, seed=5)
    times = np.quantile(time, [0.3, 0.6])
    grid, s = kaplan_meier(time, event)
    km_at = [s[np.searchsorted(grid, t, side="right") - 1] for t in times]
    sp = np.tile(km_at, (len(time), 1))
    rep = SurvivalDiagnostics(n_boot=0).fit(time, event, surv_prob=sp, times=times, risk=None)
    np.testing.assert_allclose(rep.time_metrics["skill"], 0.0, atol=1e-12)
    np.testing.assert_allclose(
        rep.time_metrics["mean_pred_event"], rep.time_metrics["km_event"], atol=1e-12
    )


def test_brier_without_censoring_is_plain_mse():
    rng = _rng(6)
    n = 200
    time = rng.exponential(size=n)
    event = np.ones(n, dtype=int)
    sp = rng.uniform(size=(n, 1))
    t = 0.7
    rep = SurvivalDiagnostics(n_boot=0).fit(time, event, surv_prob=sp, times=[t])
    expected = np.mean(((time > t).astype(float) - sp[:, 0]) ** 2)
    assert rep.time_metrics.loc[0, "brier"] == pytest.approx(expected)
    assert rep.time_metrics.loc[0, "censor_survival"] == 1.0


def test_informative_censoring_flagged():
    x, _, time, event = _simulate(n=600, seed=7, informative=1.5)
    rep = SurvivalDiagnostics(n_boot=60).fit(time, event, risk=x)
    assert rep.censoring["informative"]
    assert "informative_censoring" in {f.kind for f in rep.findings}


def test_unstable_weights_flagged_late():
    x, lam, time, event = _simulate(n=400, seed=8, cens_rate=2.0)
    times = np.array([np.quantile(time, 0.98)])
    rep = SurvivalDiagnostics(n_boot=0).fit(
        time, event, surv_prob=_true_surv(lam, times), times=times
    )
    assert "unstable_weights" in {f.kind for f in rep.findings}


def test_weak_group_detected():
    x, _, time, event = _simulate(n=800, seed=9)
    groups = np.where(np.arange(800) < 300, "noisy", "clean")
    risk = x.copy()
    risk[:300] = _rng(1).normal(size=300)  # model is blind on this group
    rep = SurvivalDiagnostics(n_boot=80).fit(time, event, risk=risk, groups=groups)
    g = rep.groups.set_index("group")
    assert bool(g.loc["noisy", "weak"])
    assert not bool(g.loc["clean", "weak"])
    assert "weak_group" in {f.kind for f in rep.findings}


def test_bootstrap_is_reproducible():
    x, _, time, event = _simulate(n=200, seed=10)
    a = SurvivalDiagnostics(n_boot=30, random_state=3).fit(time, event, risk=x)
    b = SurvivalDiagnostics(n_boot=30, random_state=3).fit(time, event, risk=x)
    assert a.discrimination == b.discrimination


def test_no_events():
    rep = SurvivalDiagnostics(n_boot=10).fit([1.0, 2.0, 3.0], [0, 0, 0], risk=[1, 2, 3])
    assert not rep.ok
    assert rep.findings[0].kind == "no_events"
    assert rep.discrimination == {}


def test_summary_and_json_roundtrip():
    x, lam, time, event = _simulate(n=200, seed=11)
    times = np.quantile(time, [0.3, 0.6])
    rep = SurvivalDiagnostics(n_boot=20).fit(
        time,
        event,
        risk=x,
        surv_prob=_true_surv(lam, times),
        times=times,
        groups=np.where(x > 0, "a", "b"),
    )
    text = rep.summary()
    assert "harrell_c" in text and "integrated Brier" in text and "ok:" in text
    d = json.loads(rep.to_json())
    assert d["n"] == 200 and len(d["time_metrics"]) == 2
    assert isinstance(d["ok"], bool)


@pytest.mark.parametrize(
    "kwargs, msg",
    [
        (dict(time=[1, 2], event=[1]), "same length"),
        (dict(time=[-1, 2], event=[1, 0]), "non-negative"),
        (dict(time=[1, 2], event=[1, 2]), "0/1"),
        (dict(time=[1, 2], event=[1, 0], surv_prob=[[0.5], [0.4]]), "times is required"),
        (dict(time=[1, 2], event=[1, 0], surv_prob=[[0.5], [1.4]], times=[1]), r"\[0, 1\]"),
        (dict(time=[1, 2], event=[1, 0], surv_prob=[0.5, 0.4], times=[1, 2]), "shape"),
        (dict(time=[1, 2], event=[1, 0], risk=[1.0]), "one value per row"),
    ],
)
def test_input_validation(kwargs, msg):
    time = kwargs.pop("time")
    event = kwargs.pop("event")
    with pytest.raises(ValueError, match=msg):
        SurvivalDiagnostics(n_boot=0).fit(time, event, **kwargs)
