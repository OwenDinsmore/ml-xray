"""Tests for ml_xray.forecast."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ml_xray.forecast import (
    ForecastDiagnostics,
    diebold_mariano,
    newey_west_variance,
)

SEASON = 7


def _seasonal(n: int, rng: np.random.Generator, noise: float = 0.5) -> np.ndarray:
    return 10 + 3 * np.sin(2 * np.pi * np.arange(n) / SEASON) + rng.normal(0, noise, n)


def _signal(n: int) -> np.ndarray:
    return 10 + 3 * np.sin(2 * np.pi * np.arange(n) / SEASON)


def _days(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2024-01-01", periods=n, freq="D")


def _checks(rep) -> dict[str, str]:
    return {f.check: f.severity for f in rep.findings}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def test_dm_h1_equals_one_sample_t_test():
    rng = np.random.default_rng(1)
    d = rng.normal(0.3, 1.0, 60)
    dm = diebold_mariano(d, h=1)
    t = stats.ttest_1samp(d, 0.0)
    assert dm["stat"] == pytest.approx(t.statistic, rel=1e-10)
    assert dm["p_value"] == pytest.approx(t.pvalue, rel=1e-8)
    assert dm["p_worse"] == pytest.approx(t.pvalue / 2, rel=1e-8)
    assert dm["p_better"] + dm["p_worse"] == pytest.approx(1.0)


def test_dm_null_is_calibrated_for_overlapping_multistep_errors():
    # MA(2) loss differentials (3-step forecasts) with zero mean: DM at h=3
    # should reject about alpha of the time, a naive t-test far more often.
    rng = np.random.default_rng(2)
    rej_dm = rej_naive = 0
    reps = 400
    for _ in range(reps):
        eps = rng.normal(size=152)
        d = eps[2:] + eps[1:-1] + eps[:-2]
        rej_dm += diebold_mariano(d, h=3)["p_value"] < 0.05
        rej_naive += diebold_mariano(d, h=1)["p_value"] < 0.05
    assert rej_dm / reps < 0.1
    assert rej_naive / reps > 0.15


def test_dm_degenerate_inputs():
    assert np.isnan(diebold_mariano([0.1, 0.2])["stat"])
    const = diebold_mariano(np.full(20, -0.5))
    assert const["p_better"] == 0.0 and const["p_value"] == 0.0
    zero = diebold_mariano(np.zeros(20))
    assert zero["p_value"] == 1.0


def test_newey_west_variance_iid_close_to_variance():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 2.0, 5000)
    assert newey_west_variance(x) == pytest.approx(4.0, rel=0.1)
    assert newey_west_variance(x, lags=0) == pytest.approx(np.var(x))
    assert np.isnan(newey_west_variance([1.0]))


# --------------------------------------------------------------------------
# skill vs baselines
# --------------------------------------------------------------------------


def test_good_seasonal_model_beats_both_baselines():
    rng = np.random.default_rng(4)
    n = 200
    y = _seasonal(n, rng)
    pred = _signal(n) + rng.normal(0, 0.2, n)
    rep = ForecastDiagnostics(y, pred, time=_days(n), season=SEASON).run()
    naive, snaive = rep.comparison("naive"), rep.comparison("seasonal_naive")
    assert naive.n == n - 1 and snaive.n == n - SEASON
    assert naive.skill > 0.5 and naive.p_better < 1e-6
    assert snaive.skill > 0.1 and snaive.p_better < 0.01
    assert rep.ok, rep.summary()
    assert rep.mase < 1


def test_noisy_model_loses_to_naive():
    rng = np.random.default_rng(5)
    n = 300
    y = np.cumsum(rng.normal(0, 1, n))  # random walk: naive is optimal
    pred = np.r_[y[0], y[:-1]] + rng.normal(0, 1, n)
    rep = ForecastDiagnostics(y, pred, time=np.arange(n)).run()
    c = rep.comparison("naive")
    assert c.relative_loss > 1 and c.p_worse < 0.05
    assert _checks(rep)["worse_than_baseline"] == "warning"
    assert not rep.ok


def test_naive_copy_has_no_skill():
    rng = np.random.default_rng(6)
    n = 120
    y = np.cumsum(rng.normal(0, 1, n))
    pred = np.r_[y[0], y[:-1]]  # literally the naive forecast
    rep = ForecastDiagnostics(y, pred, time=np.arange(n)).run()
    c = rep.comparison("naive")
    assert c.skill == pytest.approx(0.0)
    assert _checks(rep)["no_skill"] == "warning"


def test_squared_loss_and_user_baseline():
    rng = np.random.default_rng(7)
    n = 150
    y = _seasonal(n, rng)
    pred = _signal(n) + rng.normal(0, 0.2, n)
    incumbent = _signal(n) + rng.normal(0, 0.6, n)
    rep = ForecastDiagnostics(
        y, pred, time=_days(n), baseline=incumbent, baseline_name="v1", loss="squared"
    ).run()
    c = rep.comparison("v1")
    assert c.n == n
    e = y - pred
    assert c.model_loss == pytest.approx(np.mean(e**2))
    assert c.relative_loss < 1 and c.p_better < 0.05
    assert rep.comparison("seasonal_naive") is None  # season=1


def test_naive_uses_value_known_at_origin_for_multistep():
    # Forecast origin t-h: the naive forecast for horizon h is y[t-h].
    y = np.arange(20, dtype=float) ** 1.5
    t = np.r_[np.arange(5, 20), np.arange(5, 20)]
    h = np.r_[np.ones(15, int), np.full(15, 3)]
    yt = y[t]
    diag = ForecastDiagnostics(yt, yt + 1, time=t, horizon=h)
    naive = diag._baselines()["naive"]
    expect = np.r_[np.r_[np.nan, y[5:19]], np.r_[[np.nan] * 3, y[5:17]]]
    np.testing.assert_allclose(naive, expect)


def test_seasonal_naive_lag_rounds_up_to_whole_seasons():
    y = np.arange(40, dtype=float)
    diag = ForecastDiagnostics(y, y, time=np.arange(40), horizon=np.full(40, 9), season=7)
    snaive = diag._baselines()["seasonal_naive"]
    assert np.isnan(snaive[:14]).all()
    np.testing.assert_allclose(snaive[14:], y[:26])  # lag 14 = 2 seasons >= 9 steps


def test_y_train_fills_first_baselines_and_mase_scale():
    rng = np.random.default_rng(8)
    full = _seasonal(140, rng)
    train, y = full[:100], full[100:]
    pred = _signal(140)[100:]
    rep = ForecastDiagnostics(y, pred, time=np.arange(40), season=SEASON, y_train=train).run()
    assert rep.comparison("naive").n == 40
    assert rep.comparison("seasonal_naive").n == 40
    scale = np.mean(np.abs(train[SEASON:] - train[:-SEASON]))
    assert rep.mase == pytest.approx(np.mean(np.abs(y - pred)) / scale)


def test_too_few_baseline_rows_is_reported_not_tested():
    y = np.arange(10, dtype=float)
    rep = ForecastDiagnostics(y, y + 0.1, time=np.arange(10), season=7).run()
    assert _checks(rep)["baseline_coverage"] == "info"
    assert np.isnan(rep.comparison("seasonal_naive").p_value)


# --------------------------------------------------------------------------
# horizons, series, bias, stability
# --------------------------------------------------------------------------


def _horizon_panel(rng, n=160, max_h=6, decay=0.0):
    """Random walk; forecast = truth + noise that grows with h (decay>0)."""
    y = np.cumsum(rng.normal(0, 1, n + max_h))
    rows = []
    for h in range(1, max_h + 1):
        for t in range(max_h, n + max_h):
            # The naive h-step error has sd sqrt(h); the model is very good at
            # short horizons and much worse than naive at long ones.
            sd = 0.3 * np.sqrt(h) + decay * max(0, h - 3) ** 2
            rows.append((t, h, y[t], y[t] + rng.normal(0, sd)))
    df = pd.DataFrame(rows, columns=["t", "h", "y", "pred"])
    return df, y


def test_by_horizon_finds_steps_that_lose_to_naive():
    rng = np.random.default_rng(9)
    df, _ = _horizon_panel(rng, decay=1.5)
    rep = ForecastDiagnostics(df["y"], df["pred"], time=df["t"], horizon=df["h"]).run()
    bh = rep.by_horizon.set_index("horizon")
    assert list(bh.index) == [1, 2, 3, 4, 5, 6]
    assert bh.loc[1, "naive_skill"] > 0.3
    assert bh.loc[6, "naive_skill"] < 0
    assert bh.loc[6, "dm_q_worse"] < 0.05
    assert bh.loc[1, "dm_q_worse"] > 0.5
    f = next(f for f in rep.findings if f.check == "horizon_worse_than_naive")
    assert "6" in f.message and "1," not in f.message
    assert bh["mae"].is_monotonic_increasing


def test_no_horizon_means_empty_horizon_table():
    rng = np.random.default_rng(10)
    y = _seasonal(50, rng)
    rep = ForecastDiagnostics(y, _signal(50), time=np.arange(50)).run()
    assert rep.by_horizon.empty


def test_per_series_skill_flags_losing_series():
    rng = np.random.default_rng(11)
    n = 120
    rows = []
    for k in range(4):
        y = np.cumsum(rng.normal(0, 1, n)) + 100 * k
        if k < 3:
            pred = y + rng.normal(0, 0.3, n)  # good
        else:
            pred = np.r_[y[0], y[:-1]] + rng.normal(0, 1.5, n)  # worse than naive
        rows += [(f"s{k}", t, y[t], pred[t]) for t in range(n)]
    df = pd.DataFrame(rows, columns=["s", "t", "y", "pred"]).sample(frac=1, random_state=0)
    rep = ForecastDiagnostics(df["y"], df["pred"], time=df["t"], series=df["s"]).run()
    assert rep.n_series == 4 and rep.n_times == n
    bs = rep.by_series
    assert bs.iloc[0]["series"] == "s3"
    assert bs.iloc[0]["relative_loss"] > 1
    assert (bs.set_index("series").loc[["s0", "s1", "s2"], "relative_loss"] < 1).all()
    assert _checks(rep)["series_worse_than_naive"] == "warning"
    assert bs.iloc[0]["dm_q_worse"] < 0.05
    assert (bs.iloc[1:]["dm_q_worse"] > 0.5).all()
    # naive comes from each series' own history, not a neighbouring series
    assert rep.comparison("naive").n == 4 * (n - 1)


def test_bias_detected_and_signed():
    rng = np.random.default_rng(12)
    n = 200
    y = _seasonal(n, rng)
    rep = ForecastDiagnostics(y, _signal(n) - 0.4, time=np.arange(n)).run()
    assert rep.bias["mean"] == pytest.approx(0.4, abs=0.1)
    assert rep.bias["p_value"] < 0.01
    f = next(f for f in rep.findings if f.check == "bias")
    assert "under-predict" in f.message


def test_skill_decay_detected():
    rng = np.random.default_rng(13)
    n = 300
    y = np.cumsum(rng.normal(0, 1, n))
    noise = np.where(np.arange(n) < n // 2, 0.2, 1.6)
    pred = y + rng.normal(0, 1, n) * noise
    rep = ForecastDiagnostics(y, pred, time=np.arange(n)).run()
    st = rep.stability
    assert st["early_skill"] > 0.5 and st["late_skill"] < st["early_skill"]
    assert st["skill_decay_p_value"] < 0.01
    assert _checks(rep)["skill_decay"] == "warning"
    assert len(rep.by_window) == 4
    assert rep.by_window["naive_skill"].iloc[0] > rep.by_window["naive_skill"].iloc[-1]


def test_volatility_increase_alone_is_not_skill_decay():
    rng = np.random.default_rng(14)
    n = 400
    scale = np.where(np.arange(n) < n // 2, 1.0, 4.0)
    y = np.cumsum(rng.normal(0, 1, n) * scale)
    pred = y + rng.normal(0, 0.3, n) * scale  # same relative quality throughout
    rep = ForecastDiagnostics(y, pred, time=np.arange(n)).run()
    checks = _checks(rep)
    assert "skill_decay" not in checks
    assert checks.get("error_growth") == "info"
    assert rep.stability["error_growth"] > 2


def test_stable_model_has_no_stability_findings():
    rng = np.random.default_rng(15)
    n = 300
    y = np.cumsum(rng.normal(0, 1, n))
    rep = ForecastDiagnostics(y, y + rng.normal(0, 0.5, n), time=np.arange(n)).run()
    assert "skill_decay" not in _checks(rep)
    assert rep.ok


# --------------------------------------------------------------------------
# outputs and validation
# --------------------------------------------------------------------------


def test_outputs_serialise():
    rng = np.random.default_rng(16)
    df, _ = _horizon_panel(rng, n=60, max_h=3)
    rep = ForecastDiagnostics(
        df["y"],
        df["pred"],
        time=pd.to_datetime("2024-01-01") + pd.to_timedelta(df["t"], "D"),
        horizon=df["h"],
        season=SEASON,
    ).run()
    d = json.loads(rep.to_json())
    assert d["n"] == len(df)
    assert {c["baseline"] for c in d["comparisons"]} == {"naive", "seasonal_naive"}
    assert len(d["by_horizon"]) == 3
    assert isinstance(d["by_window"][0]["start"], str)
    assert "Forecast diagnostics" in rep.summary()
    assert rep.to_html().startswith('<section class="ml-xray-forecast">')
    assert list(rep.comparison_frame()["baseline"]) == ["naive", "seasonal_naive"]
    assert list(rep.findings_frame().columns)[:3] == ["check", "severity", "message"]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"y_pred": [1.0, 2.0]}, "y_pred has"),
        ({"y_true": [1.0, np.nan, 3.0]}, "NaN"),
        ({"time": [0, 1]}, "time has"),
        ({"time": [0.0, np.nan, 2.0]}, "missing"),
        ({"horizon": [1, 0, 1]}, "positive integers"),
        ({"horizon": [1, 1.5, 1]}, "positive integers"),
        ({"season": 0}, "season"),
        ({"loss": "huber"}, "loss"),
        ({"alpha": 1.0}, "alpha"),
        ({"n_windows": 1}, "n_windows"),
        ({"baseline": [1.0]}, "baseline has"),
        ({"series": ["a", "b"]}, "series has"),
    ],
)
def test_validation(kwargs, match):
    args = {"y_true": [1.0, 2.0, 3.0], "y_pred": [1.0, 2.0, 3.0], "time": [0, 1, 2]}
    args.update(kwargs)
    yt, yp = args.pop("y_true"), args.pop("y_pred")
    with pytest.raises(ValueError, match=match):
        ForecastDiagnostics(yt, yp, **args)


def test_conflicting_actuals_rejected():
    with pytest.raises(ValueError, match="conflicting y_true"):
        ForecastDiagnostics([1.0, 2.0], [1.0, 2.0], time=[0, 0], horizon=[1, 2])


def test_y_train_must_be_keyed_for_panels():
    with pytest.raises(ValueError, match="series"):
        ForecastDiagnostics(
            [1.0, 2.0], [1.0, 2.0], time=[0, 0], series=["a", "b"], y_train=[0.0, 1.0]
        )


def test_marginal_series_loser_is_info_only():
    rng = np.random.default_rng(17)
    n = 60
    rows = []
    for k in range(2):
        y = np.cumsum(rng.normal(0, 1, n))
        naive = np.r_[y[0], y[:-1]]
        # Series s1 is a hair worse than naive; far from significant.
        pred = 0.5 * (y + naive) if k == 0 else naive + rng.normal(0, 0.05, n)
        rows += [(f"s{k}", t, y[t], pred[t]) for t in range(n)]
    df = pd.DataFrame(rows, columns=["s", "t", "y", "pred"])
    rep = ForecastDiagnostics(df["y"], df["pred"], time=df["t"], series=df["s"]).run()
    f = next(f for f in rep.findings if f.check == "series_worse_than_naive")
    assert f.severity == "info" and "s1" in f.message
