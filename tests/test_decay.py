"""Tests for ml_xray.decay."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import brier_score_loss, log_loss, mean_squared_error, r2_score, roc_auc_score

from ml_xray.decay import DecayEval, mann_kendall, window_changepoints


def _monthly(n=12000, seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    return rng, ts, np.asarray(ts.month)


def _clf(err_rate, rng):
    y = rng.integers(0, 2, len(err_rate))
    pred = np.where(rng.random(len(y)) < err_rate, 1 - y, y)
    return y, pred


def test_stable_model_no_decay():
    hits = 0
    for seed in range(10):
        rng, ts, _ = _monthly(6000, seed)
        y, pred = _clf(np.full(len(ts), 0.1), rng)
        rep = DecayEval(windows="M", n_perm=199, n_boot=200, seed=seed).fit(y, pred, ts).report()
        hits += len(rep.changepoints) > 0
        assert rep.comparison["metric_reference"] == pytest.approx(0.9, abs=0.03)
    assert hits <= 2


def test_step_change_located_and_decay_flagged():
    rng, ts, mon = _monthly()
    y, pred = _clf(np.where(mon >= 9, 0.2, 0.1), rng)
    rep = DecayEval(windows="M").fit(y, pred, ts).report()
    assert list(rep.changepoints["window"]) == ["2025-09"]
    cp = rep.changepoints.iloc[0]
    assert cp.worse and cp.metric_after < cp.metric_before
    assert rep.comparison["decayed"]
    assert rep.comparison["ci_high"] < 0
    assert rep.windows.loc[rep.windows.window == "2025-10", "segment"].item() == 1
    checks = {f.check for f in rep.findings}
    assert {"decay", "changepoint"} <= checks


def test_two_change_points():
    rng, ts, mon = _monthly(20000)
    rate = np.select([mon <= 4, mon <= 8], [0.1, 0.25], 0.1)
    y, pred = _clf(rate, rng)
    rep = DecayEval(windows="M").fit(y, pred, ts).report()
    assert list(rep.changepoints["window"]) == ["2025-05", "2025-09"]
    assert list(rep.changepoints["worse"]) == [True, False]
    assert not rep.comparison["decayed"]


def test_trend_regression_mae():
    rng, ts, mon = _monthly()
    y = rng.normal(size=len(ts))
    pred = y + rng.normal(scale=1 + 0.05 * mon)
    rep = DecayEval(windows="M").fit(y, pred, ts).report()
    assert rep.task == "regression" and rep.metric == "mae"
    t = rep.trend
    assert t["slope"] > 0 and t["p_value"] < 0.01 and t["mk_p_value"] < 0.01
    assert t["sen_slope"] == pytest.approx(0.05 * np.sqrt(2 / np.pi), rel=0.3)
    assert any(f.check == "trend" and f.severity.name == "WARN" for f in rep.findings)


def test_trend_random_effects_absorbs_window_noise():
    # big window-to-window shocks without trend: inverse-variance WLS alone would
    # overstate precision; DerSimonian-Laird tau2 should be positive.
    rng, ts, mon = _monthly(24000, 3)
    shock = rng.normal(scale=0.4, size=13)[mon]
    y = rng.normal(size=len(ts))
    pred = y + rng.normal(scale=np.exp(shock))
    rep = DecayEval(windows="M").fit(y, pred, ts).report()
    assert rep.trend["tau2"] > 0
    naive_se = np.sqrt(1 / np.sum((np.arange(12) - 5.5) ** 2 / rep.windows["se"].to_numpy() ** 2))
    assert rep.trend["se"] > 2 * naive_se


def test_mann_kendall_exact():
    mk = mann_kendall(np.arange(10.0))
    assert mk["s"] == 45 and mk["tau"] == 1 and mk["sen_slope"] == pytest.approx(1)
    assert mk["p_value"] < 0.001
    mk = mann_kendall([3, 1, 2, 2, 5], t=[0, 2, 4, 6, 8])
    assert mk["s"] == 3
    y = np.array([3, 1, 2, 2, 5.0])
    i, j = np.triu_indices(5, 1)
    assert mk["s"] == np.sign(y[j] - y[i]).sum()
    assert np.isnan(mann_kendall([1.0, 2.0])["p_value"])


def test_window_changepoints_direct():
    counts = np.full(10, 100.0)
    sums = np.array([10] * 6 + [30] * 4, dtype=float)
    cps = window_changepoints(sums, counts, sigma=0.35, n_perm=499)
    assert [c["boundary"] for c in cps] == [6]
    assert window_changepoints(sums, counts, sigma=0.0) == []
    flat = window_changepoints(np.full(10, 10.0), counts, sigma=0.3, n_perm=199)
    assert flat == []


def test_window_permutation_resists_clustered_noise():
    # rows within a window share a random effect: a row-level test would fire,
    # the window-permutation test should not (most of the time)
    hits = 0
    for seed in range(10):
        rng, ts, mon = _monthly(12000, 100 + seed)
        rate = np.clip(0.15 + rng.normal(scale=0.03, size=13)[mon], 0.01, 0.9)
        y, pred = _clf(rate, rng)
        rep = DecayEval(windows="M", n_perm=199, n_boot=100, seed=seed).fit(y, pred, ts).report()
        hits += len(rep.changepoints) > 0
    assert hits <= 3


def test_mix_decomposition_exact_and_mix_finding():
    rng, ts, mon = _monthly()
    late = mon >= 7
    hard = rng.random(len(ts)) < np.where(late, 0.6, 0.2)
    seg = np.where(hard, "hard", "easy")
    y, pred = _clf(np.where(hard, 0.3, 0.05), rng)
    rep = DecayEval(windows="M").fit(y, pred, ts, groups=pd.Series(seg, name="seg")).report()
    m = rep.mix.iloc[0]
    assert m.within + m.mix + m.new_levels == pytest.approx(m.loss_change, abs=1e-12)
    assert m.mix_share > 0.8
    assert any(f.check == "mix_shift" for f in rep.findings)
    assert not any(f.check == "slice_decay" for f in rep.findings)


def test_slice_decay_and_new_levels():
    rng, ts, mon = _monthly()
    region = rng.choice(["a", "b", "c"], len(ts))
    region = np.where((mon == 12) & (rng.random(len(ts)) < 0.2), "new", region)
    y, pred = _clf(np.where((mon >= 9) & (region == "b"), 0.4, 0.1), rng)
    rep = DecayEval(windows="M").fit(y, pred, ts, groups={"region": region}).report()
    top = rep.slices.iloc[0]
    assert top.level == "b" and top.worse and top.q_value < 1e-4
    assert "new" not in set(rep.slices["level"])
    m = rep.mix.iloc[0]
    assert m.new_levels != 0
    assert m.within + m.mix + m.new_levels == pytest.approx(m.loss_change, abs=1e-12)
    assert any(f.check == "slice_decay" and "region=b" in f.message for f in rep.findings)


def test_drift_attribution_explains_covariate_shift():
    rng, ts, mon = _monthly()
    x = rng.normal(size=len(ts)) + (mon >= 7) * 1.5
    noise = rng.normal(size=len(ts))
    y, pred = _clf(1 / (1 + np.exp(-(x - 2))), rng)
    X = pd.DataFrame({"x": x, "noise": noise, "cat": rng.choice(list("pq"), len(ts))})
    rep = DecayEval(windows="M").fit(y, pred, ts, X=X).report()
    d = rep.drift.set_index("feature")
    assert rep.drift.iloc[0].feature == "x"
    assert d.loc["x", "explained_share"] > 0.7
    assert abs(d.loc["noise", "explained_share"]) < 0.2
    assert d.loc["x", "tv_distance"] > 0.3
    assert any(f.check == "drift" and "x shifted" in f.message for f in rep.findings)


def test_label_shift_finding():
    rng, ts, mon = _monthly()
    y = (rng.random(len(ts)) < np.where(mon >= 7, 0.6, 0.1)).astype(int)
    # model good on class 0, bad on class 1
    pred = np.where(rng.random(len(ts)) < np.where(y == 1, 0.5, 0.05), 1 - y, y)
    rep = DecayEval(windows="M").fit(y, pred, ts).report()
    lab = rep.drift.set_index("feature").loc["<label>"]
    assert lab.explained_share == pytest.approx(1.0, abs=0.15)
    assert any(f.check == "label_shift" for f in rep.findings)


@pytest.mark.parametrize("metric", ["log_loss", "brier", "auc"])
def test_probability_metrics_match_sklearn(metric):
    rng, ts, mon = _monthly(4000)
    y = rng.integers(0, 2, len(ts))
    p = np.clip(0.5 + (y - 0.5) * rng.uniform(0, 0.8, len(ts)), 0.01, 0.99)
    rep = DecayEval(metric, windows="Q", n_boot=50).fit(y, None, ts, y_score=p).report()
    q = (mon - 1) // 3
    fn = {"log_loss": log_loss, "brier": brier_score_loss, "auc": roc_auc_score}[metric]
    for w in range(4):
        assert rep.windows.metric[w] == pytest.approx(fn(y[q == w], p[q == w]), rel=1e-9)
    assert rep.higher_is_better == (metric == "auc")


@pytest.mark.parametrize("metric", ["rmse", "mse", "r2"])
def test_regression_metrics_match_sklearn(metric):
    rng, ts, mon = _monthly(4000)
    y = rng.normal(size=len(ts))
    pred = y + rng.normal(scale=0.5, size=len(ts))
    rep = DecayEval(metric, windows="Q", n_boot=50).fit(y, pred, ts).report()
    q = (mon - 1) // 3
    for w in range(4):
        a, b = y[q == w], pred[q == w]
        ref = {"rmse": np.sqrt(mean_squared_error(a, b)), "mse": mean_squared_error(a, b)}
        ref["r2"] = r2_score(a, b)
        assert rep.windows.metric[w] == pytest.approx(ref[metric], rel=1e-9)
        assert rep.windows.ci_low[w] <= rep.windows.metric[w] <= rep.windows.ci_high[w]


def test_multiclass_probabilities():
    rng, ts, mon = _monthly(3000)
    y = rng.integers(0, 3, len(ts))
    p = rng.dirichlet(np.ones(3), len(ts))
    p[np.arange(len(y)), y] += 1
    p /= p.sum(1, keepdims=True)
    rep = DecayEval("log_loss", windows="Q", n_boot=20).fit(y, None, ts, y_score=p).report()
    q = (mon - 1) // 3
    assert rep.windows.metric[0] == pytest.approx(log_loss(y[q == 0], p[q == 0]), rel=1e-9)
    acc = DecayEval(windows="Q", n_boot=20).fit(y, None, ts, y_score=p).report()
    assert acc.metric == "accuracy"
    assert acc.windows.metric[0] == pytest.approx(np.mean(p[q == 0].argmax(1) == y[q == 0]))


def test_equal_count_windows_numeric_time_ties_together():
    rng = np.random.default_rng(1)
    t = np.repeat(np.arange(100), 50)  # 100 timestamps x 50 rows
    y, pred = _clf(np.where(t >= 70, 0.3, 0.1), rng)
    rep = DecayEval(windows=20).fit(y, pred, t).report()
    assert len(rep.windows) == 20
    assert (rep.windows["n"] % 50 == 0).all()
    assert rep.changepoints["window"].tolist() == ["w14"]


def test_sparse_windows_marked_and_skipped():
    rng, ts, mon = _monthly(3000)
    keep = (mon != 6) | (rng.random(len(ts)) < 0.05)
    y, pred = _clf(np.full(keep.sum(), 0.1), rng)
    rep = DecayEval(windows="M", min_rows=50).fit(y, pred, ts[keep]).report()
    assert rep.windows.loc[rep.windows.window == "2025-06", "sparse"].item()
    assert rep.trend["n_windows"] == 11
    assert any(f.check == "sparse_windows" for f in rep.findings)


def test_timezone_aware_and_auto_task():
    rng, ts, _ = _monthly(2000)
    tz = pd.DatetimeIndex(ts).tz_localize("UTC").tz_convert("America/New_York")
    y, pred = _clf(np.full(len(ts), 0.1), rng)
    rep = DecayEval(windows="Q", n_boot=20).fit(y.astype(str), pred.astype(str), tz).report()
    assert rep.task == "classification" and len(rep.windows) >= 4


def test_errors():
    y = np.array([0, 1] * 20)
    ts = pd.date_range("2025-01-01", periods=40, freq="D")
    with pytest.raises(ValueError, match="unknown metric"):
        DecayEval("f1")
    with pytest.raises(ValueError, match="timestamps"):
        DecayEval().fit(y, y)
    with pytest.raises(ValueError, match="one window"):
        DecayEval(windows="Y").fit(y, y, ts)
    with pytest.raises(ValueError, match="needs y_score"):
        DecayEval("auc").fit(y, y, ts)
    with pytest.raises(ValueError, match="exceeds"):
        DecayEval(windows="W", n_reference=5, n_recent=3).fit(y, y, ts)
    with pytest.raises(ValueError, match="needs task='regression'"):
        DecayEval("mae", task="classification")._resolve_task(y, y, None)
    with pytest.raises(RuntimeError):
        DecayEval().report()


def test_export_and_determinism():
    rng, ts, mon = _monthly(5000)
    region = rng.choice(["a", "b"], len(ts))
    y, pred = _clf(np.where(mon >= 9, 0.2, 0.1), rng)
    X = pd.DataFrame({"x": rng.normal(size=len(ts)), "c": rng.choice(["u", None], len(ts))})
    a = DecayEval(windows="M", seed=7).fit(y, pred, ts, groups={"region": region}, X=X).report()
    b = DecayEval(windows="M", seed=7).fit(y, pred, ts, groups={"region": region}, X=X).report()
    pd.testing.assert_frame_equal(a.windows, b.windows)
    assert a.comparison == b.comparison
    d = a.to_dict()
    json.dumps(d)
    assert d["metric"] == "accuracy" and len(d["windows"]) == 12
    md = a.to_markdown()
    assert md.startswith("## Performance decay: accuracy") and "| region=" in md
    assert "accuracy" in a.summary()


def test_auc_bootstrap_matches_resampled_auc():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 300).astype(float)
    s = np.round(rng.random(300) * 0.5 + y * 0.3, 2)  # with ties
    ev = DecayEval("auc", n_boot=50, seed=0)
    fast = ev._boot_auc(np.arange(300), y, s, np.random.default_rng(1))
    r2 = np.random.default_rng(1)
    slow = []
    for _ in range(50):
        c = np.bincount(r2.integers(0, 300, size=300), minlength=300)
        idx = np.repeat(np.arange(300), c)
        slow.append(roc_auc_score(y[idx], s[idx]))
    np.testing.assert_allclose(fast, slow, rtol=1e-12)
