import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ml_xray.quantiles import (
    QuantileDiagnostics,
    crps_from_quantiles,
    pinball_loss,
    pit_bins,
    randomized_pit,
)

LEVELS = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])


def _data(n=4000, seed=0, scale=1.0, shift=0.0, hetero=False):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    sigma = 0.5 + 2.0 * x if hetero else np.full(n, 1.0)
    mu = 3.0 * x
    y = mu + sigma * rng.standard_normal(n)
    z = stats.norm.ppf(LEVELS)
    q = (mu + shift)[:, None] + (scale * sigma)[:, None] * z[None, :]
    return x, y, q


# ---- helpers ---------------------------------------------------------------


def test_pinball_loss_matches_definition():
    y = np.array([1.0, 2.0])
    q = np.array([[0.0, 3.0], [2.0, 2.0]])
    pl = pinball_loss(y, q, [0.25, 0.75])
    assert pl[0, 0] == pytest.approx(0.25 * 1.0)
    assert pl[0, 1] == pytest.approx((0.75 - 1) * -2.0)
    assert np.allclose(pl[1], 0.0)


def test_crps_from_dense_quantiles_matches_gaussian_closed_form():
    rng = np.random.default_rng(1)
    y = rng.standard_normal(2000)
    tau = np.linspace(0.005, 0.995, 199)
    q = np.tile(stats.norm.ppf(tau), (y.size, 1))
    approx = crps_from_quantiles(y, q, tau)
    exact = y * (2 * stats.norm.cdf(y) - 1) + 2 * stats.norm.pdf(y) - 1 / math.sqrt(math.pi)
    assert np.mean(approx) == pytest.approx(np.mean(exact), rel=0.01)


def test_pit_bins_and_randomized_pit_ranges():
    q = np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    y = np.array([-1.0, 0.5, 2.0])
    assert pit_bins(y, q).tolist() == [0, 1, 2]
    pit = randomized_pit(y, q, [0.2, 0.8])
    assert 0 <= pit[0] < 0.2 and 0.2 <= pit[1] < 0.8 and 0.8 <= pit[2] <= 1


def test_level_validation():
    with pytest.raises(ValueError):
        QuantileDiagnostics([0.0, 0.5])
    with pytest.raises(ValueError):
        QuantileDiagnostics([0.5, 0.5])
    with pytest.raises(ValueError):
        QuantileDiagnostics([0.1, 0.9]).fit([1.0, 2.0], [[1.0], [2.0]])


# ---- end-to-end --------------------------------------------------------------


def test_calibrated_model_has_no_findings_and_beats_baseline():
    x, y, q = _data(hetero=True)
    _, y_tr, _ = _data(seed=9, hetero=True)
    r = QuantileDiagnostics(LEVELS).fit(y, q, y_train=y_tr, groups=pd.DataFrame({"x": x}))
    assert r.ok, r.findings
    assert r.crps_skill > 0.1 and r.crps_diff_ci[1] < 0
    assert r.baseline_source == "training-quantile"
    assert r.n_crossed_rows == 0
    assert all(abs(lv.coverage - lv.level) < 0.03 for lv in r.levels)
    assert r.pit_chi2_p_value > 0.05
    assert len(r.slices) == 4 and not r.miscalibrated_slices()


def test_overconfident_model_flagged_as_too_narrow():
    _, y, q = _data(scale=0.5)
    r = QuantileDiagnostics(LEVELS).fit(y, q)
    assert not r.ok
    assert r.tail_share > r.expected_tail_share
    assert "too narrow" in r.shape
    assert any("overconfident" in f for f in r.findings)
    low = [lv for lv in r.levels if lv.level < 0.5]
    assert all(lv.direction == "high" and lv.significant for lv in low)


def test_underconfident_model_flagged_as_too_wide():
    _, y, q = _data(scale=2.0)
    r = QuantileDiagnostics(LEVELS).fit(y, q)
    assert r.tail_share < r.expected_tail_share
    assert any("underconfident" in f for f in r.findings)


def test_biased_model_reports_direction():
    _, y, q = _data(shift=-0.5)  # predictions too low -> y lands high
    r = QuantileDiagnostics(LEVELS).fit(y, q)
    assert r.mean_pit > 0.5
    assert any("under-predicts" in f for f in r.findings)
    assert all(lv.direction == "low" for lv in r.levels)


def test_crossing_detected_and_rearrangement_never_hurts():
    rng = np.random.default_rng(3)
    _, y, q = _data()
    q = q.copy()
    idx = rng.choice(len(y), 300, replace=False)
    q[idx, 4], q[idx, 2] = q[idx, 2], q[idx, 4].copy()
    r = QuantileDiagnostics(LEVELS).fit(y, q)
    assert r.n_crossed_rows == 300
    assert r.crossing_rate == pytest.approx(300 / len(y))
    assert r.max_crossing_severity > 0
    assert r.rearrangement_gain >= 0
    assert any("crossing" in f for f in r.findings)
    raw = QuantileDiagnostics(LEVELS, rearrange=False).fit(y, q)
    assert raw.mean_pinball >= r.mean_pinball


def test_constant_model_does_not_beat_baseline():
    _, y, _ = _data(n=1500)
    const = np.tile(np.quantile(y, LEVELS), (y.size, 1))
    r = QuantileDiagnostics(LEVELS).fit(y, const)
    assert r.baseline_source == "in-sample"
    assert r.crps_skill == pytest.approx(0.0, abs=1e-12)
    assert any("no significant CRPS gain" in f for f in r.findings)


def test_supplied_baseline_vector_and_matrix_agree():
    _, y, q = _data(n=800)
    b = np.quantile(y, LEVELS)
    r1 = QuantileDiagnostics(LEVELS).fit(y, q, baseline=b)
    r2 = QuantileDiagnostics(LEVELS).fit(y, q, baseline=np.tile(b, (y.size, 1)))
    assert r1.baseline_source == "supplied"
    assert r1.baseline_crps == pytest.approx(r2.baseline_crps)


def test_unsorted_levels_reorder_columns():
    _, y, q = _data(n=1000)
    perm = np.array([3, 0, 6, 1, 5, 2, 4])
    a = QuantileDiagnostics(LEVELS).fit(y, q)
    b = QuantileDiagnostics(LEVELS[perm]).fit(y, q[:, perm])
    assert a.crps == pytest.approx(b.crps)
    assert [lv.level for lv in b.levels] == sorted(LEVELS.tolist())
    assert b.n_crossed_rows == 0


def test_conditional_miscalibration_found_in_slice():
    # homoscedastic quantiles on heteroscedastic data: narrow for large x, wide for small x
    rng = np.random.default_rng(5)
    n = 6000
    x = rng.uniform(0, 1, n)
    sigma = 0.3 + 2.0 * x
    y = sigma * rng.standard_normal(n)
    q = np.tile(np.quantile(y, LEVELS), (n, 1))
    r = QuantileDiagnostics(LEVELS).fit(y, q, groups=pd.Series(x, name="x"))
    bad = r.miscalibrated_slices()
    assert bad
    shapes = {s.level: s.shape for s in bad}
    assert any("too narrow" in v for v in shapes.values())
    assert any("too wide" in v for v in shapes.values())
    assert any("slice(s) miscalibrated" in f for f in r.findings)


def test_categorical_groups_and_min_support():
    _, y, q = _data(n=1000)
    g = np.array(["a"] * 970 + ["b"] * 30)
    r = QuantileDiagnostics(LEVELS, min_support=50).fit(y, q, groups=g)
    assert all(s.n >= 50 for s in r.slices)


def test_nonfinite_rows_dropped():
    _, y, q = _data(n=500)
    y = y.copy()
    q = q.copy()
    y[0] = np.nan
    q[1, 3] = np.inf
    r = QuantileDiagnostics(LEVELS).fit(y, q, groups=np.arange(500) % 2)
    assert r.n == 498 and r.n_dropped == 2
    with pytest.raises(ValueError):
        QuantileDiagnostics(LEVELS).fit(np.full(3, np.nan), np.zeros((3, LEVELS.size)))


def test_groups_length_mismatch():
    _, y, q = _data(n=200)
    with pytest.raises(ValueError):
        QuantileDiagnostics(LEVELS).fit(y, q, groups=np.zeros(10))


def test_single_level():
    _, y, q = _data(n=2000)
    r = QuantileDiagnostics([0.5]).fit(y, q[:, 3])
    assert len(r.levels) == 1 and r.n_crossed_rows == 0
    assert abs(r.levels[0].coverage - 0.5) < 0.05


def test_pit_counts_sum_and_expected():
    _, y, q = _data(n=1200)
    r = QuantileDiagnostics(LEVELS).fit(y, q)
    assert sum(r.pit_counts) == r.n
    assert sum(r.pit_expected) == pytest.approx(r.n)
    assert len(r.pit_counts) == LEVELS.size + 1


def test_serialisation_summary_and_html(tmp_path):
    x, y, q = _data(n=1500, scale=0.6)
    r = QuantileDiagnostics(LEVELS).fit(y, q, groups=pd.DataFrame({"x": x}))
    d = json.loads(r.to_json(str(tmp_path / "q.json")))
    assert d["n"] == r.n and len(d["levels"]) == LEVELS.size
    assert d["shape"] == r.shape and isinstance(d["crps_diff_ci"], list)
    text = r.summary()
    assert "Quantile predictions" in text and "Findings" in text
    html = r.to_html(str(tmp_path / "q.html"))
    assert "Quantile predictions" in html and (tmp_path / "q.html").exists()
    assert len(r.levels_frame()) == LEVELS.size
    assert list(r.to_frame().columns)[:3] == ["group", "level", "n"]
    assert bool(r) is r.ok


def test_deterministic_given_seed():
    _, y, q = _data(n=700)
    a = QuantileDiagnostics(LEVELS, random_state=4).fit(y, q)
    b = QuantileDiagnostics(LEVELS, random_state=4).fit(y, q)
    assert a.pit_ks_p_value == b.pit_ks_p_value and a.mean_pit == b.mean_pit


def test_false_alarm_rate_on_calibrated_models_is_controlled():
    flagged = 0
    for seed in range(40):
        x, y, q = _data(n=1000, seed=seed, hetero=True)
        _, y_tr, _ = _data(n=1000, seed=seed + 100, hetero=True)
        r = QuantileDiagnostics(LEVELS).fit(y, q, y_train=y_tr, groups=pd.DataFrame({"x": x}))
        flagged += not r.ok
    assert flagged / 40 <= 0.2
