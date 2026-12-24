from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from ml_xray.power import (
    EvaluationPower,
    hanley_mcneil_se,
    minimum_detectable_difference,
    paired_power,
    required_n_difference,
    required_n_proportion,
    wilson_interval,
)


def _binary(n=2000, acc=0.85, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    flip = rng.random(n) > acc
    pred = np.where(flip, 1 - y, y)
    score = np.clip(0.5 + (2 * y - 1) * 0.3 + rng.normal(0, 0.3, n), 0, 1)
    return y, pred, score


# ------------------------------------------------------------------ helpers
def test_wilson_matches_known_values():
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3)
    assert hi == pytest.approx(0.5962, abs=1e-3)
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == 1.0
    assert all(math.isnan(v) for v in wilson_interval(0, 0))


def test_required_n_proportion_classic():
    # textbook: p=0.5, ±5 points, 95% -> 385
    assert required_n_proportion(0.5, 0.05) == 385
    # degenerate rates still need more than one row
    assert required_n_proportion(1.0, 0.05) > 10
    with pytest.raises(ValueError):
        required_n_proportion(0.5, 0)


def test_mdd_and_required_n_are_inverse():
    sd, n = 0.3, 1000
    mdd = minimum_detectable_difference(sd, n)
    assert paired_power(mdd, sd, n) == pytest.approx(0.8, abs=0.01)
    need = required_n_difference(mdd, sd)
    assert abs(need - n) <= 2


def test_mdd_achieves_nominal_power_by_simulation():
    rng = np.random.default_rng(1)
    n, sd = 400, 1.0
    delta = minimum_detectable_difference(sd, n)
    rejects = 0
    sims = 2000
    for _ in range(sims):
        d = rng.normal(delta, sd, n)
        z = d.mean() / (d.std(ddof=1) / math.sqrt(n))
        rejects += abs(z) > 1.96
    assert rejects / sims == pytest.approx(0.8, abs=0.04)


def test_hanley_mcneil_close_to_bootstrap():
    rng = np.random.default_rng(2)
    n_pos = n_neg = 300
    from ml_xray.power import _auc

    y = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
    s = np.r_[rng.normal(1, 1, n_pos), rng.normal(0, 1, n_neg)]
    auc = _auc(y, s)
    boots = []
    for _ in range(400):
        i = np.r_[rng.integers(0, n_pos, n_pos), n_pos + rng.integers(0, n_neg, n_neg)]
        boots.append(_auc(y[i], s[i]))
    se_hm = hanley_mcneil_se(auc, n_pos, n_neg)
    assert se_hm == pytest.approx(np.std(boots), rel=0.25)


# ----------------------------------------------------------- classification
def test_binary_metrics_and_required_n():
    y, pred, score = _binary(n=500)
    rep = EvaluationPower(target_half_width=0.02).fit(y, pred, proba=score)
    assert rep.task == "classification"
    m = rep.metrics.set_index("metric")
    assert set(m.index) == {"accuracy", "recall", "precision", "specificity", "roc_auc"}
    acc = m.loc["accuracy"]
    assert acc["value"] == pytest.approx((y == pred).mean())
    assert acc["ci_low"] < acc["value"] < acc["ci_high"]
    # ±2 points at ~85% needs ~1225 rows; 500 is not enough
    assert not acc["adequate"]
    assert 1100 < acc["required_n"] < 1400
    # recall uses positives only, so required total rows ≈ 2x the positives needed
    assert m.loc["recall", "n_effective"] == int(y.sum())
    assert m.loc["recall", "required_n"] > acc["required_n"]
    assert any(f.kind == "imprecise_metric" for f in rep.findings)
    assert rep.ok  # warnings only by default


def test_large_set_is_adequate_and_fail_gate():
    y, pred, _ = _binary(n=20000)
    rep = EvaluationPower(target_half_width=0.02).fit(y, pred)
    assert rep.metrics.set_index("metric").loc["accuracy", "adequate"]
    y, pred, _ = _binary(n=200)
    rep = EvaluationPower(target_half_width=0.02, fail_on_imprecise=True).fit(y, pred)
    assert not rep.ok


def test_auc_required_n_scales_inverse_square():
    y, pred, score = _binary(n=1000)
    a = EvaluationPower(target_half_width=0.02).fit(y, pred, proba=score)
    b = EvaluationPower(target_half_width=0.01).fit(y, pred, proba=score)
    ra = a.metrics.set_index("metric").loc["roc_auc", "required_n"]
    rb = b.metrics.set_index("metric").loc["roc_auc", "required_n"]
    assert rb / ra == pytest.approx(4, rel=0.01)


def test_multiclass_only_accuracy():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 4, 800)
    pred = np.where(rng.random(800) < 0.7, y, rng.integers(0, 4, 800))
    rep = EvaluationPower().fit(y, pred)
    assert rep.metrics["metric"].tolist() == ["accuracy"]
    with pytest.raises(ValueError, match="binary"):
        EvaluationPower().fit(y, pred, proba=rng.random(800))


def test_string_labels_and_positive_label():
    y = np.array(["spam", "ham"] * 100)
    pred = y.copy()
    pred[:20] = np.where(pred[:20] == "spam", "ham", "spam")
    rep = EvaluationPower().fit(y, pred, positive_label="spam")
    m = rep.metrics.set_index("metric")
    assert m.loc["recall", "n_effective"] == 100
    with pytest.raises(ValueError, match="positive_label"):
        EvaluationPower().fit(y, pred, positive_label="eggs")


# --------------------------------------------------------------- comparison
def test_paired_comparison_detects_real_gain():
    rng = np.random.default_rng(4)
    n = 3000
    y = rng.integers(0, 2, n)
    wrong_a = rng.random(n) < 0.20
    # B fixes ~a third of A's errors and breaks few new rows: correlated errors
    wrong_b = wrong_a & (rng.random(n) < 0.66) | (~wrong_a & (rng.random(n) < 0.01))
    a = np.where(wrong_a, 1 - y, y)
    b = np.where(wrong_b, 1 - y, y)
    rep = EvaluationPower(target_difference=0.01).fit(y, a, y_pred_b=b)
    c = rep.comparison
    assert c["paired"]
    assert c["observed_difference"] == pytest.approx((b == y).mean() - (a == y).mean())
    assert c["p_value"] < 1e-6
    assert c["error_correlation"] > 0.5
    # correlated errors -> paired MDD well below the independent-errors bound
    unpaired = EvaluationPower().fit(y, a).comparison
    assert not unpaired["paired"]
    assert c["minimum_detectable_difference"] < unpaired["minimum_detectable_difference"]
    assert not any(f.kind == "inconclusive_comparison" for f in rep.findings)


def test_inconclusive_comparison_flagged():
    rng = np.random.default_rng(5)
    n = 300
    y = rng.integers(0, 2, n)
    a = np.where(rng.random(n) < 0.2, 1 - y, y)
    b = np.where(rng.random(n) < 0.2, 1 - y, y)
    rep = EvaluationPower(target_difference=0.01).fit(y, a, y_pred_b=b)
    kinds = {f.kind for f in rep.findings}
    assert "underpowered_comparison" in kinds
    assert rep.comparison["required_n_for_target"] > n
    assert 0 < rep.comparison["power_at_target"] < 0.5
    if rep.comparison["p_value"] >= 0.05 and abs(rep.comparison["observed_difference"]) < (
        rep.comparison["minimum_detectable_difference"]
    ):
        assert "inconclusive_comparison" in kinds


def test_identical_models():
    y, pred, _ = _binary(n=300)
    rep = EvaluationPower().fit(y, pred, y_pred_b=pred)
    assert rep.comparison["observed_difference"] == 0
    assert rep.comparison["p_value"] == 1.0


# --------------------------------------------------------------- regression
def test_regression_metrics_and_comparison():
    rng = np.random.default_rng(6)
    n = 1000
    y = rng.normal(10, 3, n)
    a = y + rng.normal(0, 1.0, n)
    b = y + rng.normal(0, 0.9, n)
    rep = EvaluationPower(target_half_width=0.05, target_difference=0.05).fit(y, a, y_pred_b=b)
    assert rep.task == "regression"
    m = rep.metrics.set_index("metric")
    mae = np.abs(a - y).mean()
    assert m.loc["mae", "value"] == pytest.approx(mae)
    assert m.loc["mae", "target_half_width"] == pytest.approx(0.05 * mae)
    assert m.loc["rmse", "value"] == pytest.approx(np.sqrt(((a - y) ** 2).mean()))
    assert rep.comparison["metric"] == "mae"
    assert rep.comparison["observed_difference"] < 0  # B has lower MAE
    with pytest.raises(ValueError, match="classification"):
        EvaluationPower().fit(y, a, proba=rng.random(n))


def test_mae_ci_coverage():
    rng = np.random.default_rng(7)
    true_mae = math.sqrt(2 / math.pi)  # E|N(0,1)|
    hits = 0
    sims = 300
    for _ in range(sims):
        y = rng.normal(0, 5, 200)
        rep = EvaluationPower(task="regression").fit(y, y + rng.normal(0, 1, 200))
        r = rep.metrics.set_index("metric").loc["mae"]
        hits += r["ci_low"] <= true_mae <= r["ci_high"]
    assert hits / sims == pytest.approx(0.95, abs=0.04)


# ------------------------------------------------------------------- slices
def test_slices_flag_small_groups():
    y, pred, _ = _binary(n=3000)
    groups = np.where(np.arange(3000) < 2950, "big", "tiny")
    rep = EvaluationPower(target_half_width=0.05).fit(y, pred, groups=groups)
    s = rep.slices.set_index("group")
    assert s.loc["tiny", "n"] == 50
    assert not s.loc["tiny", "adequate"]
    assert s.loc["big", "adequate"]
    assert rep.slices.iloc[0]["group"] == "tiny"  # inadequate first
    assert any(f.kind == "small_slices" for f in rep.findings)


def test_slices_handle_missing_and_singletons_regression():
    rng = np.random.default_rng(8)
    y = rng.normal(0, 1, 100)
    p = y + rng.normal(0, 0.5, 100)
    groups = pd.Series(["a"] * 98 + [None, "solo"])
    rep = EvaluationPower().fit(y, p, groups=groups)
    s = rep.slices.set_index("group")
    assert "<missing>" in s.index and "solo" in s.index
    assert not s.loc["solo", "adequate"]


# ------------------------------------------------------------- validation / io
def test_validation_errors():
    with pytest.raises(ValueError):
        EvaluationPower(confidence=1.5)
    with pytest.raises(ValueError):
        EvaluationPower(power=1)
    with pytest.raises(ValueError):
        EvaluationPower(task="ranking")
    with pytest.raises(ValueError):
        EvaluationPower(target_difference=0)
    with pytest.raises(ValueError, match="same length"):
        EvaluationPower().fit([0, 1, 1], [0, 1])
    with pytest.raises(ValueError, match="missing"):
        EvaluationPower().fit([0, 1, None], [0, 1, 1])
    with pytest.raises(ValueError, match="at least 2"):
        EvaluationPower().fit([1], [1])


def test_summary_and_json_roundtrip():
    y, pred, score = _binary(n=400)
    b = pred.copy()
    b[:10] = y[:10]
    rep = EvaluationPower(target_difference=0.02).fit(y, pred, proba=score, groups=y, y_pred_b=b)
    text = rep.summary()
    assert "accuracy" in text and "roc_auc" in text and "MDD" in text
    d = json.loads(rep.to_json())
    assert d["n"] == 400 and isinstance(d["metrics"], list) and d["slices"]
