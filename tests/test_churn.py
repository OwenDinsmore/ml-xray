"""Tests for ml_xray.churn.PredictionChurn."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

from ml_xray.churn import PredictionChurn, wilson_interval


def _rng(seed=0):
    return np.random.default_rng(seed)


def test_identical_predictions_no_churn():
    a = np.array([0, 1, 1, 0, 2] * 20)
    r = PredictionChurn(max_flip_rate=0.0).fit(a, a.copy(), y_true=a)
    assert r.n_flips == 0
    assert r.flip_rate == 0
    assert r.flip_rate_ci[0] == 0
    assert r.ok
    assert len(r.directional) == 0
    assert r.outcomes["broken"] == 0 and r.outcomes["fixed"] == 0
    assert r.outcomes["mcnemar_p"] == 1.0
    assert r.flipped_rows().size == 0


def test_counts_and_outcomes_exact():
    y = np.array([0, 0, 1, 1, 2, 2, 0, 1])
    a = np.array([0, 1, 1, 0, 2, 1, 0, 1])  # right: 0,2,4,6,7
    b = np.array([0, 0, 1, 2, 1, 2, 1, 1])  # right: 0,1,2,5,7
    r = PredictionChurn().fit(a, b, y_true=y)
    o = r.outcomes
    assert r.n_flips == int((a != b).sum()) == 5
    assert o["fixed"] == 2  # rows 1, 5
    assert o["broken"] == 2  # rows 4, 6
    assert o["wrong_to_wrong"] == 1  # row 3
    assert o["both_right"] == 3
    assert o["both_wrong_same"] == 0
    assert (
        sum(o[k] for k in ("both_right", "both_wrong_same", "fixed", "broken", "wrong_to_wrong"))
        == 8
    )
    assert o["accuracy_a"] == pytest.approx(5 / 8)
    assert o["accuracy_b"] == pytest.approx(5 / 8)
    assert o["negative_flip_rate"] == pytest.approx(2 / 8)
    assert o["mcnemar_p"] == pytest.approx(1.0)
    assert o["broken_share_of_flips"] == pytest.approx(2 / 5)
    np.testing.assert_array_equal(r.flipped_rows(), [1, 3, 4, 5, 6])
    t = r.transitions
    assert t.to_numpy().sum() == 8
    assert t.loc[0, 1] == 1 and t.loc[1, 2] == 1


def test_wilson_interval_known_values():
    lo, hi = wilson_interval(10, 100)
    assert lo == pytest.approx(0.0552, abs=1e-3)
    assert hi == pytest.approx(0.1744, abs=1e-3)
    assert wilson_interval(0, 50)[0] == 0
    assert np.isnan(wilson_interval(0, 0)[0])


def test_flip_gate_uses_lower_bound():
    rng = _rng(1)
    a = rng.integers(0, 2, 200)
    b = a.copy()
    b[:12] = 1 - b[:12]  # 6% flips
    # CI lower bound is ~3.4%, so a 5% cap does not fail on noise ...
    assert PredictionChurn(max_flip_rate=0.05).fit(a, b).ok
    # ... but a 1% cap does.
    r = PredictionChurn(max_flip_rate=0.01).fit(a, b)
    assert not r.ok
    assert any(f.kind == "flip_rate" for f in r.findings)


def test_accuracy_regression_detected_by_mcnemar():
    rng = _rng(2)
    n = 1000
    y = rng.integers(0, 2, n)
    a = y.copy()
    a[rng.random(n) < 0.1] ^= 1
    b = a.copy()
    right = np.flatnonzero(a == y)
    b[right[:60]] ^= 1  # 60 broken, 0 fixed
    r = PredictionChurn().fit(a, b, y_true=y)
    o = r.outcomes
    assert o["broken"] == 60 and o["fixed"] == 0
    assert o["mcnemar_p"] == pytest.approx(binomtest(0, 60, 0.5).pvalue)
    assert o["accuracy_delta"] == pytest.approx(-0.06)
    lo, hi = o["accuracy_delta_ci"]
    assert lo < -0.06 < hi < 0
    assert not r.ok
    assert any(f.kind == "accuracy_regression" for f in r.findings)


def test_hidden_regressions_warning_when_net_gain():
    rng = _rng(3)
    n = 1000
    y = rng.integers(0, 2, n)
    a = y.copy()
    a[:200] ^= 1  # 80% accurate
    b = a.copy()
    b[:100] ^= 1  # 100 fixes
    b[500:540] ^= 1  # 40 breaks
    r = PredictionChurn().fit(a, b, y_true=y)
    assert r.outcomes["accuracy_delta"] > 0
    kinds = {f.kind for f in r.findings}
    assert "hidden_regressions" in kinds
    assert "accuracy_regression" not in kinds
    assert r.ok
    r2 = PredictionChurn(max_negative_flip_rate=0.01).fit(a, b, y_true=y)
    assert not r2.ok
    assert any(f.kind == "negative_flip_rate" for f in r2.findings)


def test_directional_shift_detected_and_oriented():
    rng = _rng(4)
    n = 2000
    a = rng.choice(["cat", "dog", "fox"], n)
    b = a.copy()
    dogs = np.flatnonzero(a == "dog")
    cats = np.flatnonzero(a == "cat")
    b[dogs[:80]] = "cat"  # dog -> cat 80
    b[cats[:5]] = "dog"  # cat -> dog 5
    foxes = np.flatnonzero(a == "fox")
    b[foxes[:10]] = "cat"
    b[cats[5:15]] = "fox"  # symmetric 10 vs 10
    r = PredictionChurn().fit(a, b)
    d = r.directional
    top = d.iloc[0]
    assert (top["class_i"], top["class_j"]) == ("dog", "cat")
    assert (top["i_to_j"], top["j_to_i"]) == (80, 5)
    assert bool(top["significant"])
    sym = d[(d["class_i"].isin(["cat", "fox"])) & (d["class_j"].isin(["cat", "fox"]))].iloc[0]
    assert not bool(sym["significant"])
    assert any(f.kind == "directional_shift" for f in r.findings)
    assert "one-way shift: dog->cat" in r.summary()


def test_slice_hotspot_found_and_null_slices_quiet():
    rng = _rng(5)
    n = 3000
    X = pd.DataFrame(
        {
            "region": rng.choice(["EU", "US", "APAC"], n),
            "noise": rng.normal(size=n),
        }
    )
    y = rng.integers(0, 2, n)
    a = y.copy()
    b = a.copy()
    eu = (X["region"] == "EU").to_numpy()
    flip = (rng.random(n) < np.where(eu, 0.15, 0.02)).astype(bool)
    b[flip] ^= 1  # all flips break a right answer
    r = PredictionChurn().fit(a, b, y_true=y, X=X)
    s = r.slices
    sig = s[s["significant"]]
    assert ("region", "EU") in set(zip(sig["feature"], sig["level"]))
    assert not sig["feature"].eq("noise").any()
    eu_row = s[(s["feature"] == "region") & (s["level"] == "EU")].iloc[0]
    assert eu_row["flip_rate"] == pytest.approx(flip[eu].mean())
    assert bool(eu_row["nf_significant"])
    kinds = [f.kind for f in r.findings]
    assert "churn_hotspot" in kinds and "negative_flip_hotspot" in kinds


def test_slices_no_false_positives_under_null():
    hits = 0
    for seed in range(20):
        rng = _rng(100 + seed)
        n = 1500
        X = pd.DataFrame({"g": rng.choice(list("abcde"), n), "x": rng.normal(size=n)})
        a = rng.integers(0, 3, n)
        b = a.copy()
        m = rng.random(n) < 0.05
        b[m] = (b[m] + 1) % 3
        r = PredictionChurn().fit(a, b, X=X)
        hits += int(r.slices["significant"].any())
    assert hits <= 3


def test_score_churn_binary():
    rng = _rng(6)
    n = 1000
    pa = rng.random(n)
    pb = np.clip(pa + rng.normal(0, 0.02, n), 0, 1)
    a = (pa >= 0.5).astype(int)
    b = (pb >= 0.5).astype(int)
    r = PredictionChurn(margin=0.2).fit(a, b, proba_a=pa, proba_b=pb)
    s = r.score_churn
    assert s["spearman"] > 0.99
    assert s["mean_abs_change"] == pytest.approx(np.mean(np.abs(pb - pa)), rel=1e-9)
    # tiny noise: every flip sits close to 0.5 for both models
    assert r.n_flips > 0
    assert s["low_margin_flip_share"] == pytest.approx(1.0)
    assert s["confident_flips"] == 0
    assert not any(f.kind == "confident_flips" for f in r.findings)


def test_confident_flips_warning_multiclass():
    n = 100
    pa = np.tile([0.9, 0.05, 0.05], (n, 1))
    pb = np.tile([0.05, 0.9, 0.05], (n, 1))
    a = np.zeros(n, dtype=int)
    b = np.ones(n, dtype=int)
    r = PredictionChurn(classes=[0, 1, 2]).fit(a, b, proba_a=pa, proba_b=pb)
    assert r.score_churn["confident_flips"] == n
    assert r.score_churn["mean_abs_change"] == pytest.approx(0.85)
    assert np.isnan(r.score_churn["spearman"])
    assert any(f.kind == "confident_flips" for f in r.findings)


def test_string_labels_and_explicit_class_order():
    a = np.array(["no", "yes", "yes", "no"])
    b = np.array(["no", "no", "yes", "no"])
    pa = np.array([[0.2, 0.8], [0.7, 0.3], [0.1, 0.9], [0.3, 0.7]])  # columns yes, no
    pb = np.array([[0.2, 0.8], [0.3, 0.7], [0.1, 0.9], [0.3, 0.7]])
    r = PredictionChurn(classes=["yes", "no"]).fit(a, b, proba_a=pa, proba_b=pb)
    assert r.classes == ["yes", "no"]
    assert list(r.transitions.index) == ["yes", "no"]
    # row 1: baseline predicted "yes" with p=0.7, candidate gives "yes" p=0.3
    assert r.score_churn["max_abs_change"] == pytest.approx(0.4)


def test_validation_errors():
    pc = PredictionChurn()
    with pytest.raises(ValueError, match="rows"):
        pc.fit([0, 1], [0, 1, 1])
    with pytest.raises(ValueError, match="no rows"):
        pc.fit([], [])
    with pytest.raises(ValueError, match="missing"):
        pc.fit(np.array([0, None], dtype=object), [0, 1])
    with pytest.raises(ValueError, match="both proba"):
        pc.fit([0, 1], [0, 1], proba_a=[0.1, 0.9])
    with pytest.raises(ValueError, match="not in classes"):
        PredictionChurn(classes=[0, 1]).fit([0, 2], [0, 1])
    with pytest.raises(ValueError, match="columns"):
        pc.fit([0, 1, 2], [0, 1, 1], proba_a=np.ones((3, 2)) / 2, proba_b=np.ones((3, 2)) / 2)
    with pytest.raises(ValueError, match="1-D"):
        pc.fit([0, 1, 2], [0, 1, 1], proba_a=[0.1, 0.2, 0.3], proba_b=[0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="X has"):
        pc.fit([0, 1], [0, 1], X=pd.DataFrame({"a": [1, 2, 3]}))
    with pytest.raises(ValueError, match="alpha"):
        PredictionChurn(alpha=0)
    with pytest.raises(ValueError, match="max_flip_rate"):
        PredictionChurn(max_flip_rate=2)


def test_json_and_summary_roundtrip():
    rng = _rng(7)
    n = 400
    y = rng.integers(0, 2, n)
    a = y.copy()
    b = y.copy()
    b[:30] ^= 1
    X = pd.DataFrame({"g": np.where(np.arange(n) < 100, "x", "y")})
    pa = np.where(a == 1, 0.8, 0.2)
    pb = np.where(b == 1, 0.8, 0.2)
    r = PredictionChurn().fit(a, b, y_true=y, X=X, proba_a=pa, proba_b=pb)
    d = json.loads(r.to_json())
    assert d["n"] == n and d["n_flips"] == 30
    assert d["ok"] == r.ok
    assert d["transitions"]["0"]["1"] + d["transitions"]["1"]["0"] == 30
    assert isinstance(d["slices"], list) and d["slices"]
    text = r.summary()
    assert "30/400 rows flipped" in text
    assert "negative flip rate" in text
    assert "churn hotspot: g=x" in text
    assert text.splitlines()[-1] in {"OK", "NOT OK"}


def test_pandas_series_inputs():
    a = pd.Series([1, 0, 1, 1], index=[10, 11, 12, 13])
    b = pd.Series([1, 1, 1, 0], index=[10, 11, 12, 13])
    X = pd.DataFrame({"g": ["a", "a", "b", "b"]}, index=[10, 11, 12, 13])
    r = PredictionChurn(min_slice_size=1).fit(a, b, y_true=a, X=X)
    assert r.n_flips == 2
    assert set(r.slices["level"]) == {"a", "b"}
