import json

import numpy as np
import pandas as pd
import pytest

from ml_xray.confusion import ConfusionAnalysis, bh_qvalues, wilson_interval


def _uniform_noise(n=3000, k=4, acc=0.8, seed=0):
    """Errors spread uniformly over the wrong classes: nothing should be flagged."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    pred = y.copy()
    wrong = rng.random(n) > acc
    shift = rng.integers(1, k, n)
    pred[wrong] = (y[wrong] + shift[wrong]) % k
    return y, pred


def _structured(seed=1):
    """'cat' errors pile into 'dog'; 'fox' is collapsed into 'dog' one-way."""
    rng = np.random.default_rng(seed)
    classes = np.array(["cat", "dog", "fox", "owl"])
    y = rng.choice(classes, 4000)
    pred = y.copy()
    for i, t in enumerate(y):
        r = rng.random()
        if t == "cat" and r < 0.25:
            pred[i] = "dog" if rng.random() < 0.85 else rng.choice(["fox", "owl"])
        elif t == "fox" and r < 0.45:
            pred[i] = "dog"
        elif t in ("dog", "owl") and r < 0.08:
            pred[i] = rng.choice([c for c in classes if c != t])
    return y, pred


def test_wilson_interval_basic():
    lo, hi = wilson_interval(50, 100)
    assert lo < 0.5 < hi
    assert abs((lo + hi) / 2 - 0.5) < 1e-9
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == pytest.approx(1.0)
    assert np.isnan(wilson_interval(0, 0)[0])


def test_bh_qvalues_matches_manual_and_ignores_nan():
    p = np.array([0.01, 0.04, np.nan, 0.03, 0.5])
    q = bh_qvalues(p)
    assert np.isnan(q[2])
    # m = 4 non-NaN: sorted 0.01,0.03,0.04,0.5 -> 0.04,0.0533,0.0533,0.5
    np.testing.assert_allclose(q[[0, 3, 1, 4]], [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.5])
    assert bh_qvalues([]).size == 0


def test_matrix_and_headline_metrics_match_sklearn():
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        cohen_kappa_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    y, pred = _structured()
    rep = ConfusionAnalysis().fit(y, pred)
    labels = rep.labels
    assert labels == ["cat", "dog", "fox", "owl"]
    np.testing.assert_array_equal(rep.matrix.values, confusion_matrix(y, pred, labels=labels))
    o = rep.overall
    assert o["n"] == 4000
    assert o["accuracy"] == pytest.approx(accuracy_score(y, pred))
    assert o["accuracy_lo"] < o["accuracy"] < o["accuracy_hi"]
    assert o["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, pred))
    assert o["macro_f1"] == pytest.approx(f1_score(y, pred, average="macro"))
    assert o["weighted_f1"] == pytest.approx(f1_score(y, pred, average="weighted"))
    assert o["kappa"] == pytest.approx(cohen_kappa_score(y, pred))
    pc = rep.per_class
    np.testing.assert_allclose(pc["recall"], recall_score(y, pred, average=None, labels=labels))
    np.testing.assert_allclose(
        pc["precision"], precision_score(y, pred, average=None, labels=labels)
    )
    assert (pc["recall_lo"] <= pc["recall"]).all() and (pc["recall"] <= pc["recall_hi"]).all()


def test_uniform_noise_is_clean():
    for seed in range(5):
        y, pred = _uniform_noise(seed=seed)
        rep = ConfusionAnalysis().fit(y, pred)
        assert rep.ok, rep.findings
        assert rep.confused_pairs.empty


def test_false_positive_rate_under_null_is_controlled():
    flagged = 0
    for seed in range(40):
        y, pred = _uniform_noise(n=800, k=5, acc=0.7, seed=100 + seed)
        rep = ConfusionAnalysis(min_count=1, min_lift=1.0, min_rate_ratio=1.0).fit(y, pred)
        flagged += int(rep.pairs["flagged"].any() or rep.asymmetry["flagged"].any())
    assert flagged <= 6  # ~2 families at FDR 5% -> expect ~10% runs at most


def test_structured_confusion_is_found():
    y, pred = _structured()
    rep = ConfusionAnalysis().fit(y, pred)
    assert not rep.ok
    top = rep.confused_pairs
    flagged = set(zip(top["true"], top["pred"]))
    assert ("cat", "dog") in flagged
    assert ("fox", "dog") in flagged
    assert ("dog", "owl") not in flagged
    pc = rep.per_class
    assert pc.loc["fox", "weak_recall"]  # cat (75%) is not worse than the pooled rest (~80%)
    assert not pc.loc["owl", "weak_recall"]
    assert pc.loc["dog", "weak_precision"]  # dog absorbs everyone's errors
    asym = rep.asymmetry.set_index(["a", "b"])
    assert asym.loc[("dog", "fox"), "flagged"]
    text = "\n".join(rep.findings)
    assert "'fox' is called 'dog'" in text
    assert "'cat' -> 'dog'" in text


def test_asymmetry_accounts_for_class_size():
    # big class A, small class B, equal per-row swap rates of 10% -> not asymmetric
    y = np.array(["A"] * 2000 + ["B"] * 200)
    pred = y.copy()
    pred[:200] = "B"  # 10% of A
    pred[2000:2020] = "A"  # 10% of B
    rep = ConfusionAnalysis().fit(y, pred)
    assert not rep.asymmetry["flagged"].any()
    # now B is swallowed into A at 40% -> one-directional
    pred[2000:2080] = "A"
    rep = ConfusionAnalysis().fit(y, pred)
    assert rep.asymmetry["flagged"].all()
    assert any("'B' is called 'A'" in f for f in rep.findings)


def test_binary_pairs_are_not_tested():
    y = np.array([0] * 100 + [1] * 100)
    pred = y.copy()
    pred[:30] = 1
    rep = ConfusionAnalysis().fit(y, pred)
    assert rep.pairs["p"].isna().all()
    assert not rep.pairs["flagged"].any()


def test_never_predicted_and_absent_classes():
    y = np.array(["a"] * 50 + ["b"] * 50 + ["c"] * 10)
    pred = np.array(["a"] * 50 + ["b"] * 50 + ["a"] * 5 + ["d"] * 5)
    rep = ConfusionAnalysis().fit(y, pred)
    assert rep.labels == ["a", "b", "c", "d"]
    assert rep.per_class.loc["c", "never_predicted"]
    assert np.isnan(rep.per_class.loc["c", "precision"])
    assert np.isnan(rep.per_class.loc["d", "recall"])
    text = "\n".join(rep.findings)
    assert "'c': 10 rows but never predicted" in text
    assert "'d': predicted 5 times but absent" in text
    # absent class d doesn't enter macro averages
    assert rep.overall["balanced_accuracy"] == pytest.approx((1 + 1 + 0) / 3)


def test_perfect_classifier():
    y = np.repeat([1, 2, 3], 30)
    rep = ConfusionAnalysis().fit(y, y)
    assert rep.ok
    assert rep.pairs.empty and rep.asymmetry.empty
    assert rep.overall["accuracy"] == 1.0
    assert rep.overall["kappa"] == pytest.approx(1.0)


def test_explicit_labels_order_and_validation():
    y = ["x", "y", "x", "z"]
    rep = ConfusionAnalysis(labels=["z", "y", "x"]).fit(y, y)
    assert list(rep.matrix.index) == ["z", "y", "x"]
    with pytest.raises(ValueError, match="not in labels"):
        ConfusionAnalysis(labels=["x", "y"]).fit(y, y)
    with pytest.raises(ValueError, match="duplicates"):
        ConfusionAnalysis(labels=["x", "x", "y", "z"]).fit(y, y)


def test_mixed_type_labels_fall_back_to_appearance_order():
    y = np.array([1, "a", 1, "a"], dtype=object)
    rep = ConfusionAnalysis().fit(y, y)
    assert rep.labels == [1, "a"]


@pytest.mark.parametrize(
    "y_true,y_pred,msg",
    [
        ([1, 2], [1], "rows"),
        ([], [], "no rows"),
        ([1, None], [1, 2], "missing"),
        ([1, 1], [1, 1], "two classes"),
        ([0, 1], [[0.2, 0.8], [0.6, 0.4]], "probability"),
    ],
)
def test_bad_inputs(y_true, y_pred, msg):
    with pytest.raises(ValueError, match=msg):
        ConfusionAnalysis().fit(y_true, y_pred)


@pytest.mark.parametrize(
    "kwargs", [{"alpha": 0}, {"confidence": 1.0}, {"min_count": 0}, {"min_lift": 0.5}]
)
def test_bad_params(kwargs):
    with pytest.raises(ValueError):
        ConfusionAnalysis(**kwargs)


def test_accepts_pandas_and_exports():
    y, pred = _structured(seed=3)
    rep = ConfusionAnalysis().fit(pd.Series(y), pd.Series(pred))
    d = json.loads(rep.to_json())
    assert d["ok"] is False
    assert len(d["matrix"]) == 4
    assert {"label", "recall", "recall_q"} <= set(d["per_class"][0])
    s = rep.summary()
    assert "accuracy" in s and "finding" in s
    assert "findings=" in repr(rep)
    norm = rep.normalized("true")
    np.testing.assert_allclose(norm.sum(axis=1), 1.0)
    np.testing.assert_allclose(rep.normalized("pred").sum(axis=0), 1.0)
    with pytest.raises(ValueError):
        rep.normalized("rows")
    assert rep.frame().equals(rep.per_class)


def test_min_count_and_lift_gate_small_cells():
    y, pred = _structured()
    strict = ConfusionAnalysis(min_count=10_000).fit(y, pred)
    assert not strict.pairs["flagged"].any()
    assert not strict.asymmetry["flagged"].any()
