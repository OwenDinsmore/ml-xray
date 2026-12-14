"""Tests for slice discovery: a planted weak region must rank first with a
negative delta and be significant; a clean model must surface no high-rank
false positives. Also covers binning, metric resolution, and BH correction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import synthetic
from ml_xray.slices import (
    Slice,
    SliceFinder,
    benjamini_hochberg,
    bin_feature,
    resolve_metric,
    slice_pvalue,
)


def test_weak_region_ranks_first():
    planted = synthetic.weak_region_predictions()
    finder = SliceFinder(metric="accuracy", min_support=50, max_depth=2).fit(
        planted.X, planted.y_true, planted.y_pred
    )
    report = finder.report()
    assert report.slices, "expected at least one underperforming slice"

    top = report.slices[0]
    # The planted weak predicate must be the (or part of the) top slice.
    assert top.predicate.get("region") == "EU"
    assert top.delta < 0  # underperforms the baseline (higher-is-better metric)
    assert top.p_value < 0.05
    assert top.metric_value < top.baseline


def test_clean_model_no_high_rank_false_positive():
    planted = synthetic.clean_predictions()
    finder = SliceFinder(metric="accuracy", min_support=50).fit(
        planted.X, planted.y_true, planted.y_pred
    )
    report = finder.report()
    # A uniformly-erroring model should not produce strong, significant slices.
    strong = [s for s in report.slices if abs(s.delta) > 0.1]
    assert strong == []


def test_slice_report_ranking_is_descending():
    planted = synthetic.weak_region_predictions()
    report = (
        SliceFinder(metric="accuracy", min_support=50)
        .fit(planted.X, planted.y_true, planted.y_pred)
        .report()
    )
    harms = [abs(s.delta) * np.log(max(s.support, 2)) for s in report.slices]
    assert harms == sorted(harms, reverse=True)


def test_top_k_respected():
    planted = synthetic.weak_region_predictions()
    report = (
        SliceFinder(metric="accuracy", min_support=30, top_k=3)
        .fit(planted.X, planted.y_true, planted.y_pred)
        .report()
    )
    assert len(report.slices) <= 3


def test_regression_metric_auto():
    rng = np.random.default_rng(0)
    n = 1500
    group = rng.choice(["a", "b"], size=n)
    y_true = rng.normal(0, 1, n)
    y_pred = y_true + rng.normal(0, 0.1, n)
    # Group 'b' has large errors -> underperforms on MSE (lower is better).
    bad = group == "b"
    y_pred[bad] = y_true[bad] + rng.normal(0, 3, bad.sum())
    X = pd.DataFrame({"group": group})
    report = (
        SliceFinder(metric="auto", min_support=50)
        .fit(X, y_true, y_pred, task="regression")
        .report()
    )
    assert report.metric == "mse"
    assert report.slices
    assert report.slices[0].predicate.get("group") == "b"
    assert report.slices[0].delta > 0  # higher MSE than baseline


def test_bin_feature_quantile_labels():
    s = pd.Series(np.arange(100, dtype=float))
    binned = bin_feature(s, strategy="quantile", n_bins=4)
    assert binned.nunique() == 4
    assert binned.isna().sum() == 0


def test_resolve_metric_directions():
    assert resolve_metric("accuracy", None).greater_is_better is True
    assert resolve_metric("mse", None).greater_is_better is False
    assert resolve_metric("auto", "classification").name == "accuracy"
    assert resolve_metric("auto", "regression").name == "mse"


def test_benjamini_hochberg_monotone():
    p = np.array([0.001, 0.02, 0.04, 0.5, 0.9])
    mask = benjamini_hochberg(p, alpha=0.05)
    # The two smallest should survive; the largest should not.
    assert mask[0]
    assert not mask[-1]
    assert benjamini_hochberg(np.array([]), 0.05).size == 0


def test_slice_dataclass_describe():
    s = Slice({"region": "EU", "tenure": "<3mo"}, 1204, 0.42, 0.79, -0.37, 0.001)
    assert s.describe() == "region=EU & tenure=<3mo"


# -- probabilistic metrics (log_loss / brier) ---------------------------------


def _overconfident_region(n=3000, seed=0):
    """Same 80% accuracy everywhere, but region 'B' is overconfident.

    Elsewhere the model is calibrated (p = 0.8 on its prediction); in 'B' it
    says 0.99, so accuracy is flat while log loss / Brier blow up in 'B'.
    """
    rng = np.random.default_rng(seed)
    region = rng.choice(["A", "B", "C", "D"], size=n)
    other = rng.normal(size=n)
    y_true = rng.integers(0, 2, size=n)
    correct = rng.random(n) < 0.8
    y_pred = np.where(correct, y_true, 1 - y_true)
    conf = np.where(region == "B", 0.99, 0.8)
    p1 = np.where(y_pred == 1, conf, 1 - conf)
    X = pd.DataFrame({"region": region, "other": other})
    return X, y_true, y_pred, p1


def test_log_loss_finds_overconfident_slice_accuracy_does_not():
    X, y_true, y_pred, p1 = _overconfident_region(n=8000)
    acc = SliceFinder(metric="accuracy", min_support=50).fit(X, y_true, y_pred, p1).report()
    assert not [s for s in acc.slices if s.predicate.get("region") == "B"]

    for name in ("log_loss", "brier"):
        rep = SliceFinder(metric=name, min_support=50).fit(X, y_true, y_pred, p1).report()
        assert rep.metric == name
        assert rep.slices, name
        top = rep.slices[0]
        assert top.predicate.get("region") == "B", (name, top.predicate)
        assert top.delta > 0  # lower-is-better metric got worse
        assert top.p_value < 1e-3


def test_proba_metrics_match_sklearn_binary_and_multiclass():
    from sklearn.metrics import brier_score_loss, log_loss

    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=200)
    p1 = rng.uniform(0.01, 0.99, size=200)
    assert np.isclose(resolve_metric("log_loss", None)(y, None, p1), log_loss(y, p1))
    assert np.isclose(resolve_metric("brier", None)(y, None, p1), brier_score_loss(y, p1))
    # A 2-column matrix gives the same binary scores.
    P2 = np.column_stack([1 - p1, p1])
    assert np.isclose(resolve_metric("log_loss", None)(y, None, P2), log_loss(y, P2))
    assert np.isclose(resolve_metric("brier", None)(y, None, P2), brier_score_loss(y, p1))

    y3 = rng.choice(["cat", "dog", "eel"], size=300)
    P3 = rng.dirichlet(np.ones(3), size=300)
    assert np.isclose(resolve_metric("log_loss", None)(y3, None, P3), log_loss(y3, P3))
    expected = np.mean(((P3 - (y3[:, None] == np.array(["cat", "dog", "eel"]))) ** 2).sum(1))
    assert np.isclose(resolve_metric("brier", None)(y3, None, P3), expected)


def test_multiclass_slice_scores_use_global_class_columns():
    """A slice that never sees a class must still read the right proba column."""
    rng = np.random.default_rng(2)
    n = 900
    group = np.repeat(["g1", "g2", "g3"], n // 3)
    y = np.where(group == "g1", rng.choice(["a", "b"], n), rng.choice(["a", "b", "c"], n))
    P = rng.dirichlet(np.ones(3) * 2, size=n)
    X = pd.DataFrame({"group": group})
    rep = SliceFinder(metric="log_loss", min_support=30, significance=1.0).fit(X, y, y, P)
    report = rep.report()
    from sklearn.metrics import log_loss

    assert np.isclose(report.baseline, log_loss(y, P))
    for s in report.slices:
        mask = group == s.predicate["group"]
        assert np.isclose(s.metric_value, log_loss(y[mask], P[mask], labels=["a", "b", "c"]))


def test_proba_metric_validation_errors():
    X = pd.DataFrame({"f": ["x", "y"] * 50})
    y = np.array([0, 1] * 50)
    for bad, msg in [
        (None, "needs predicted probabilities"),
        (np.full(100, 1.5), r"\[0, 1\]"),
        (np.full(100, np.nan), "NaN"),
        (np.full((100, 3), 1 / 3), "columns"),
        (np.full(99, 0.5), "rows"),
    ]:
        with pytest.raises(ValueError, match=msg):
            SliceFinder(metric="log_loss", min_support=10).fit(X, y, y, bad)
    with pytest.raises(ValueError, match="binary"):
        resolve_metric("brier", None)(np.array([0, 1, 2]), None, np.array([0.1, 0.2, 0.3]))
    from ml_xray.slices import row_losses

    with pytest.raises(ValueError, match="not in classes"):
        row_losses(resolve_metric("brier", None), y, y, np.full((100, 2), 0.5), classes=[0, 2])


def test_explicit_classes_order_for_proba_columns():
    y = np.array(["no", "yes"] * 50)
    P = np.tile([[0.9, 0.1]], (100, 1))  # column 0 = "yes" when classes given
    X = pd.DataFrame({"f": ["x"] * 50 + ["y"] * 50})
    default = SliceFinder(metric="brier", min_support=10).fit(X, y, y, P).report()
    flipped = (
        SliceFinder(metric="brier", min_support=10).fit(X, y, y, P, classes=["yes", "no"]).report()
    )
    assert np.isclose(default.baseline, np.mean(np.where(y == "yes", 0.81, 0.01)))
    assert np.isclose(flipped.baseline, np.mean(np.where(y == "yes", 0.01, 0.81)))


def test_mse_significance_uses_squared_error():
    """MSE slices are tested on squared error (what MSE averages), not |error|."""
    from ml_xray.slices import row_losses

    m = resolve_metric("mse", "regression")
    yt = np.array([0.0, 0.0, 0.0])
    yp = np.array([1.0, 2.0, 3.0])
    assert np.allclose(row_losses(m, yt, yp, task="regression"), [1.0, 4.0, 9.0])
    assert np.allclose(row_losses(resolve_metric("mae", None), yt, yp), [1.0, 2.0, 3.0])
    # Custom callables fall back to 0/1 error / absolute error by task.
    custom = resolve_metric(lambda a, b, c: 0.0, None)
    assert np.allclose(row_losses(custom, yt, yp, task="regression"), [1.0, 2.0, 3.0])
    assert np.allclose(row_losses(custom, yt, yp, task="classification"), [1.0, 1.0, 1.0])


def test_slice_pvalue_continuous_loss_on_classification_task():
    in_slice = np.zeros(400, dtype=bool)
    in_slice[:100] = True
    rng = np.random.default_rng(3)
    loss = rng.exponential(0.3, size=400)
    loss[:100] += 1.0
    # A non-0/1 loss must not be summed into a "count" for a proportion test.
    assert slice_pvalue(in_slice, loss, "classification") < 1e-10
