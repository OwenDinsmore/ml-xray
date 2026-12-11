"""Tests for slice discovery: a planted weak region must rank first with a
negative delta and be significant; a clean model must surface no high-rank
false positives. Also covers binning, metric resolution, and BH correction."""

from __future__ import annotations

import numpy as np
import pandas as pd

import synthetic
from ml_xray.slices import (
    Slice,
    SliceFinder,
    benjamini_hochberg,
    bh_adjust,
    bin_feature,
    resolve_metric,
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


# -- discretization robustness ------------------------------------------------


def test_bin_labels_unique_for_large_magnitude_feature():
    # Year-like values: %.3g rendered 2019 and 2021 both as "2.02e+03", which
    # produced duplicate interval labels and crashed pd.cut.
    s = pd.Series(np.repeat(np.arange(2015, 2024), 20).astype(float))
    binned = bin_feature(s, strategy="quantile", n_bins=4)
    assert binned.nunique() == 4
    assert "e+03" not in " ".join(binned.unique())


def test_bin_labels_unique_for_tightly_clustered_feature():
    rng = np.random.default_rng(1)
    s = pd.Series(rng.normal(1000.0, 0.01, 500))
    binned = bin_feature(s, strategy="quantile", n_bins=5)
    assert binned.nunique() == 5


def test_low_cardinality_numeric_keeps_exact_levels():
    s = pd.Series([0, 1, 1, 0, 1, 2, 0, 2] * 10)
    binned = bin_feature(s, strategy="quantile", n_bins=4)
    assert set(binned) == {"0", "1", "2"}
    # A 0/1 flag used to collapse into a single [-inf, inf] bucket.
    flag = bin_feature(pd.Series([0.0, 1.0] * 50), strategy="quantile", n_bins=4)
    assert flag.nunique() == 2


def test_bin_feature_missing_and_custom_duplicate_edges():
    s = pd.Series([1.0, np.nan, 5.0, 9.0, 3.0, 7.0])
    binned = bin_feature(s, strategy="custom", edges=[0, 4, 4, 10])
    assert binned.iloc[1] == "__missing__"
    assert binned.nunique() == 3  # two intervals + missing


def test_slice_finder_on_year_and_flag_features():
    rng = np.random.default_rng(0)
    n = 2000
    X = pd.DataFrame(
        {
            "year": rng.integers(2015, 2024, n),
            "price": rng.normal(1000.0, 0.5, n),
            "flag": rng.integers(0, 2, n),
        }
    )
    y = rng.integers(0, 2, n)
    pred = y.copy()
    weak = ((X["year"] >= 2021) & (X["flag"] == 1)).to_numpy()
    flip = weak & (rng.random(n) < 0.4)
    pred[flip] = 1 - pred[flip]

    report = SliceFinder(min_support=50).fit(X, y, pred).report()
    assert report.slices
    top = report.slices[0]
    assert top.predicate.get("flag") == "1"
    assert top.predicate.get("year", "").startswith("[202")


# -- q-values -----------------------------------------------------------------


def test_bh_adjust_matches_scipy_and_mask():
    from scipy.stats import false_discovery_control

    rng = np.random.default_rng(3)
    p = rng.random(200) ** 4
    q = bh_adjust(p)
    np.testing.assert_allclose(q, false_discovery_control(p), rtol=1e-12)
    for alpha in (0.01, 0.05, 0.2):
        np.testing.assert_array_equal(q <= alpha, benjamini_hochberg(p, alpha=alpha))
    assert bh_adjust(np.array([])).size == 0


def test_slices_report_q_values():
    planted = synthetic.weak_region_predictions()
    finder = SliceFinder(metric="accuracy", min_support=50, significance=0.05)
    report = finder.fit(planted.X, planted.y_true, planted.y_pred).report()
    assert report.slices
    for s in report.slices:
        assert s.p_value <= s.q_value <= 0.05
    assert "q_value" in report.to_dict()["slices"][0]


def test_slice_q_value_defaults_to_nan():
    s = Slice({"region": "EU"}, 10, 0.5, 0.8, -0.3, 0.01)
    assert np.isnan(s.q_value)
