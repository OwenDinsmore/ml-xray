"""Tests for target task inference: small labelled datasets must not be mistaken
for regression, while genuine regression targets stay regression."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_xray.lint import Linter
from ml_xray.lint._util import infer_task
from ml_xray.slices import SliceFinder


def _rng():
    return np.random.default_rng(0)


@pytest.mark.parametrize(
    "y, expected",
    [
        # 10-class integer labels on a small dataset (used to be "regression").
        (pd.Series(np.arange(100) % 10), "classification"),
        # 3-class integer labels with 50 rows (used to be "regression").
        (pd.Series(np.arange(50) % 3), "classification"),
        # Binary targets are always classification, even when tiny.
        (pd.Series([0, 1, 1, 0]), "classification"),
        (pd.Series([0.0, 1.0, 1.0]), "classification"),
        # String / boolean / categorical labels.
        (pd.Series(["a", "b", "c"] * 3), "classification"),
        (pd.Series([True, False] * 5), "classification"),
        (pd.Series(pd.Categorical(np.linspace(0, 1, 50))), "classification"),
        # Nullable integer dtype.
        (pd.Series(np.arange(60) % 4, dtype="Int64"), "classification"),
        # Many rows, up to 20 levels: unchanged.
        (pd.Series(np.arange(2000) % 20), "classification"),
        # Continuous floats are regression even with few rows.
        (pd.Series(_rng().normal(size=30)), "regression"),
        (pd.Series(_rng().normal(size=5000)), "regression"),
        # Integer targets with many distinct values (ages, prices) stay regression.
        (pd.Series(_rng().integers(18, 90, 40)), "regression"),
        (pd.Series(_rng().integers(100, 130, 5000)), "regression"),
        # Too few rows per distinct value to look like class labels.
        (pd.Series(np.arange(12) % 6), "regression"),
        # Empty / all-missing.
        (pd.Series([], dtype=float), "classification"),
        (pd.Series([np.nan, np.nan]), "classification"),
    ],
)
def test_infer_task(y, expected):
    assert infer_task(y) == expected


def test_integer_labels_upcast_to_float_by_missing_value():
    # A single missing label makes pandas store integer classes as float64;
    # that must not flip the task to regression.
    y = pd.Series(np.arange(60) % 3, dtype=float)
    y.iloc[0] = np.nan
    assert y.dtype == np.float64
    assert infer_task(y) == "classification"
    assert infer_task(y.dropna().astype(int)) == "classification"


def test_fractional_float_with_few_levels_unchanged():
    # Fractional floats keep the conservative rule: few levels relative to n.
    many = pd.Series(np.tile([0.5, 1.5, 2.5, 3.5], 250))
    few_rows = pd.Series(np.tile([0.5, 1.5, 2.5, 3.5], 5))
    assert infer_task(many) == "classification"
    assert infer_task(few_rows) == "regression"


def test_linter_runs_classification_checks_on_small_multiclass_data():
    rng = _rng()
    n = 100
    y = np.arange(n) % 10
    y[:2] = 9  # leaves class 0 with 8 rows and class 9 with 12
    df = pd.DataFrame({"x": rng.normal(size=n), "y": y})
    report = Linter(target="y").run(df)
    assert report.meta["task"] == "classification"


def test_linter_explicit_task_still_overrides():
    df = pd.DataFrame({"x": np.arange(100.0), "y": np.arange(100) % 10})
    report = Linter(target="y").run(df, task="regression")
    assert report.meta["task"] == "regression"


def test_slice_finder_uses_accuracy_for_small_multiclass_target():
    n = 100
    X = pd.DataFrame({"g": np.where(np.arange(n) < 50, "a", "b")})
    y_true = np.arange(n) % 10
    y_pred = y_true.copy()
    y_pred[:25] = (y_pred[:25] + 1) % 10  # errors concentrated in group "a"
    report = SliceFinder(min_support=20).fit(X, y_true, y_pred).report()
    assert report.metric == "accuracy"
