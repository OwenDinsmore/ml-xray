"""Tests for the label_shift check: class-prior shift, unseen/missing classes,
and regression target shift must be flagged with the right severity; same-
distribution splits (large or small) must stay silent."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml_xray.lint import Linter, Severity
from ml_xray.lint.base import LintContext, get_registry
from ml_xray.lint.checks.label_shift import LabelShiftCheck


def _cls_frame(rng, n_train, n_test, p_train, p_test, classes=(0, 1)):
    y_tr = rng.choice(classes, size=n_train, p=p_train)
    y_te = rng.choice(classes, size=n_test, p=p_test)
    df = pd.DataFrame({"x": rng.normal(size=n_train + n_test), "y": np.concatenate([y_tr, y_te])})
    split = pd.Series(["train"] * n_train + ["test"] * n_test)
    return df, split


def _run(df, split, **kw):
    return LabelShiftCheck(**kw).run(LintContext(df=df, target="y", split=split))


def _kind(findings, kind):
    return [f for f in findings if f.detail.get("kind") == kind]


def test_registered():
    assert "label_shift" in get_registry()


def test_large_prior_shift_is_error_with_logit_offset():
    rng = np.random.default_rng(0)
    df, split = _cls_frame(rng, 3000, 1000, [0.8, 0.2], [0.5, 0.5])
    (f,) = _kind(_run(df, split), "prior_shift")
    assert f.severity is Severity.ERROR
    assert f.column == "y"
    assert f.detail["tvd"] == pytest.approx(0.3, abs=0.05)
    lpr = f.detail["log_prior_ratio"]
    # log(p_test / p_train) for the positive class ~ log(0.5 / 0.2)
    assert lpr[1] == pytest.approx(np.log(0.5 / 0.2), abs=0.15)
    assert lpr[0] < 0
    json.dumps(f.to_dict())  # numpy scalars converted


def test_rare_positive_rate_tripling_is_warn_via_ratio():
    # TVD is only ~0.02, but a 1% -> 3% positive rate breaks calibration.
    rng = np.random.default_rng(1)
    df, split = _cls_frame(rng, 20000, 10000, [0.99, 0.01], [0.97, 0.03])
    (f,) = _kind(_run(df, split), "prior_shift")
    assert f.severity is Severity.WARN
    assert f.detail["tvd"] < 0.05
    assert f.detail["max_ratio"] > 2


@pytest.mark.parametrize("n", [200, 50000])
def test_same_distribution_not_flagged(n):
    # Large n makes tiny differences "significant"; the effect-size gate keeps
    # them quiet. Small n has no power. Neither should fire.
    hits = 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        df, split = _cls_frame(rng, n, n, [0.7, 0.2, 0.1], [0.7, 0.2, 0.1], classes=(0, 1, 2))
        hits += len(_run(df, split))
    assert hits == 0


def test_significant_but_tiny_shift_not_flagged():
    rng = np.random.default_rng(2)
    df, split = _cls_frame(rng, 200000, 200000, [0.5, 0.5], [0.48, 0.52])
    assert _kind(_run(df, split), "prior_shift") == []


def test_unseen_and_missing_classes():
    df = pd.DataFrame(
        {
            "x": np.arange(130.0),
            "y": ["a"] * 50 + ["b"] * 40 + ["z"] * 10 + ["a"] * 20 + ["c"] * 5 + ["a"] * 5,
        }
    )
    split = pd.Series(["train"] * 100 + ["test"] * 30)
    findings = _run(df, split)
    (unseen,) = _kind(findings, "unseen_class")
    assert unseen.severity is Severity.ERROR
    assert unseen.detail["classes"] == ["c"]
    assert unseen.rows == list(range(120, 125))
    missing = _kind(findings, "missing_class")
    assert missing and missing[0].severity is Severity.INFO
    assert set(missing[0].detail["classes"]) == {"b", "z"}


def test_every_non_reference_split_compared_and_reference_is_train():
    rng = np.random.default_rng(3)
    y = np.concatenate(
        [
            rng.choice([0, 1], 2000, p=[0.5, 0.5]),
            rng.choice([0, 1], 2000, p=[0.5, 0.5]),
            rng.choice([0, 1], 2000, p=[0.9, 0.1]),
        ]
    )
    df = pd.DataFrame({"x": np.zeros(6000), "y": y})
    split = pd.Series(["train"] * 2000 + ["val"] * 2000 + ["test"] * 2000)
    shifts = _kind(_run(df, split), "prior_shift")
    assert [(f.detail["reference"], f.detail["split"]) for f in shifts] == [("train", "test")]


def test_regression_mean_shift_error_and_extrapolation():
    rng = np.random.default_rng(4)
    y = np.concatenate([rng.normal(0, 1, 2000), rng.normal(1.0, 1, 1000)])
    df = pd.DataFrame({"x": rng.normal(size=3000), "y": y})
    split = pd.Series(["train"] * 2000 + ["test"] * 1000)
    (f,) = _kind(_run(df, split), "target_shift")
    assert f.severity is Severity.ERROR
    assert f.detail["smd"] == pytest.approx(1.0, abs=0.15)
    assert 0 <= f.detail["frac_outside_range"] < 0.2


def test_regression_variance_shift_warn():
    rng = np.random.default_rng(5)
    y = np.concatenate([rng.normal(0, 1, 3000), rng.normal(0, 1.8, 3000)])
    df = pd.DataFrame({"x": rng.normal(size=6000), "y": y})
    split = pd.Series(["train"] * 3000 + ["test"] * 3000)
    (f,) = _kind(_run(df, split, ks_warn=0.5), "target_shift")
    assert f.severity is Severity.WARN
    assert f.detail["std_ratio"] == pytest.approx(1.8, abs=0.1)


def test_regression_same_distribution_not_flagged():
    for seed in range(10):
        rng = np.random.default_rng(seed)
        df = pd.DataFrame({"x": np.zeros(4000), "y": rng.lognormal(size=4000)})
        split = pd.Series(["train"] * 2000 + ["test"] * 2000)
        assert _run(df, split) == []


def test_noop_without_split_or_target_or_enough_rows():
    rng = np.random.default_rng(6)
    df, split = _cls_frame(rng, 500, 500, [0.9, 0.1], [0.1, 0.9])
    assert LabelShiftCheck().run(LintContext(df=df, target="y")) == []
    assert LabelShiftCheck().run(LintContext(df=df, split=split)) == []
    one = pd.Series(["train"] * 1000)
    assert LabelShiftCheck().run(LintContext(df=df, target="y", split=one)) == []
    tiny, tsplit = _cls_frame(rng, 500, 10, [0.9, 0.1], [0.1, 0.9])
    assert _kind(_run(tiny, tsplit), "prior_shift") == []


def test_missing_targets_ignored():
    rng = np.random.default_rng(7)
    df, split = _cls_frame(rng, 2000, 2000, [0.5, 0.5], [0.5, 0.5])
    df["y"] = df["y"].astype(float)
    df.loc[2000:2600, "y"] = np.nan  # lots of unlabeled test rows: not a shift
    assert _run(df, split) == []


def test_linter_runs_label_shift_by_default():
    rng = np.random.default_rng(8)
    df, split = _cls_frame(rng, 3000, 1000, [0.8, 0.2], [0.4, 0.6])
    report = Linter(target="y").run(df, split=split)
    assert any(f.check == "label_shift" and f.severity is Severity.ERROR for f in report)
