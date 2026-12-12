"""Tests for the label-noise check: planted label flips must be recovered with
good precision/recall, and a clean dataset must not raise many false positives."""

from __future__ import annotations

import synthetic
from ml_xray.lint.base import LintContext
from ml_xray.lint.checks.label_noise import LabelNoiseCheck


def test_flipped_labels_recovered():
    planted = synthetic.with_label_noise(n=800, flip=40, seed=5)
    ctx = LintContext(df=planted.df, target=planted.target, seed=0)
    findings = LabelNoiseCheck().run(ctx)
    assert findings, "expected label-noise findings"

    detected = set(findings[0].rows)
    planted_rows = set(planted.rows)

    tp = len(detected & planted_rows)
    recall = tp / len(planted_rows)
    precision = tp / max(len(detected), 1)
    # On two well-separated blobs, flips are highly detectable.
    assert recall >= 0.7, f"recall too low: {recall:.2f}"
    assert precision >= 0.6, f"precision too low: {precision:.2f}"


def test_clean_dataset_few_false_positives():
    planted = synthetic.with_label_noise(n=800, flip=0, seed=9)
    ctx = LintContext(df=planted.df, target=planted.target, seed=0)
    findings = LabelNoiseCheck().run(ctx)
    n_flagged = len(findings[0].rows) if findings else 0
    # With no planted noise, false positives should be a tiny fraction.
    assert n_flagged <= 0.02 * len(planted.df)


def test_regression_target_skipped():
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=200), "y": rng.normal(size=200)})
    ctx = LintContext(df=df, target="y", task="regression")
    assert LabelNoiseCheck().run(ctx) == []


def _overlapping_blobs(n: int, sep: float, seed: int):
    """Clean two-class Gaussian data plus the Bayes-optimal flag count.

    The Bayes count is how many rows a *perfect* model would still flag (true
    posterior of the given label < 0.2 and another class more likely): the
    floor any honest out-of-fold detector should stay near on clean data.
    """
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    centers = rng.normal(0, sep, (2, 4))
    X = centers[y] + rng.normal(0, 1, (n, 4))
    loglik = -0.5 * ((X[:, None, :] - centers[None]) ** 2).sum(-1)
    post = np.exp(loglik - loglik.max(axis=1, keepdims=True))
    post /= post.sum(axis=1, keepdims=True)
    bayes = int(((post.argmax(1) != y) & (post[np.arange(n), y] < 0.2)).sum())
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(4)])
    df["y"] = y
    return df, bayes


def test_inseparable_clean_classes_not_flagged():
    # Nearly inseparable but perfectly clean classes: the over-confident
    # out-of-fold model used to flag ~16% of these rows as mislabeled (ERROR).
    df, _ = _overlapping_blobs(n=1000, sep=0.3, seed=6)
    findings = LabelNoiseCheck().run(LintContext(df=df, target="y", seed=0))
    n_flagged = len(findings[0].rows) if findings else 0
    assert n_flagged <= 0.03 * len(df)


def test_overlapping_clean_classes_near_bayes_floor():
    # Moderately overlapping clean classes: flags should stay near what a
    # perfect model would flag (previously ~2x the Bayes floor).
    df, bayes = _overlapping_blobs(n=1000, sep=0.7, seed=6)
    findings = LabelNoiseCheck().run(LintContext(df=df, target="y", seed=0))
    n_flagged = len(findings[0].rows) if findings else 0
    assert n_flagged <= 1.5 * bayes + 10


def test_suggested_labels_and_confusions():
    import json

    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(3)
    names = np.array(["cat", "dog", "fox"])
    n = 900
    y = rng.integers(0, 3, n)
    centers = np.array([[-4.0, 0.0], [4.0, 0.0], [0.0, 5.0]])
    X = centers[y] + rng.normal(0, 0.7, (n, 2))
    flip_idx = rng.choice(np.flatnonzero(y == 0), size=20, replace=False)
    y_noisy = y.copy()
    y_noisy[flip_idx] = 1  # true cats labeled "dog"
    df = pd.DataFrame({"a": X[:, 0], "b": X[:, 1], "label": names[y_noisy]})

    findings = LabelNoiseCheck().run(LintContext(df=df, target="label", seed=0))
    assert findings
    detail = findings[0].detail
    top = detail["confusions"][0]
    assert top == {"given": "dog", "suggested": "cat", "count": top["count"]}
    assert top["count"] >= 15
    assert detail["examples"], "expected per-row examples"
    for ex in detail["examples"]:
        assert ex["suggested"] != ex["given"]
        assert ex["p_suggested"] > ex["p_given"]
        assert df.loc[ex["row"], "label"] == ex["given"]
    assert [ex["row"] for ex in detail["examples"]] == detail["example_rows"]
    assert np.isfinite(detail["temperature"]) and detail["temperature"] > 0
    json.dumps(detail)  # numpy scalars must not leak into the finding


def test_temperature_scale_softens_overconfidence_and_keeps_argmax():
    import numpy as np

    from ml_xray.lint.checks.label_noise import temperature_scale

    rng = np.random.default_rng(0)
    n = 2000
    # The true P(y=1) is 0.7 everywhere, but the model claims 0.99.
    y = (rng.random(n) < 0.7).astype(int)
    proba = np.tile([0.01, 0.99], (n, 1))
    cal, t = temperature_scale(proba, y)
    assert t > 1
    assert abs(cal[0, 1] - 0.7) < 0.03
    assert (cal.argmax(axis=1) == proba.argmax(axis=1)).all()
    np.testing.assert_allclose(cal.sum(axis=1), 1.0)


def test_temperature_scale_leaves_calibrated_probabilities_alone():
    import numpy as np

    from ml_xray.lint.checks.label_noise import temperature_scale

    rng = np.random.default_rng(1)
    p1 = rng.uniform(0.05, 0.95, 4000)
    y = (rng.random(4000) < p1).astype(int)
    proba = np.column_stack([1 - p1, p1])
    cal, t = temperature_scale(proba, y)
    assert 0.85 < t < 1.15
    np.testing.assert_allclose(cal, proba, atol=0.05)


def test_temperature_scale_degenerate_input():
    import numpy as np

    from ml_xray.lint.checks.label_noise import temperature_scale

    proba = np.ones((5, 1))
    out, t = temperature_scale(proba, np.zeros(5, int))
    assert t == 1.0
    assert np.array_equal(out, proba)
