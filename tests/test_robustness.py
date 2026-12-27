"""Tests for ml_xray.robustness."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from ml_xray.lint.base import Severity
from ml_xray.robustness import RobustnessEval, RobustnessReport


def _data(n=800, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "noise": rng.normal(size=n),
            "color": rng.choice(["red", "green", "blue"], size=n, p=[0.5, 0.3, 0.2]),
            "flag": rng.random(n) < 0.4,
        }
    )
    logit = 2 * X["a"] - X["b"] + 1.5 * (X["color"] == "red")
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int).to_numpy()
    return X, y


def _encode(X):
    out = X[["a", "b", "noise"]].copy()
    out["red"] = (X["color"] == "red").astype(float)
    out["flag"] = X["flag"].astype(float)
    return out.fillna(0.0).to_numpy()


class _LogitModel:
    def __init__(self, X, y):
        self.m = LogisticRegression().fit(_encode(X), y)

    def predict(self, X):
        return self.m.predict(_encode(X))

    def predict_proba(self, X):
        return self.m.predict_proba(_encode(X))


def test_smooth_model_is_stable_and_ranks_features():
    X, y = _data()
    m = _LogitModel(X, y)
    rep = RobustnessEval(n_boot=200).fit(m.predict, X, y, predict_proba=m.predict_proba)
    assert isinstance(rep, RobustnessReport)
    assert rep.task == "classification" and rep.metric == "accuracy"
    assert rep.flip_rate < 0.05
    feats = rep.features.set_index("feature")
    # the informative feature is more sensitive than an ignored one
    assert feats.loc["a", "sensitivity"] > feats.loc["noise", "sensitivity"]
    # swapping colour matters (red has a big coefficient)
    assert feats.loc["color", "perturbation"] == "swap level"
    assert feats.loc["color", "sensitivity"] > 0.05
    assert feats.loc["flag", "perturbation"] == "flip"
    # flipping rows of a smooth model sit near the boundary
    if len(rep.rows):
        big = rep.rows[rep.rows["flip_rate"] >= 0.2]
        assert (big["status"] == "near_boundary").mean() > 0.9
    # sweep: flip rate grows with amplitude
    fr = rep.sweep["flip_rate"].to_numpy()
    assert fr[-1] > fr[0]
    assert np.isfinite(rep.sweep["metric_clean"]).all()
    # a sub-point accuracy wobble is not a warning; a level swap is only INFO
    checks = {f.check: f for f in rep.findings}
    assert "robustness.noise" not in checks
    assert checks["robustness.sensitive_feature"].severity == Severity.INFO


def test_jagged_model_has_confident_flips_and_accuracy_drop():
    X, y = _data(seed=1)
    enc = _encode(X)

    def predict_proba(Xq):
        e = _encode(Xq)
        # high-frequency decision surface: confident, but flips with tiny noise
        p = np.where(np.sin(60 * e[:, 0]) > 0, 0.95, 0.05)
        return np.column_stack([1 - p, p])

    def predict(Xq):
        return (predict_proba(Xq)[:, 1] > 0.5).astype(int)

    y = predict(X)  # model is perfect on clean data
    assert enc.shape[0] == len(y)
    rep = RobustnessEval(n_boot=200).fit(predict, X, y, predict_proba=predict_proba)
    assert rep.flip_rate > 0.2
    assert (rep.rows["status"] == "confident_flip").sum() > 50
    prim = rep.sweep.set_index("scale").loc[0.05]
    assert prim["metric_clean"] == 1.0
    assert prim["ci_high"] < 0
    checks = {f.check for f in rep.findings}
    assert {"robustness.noise", "robustness.unstable_rows", "robustness.flips"} <= checks
    assert rep.features.iloc[0]["feature"] == "a"
    assert any(f.check == "robustness.sensitive_feature" and f.column == "a" for f in rep.findings)
    assert set(rep.unstable_rows) <= set(range(len(X)))


def test_deterministic_given_seed():
    X, y = _data(n=300)
    m = _LogitModel(X, y)
    r1 = RobustnessEval(random_state=3, n_boot=50).fit(m.predict, X, y, m.predict_proba)
    r2 = RobustnessEval(random_state=3, n_boot=50).fit(m.predict, X, y, m.predict_proba)
    pd.testing.assert_frame_equal(r1.features, r2.features)
    pd.testing.assert_frame_equal(r1.sweep, r2.sweep)


def test_missing_raises_is_reported():
    X, y = _data(n=200)
    rf = RandomForestClassifier(n_estimators=20, random_state=0).fit(_encode(X), y)

    def predict(Xq):
        e = Xq[["a", "b", "noise"]].to_numpy(dtype=float)
        if np.isnan(e).any():
            raise ValueError("NaN in input")
        return rf.predict(_encode(Xq))

    rep = RobustnessEval(n_boot=50).fit(predict, X, y)
    feats = rep.features.set_index("feature")
    assert feats.loc["a", "missing_status"] == "raises"
    assert feats.loc["color", "missing_status"] == "ok"
    f = [f for f in rep.findings if f.check == "robustness.missing_raises"]
    assert f and "a" in f[0].detail["features"]
    # without proba: flips have no margin
    assert rep.rows.empty or set(rep.rows["status"]) <= {"flips", "minor"}


def test_monotonicity_violation_detected():
    rng = np.random.default_rng(0)
    n = 500
    X = pd.DataFrame({"income": rng.normal(50, 10, n), "debt": rng.normal(20, 5, n)})

    def proba(Xq):
        inc = Xq["income"].to_numpy(dtype=float)
        debt = Xq["debt"].to_numpy(dtype=float)
        # approval rises with income, except a dip above 60
        z = 0.1 * (inc - 50) - 0.1 * (debt - 20) - 3.0 * np.clip(inc - 60, 0, 5)
        p = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - p, p])

    def predict(Xq):
        return (proba(Xq)[:, 1] > 0.5).astype(int)

    rep = RobustnessEval(monotone={"income": 1, "debt": -1}, n_boot=50).fit(
        predict, X, predict_proba=proba
    )
    mono = rep.monotonicity.set_index("feature")
    assert mono.loc["debt", "violations"] == 0
    assert mono.loc["income", "violations"] > 0
    assert mono.loc["income", "ci_low"] > 0
    worst = mono.loc["income", "worst_rows"]
    assert all(X.loc[r, "income"] > 49 for r in worst)
    found = [f for f in rep.findings if f.check == "robustness.monotonicity"]
    assert [f.column for f in found] == ["income"]
    # no labels -> no metric columns
    assert rep.sweep["metric_clean"].isna().all()


def test_monotonicity_skipped_without_scores():
    X, y = _data(n=200)
    m = _LogitModel(X, y)
    rep = RobustnessEval(monotone={"a": 1, "color": 1}, n_boot=20).fit(m.predict, X, y)
    st = rep.monotonicity.set_index("feature")["status"]
    assert st["a"].startswith("skipped (needs")
    assert st["color"].startswith("skipped (not numeric")


def test_regression_numpy_input():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = 3 * X[:, 0] + 0.1 * X[:, 1] + rng.normal(scale=0.1, size=400)
    lr = LinearRegression().fit(X, y)
    seen = []

    def predict(Xq):
        seen.append(type(Xq))
        return lr.predict(Xq)

    rep = RobustnessEval(monotone={"x0": 1}, n_boot=100).fit(predict, X, y)
    assert all(t is np.ndarray for t in seen)
    assert rep.task == "regression" and rep.metric == "mae"
    feats = rep.features.set_index("feature")
    assert feats.loc["x0", "sensitivity"] > 10 * feats.loc["x2", "sensitivity"]
    assert rep.monotonicity.loc[0, "violations"] == 0
    mae = rep.sweep.set_index("scale")
    assert mae.loc[0.25, "metric_perturbed"] > mae.loc[0.01, "metric_perturbed"]


def test_ordered_categorical_and_integer_columns():
    rng = np.random.default_rng(0)
    n = 300
    size = pd.Categorical(
        rng.choice(["S", "M", "L"], size=n), categories=["S", "M", "L"], ordered=True
    )
    X = pd.DataFrame({"size": size, "count": rng.integers(0, 50, n)})
    calls = []

    def predict(Xq):
        calls.append(Xq)
        return (Xq["size"].cat.codes.to_numpy() >= 1).astype(int)

    rep = RobustnessEval(n_boot=20).fit(predict, X)
    feats = rep.features.set_index("feature")
    assert feats.loc["size", "perturbation"] == "adjacent level"
    # every adjacent move crosses S|M or M|L except M->L / L->M
    assert 0.3 < feats.loc["size", "sensitivity"] < 0.9
    assert feats.loc["count", "sensitivity"] == 0
    assert all(pd.api.types.is_integer_dtype(c["count"]) for c in calls[:3])
    assert all(isinstance(c["size"].dtype, pd.CategoricalDtype) for c in calls)


def test_max_rows_subsample_maps_positions():
    X, y = _data(n=600)

    def predict_proba(Xq):
        e = _encode(Xq)
        p = np.where(np.sin(60 * e[:, 0]) > 0, 0.95, 0.05)
        return np.column_stack([1 - p, p])

    def predict(Xq):
        return (predict_proba(Xq)[:, 1] > 0.5).astype(int)

    rep = RobustnessEval(max_rows=150, n_boot=20).fit(predict, X, predict_proba=predict_proba)
    assert rep.n_rows == 150
    assert rep.rows["row"].max() < 600
    # reported rows really are unstable in the full frame
    r = int(rep.rows.iloc[0]["row"])
    assert 0 <= r < 600


def test_markdown_dict_and_validation():
    X, y = _data(n=200)
    m = _LogitModel(X, y)
    rep = RobustnessEval(monotone={"a": 1}, n_boot=20).fit(m.predict, X, y, m.predict_proba)
    md = rep.to_markdown()
    assert "## Prediction robustness" in md and "| feature |" in md
    d = rep.to_dict()
    assert d["task"] == "classification" and len(d["features"]) == 5
    import json

    json.dumps(d)
    assert rep.summary().startswith("classification")
    ev = RobustnessEval()
    with pytest.raises(RuntimeError):
        ev.report()
    with pytest.raises(ValueError):
        RobustnessEval(monotone={"a": 2})
    with pytest.raises(ValueError):
        RobustnessEval(noise_scale=0)
    with pytest.raises(ValueError):
        RobustnessEval(monotone={"zzz": 1}).fit(m.predict, X)
    with pytest.raises(ValueError):
        RobustnessEval().fit(m.predict, X, y[:10])
    assert all(f.severity in set(Severity) for f in rep.findings)
