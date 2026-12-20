"""Tests for ml_xray.importance."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from ml_xray.importance import (
    PermutationImportance,
    _bh,
    correlated_groups,
    permutation_importance,
)


@pytest.fixture
def reg_data():
    rng = np.random.default_rng(1)
    n = 600
    X = pd.DataFrame(
        {
            "strong": rng.normal(size=n),
            "weak": rng.normal(size=n),
            "noise": rng.normal(size=n),
        }
    )
    y = 3 * X["strong"] + 0.5 * X["weak"] + rng.normal(scale=0.5, size=n)
    model = LinearRegression().fit(X, y)
    return model, X, y


def test_ranks_signal_over_noise(reg_data):
    model, X, y = reg_data
    rep = PermutationImportance(metric="r2", n_repeats=15, min_importance=0.01).fit(model, X, y)
    assert list(rep.table["feature"][:2]) == ["strong", "weak"]
    assert rep.important == ["strong", "weak"]
    assert "noise" in rep.negligible
    # In-sample, a fitted non-zero coefficient on noise gives a tiny but
    # *consistent* drop: significant without min_importance (documented).
    noise = rep.table[rep.table["feature"] == "noise"].iloc[0]
    assert 0 <= noise["importance"] < 0.01
    assert rep.table["rank"].tolist() == [1, 2, 3]
    assert rep.baseline_score == pytest.approx(model.score(X, y))
    strong = rep.table.iloc[0]
    assert strong["ci_low"] < strong["importance"] < strong["ci_high"]
    assert strong["relative"] == pytest.approx(strong["importance"] / rep.baseline_score)


def test_loss_metrics_are_higher_better(reg_data):
    model, X, y = reg_data
    rep = PermutationImportance(metric="mse", n_repeats=5).fit(model, X, y)
    assert rep.baseline_score < 0  # negated loss
    assert rep.table.iloc[0]["feature"] == "strong"
    assert rep.table.iloc[0]["importance"] > 0


def test_deterministic_with_seed(reg_data):
    model, X, y = reg_data
    a = PermutationImportance(metric="r2", n_repeats=5, random_state=3).fit(model, X, y)
    b = PermutationImportance(metric="r2", n_repeats=5, random_state=3).fit(model, X, y)
    pd.testing.assert_frame_equal(a.table, b.table)


def test_correlated_features_hide_each_other_unless_grouped():
    rng = np.random.default_rng(0)
    n = 800
    z = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "a": z + rng.normal(scale=0.05, size=n),
            "b": z + rng.normal(scale=0.05, size=n),
            "other": rng.normal(size=n),
        }
    )
    y = z + 0.3 * X["other"] + rng.normal(scale=0.3, size=n)

    # A model that averages the twins: dropping either keeps half the signal.
    def predict(frame):
        return 0.5 * frame["a"] + 0.5 * frame["b"] + 0.3 * frame["other"]

    single = PermutationImportance(metric="r2", n_repeats=10).fit(predict, X, y)
    grouped = PermutationImportance(metric="r2", n_repeats=10, groups="correlated").fit(
        predict, X, y
    )
    assert [["a", "b"], ["other"]] == grouped.groups
    imp_single = dict(zip(single.table["feature"], single.table["importance"]))
    imp_group = dict(zip(grouped.table["feature"], grouped.table["importance"]))
    assert imp_group["a + b"] > imp_single["a"] + imp_single["b"]
    assert grouped.table.loc[grouped.table["feature"] == "a + b", "n_columns"].item() == 2
    assert "{a, b}" in grouped.summary()


def test_joint_permutation_uses_same_rows():
    X = pd.DataFrame({"a": np.arange(50.0), "b": np.arange(50.0) * 2})
    y = np.arange(50.0)
    seen = []

    def predict(frame):
        seen.append(frame.copy())
        return frame["a"].to_numpy()

    PermutationImportance(metric="r2", n_repeats=2, groups=[["a", "b"]]).fit(predict, X, y)
    for frame in seen[1:]:
        np.testing.assert_allclose(frame["b"], frame["a"] * 2)


def test_harmful_feature_flagged():
    rng = np.random.default_rng(2)
    n = 500
    X = pd.DataFrame({"good": rng.normal(size=n), "bad": rng.normal(size=n)})
    y = X["good"] - X["bad"]

    # Model learned the wrong sign for 'bad': error 2*bad (var 4) vs var 2 once shuffled.
    def predict(frame):
        return frame["good"] + frame["bad"]

    rep = PermutationImportance(metric="mse", n_repeats=10).fit(predict, X, y)
    assert rep.harmful == ["bad"]
    assert rep.important == ["good"]
    row = rep.table[rep.table["feature"] == "bad"].iloc[0]
    assert row["importance"] < 0 and row["rank"] == 2
    assert "Harmful" in rep.summary()


def test_min_importance_turns_tiny_drops_negligible(reg_data):
    model, X, y = reg_data
    rep = PermutationImportance(metric="r2", n_repeats=10, min_importance=0.5).fit(model, X, y)
    assert rep.important == ["strong"]
    assert "weak" in rep.negligible


def test_classifier_proba_metrics():
    rng = np.random.default_rng(4)
    n = 600
    X = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    y = (X["x1"] + rng.normal(scale=0.5, size=n) > 0).astype(int)
    clf = LogisticRegression().fit(X, y)
    for metric in ["roc_auc", "log_loss", "brier", "accuracy"]:
        rep = PermutationImportance(metric=metric, n_repeats=5).fit(clf, X, y)
        assert rep.table.iloc[0]["feature"] == "x1", metric
        assert rep.important[:1] == ["x1"]


def test_multiclass_auc_and_logloss():
    rng = np.random.default_rng(5)
    n = 600
    X = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    y = np.digitize(X["x1"] + rng.normal(scale=0.3, size=n), [-0.5, 0.5])
    clf = LogisticRegression(max_iter=500).fit(X, y)
    for metric in ["roc_auc", "log_loss"]:
        rep = PermutationImportance(metric=metric, n_repeats=4).fit(clf, X, y)
        assert rep.table.iloc[0]["feature"] == "x1"


def test_custom_callable_metric(reg_data):
    model, X, y = reg_data

    def neg_max_err(yt, yp):
        return -float(np.max(np.abs(np.asarray(yt) - yp)))

    rep = permutation_importance(model, X, y, metric=neg_max_err, n_repeats=4)
    assert rep.metric == "neg_max_err"
    assert rep.table.iloc[0]["feature"] == "strong"


def test_numpy_input_and_exports(reg_data):
    model, X, y = reg_data
    lin = LinearRegression().fit(X.to_numpy(), y)
    rep = PermutationImportance(metric="r2", n_repeats=3).fit(
        lambda a: lin.predict(np.asarray(a)), X.to_numpy(), y
    )
    assert set(rep.table["feature"]) == {"x0", "x1", "x2"}
    d = json.loads(rep.to_json())
    assert d["metric"] == "r2" and len(d["features"]) == 3 and d["groups"] == []
    assert rep.to_frame() is not rep.table
    assert "Permutation importance (r2" in rep.summary()
    assert rep.raw["x0"].shape == (3,)


def test_constant_drop_has_no_se():
    X = pd.DataFrame({"a": [0.0, 1.0] * 10, "z": np.zeros(20)})
    y = X["a"].to_numpy()
    rep = PermutationImportance(metric="mae", n_repeats=3).fit(lambda f: f["a"].to_numpy(), X, y)
    z = rep.table[rep.table["feature"] == "z"].iloc[0]
    assert z["importance"] == 0 and z["p_value"] == 1.0 and z["verdict"] == "negligible"


@pytest.mark.parametrize(
    "kwargs, msg",
    [
        ({"n_repeats": 1}, "n_repeats"),
        ({"groups": "bogus"}, "groups"),
        ({"alpha": 0}, "alpha"),
    ],
)
def test_bad_params(kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        PermutationImportance(**kwargs)


def test_bad_inputs(reg_data):
    model, X, y = reg_data
    with pytest.raises(ValueError, match="unknown metric"):
        PermutationImportance(metric="f2").fit(model, X, y)
    with pytest.raises(ValueError, match="rows"):
        PermutationImportance().fit(model, X, y[:-1])
    with pytest.raises(ValueError, match="not in X"):
        PermutationImportance(metric="r2", groups=[["nope"]]).fit(model, X, y)
    with pytest.raises(ValueError, match="more than one group"):
        PermutationImportance(metric="r2", groups=[["strong"], ["strong", "weak"]]).fit(model, X, y)
    with pytest.raises(TypeError, match="predict_proba"):
        PermutationImportance(metric="roc_auc").fit(model, X, y)
    dup = pd.concat([X, X[["noise"]]], axis=1)
    with pytest.raises(ValueError, match="duplicate"):
        PermutationImportance(metric="r2").fit(model, dup, y)


def test_correlated_groups_edge_cases():
    rng = np.random.default_rng(0)
    z = rng.normal(size=200)
    X = pd.DataFrame(
        {
            "cat": ["a", "b"] * 100,
            "z1": z,
            "const": 1.0,
            "z2": z**3,  # monotone -> Spearman 1
            "w": rng.normal(size=200),
        }
    )
    groups = correlated_groups(X, threshold=0.9)
    assert ["z1", "z2"] in groups
    assert ["cat"] in groups and ["const"] in groups and ["w"] in groups
    assert correlated_groups(X, threshold=1.0, columns=["w"]) == [["w"]]
    with pytest.raises(ValueError):
        correlated_groups(X, threshold=0)


def test_bh_matches_manual():
    p = np.array([0.01, 0.04, 0.03, np.nan, 0.5])
    q = _bh(p)
    assert np.isnan(q[3])
    np.testing.assert_allclose(q[[0, 2, 1, 4]], [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.5])
