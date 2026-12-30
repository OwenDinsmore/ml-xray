"""Tests for ``ml_xray.labelfree`` (label-free production performance estimation)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from ml_xray.labelfree import (
    LabelFreeEval,
    atc_threshold,
    binary_metrics,
    expected_binary_metrics,
)


def _binary(rng, n, sd, temp=1.0, mu=0.0):
    """Covariate-shift world: P(y=1 | x) = sigmoid(3x) everywhere; the model
    outputs sigmoid(3 * temp * x) (temp > 1: over-confident)."""
    x = rng.normal(mu, sd, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-3 * x))).astype(int)
    p = 1 / (1 + np.exp(-3 * temp * x))
    return y, p


def _multiclass(rng, n, spread, temp=1.0):
    """Covariate shift in 2-D: P(y | x) is fixed (3 Gaussian classes, unit
    variance); production moves P(x) toward the hard middle via ``spread``."""
    centers = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 1.7]])
    x = centers.mean(0) + rng.normal(0, spread, (n, 2))
    logits = -0.5 * ((x[:, None, :] - centers[None]) ** 2).sum(-1)
    true = np.exp(logits - logits.max(1, keepdims=True))
    true /= true.sum(1, keepdims=True)
    y = (rng.random((n, 1)) > np.cumsum(true, 1)).sum(1)
    p = np.exp(temp * (logits - logits.max(1, keepdims=True)))
    return y, p / p.sum(1, keepdims=True)


def _fast(**kw):
    kw.setdefault("n_bootstrap", 100)
    return LabelFreeEval(**kw)


# --------------------------------------------------------------------------- primitives


def test_binary_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = rng.random(500)
    yh = (s > 0.4).astype(int)
    m = binary_metrics(y, yh, s)
    assert m["accuracy"] == pytest.approx(accuracy_score(y, yh))
    assert m["f1"] == pytest.approx(f1_score(y, yh))
    assert m["roc_auc"] == pytest.approx(roc_auc_score(y, s))
    assert m["positive_rate"] == pytest.approx(y.mean())


def test_expected_metrics_equal_realised_for_degenerate_q():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.random(300), 2)  # ties on purpose
    yh = (s > 0.5).astype(int)
    exp = expected_binary_metrics(y.astype(float), yh, s)
    real = binary_metrics(y, yh, s)
    for k in real:
        assert exp[k] == pytest.approx(real[k], abs=1e-12)


def test_expected_auc_matches_monte_carlo():
    rng = np.random.default_rng(2)
    n = 400
    s = rng.random(n)
    q = np.clip(s + rng.normal(0, 0.1, n), 0.02, 0.98)
    yh = (s > 0.5).astype(int)
    exp = expected_binary_metrics(q, yh, s)
    draws = [binary_metrics(rng.random(n) < q, yh, s) for _ in range(2000)]
    for k in ("accuracy", "f1", "roc_auc"):
        mc = np.mean([d[k] for d in draws])
        assert exp[k] == pytest.approx(mc, abs=0.005)


def test_atc_threshold_reproduces_accuracy():
    rng = np.random.default_rng(3)
    conf = rng.random(1000)
    correct = rng.random(1000) < 0.7
    t = atc_threshold(conf, correct)
    assert np.mean(conf > t) == pytest.approx(correct.mean(), abs=0.002)
    assert np.mean(conf > atc_threshold(conf, np.ones(1000))) == 1.0
    assert np.mean(conf > atc_threshold(conf, np.zeros(1000))) == 0.0


# --------------------------------------------------------------------------- estimation


def test_detects_drop_under_covariate_shift_and_tracks_truth():
    rng = np.random.default_rng(4)
    yr, pr = _binary(rng, 3000, 1.5)
    yp, pp = _binary(rng, 3000, 0.6)  # mass near the boundary: harder
    rep = _fast().fit(yr, pr, pp, y_prod=yp)
    e = rep.estimates.set_index(["method", "metric"])
    for metric in ("accuracy", "f1", "roc_auc"):
        r = e.loc[("cbpe", metric)]
        assert r["ci_low"] <= r["realised"] <= r["ci_high"], metric
        assert abs(r["error"]) < 0.03
    assert "performance_drop" in rep.codes()
    assert not rep.ok
    assert "confidence_shift" in rep.codes()
    assert rep.estimate("accuracy") < rep.estimates["reference"].iloc[0] - 0.05


def test_no_shift_is_quiet():
    rng = np.random.default_rng(5)
    yr, pr = _binary(rng, 2000, 1.2)
    yp, pp = _binary(rng, 2000, 1.2)
    rep = _fast().fit(yr, pr, pp)
    assert rep.ok
    assert not {"performance_drop", "methods_disagree", "out_of_support"} & set(rep.codes())


def test_null_false_drop_rate_is_small():
    flags = 0
    covered = 0
    seeds = 40
    for seed in range(seeds):
        rng = np.random.default_rng(100 + seed)
        yr, pr = _binary(rng, 1000, 1.2)
        yp, pp = _binary(rng, 1000, 1.2)
        rep = LabelFreeEval(n_bootstrap=60, random_state=seed).fit(yr, pr, pp, y_prod=yp)
        codes = rep.codes()
        flags += ("performance_drop" in codes) or ("possible_drop" in codes)
        r = rep.estimates.query("method == 'cbpe' and metric == 'accuracy'").iloc[0]
        covered += r["ci_low"] <= r["realised"] <= r["ci_high"]
    assert flags / seeds <= 0.15
    assert covered / seeds >= 0.85


def test_overconfident_model_cbpe_corrects_raw_bias():
    rng = np.random.default_rng(6)
    yr, pr = _binary(rng, 3000, 1.5, temp=2.5)
    yp, pp = _binary(rng, 3000, 1.0, temp=2.5)
    rep = _fast().fit(yr, pr, pp, y_prod=yp)
    e = rep.estimates.set_index(["method", "metric"])
    assert abs(e.loc[("cbpe", "accuracy"), "error"]) < 0.025
    assert abs(e.loc[("atc", "accuracy"), "error"]) < 0.04
    assert e.loc[("raw_confidence", "accuracy"), "error"] > 0.05
    assert "raw_uncalibrated" in rep.codes()


def test_multiclass_accuracy_estimates():
    rng = np.random.default_rng(7)
    yr, pr = _multiclass(rng, 3000, 2.0, temp=1.5)
    yp, pp = _multiclass(rng, 3000, 1.2, temp=1.5)  # mass nearer the class boundaries
    rep = _fast().fit(yr, pr, pp, y_prod=yp)
    assert rep.task == "multiclass"
    e = rep.estimates.set_index(["method", "metric"])
    assert set(e.index.get_level_values("metric")) == {"accuracy"}
    assert abs(e.loc[("cbpe", "accuracy"), "error"]) < 0.03
    assert abs(e.loc[("atc", "accuracy"), "error"]) < 0.04
    assert "performance_drop" in rep.codes()


def test_extreme_shift_flags_methods_disagree():
    # Far outside the reference mix ATC (a single threshold) breaks down while
    # CBPE still tracks the truth; the disagreement is reported.
    rng = np.random.default_rng(7)
    yr, pr = _multiclass(rng, 3000, 2.0, temp=1.5)
    yp, pp = _multiclass(rng, 3000, 0.6, temp=1.5)
    rep = _fast().fit(yr, pr, pp, y_prod=yp)
    e = rep.estimates.set_index("method")
    assert "methods_disagree" in rep.codes()
    assert abs(e.loc["cbpe", "error"]) < abs(e.loc["atc", "error"])


def test_two_column_proba_equals_one_column():
    rng = np.random.default_rng(8)
    yr, pr = _binary(rng, 800, 1.2)
    yp, pp = _binary(rng, 800, 1.0)
    a = _fast().fit(yr, pr, pp)
    b = _fast().fit(yr, np.column_stack([1 - pr, pr]), np.column_stack([1 - pp, pp]))
    assert a.estimates["estimate"].tolist() == pytest.approx(b.estimates["estimate"].tolist())


def test_cross_fitted_reference_estimate_is_close_to_realised():
    rng = np.random.default_rng(9)
    yr, pr = _binary(rng, 2000, 1.2)
    yp, pp = _binary(rng, 500, 1.2)
    rep = _fast().fit(yr, pr, pp)
    cb = rep.estimates.query("method in ['cbpe', 'atc']")
    assert np.all(np.abs(cb["reference_estimate"] - cb["reference"]) < 0.03)
    assert "estimator_unreliable" not in rep.codes()


def test_concept_shift_makes_methods_disagree_or_support_warn():
    # Production scores live where the reference has almost nothing and the
    # labels flip there: covariate-shift estimators cannot be trusted.
    rng = np.random.default_rng(10)
    yr, pr = _binary(rng, 2000, 0.4)
    x = rng.normal(0, 3.0, 2000)
    pp = 1 / (1 + np.exp(-3 * x))
    rep = _fast().fit(yr, pr, pp)
    assert "out_of_support" in rep.codes()


# --------------------------------------------------------------------------- chunks


def test_chunk_alerts_only_on_shifted_chunks():
    rng = np.random.default_rng(11)
    yr, pr = _binary(rng, 4000, 1.2)
    parts_y, parts_p, labels = [], [], []
    for i in range(8):
        sd = 1.2 if i < 6 else 0.4
        y, p = _binary(rng, 400, sd)
        parts_y.append(y)
        parts_p.append(p)
        labels += [f"w{i}"] * 400
    rep = _fast().fit(
        yr, pr, np.concatenate(parts_p), chunks=np.array(labels), y_prod=np.concatenate(parts_y)
    )
    c = rep.chunks.set_index("chunk")
    assert c.loc[["w6", "w7"], "alert"].all()
    assert c.loc[[f"w{i}" for i in range(6)], "alert"].sum() <= 1
    assert "chunk_alert" in rep.codes()
    assert {"realised", "atc", "band_low", "band_high"} <= set(rep.chunks.columns)


def test_small_chunks_never_alert_and_metric_choice():
    rng = np.random.default_rng(12)
    yr, pr = _binary(rng, 1000, 1.2)
    yp, pp = _binary(rng, 60, 0.3)
    chunks = np.array(["a"] * 30 + ["b"] * 30)
    rep = LabelFreeEval(n_bootstrap=50, min_chunk_size=50).fit(
        yr, pr, pp, chunks=chunks, chunk_metric="roc_auc"
    )
    assert not rep.chunks["alert"].any()
    assert rep.chunks["atc"].isna().all()
    assert rep.chunk_metric == "roc_auc"


# --------------------------------------------------------------------------- validation & output


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"y_ref": np.array([0, 1, 2] * 10)}, "class indices"),
        ({"proba_ref": np.full(30, 1.5)}, r"\[0, 1\]"),
        ({"proba_prod": np.full((30, 3), 0.5)}, "different numbers|sum to 1"),
        ({"chunks": np.arange(5)}, "one label per production row"),
        ({"chunk_metric": "roc_auc", "multiclass": True}, "chunk_metric"),
        ({"y_ref": np.zeros(30, int)}, "two classes"),
    ],
)
def test_validation(kwargs, match):
    rng = np.random.default_rng(13)
    yr, pr = _binary(rng, 30, 1.0)
    yp, pp = _binary(rng, 30, 1.0)
    args = {"y_ref": yr, "proba_ref": pr, "proba_prod": pp}
    extra = {}
    if kwargs.pop("multiclass", False):
        y3, p3 = _multiclass(rng, 30, 2.0)
        args = {"y_ref": y3, "proba_ref": p3, "proba_prod": p3}
    for k in list(kwargs):
        if k in args:
            args[k] = kwargs.pop(k)
    extra.update(kwargs)
    with pytest.raises(ValueError, match=match):
        _fast().fit(args["y_ref"], args["proba_ref"], args["proba_prod"], **extra)


def test_constructor_validation():
    with pytest.raises(ValueError):
        LabelFreeEval(alpha=1.5)
    with pytest.raises(ValueError):
        LabelFreeEval(n_bootstrap=5)
    with pytest.raises(ValueError):
        LabelFreeEval(n_folds=1)


def test_exports_and_plots():
    rng = np.random.default_rng(14)
    yr, pr = _binary(rng, 800, 1.2)
    yp, pp = _binary(rng, 800, 0.6)
    rep = _fast().fit(yr, pr, pp, chunks=np.repeat(["a", "b"], 400), y_prod=yp)
    d = json.loads(rep.to_json())
    assert d["task"] == "binary" and len(d["estimates"]) == 9 and len(d["chunks"]) == 2
    md = rep.to_markdown()
    assert "| cbpe | accuracy |" in md and "| chunk |" in md
    s = rep.summary()
    assert "cbpe" in s and "chunks: 2" in s
    with pytest.raises(KeyError):
        rep.estimate("roc_auc", method="atc")

    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    assert rep.plot("chunks") is not None
    assert rep.plot("estimates") is not None
    with pytest.raises(ValueError):
        rep.plot("nope")
