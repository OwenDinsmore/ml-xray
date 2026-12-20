"""Tests for ``ml_xray.threshold`` — decision-threshold analysis."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix, f1_score, precision_score, roc_curve

from ml_xray.cli import main
from ml_xray.threshold import (
    ThresholdAnalysis,
    confusion_at,
    threshold_section,
    threshold_table,
)


def _scores(n=1500, prevalence=0.15, sep=1.5, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prevalence).astype(int)
    logit = rng.normal(0, 1, n) + sep * y - 2.0
    return y, 1 / (1 + np.exp(-logit))


def _calibrated(n=40_000, seed=3):
    """Scores that are true probabilities: y ~ Bernoulli(p)."""
    rng = np.random.default_rng(seed)
    p = rng.beta(1.2, 3.0, n)
    y = (rng.random(n) < p).astype(int)
    return y, p


# --------------------------------------------------------------------------
# threshold_table / confusion_at
# --------------------------------------------------------------------------


def test_table_matches_sklearn_roc_curve():
    y, s = _scores()
    tab = threshold_table(y, s)
    fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
    assert len(tab) == len(thr)
    np.testing.assert_allclose(tab["recall"], tpr)
    np.testing.assert_allclose(1 - tab["specificity"], fpr)
    np.testing.assert_allclose(tab["threshold"].iloc[1:], thr[1:])
    assert (tab[["tp", "fp", "tn", "fn"]].sum(axis=1) == len(y)).all()


def test_first_row_predicts_nothing_last_row_everything():
    y, s = _scores(n=200)
    tab = threshold_table(y, s)
    first, last = tab.iloc[0], tab.iloc[-1]
    assert np.isinf(first["threshold"]) and first["tp"] == 0 and first["fp"] == 0
    assert np.isnan(first["precision"]) and first["f1"] == 0
    assert last["tn"] == 0 and last["fn"] == 0 and last["predicted_positive_rate"] == 1


def test_ties_collapse_to_one_threshold():
    y = np.array([0, 1, 0, 1, 1, 0])
    s = np.array([0.2, 0.2, 0.5, 0.5, 0.9, 0.9])
    tab = threshold_table(y, s)
    assert list(tab["threshold"].iloc[1:]) == [0.9, 0.5, 0.2]
    assert list(tab["tp"]) == [0, 1, 2, 3]


@pytest.mark.parametrize("thr", [0.05, 0.2, 0.5, 0.9])
def test_confusion_at_matches_sklearn(thr):
    y, s = _scores(seed=4)
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m = confusion_at(y, s, thr, cost_fp=2, cost_fn=7)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (tp, fp, tn, fn)
    assert m["f1"] == pytest.approx(f1_score(y, pred, zero_division=0))
    if tp + fp:
        assert m["precision"] == pytest.approx(precision_score(y, pred))
    assert m["cost"] == pytest.approx((2 * fp + 7 * fn) / len(y))


# --------------------------------------------------------------------------
# Criteria
# --------------------------------------------------------------------------


def _brute_force(y, s, fn):
    cands = np.r_[np.inf, np.unique(s)]
    return {t: fn((s >= t).astype(int)) for t in cands}


def test_f1_point_is_the_global_maximum():
    y, s = _scores(seed=5)
    rep = ThresholdAnalysis(n_bootstrap=0).fit(y, s).report()
    best = max(_brute_force(y, s, lambda p: f1_score(y, p, zero_division=0)).values())
    assert rep.points["f1"].metrics["f1"] == pytest.approx(best)


def test_min_cost_point_is_the_global_minimum():
    y, s = _scores(seed=6)
    rep = ThresholdAnalysis(cost_fp=1, cost_fn=8, n_bootstrap=0).fit(y, s).report()

    def cost(p):
        return (np.sum((p == 1) & (y == 0)) + 8 * np.sum((p == 0) & (y == 1))) / len(y)

    assert rep.points["min_cost"].metrics["cost"] == pytest.approx(
        min(_brute_force(y, s, cost).values())
    )


def test_min_cost_recovers_bayes_threshold_on_calibrated_scores():
    # With calibrated probabilities the cost-optimal cut is c_fp / (c_fp + c_fn).
    y, p = _calibrated()
    for c_fn, expected in [(1, 0.5), (4, 0.2), (9, 0.1)]:
        rep = ThresholdAnalysis(cost_fp=1, cost_fn=c_fn, n_bootstrap=0).fit(y, p).report()
        assert rep.points["min_cost"].threshold == pytest.approx(expected, abs=0.05)


def test_youden_point_is_max_tpr_minus_fpr():
    y, s = _scores(seed=7)
    rep = ThresholdAnalysis(n_bootstrap=0).fit(y, s).report()
    fpr, tpr, _ = roc_curve(y, s)
    assert rep.points["youden"].metrics["youden"] == pytest.approx(np.max(tpr - fpr))


def test_min_recall_is_best_precision_among_feasible():
    y, s = _scores(seed=8)
    rep = ThresholdAnalysis(min_recall=0.9, n_bootstrap=0).fit(y, s).report()
    p = rep.points["min_recall"]
    assert p.metrics["recall"] >= 0.9
    tab = rep.table
    feasible = tab[tab["recall"] >= 0.9]
    assert p.metrics["precision"] == pytest.approx(feasible["precision"].max())


def test_min_precision_is_best_recall_among_feasible():
    y, s = _scores(seed=9)
    rep = ThresholdAnalysis(min_precision=0.6, n_bootstrap=0).fit(y, s).report()
    p = rep.points["min_precision"]
    assert p.metrics["precision"] >= 0.6
    tab = rep.table
    feasible = tab[tab["precision"] >= 0.6]
    assert p.metrics["recall"] == pytest.approx(feasible["recall"].max())


def test_infeasible_precision_floor_is_reported_not_raised():
    y = np.array([0, 1, 0, 1, 0, 0, 1, 0])
    s = np.full(8, 0.4)  # one threshold: precision is the prevalence, 3/8
    rep = ThresholdAnalysis(min_precision=0.9, n_bootstrap=20).fit(y, s).report()
    p = rep.points["min_precision"]
    assert not p.feasible and p.threshold is None
    assert "infeasible" in p.describe()
    assert rep.to_dict()["points"]["min_precision"]["feasible"] is False
    assert "infeasible" in threshold_section(rep)


def test_ties_pick_the_highest_threshold_and_ignore_row_order():
    y, s = _scores(seed=10)
    s = np.round(s, 2)  # lots of ties
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(y))
    a = ThresholdAnalysis(min_recall=0.7, n_bootstrap=0).fit(y, s).report()
    b = ThresholdAnalysis(min_recall=0.7, n_bootstrap=0).fit(y[perm], s[perm]).report()
    for name in a.points:
        assert a.points[name].threshold == b.points[name].threshold


def test_default_point_only_for_probability_scores():
    y, s = _scores(seed=11)
    assert "default_0.5" in ThresholdAnalysis(n_bootstrap=0).fit(y, s).report().points
    logits = np.log(s / (1 - s))
    rep = ThresholdAnalysis(n_bootstrap=0).fit(y, logits).report()
    assert "default_0.5" not in rep.points
    # thresholds are on the logit scale and still pick the same rows
    prob = ThresholdAnalysis(n_bootstrap=0).fit(y, s).report()
    assert rep.points["f1"].metrics["f1"] == pytest.approx(prob.points["f1"].metrics["f1"])


# --------------------------------------------------------------------------
# Bootstrap
# --------------------------------------------------------------------------


def test_bootstrap_is_seeded_and_reports_honest_oob_numbers():
    y, s = _scores(n=600, seed=12)
    a = ThresholdAnalysis(min_recall=0.8, n_bootstrap=60, seed=1).fit(y, s).report()
    b = ThresholdAnalysis(min_recall=0.8, n_bootstrap=60, seed=1).fit(y, s).report()
    assert a.to_dict() == b.to_dict()
    p = a.points["f1"]
    lo, hi = p.threshold_ci
    assert lo <= hi
    assert 0 < p.n_bootstrap <= 60
    assert set(p.oob) >= {"precision", "recall", "f1", "cost"}
    assert p.optimism == pytest.approx(p.metrics["f1"] - p.oob["f1"])
    assert 0.0 <= a.points["min_recall"].constraint_met_rate <= 1.0


def test_tuned_threshold_is_optimistic_on_average():
    # Averaged over datasets, the in-sample F1 at a tuned threshold beats out-of-bag.
    optimism = []
    for seed in range(8):
        y, s = _scores(n=250, sep=0.8, seed=100 + seed)
        rep = ThresholdAnalysis(n_bootstrap=40, seed=seed).fit(y, s).report()
        optimism.append(rep.points["f1"].optimism)
    assert np.mean(optimism) > 0


def test_recall_floor_holds_out_of_bag_only_about_half_the_time():
    # Tuning to *just* reach a recall floor means unseen rows miss it often.
    y, s = _scores(n=2000, seed=13)
    rep = ThresholdAnalysis(min_recall=0.8, n_bootstrap=100, seed=0).fit(y, s).report()
    rate = rep.points["min_recall"].constraint_met_rate
    assert 0.2 < rate < 0.8


def test_no_bootstrap_leaves_oob_empty():
    y, s = _scores(n=300)
    rep = ThresholdAnalysis(n_bootstrap=0).fit(y, s).report()
    assert all(p.oob is None and p.threshold_ci is None for p in rep.points.values())


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


def test_string_labels_need_pos_label():
    y, s = _scores(n=300)
    labels = np.where(y == 1, "fraud", "ok")
    with pytest.raises(ValueError, match="pos_label"):
        ThresholdAnalysis(n_bootstrap=0).fit(labels, s)
    rep = ThresholdAnalysis(n_bootstrap=0, pos_label="fraud").fit(labels, s).report()
    ref = ThresholdAnalysis(n_bootstrap=0).fit(y, s).report()
    assert rep.points["f1"].threshold == ref.points["f1"].threshold
    assert rep.pos_label == "fraud"


@pytest.mark.parametrize("encode", [lambda y: y.astype(bool), lambda y: np.where(y == 1, 1, -1)])
def test_bool_and_signed_labels_are_inferred(encode):
    y, s = _scores(n=300)
    rep = ThresholdAnalysis(n_bootstrap=0).fit(encode(y), s).report()
    assert rep.n_positive == y.sum()


def test_two_column_probabilities_use_positive_column():
    y, s = _scores(n=300)
    rep = ThresholdAnalysis(n_bootstrap=0).fit(y, np.c_[1 - s, s]).report()
    ref = ThresholdAnalysis(n_bootstrap=0).fit(y, s).report()
    assert rep.points["f1"].threshold == ref.points["f1"].threshold


def test_pandas_inputs_with_custom_index():
    y, s = _scores(n=300)
    idx = pd.Index(np.arange(300) * 7 + 1000)
    rep = ThresholdAnalysis(n_bootstrap=0).fit(pd.Series(y, index=idx), pd.Series(s, index=idx))
    assert rep.report().n == 300


@pytest.mark.parametrize(
    "y, s, match",
    [
        ([0, 1, 2, 1], [0.1, 0.2, 0.3, 0.4], "binary"),
        ([1, 1, 1], [0.1, 0.2, 0.3], "both classes"),
        ([0, 1, None, 1], [0.1, 0.2, 0.3, 0.4], "missing"),
        ([0, 1, 0], [0.1, 0.2], "rows"),
        ([0, 1, 0], [0.1, np.nan, 0.3], "NaN"),
        ([0, 1, 0], [[0.1, 0.2, 0.7]] * 3, "columns"),
    ],
)
def test_bad_inputs_raise(y, s, match):
    with pytest.raises(ValueError, match=match):
        ThresholdAnalysis(n_bootstrap=0).fit(y, s)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cost_fp": -1},
        {"cost_fp": 0, "cost_fn": 0},
        {"cost_fn": float("nan")},
        {"min_recall": 0},
        {"min_precision": 1.5},
        {"n_bootstrap": -1},
    ],
)
def test_bad_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        ThresholdAnalysis(**kwargs)


def test_report_before_fit_raises():
    with pytest.raises(RuntimeError):
        ThresholdAnalysis().report()


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------


def test_outputs_are_json_safe_and_render(tmp_path):
    y, s = _scores(n=400)
    rep = ThresholdAnalysis(min_recall=0.85, n_bootstrap=20).fit(y, s).report()
    json.dumps(rep.to_dict())
    frame = rep.to_frame()
    assert list(frame["criterion"]) == list(rep.points)
    assert {"oob_f1", "threshold_ci_low", "constraint_met_rate"} <= set(frame.columns)
    assert "min_recall" in rep.summary()
    path = tmp_path / "thr.html"
    html = rep.to_html(str(path))
    assert path.read_text(encoding="utf-8") == html
    assert "Decision thresholds" in html and "min_recall = 0.85" in html
    assert rep.at(0.5) == rep.points["default_0.5"].metrics


def test_cli_threshold(tmp_path, capsys):
    y, s = _scores(n=400)
    csv = tmp_path / "preds.csv"
    pd.DataFrame({"label": np.where(y == 1, "bad", "good"), "score": s}).to_csv(csv, index=False)
    out = tmp_path / "thr.json"
    code = main(
        [
            "threshold",
            str(csv),
            "--label",
            "label",
            "--score",
            "score",
            "--pos-label",
            "bad",
            "--cost-fn",
            "5",
            "--min-recall",
            "0.8",
            "--bootstrap",
            "10",
            "--json",
            str(out),
            "--html",
            str(tmp_path / "thr.html"),
        ]
    )
    assert code == 0
    data = json.loads(out.read_text())
    assert data["cost_fn"] == 5 and "min_recall" in data["points"]
    assert "min_cost" in capsys.readouterr().out


def test_cli_threshold_errors(tmp_path, capsys):
    csv = tmp_path / "preds.csv"
    pd.DataFrame({"y_true": [0, 1, 0, 1], "y_proba": [0.1, 0.9, 0.4, 0.6]}).to_csv(csv, index=False)
    assert main(["threshold", str(csv), "--score", "nope"]) == 2
    assert main(["threshold", str(csv), "--pos-label", "yes"]) == 2
    assert main(["threshold", str(csv), "--min-recall", "2"]) == 2
    err = capsys.readouterr().err
    assert "not found" in err and "min_recall" in err
    assert main(["threshold", str(csv), "--bootstrap", "0"]) == 0
