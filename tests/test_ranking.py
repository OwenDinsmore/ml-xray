"""Tests for ml_xray.ranking."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import ndcg_score

from ml_xray.ranking import METRICS, RankingDiagnostics, bh_qvalues, query_metrics


def _brute_force(rel, score, k, **kw):
    """Average each metric over every tie-breaking order consistent with the scores."""
    rel = np.asarray(rel)
    score = np.asarray(score, dtype=float)
    n = rel.size
    vals = []
    for perm in itertools.permutations(range(n)):
        perm = np.array(perm)
        if np.any(np.diff(score[perm]) > 0):
            continue
        eps = np.empty(n)
        eps[perm] = -np.arange(n) * 1e-9
        vals.append(query_metrics(rel, score + eps, k, **kw))
    return {m: float(np.mean([v[m] for v in vals])) for m in METRICS}


def _panel(n_queries=400, noise=0.7, seed=0, locale_noise=None, size=(5, 30)):
    rng = np.random.default_rng(seed)
    qid, rel, score, loc = [], [], [], []
    for q in range(n_queries):
        n = int(rng.integers(*size))
        r = rng.integers(0, 3, n) * (rng.random(n) < 0.4)
        lo = "EU" if q % 3 == 0 else "US"
        sd = locale_noise if (locale_noise is not None and lo == "EU") else noise
        qid += [q] * n
        rel += list(r)
        score += list(r + rng.normal(0, sd, n))
        loc.append(lo)
    qf = pd.DataFrame({"locale": loc}, index=range(n_queries))
    return np.array(qid), np.array(rel), np.array(score), qf


# --- exact per-query metrics -------------------------------------------------


def test_ndcg_matches_sklearn_with_ties_and_cutoffs():
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(300):
        n = int(rng.integers(2, 10))
        rel = rng.integers(0, 4, n)
        score = rng.integers(0, 3, n).astype(float)  # many ties
        k = int(rng.integers(1, n + 1))
        if rel.sum() == 0:
            continue
        ours = query_metrics(rel, score, k)["ndcg"]
        assert ours == pytest.approx(ndcg_score([rel], [score], k=k), abs=1e-12)
        checked += 1
    assert checked > 200


def test_ndcg_full_list_matches_sklearn():
    rel = np.array([3, 2, 0, 1, 0, 2])
    score = np.array([0.1, 0.9, 0.5, 0.5, 0.2, 0.3])
    assert query_metrics(rel, score, None)["ndcg"] == pytest.approx(ndcg_score([rel], [score]))


@pytest.mark.parametrize("gain", ["linear", "exponential"])
def test_tie_average_equals_brute_force_expectation(gain):
    rng = np.random.default_rng(1)
    for _ in range(120):
        n = int(rng.integers(2, 7))
        rel = rng.integers(0, 3, n)
        score = rng.integers(0, 2, n).astype(float)
        k = int(rng.integers(1, n + 1))
        if (rel >= 1).sum() == 0:
            continue
        ours = query_metrics(rel, score, k, gain=gain)
        brute = _brute_force(rel, score, k, gain=gain)
        for m in METRICS:
            assert ours[m] == pytest.approx(brute[m], abs=1e-10), (m, rel, score, k)


def test_relevance_threshold_changes_binary_metrics_only():
    rel = np.array([1, 2, 0, 1])
    score = np.array([0.9, 0.1, 0.5, 0.3])
    low = query_metrics(rel, score, 2, relevance_threshold=1)
    high = query_metrics(rel, score, 2, relevance_threshold=2)
    assert low["ndcg"] == high["ndcg"]
    assert low["mrr"] == 1.0
    assert high["mrr"] == 0.0  # the only grade-2 item is ranked 4th
    assert high["recall"] == 0.0 and low["recall"] == pytest.approx(1 / 3)
    assert high["n_relevant"] == 1


def test_hand_computed_values():
    rel = np.array([0, 1, 0, 1])
    score = np.array([4.0, 3.0, 2.0, 1.0])  # relevant at ranks 2 and 4
    m = query_metrics(rel, score, None)
    assert m["mrr"] == pytest.approx(0.5)
    assert m["map"] == pytest.approx((1 / 2 + 2 / 4) / 2)
    dcg = 1 / np.log2(3) + 1 / np.log2(5)
    idcg = 1 + 1 / np.log2(3)
    assert m["ndcg"] == pytest.approx(dcg / idcg)
    m2 = query_metrics(rel, score, 2)
    assert m2["recall"] == pytest.approx(0.5)
    assert m2["precision"] == pytest.approx(0.5)
    assert m2["map"] == pytest.approx(0.5 / 2)  # AP@2 normalised by min(R, k) = 2


def test_pessimistic_and_optimistic_bracket_average():
    rel = np.array([1, 0, 0, 1, 0])
    score = np.zeros(5)
    pes = query_metrics(rel, score, 3, ties="pessimistic")
    avg = query_metrics(rel, score, 3, ties="average")
    opt = query_metrics(rel, score, 3, ties="optimistic")
    for m in METRICS:
        assert pes[m] <= avg[m] + 1e-12 <= opt[m] + 2e-12
    assert opt["ndcg"] == pytest.approx(1.0)
    assert pes["mrr"] == 0.0  # 3 irrelevant items fill the top 3


def test_no_relevant_item_is_nan():
    m = query_metrics([0, 0, 0], [0.3, 0.2, 0.1], 2)
    assert all(np.isnan(m[k]) for k in METRICS)


def test_random_order_expectation_of_simple_case():
    # one relevant of n items in random order: E[RR] = H_n / n, E[recall@k] = k / n
    n, k = 7, 3
    m = query_metrics([1] + [0] * (n - 1), np.zeros(n), k)
    assert m["mrr"] == pytest.approx(sum(1 / i for i in range(1, k + 1)) / n)
    assert m["recall"] == pytest.approx(k / n)


# --- diagnostics -------------------------------------------------------------


def test_good_ranking_beats_random_and_is_ok():
    q, rel, score, _ = _panel(seed=2)
    rep = RankingDiagnostics(k=10, n_bootstrap=300).fit(q, rel, score)
    m = rep.metrics.set_index("metric")
    assert (m["lift"] > 0.1).all()
    assert (m["p_value"] < 1e-10).all()
    assert (m["ci_low"] <= m["mean"]).all() and (m["mean"] <= m["ci_high"]).all()
    assert (m["lift_ci_low"] > 0).all()
    assert not any(f["check"] == "no_better_than_random" for f in rep.findings)
    assert rep.ties["mean_ndcg_gap"] == 0.0


def test_mean_matches_sklearn_ndcg_on_equal_length_queries():
    rng = np.random.default_rng(3)
    Q, n = 50, 8
    rel = rng.integers(0, 4, (Q, n))
    rel[:, 0] = np.maximum(rel[:, 0], 1)  # every query has a relevant item
    score = np.round(rel + rng.normal(0, 1.0, (Q, n)), 1)
    q = np.repeat(np.arange(Q), n)
    rep = RankingDiagnostics(k=5, n_bootstrap=0).fit(q, rel.ravel(), score.ravel())
    ours = rep.metrics.set_index("metric").loc["ndcg", "mean"]
    assert ours == pytest.approx(ndcg_score(rel, score, k=5))


def test_empty_zero_matches_sklearn_convention():
    rel = np.array([[1, 0, 2], [0, 0, 0], [0, 1, 0]])
    score = np.array([[0.2, 0.5, 0.1], [0.1, 0.2, 0.3], [0.9, 0.8, 0.1]])
    q = np.repeat(np.arange(3), 3)
    zero = RankingDiagnostics(k=None, empty="zero", n_bootstrap=0).fit(
        q, rel.ravel(), score.ravel()
    )
    assert zero.metrics.set_index("metric").loc["ndcg", "mean"] == pytest.approx(
        ndcg_score(rel, score)
    )
    excl = RankingDiagnostics(k=None, n_bootstrap=0).fit(q, rel.ravel(), score.ravel())
    assert excl.counts["n_empty"] == 1 and excl.counts["n_scored"] == 2
    assert any("no relevant item" in n for n in excl.notes)


def test_inverted_scores_flag_no_better_than_random():
    q, rel, score, _ = _panel(seed=4)
    rep = RankingDiagnostics(k=10, n_bootstrap=0).fit(q, rel, -score)
    found = [f for f in rep.findings if f["check"] == "no_better_than_random"]
    assert found and found[0]["lift"] < 0
    assert not rep.ok
    assert rep.counts["n_worse_than_random"] > 0.8 * rep.counts["n_scored"]


def test_null_calibration_of_baseline_and_slice_tests():
    rng = np.random.default_rng(5)
    reps, rejections, slice_fp = 60, {m: 0 for m in METRICS}, 0
    for _ in range(reps):
        Q = 200
        sizes = rng.integers(3, 40, Q)
        q = np.repeat(np.arange(Q), sizes)
        rel = rng.integers(0, 3, q.size) * (rng.random(q.size) < 0.3)
        qf = pd.DataFrame({"g": rng.choice(list("abc"), Q)})
        rep = RankingDiagnostics(k=10, n_bootstrap=0).fit(
            q, rel, rng.random(q.size), query_features=qf
        )
        for _, row in rep.metrics.iterrows():
            rejections[row["metric"]] += row["p_value"] < 0.05
        slice_fp += bool(rep.slices["flagged"].any())
    for m in METRICS:
        assert rejections[m] / reps <= 0.12, (m, rejections[m])
    # slicing on lift: long queries are not flagged just for being harder
    assert slice_fp / reps <= 0.12


def test_slice_on_metric_flags_intrinsically_harder_queries():
    rng = np.random.default_rng(6)
    q, rel, _, _ = _panel(seed=6, size=(3, 60))
    score = rng.random(q.size)
    metric = RankingDiagnostics(k=10, n_bootstrap=0, slice_on="metric").fit(q, rel, score)
    assert metric.weak_slices["feature"].eq("n_items").any()
    lift = RankingDiagnostics(k=10, n_bootstrap=0, slice_on="lift").fit(q, rel, score)
    assert not lift.weak_slices["feature"].eq("n_items").any()


def test_weak_query_feature_slice_is_found():
    q, rel, score, qf = _panel(n_queries=450, seed=7, locale_noise=5.0)
    rep = RankingDiagnostics(k=10, n_bootstrap=0).fit(q, rel, score, query_features=qf)
    weak = rep.weak_slices
    top = weak.iloc[0]
    assert (top["feature"], top["level"]) == ("locale", "EU")
    assert top["q_value"] < 1e-6
    assert top["delta"] < -0.1
    assert any(f["check"] == "weak_slice" and f["level"] == "EU" for f in rep.findings)
    assert "locale=EU" in rep.summary()
    assert not ((weak["feature"] == "locale") & (weak["level"] == "US")).any()


def test_ties_are_flagged_and_bracketed():
    q, rel, score, _ = _panel(seed=8)
    coarse = np.round(score)
    rep = RankingDiagnostics(k=10, n_bootstrap=0).fit(q, rel, coarse)
    t = rep.ties
    assert t["share_queries_with_topk_ties"] > 0.5
    assert t["ndcg_pessimistic"] < rep.metrics.set_index("metric").loc["ndcg", "mean"]
    assert t["ndcg_optimistic"] > rep.metrics.set_index("metric").loc["ndcg", "mean"]
    assert any(f["check"] == "score_ties" for f in rep.findings)
    pes = RankingDiagnostics(k=10, ties="pessimistic", n_bootstrap=0).fit(q, rel, coarse)
    assert pes.metrics.set_index("metric").loc["ndcg", "mean"] == pytest.approx(
        t["ndcg_pessimistic"]
    )


def test_constant_score_queries_are_flagged_and_trivial_ones_are_not():
    q = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    rel = np.array([1, 0, 0, 1, 1, 2, 0, 1])
    score = np.array([0.5, 0.5, 0.5, 0.3, 0.3, 0.9, 0.1, 0.5])
    rep = RankingDiagnostics(k=2, n_bootstrap=0, min_queries=1).fit(q, rel, score)
    pq = rep.per_query.set_index("query_id")
    assert pq.loc[0, "constant_score"] and not pq.loc[0, "trivial"]
    assert pq.loc[1, "trivial"]  # all items equally relevant: order cannot matter
    assert rep.ties["n_constant_queries"] == 1
    assert rep.counts["n_trivial"] == 1
    assert any(f["check"] == "constant_scores" for f in rep.findings)


def test_worst_queries_and_string_ids():
    q = np.array(["a", "a", "b", "b", "c", "c"])
    rel = np.array([1, 0, 1, 0, 0, 1])
    score = np.array([0.9, 0.1, 0.8, 0.2, 0.7, 0.3])
    rep = RankingDiagnostics(k=1, n_bootstrap=50, min_queries=1).fit(q, rel, score)
    worst = rep.worst_queries(1)
    assert worst.loc[0, "query_id"] == "c"
    assert worst.loc[0, "ndcg"] == 0.0
    assert rep.counts["n_worse_than_random"] == 1


def test_exports_are_json_safe():
    q, rel, score, qf = _panel(n_queries=120, seed=9)
    rep = RankingDiagnostics(k=5, n_bootstrap=50).fit(
        pd.Series(q), pd.Series(rel), pd.Series(score), query_features=qf
    )
    d = json.loads(rep.to_json())
    assert d["k"] == 5 and d["primary"] == "ndcg"
    assert {m["metric"] for m in d["metrics"]} == set(METRICS)
    assert isinstance(d["ok"], bool)
    assert "RankingReport(ndcg@5=" in repr(rep)
    assert "ndcg" in rep.summary()
    assert list(rep.frame()["metric"]) == list(METRICS)


def test_bootstrap_is_reproducible():
    q, rel, score, _ = _panel(n_queries=80, seed=10)
    a = RankingDiagnostics(n_bootstrap=200, random_state=3).fit(q, rel, score).metrics
    b = RankingDiagnostics(n_bootstrap=200, random_state=3).fit(q, rel, score).metrics
    pd.testing.assert_frame_equal(a, b)


def test_bh_qvalues():
    p = np.array([0.01, 0.04, np.nan, 0.03])
    q = bh_qvalues(p)
    assert np.isnan(q[2])
    assert q[0] == pytest.approx(0.03)
    assert q[1] == pytest.approx(0.04) and q[3] == pytest.approx(0.04)


@pytest.mark.parametrize(
    "args, msg",
    [
        (([0, 0], [1, 0, 1], [0.1, 0.2]), "length mismatch"),
        (([0, 0], [1, -1], [0.1, 0.2]), "non-negative"),
        (([0, 0], [1, np.nan], [0.1, 0.2]), "NaN"),
        (([0, 0], [1, 0], [0.1, np.inf]), "y_score"),
        (([0, 0], ["x", "y"], [0.1, 0.2]), "numeric"),
        (([], [], []), "no rows"),
        (([0, 0, 1], [0, 0, 0], [0.1, 0.2, 0.3]), "no query has a relevant item"),
        (([[0]], [[1]], [[0.5]]), "1-D"),
    ],
)
def test_bad_inputs(args, msg):
    with pytest.raises(ValueError, match=msg):
        RankingDiagnostics(n_bootstrap=0).fit(*args)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k": 0},
        {"k": 2.5},
        {"ties": "random"},
        {"gain": "log"},
        {"primary": "auc"},
        {"empty": "drop"},
        {"confidence": 1.0},
        {"alpha": 0},
        {"n_bootstrap": -1},
        {"min_queries": 0},
        {"max_slice_levels": 1},
        {"slice_on": "rank"},
        {"relevance_threshold": 0},
    ],
)
def test_bad_params(kwargs):
    with pytest.raises(ValueError):
        RankingDiagnostics(**kwargs)


def test_query_features_validation():
    q, rel, score, _ = _panel(n_queries=60, seed=11)
    with pytest.raises(ValueError, match="DataFrame"):
        RankingDiagnostics(n_bootstrap=0).fit(q, rel, score, query_features={"a": 1})
    with pytest.raises(ValueError, match="matches no query"):
        RankingDiagnostics(n_bootstrap=0).fit(
            q, rel, score, query_features=pd.DataFrame({"a": [1]}, index=["zz"])
        )
    with pytest.raises(ValueError, match="clashes"):
        RankingDiagnostics(n_bootstrap=0).fit(
            q, rel, score, query_features=pd.DataFrame({"n_items": range(60)})
        )


def test_numeric_query_feature_is_binned():
    q, rel, score, _ = _panel(n_queries=200, seed=12)
    qf = pd.DataFrame({"length": np.arange(200)})
    rep = RankingDiagnostics(n_bootstrap=0, max_slice_levels=4).fit(
        q, rel, score, query_features=qf
    )
    levels = rep.slices.loc[rep.slices["feature"] == "length", "level"]
    assert 2 <= levels.nunique() <= 4
