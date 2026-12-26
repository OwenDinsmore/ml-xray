"""Tests for ml_xray.clustering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics

from ml_xray.clustering import ClusteringEval, contingency_scores


def _blobs(n_per=60, centers=((0, 0), (8, 0), (0, 8)), scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(c, scale, size=(n_per, 2)) for c in centers])
    y = np.repeat(np.arange(len(centers)), n_per)
    return X, y


def _table(y, k):
    ya = np.unique(y, return_inverse=True)[1]
    ka = np.unique(k, return_inverse=True)[1]
    t = np.zeros((ya.max() + 1, ka.max() + 1))
    np.add.at(t, (ya, ka), 1)
    return t


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_contingency_scores_match_sklearn(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, 300)
    k = np.where(rng.random(300) < 0.6, y, rng.integers(0, 6, 300))
    s = contingency_scores(_table(y, k))
    assert s["ari"] == pytest.approx(metrics.adjusted_rand_score(y, k))
    assert s["nmi"] == pytest.approx(metrics.normalized_mutual_info_score(y, k))
    assert s["nmi"] == pytest.approx(metrics.v_measure_score(y, k))
    assert s["homogeneity"] == pytest.approx(metrics.homogeneity_score(y, k))
    assert s["completeness"] == pytest.approx(metrics.completeness_score(y, k))
    assert s["fmi"] == pytest.approx(metrics.fowlkes_mallows_score(y, k))
    cm = metrics.cluster.contingency_matrix(y, k)
    assert s["purity"] == pytest.approx(cm.max(axis=0).sum() / cm.sum())
    assert s["inverse_purity"] == pytest.approx(cm.max(axis=1).sum() / cm.sum())


def test_contingency_scores_batched_and_degenerate():
    y = np.array([0, 0, 1, 1])
    t = np.array([[2, 0, 0, 0], [0, 2, 0, 0]])
    one = np.array([[2, 0, 0, 0], [2, 0, 0, 0]])
    single = np.array([[1, 1, 0, 0], [0, 0, 1, 1]])
    batch = np.stack([t, one, single])
    s = contingency_scores(batch)
    assert s["ari"].shape == (3,)
    assert s["ari"][0] == pytest.approx(1.0)
    assert s["ari"][1] == pytest.approx(metrics.adjusted_rand_score(y, np.zeros(4)))
    assert s["ari"][2] == pytest.approx(metrics.adjusted_rand_score(y, np.arange(4)))
    assert s["completeness"][1] == pytest.approx(1.0)
    assert s["homogeneity"][2] == pytest.approx(1.0)


def test_perfect_clustering_scores_and_ci():
    X, y = _blobs()
    labels = np.array([f"c{v}" for v in (2 - y)])  # relabelled, still perfect
    rep = ClusteringEval(n_boot=200, n_perm=100).fit(labels, y_true=y, X=X).report()
    s = rep.summary
    assert s["ari"] == pytest.approx(1.0)
    assert s["ami"] == pytest.approx(1.0)
    assert s["purity"] == pytest.approx(1.0)
    assert s["ari_p_value"] <= 0.02
    assert rep.scores.loc["ari", "chance_mean"] == pytest.approx(0.0, abs=0.05)
    assert s["silhouette"] > 0.6
    lo, hi = s["silhouette_ci"]
    assert lo <= s["silhouette"] <= hi
    assert set(rep.by_cluster["majority_class"]) == {0, 1, 2}
    assert (rep.by_class["best_cluster_share"] == 1.0).all()
    assert not [f for f in rep.findings if f["severity"] != "info"]


def test_random_labels_flagged_chance_level():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 3, 400)
    labels = rng.integers(0, 3, 400)
    rep = ClusteringEval(n_boot=100, n_perm=200, random_state=1).fit(labels, y_true=y).report()
    assert rep.summary["ari_p_value"] > 0.05
    lo, hi = rep.summary["ari_ci"]
    assert lo < 0.02
    assert "chance_level" in {f["kind"] for f in rep.findings}


def test_merged_and_split_detected():
    _, y = _blobs(n_per=50)
    labels = y.copy()
    labels[y == 1] = 0  # classes 0 and 1 merged into cluster 0
    labels[(y == 2) & (np.arange(len(y)) % 2 == 0)] = 5  # class 2 split in two
    rep = ClusteringEval(n_boot=50, n_perm=50).fit(labels, y_true=y).report()
    kinds = {(f["kind"], f["subject"]) for f in rep.findings}
    assert ("merged_cluster", 0) in kinds
    assert ("split_class", 2) in kinds
    r = rep.by_cluster.loc[0]
    assert r["purity"] == pytest.approx(0.5)
    assert r["n_classes_90"] == 2
    assert rep.by_class.loc[2, "n_clusters_90"] == 2
    assert rep.contingency.loc[2].sum() == 50


def test_silhouettes_match_sklearn_and_nearest_cluster():
    X, y = _blobs(n_per=40, centers=((0, 0), (3, 0), (20, 0)), seed=4)
    rep = ClusteringEval(n_boot=0).fit(y, X=X).report()
    sil = rep.silhouettes.sort_values("row")
    np.testing.assert_allclose(sil["silhouette"], metrics.silhouette_samples(X, y), atol=1e-10)
    assert rep.summary["silhouette"] == pytest.approx(metrics.silhouette_score(X, y))
    assert rep.summary["davies_bouldin"] == pytest.approx(metrics.davies_bouldin_score(X, y))
    assert rep.by_cluster.loc[0, "nearest_cluster"] == 1
    assert rep.by_cluster.loc[2, "nearest_cluster"] == 1
    assert np.isnan(rep.summary["silhouette_ci"][0])  # n_boot=0


def test_silhouette_cosine_and_singletons_match_sklearn():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(30, 4))
    y = np.r_[np.zeros(14, int), np.ones(15, int), [2]]  # cluster 2 is a singleton
    rep = ClusteringEval(n_boot=0, metric="cosine").fit(y, X=X).report()
    sil = rep.silhouettes.sort_values("row")["silhouette"].to_numpy()
    np.testing.assert_allclose(sil, metrics.silhouette_samples(X, y, metric="cosine"), atol=1e-10)


def test_poorly_separated_cluster_flagged():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(200, 2))
    labels = (X[:, 0] > 0).astype(int)
    labels[rng.random(200) < 0.5] = 2  # cluster 2 is scattered over the others
    rep = ClusteringEval(n_boot=0).fit(labels, X=X).report()
    flagged = {f["subject"] for f in rep.findings if f["kind"] == "poorly_separated"}
    assert 2 in flagged


def test_silhouette_subsample_is_capped_and_deterministic():
    X, y = _blobs(n_per=300)
    a = ClusteringEval(n_boot=20, sample_size=200, random_state=7).fit(y, X=X).report()
    b = ClusteringEval(n_boot=20, sample_size=200, random_state=7).fit(y, X=X).report()
    assert a.summary["silhouette_rows"] == 200
    assert len(a.silhouettes) == 200
    assert a.summary["silhouette"] == b.summary["silhouette"]
    assert a.summary["silhouette"] == pytest.approx(metrics.silhouette_score(X, y), abs=0.05)


def test_noise_modes():
    _, y = _blobs(n_per=30)
    labels = y.copy()
    labels[::5] = -1
    single = ClusteringEval(n_boot=0, n_perm=0).fit(labels, y_true=y).report().summary
    pooled = ClusteringEval(n_boot=0, n_perm=0, noise="cluster").fit(labels, y_true=y)
    pooled = pooled.report().summary
    excl = ClusteringEval(n_boot=0, n_perm=0, noise="exclude").fit(labels, y_true=y)
    excl = excl.report().summary
    assert excl["ari"] == pytest.approx(1.0)
    assert excl["n_scored"] == len(y) - (labels == -1).sum()
    k = labels.copy()
    k[labels == -1] = 100 + np.arange((labels == -1).sum())
    assert single["ari"] == pytest.approx(metrics.adjusted_rand_score(y, k))
    assert pooled["ari"] == pytest.approx(metrics.adjusted_rand_score(y, labels))
    assert single["noise_share"] == pytest.approx(0.2)
    assert single["n_clusters"] == 3


def test_noise_excluded_from_geometry_and_contingency():
    X, y = _blobs(n_per=30)
    labels = y.copy()
    labels[:10] = -1
    rep = ClusteringEval(n_boot=0, n_perm=0).fit(labels, y_true=y, X=X).report()
    assert -1 not in rep.by_cluster.index
    assert "<noise>" in rep.contingency.columns
    assert rep.contingency["<noise>"].sum() == 10
    assert rep.by_class.loc[0, "noise_share"] == pytest.approx(10 / 30)
    keep = labels != -1
    assert rep.summary["silhouette"] == pytest.approx(
        metrics.silhouette_score(X[keep], labels[keep])
    )


def test_high_noise_and_dominant_cluster_findings():
    labels = np.r_[np.zeros(90, int), np.ones(10, int), -np.ones(60, int)]
    rep = ClusteringEval(n_boot=0, n_perm=0).fit(labels).report()
    kinds = {f["kind"] for f in rep.findings}
    assert {"high_noise", "dominant_cluster"} <= kinds


def test_stability_with_alternative_clustering():
    _, y = _blobs(n_per=40)
    alt = y.copy()
    alt[y == 2] = np.where(np.arange((y == 2).sum()) % 2, 7, 8)  # cluster 2 shatters
    rep = ClusteringEval(n_boot=100).fit(y, labels_alt=alt).report()
    s = rep.summary
    assert s["stability_ari"] == pytest.approx(metrics.adjusted_rand_score(y, alt))
    lo, hi = s["stability_ari_ci"]
    assert lo <= s["stability_ari"] + 1e-9 and hi >= lo
    bc = rep.by_cluster
    assert bc.loc[0, "stability_jaccard"] == pytest.approx(1.0)
    assert bc.loc[2, "stability_jaccard"] == pytest.approx(0.5)
    assert bc.loc[2, "alt_match"] in (7, 8)
    alt[y == 2] = np.arange((y == 2).sum()) % 4 + 10
    rep = ClusteringEval(n_boot=0).fit(y, labels_alt=alt).report()
    assert ("unstable_cluster", 2) in {(f["kind"], f["subject"]) for f in rep.findings}


def test_nmi_inflation_with_many_small_clusters():
    rng = np.random.default_rng(8)
    y = rng.integers(0, 2, 200)
    labels = np.arange(200) // 2  # 100 tiny clusters unrelated to y
    rep = ClusteringEval(n_boot=0, n_perm=100).fit(labels, y_true=y).report()
    assert rep.summary["chance_nmi"] > 0.1
    assert rep.summary["ami"] < rep.summary["nmi"]
    assert "nmi_inflated" in {f["kind"] for f in rep.findings}


def test_degenerate_single_cluster():
    X, y = _blobs(n_per=10)
    rep = ClusteringEval(n_boot=10, n_perm=10).fit(np.zeros(len(y)), y_true=y, X=X).report()
    assert np.isnan(rep.summary["silhouette"])
    assert "degenerate" in {f["kind"] for f in rep.findings}
    assert rep.summary["completeness"] == pytest.approx(1.0)


def test_report_exports():
    X, y = _blobs(n_per=20)
    labels = y.copy()
    labels[y == 1] = 0
    rep = ClusteringEval(n_boot=20, n_perm=20).fit(labels, y_true=y, X=X).report()
    md = rep.to_markdown()
    assert "## Clustering evaluation" in md and "| ari |" in md and "### Findings" in md
    frame = rep.to_frame()
    assert isinstance(frame, pd.DataFrame) and len(frame) == len(rep.findings)
    assert list(frame.columns) == ["kind", "severity", "subject", "value", "message"]
    # labels only: still renders
    assert "Clustering evaluation" in ClusteringEval().fit(labels).report().to_markdown()


def test_input_validation():
    with pytest.raises(ValueError):
        ClusteringEval(noise="drop")
    with pytest.raises(ValueError):
        ClusteringEval(confidence=1.0)
    ev = ClusteringEval()
    with pytest.raises(RuntimeError):
        ev.report()
    with pytest.raises(ValueError):
        ev.fit([0, 1, 1], y_true=[0, 1])
    with pytest.raises(ValueError):
        ev.fit([0, 1, 1], X=np.zeros((2, 2)))
    with pytest.raises(ValueError):
        ev.fit([0, 1, 1], X=[[0.0], [np.nan], [1.0]])
    with pytest.raises(ValueError):
        ev.fit([0, None, 1])
    with pytest.raises(ValueError):
        ev.fit([0, 1, 1], labels_alt=[0, 1])
    with pytest.raises(ValueError):
        ClusteringEval(noise="exclude").fit([-1, -1, 0], y_true=[0, 1, 0]).report()


def test_many_noise_singletons_scale_and_match_sklearn():
    rng = np.random.default_rng(9)
    n = 6000
    y = rng.integers(0, 5, n)
    labels = np.where(rng.random(n) < 0.7, y, rng.integers(0, 5, n))
    labels[rng.random(n) < 0.2] = -1  # ~1,200 singleton clusters for scoring
    rep = ClusteringEval(n_boot=100, n_perm=50).fit(labels, y_true=y, labels_alt=labels).report()
    k = labels.copy()
    k[labels == -1] = 100 + np.arange((labels == -1).sum())
    assert rep.summary["ari"] == pytest.approx(metrics.adjusted_rand_score(y, k))
    assert rep.summary["purity"] == pytest.approx(
        metrics.cluster.contingency_matrix(y, k).max(axis=0).sum() / n
    )
    lo, hi = rep.summary["ari_ci"]
    assert lo <= rep.summary["ari"] <= hi
    assert rep.summary["stability_ari"] == pytest.approx(1.0)
    assert (rep.by_cluster["stability_jaccard"] == 1.0).all()
