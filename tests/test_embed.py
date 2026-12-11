"""Tests for embedding diff: identical spaces (overlap ~= 1), unrelated spaces
(overlap ~= 0), and a controlled partial perturbation (overlap in a known band,
movers surface the perturbed points). Also covers Procrustes alignment and
projection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import synthetic
from ml_xray.embed import EmbeddingDiff, chance_overlap
from ml_xray.embed.align import orthogonal_procrustes
from ml_xray.embed.diff import _knn_indices
from ml_xray.embed.project import project_2d
from ml_xray.report import embed_section


def test_identical_spaces_full_overlap():
    planted = synthetic.identical_spaces()
    report = EmbeddingDiff(k=10).fit(planted.emb_a, planted.emb_b).report()
    assert report.neighbor_overlap > 0.99
    assert report.cluster_stability > 0.99
    assert float(report.per_point_drift.max()) < 1e-9


def test_unrelated_spaces_near_zero_overlap():
    planted = synthetic.unrelated_spaces()
    report = EmbeddingDiff(k=10).fit(planted.emb_a, planted.emb_b).report()
    assert report.neighbor_overlap < 0.2
    assert report.cluster_stability < 0.2


def test_partial_perturbation_band_and_movers():
    planted = synthetic.partially_perturbed_spaces(n=300, moved=30)
    report = EmbeddingDiff(k=10).fit(planted.emb_a, planted.emb_b).report()
    # Most points unchanged, a minority moved -> overlap sits in a middle band.
    assert 0.5 < report.neighbor_overlap < 0.95

    moved = set(planted.moved_ids.tolist())
    top_movers = set(report.movers[: len(moved)])
    recall = len(top_movers & moved) / len(moved)
    assert recall >= 0.8, f"movers recall too low: {recall:.2f}"


def test_different_dimensionality_is_supported():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(120, 32))
    b = rng.normal(size=(120, 8))
    report = EmbeddingDiff(k=5).fit(a, b).report()
    assert 0.0 <= report.neighbor_overlap <= 1.0


def test_row_count_mismatch_raises():
    a = np.zeros((10, 4))
    b = np.zeros((9, 4))
    try:
        EmbeddingDiff().fit(a, b)
    except ValueError:
        return
    raise AssertionError("expected ValueError on row-count mismatch")


def test_procrustes_recovers_rotation():
    rng = np.random.default_rng(0)
    source = rng.normal(size=(50, 3))
    # A known rotation about the z-axis.
    theta = 0.7
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1],
        ]
    )
    target = source @ rot
    aligned, r = orthogonal_procrustes(source, target, allow_reflection=False)
    assert np.allclose(aligned, target, atol=1e-8)
    assert np.isclose(np.linalg.det(r), 1.0, atol=1e-6)


def test_project_2d_shared_basis_shapes():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(60, 10))
    b = rng.normal(size=(60, 10))
    pa, pb = project_2d(a, b, projector="pca")
    assert pa.shape == (60, 2)
    assert pb.shape == (60, 2)


def test_report_movers_use_ids():
    planted = synthetic.partially_perturbed_spaces(n=120, moved=10)
    ids = [f"item-{i}" for i in range(120)]
    report = EmbeddingDiff(k=8).fit(planted.emb_a, planted.emb_b, ids=ids).report()
    assert all(isinstance(m, str) for m in report.movers)
    moved_ids = {f"item-{i}" for i in planted.moved_ids.tolist()}
    assert len(set(report.movers[:10]) & moved_ids) >= 7


# --- neighbor correctness, metrics, chance level, labels, validation ---------


def test_exact_duplicates_never_list_self_as_neighbor():
    # Identical texts embed identically; a distance-0 tie can put the twin ahead
    # of self. Self must be removed by index, and the twin kept.
    rng = np.random.default_rng(0)
    base = rng.normal(size=(150, 16))
    emb = np.vstack([base, base[:50]])
    knn = _knn_indices(emb, 5)
    assert knn.shape == (200, 5)
    assert not (knn == np.arange(200)[:, None]).any()
    for i in range(50):
        assert i + 150 in knn[i] and i in knn[i + 150]


def test_more_ties_than_k_still_excludes_self():
    emb = np.zeros((6, 3))  # every row identical: self may not be returned at all
    knn = _knn_indices(emb, 2)
    assert knn.shape == (6, 2)
    assert not (knn == np.arange(6)[:, None]).any()


def test_duplicated_points_do_not_become_movers():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(150, 16))
    a = np.vstack([base, base[:50]])
    b = a + rng.normal(scale=1e-9, size=a.shape)
    report = EmbeddingDiff(k=1).fit(a, b).report()
    # Each duplicated row's single neighbor is its twin in both spaces.
    dup_rows = np.r_[0:50, 150:200]
    assert report.per_point_drift[dup_rows].max() == 0.0


def test_cosine_metric_ignores_vector_norms():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(200, 12))
    b = a * rng.uniform(0.2, 5.0, size=(200, 1))  # same directions, new lengths
    euclid = EmbeddingDiff(k=10).fit(a, b).report()
    cosine = EmbeddingDiff(k=10, metric="cosine").fit(a, b).report()
    assert cosine.neighbor_overlap > 0.99
    assert cosine.cluster_stability > 0.95
    assert euclid.neighbor_overlap < 0.8
    assert cosine.metric == "cosine" and cosine.to_dict()["metric"] == "cosine"


def test_cosine_rejects_zero_rows_and_bad_metric():
    a = np.ones((10, 3))
    a[4] = 0.0
    with pytest.raises(ValueError, match="all-zero"):
        EmbeddingDiff(metric="cosine").fit(a, np.ones((10, 3)))
    with pytest.raises(ValueError, match="metric"):
        EmbeddingDiff(metric="manhattan")
    with pytest.raises(ValueError, match="k must be"):
        EmbeddingDiff(k=0)


@pytest.mark.parametrize("n,k", [(50, 5), (400, 10), (12, 11)])
def test_chance_overlap_matches_simulation(n, k):
    rng = np.random.default_rng(2)
    sims = []
    for _ in range(4000):
        x = set(rng.choice(n - 1, k, replace=False).tolist())
        y = set(rng.choice(n - 1, k, replace=False).tolist())
        sims.append(len(x & y) / len(x | y))
    assert chance_overlap(n, k) == pytest.approx(np.mean(sims), abs=0.01)
    assert chance_overlap(12, 11) == pytest.approx(1.0)  # every other point is a neighbor


def test_unrelated_spaces_sit_at_chance_level():
    planted = synthetic.unrelated_spaces()
    report = EmbeddingDiff(k=10).fit(planted.emb_a, planted.emb_b).report()
    assert report.overlap_chance == pytest.approx(chance_overlap(len(planted.emb_a), 10))
    assert abs(report.neighbor_overlap - report.overlap_chance) < 0.03
    assert "overlap_chance" in report.to_dict()


def test_label_purity_tracks_class_separation():
    rng = np.random.default_rng(3)
    y = np.repeat(["cat", "dog", "eel"], 100)
    centers = {"cat": 0.0, "dog": 4.0, "eel": 8.0}
    sep = np.array([centers[c] for c in y])[:, None]
    a = rng.normal(size=(300, 6))  # v1: classes mixed
    b = rng.normal(size=(300, 6)) + sep  # v2: classes separated
    report = EmbeddingDiff(k=10).fit(a, b, labels=list(y)).report()
    assert report.label_purity_a < 0.5
    assert report.label_purity_b > 0.95
    assert set(report.label_purity_by_class) == {"cat", "dog", "eel"}
    assert report.label_purity_by_class["dog"]["n"] == 100
    d = report.to_dict()
    assert d["label_purity_b"] == pytest.approx(report.label_purity_b)
    html = embed_section(report)
    assert "Label purity" in html and "eel" in html


def test_no_labels_means_no_purity():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(40, 3))
    report = EmbeddingDiff(k=5).fit(a, a).report()
    assert np.isnan(report.label_purity_a) and report.label_purity_by_class == {}
    assert "label_purity_a" not in report.to_dict()
    html = embed_section(report)
    assert "Label purity" not in html and "chance overlap" in html


def test_input_validation():
    a = np.random.default_rng(5).normal(size=(20, 4))
    bad = a.copy()
    bad[3, 1] = np.nan
    with pytest.raises(ValueError, match="NaN/inf"):
        EmbeddingDiff().fit(bad, a)
    with pytest.raises(ValueError, match="at least 2 rows"):
        EmbeddingDiff().fit(a[:1], a[:1])
    with pytest.raises(ValueError, match="ids has"):
        EmbeddingDiff().fit(a, a, ids=range(5))
    with pytest.raises(ValueError, match="labels has"):
        EmbeddingDiff().fit(a, a, labels=["x"] * 3)
    with pytest.raises(ValueError, match="2-D"):
        EmbeddingDiff().fit(a.ravel(), a.ravel())


def test_cli_embed_diff_metric_and_labels(tmp_path, capsys):
    from ml_xray.cli import main

    rng = np.random.default_rng(6)
    a = rng.normal(size=(60, 5))
    np.save(tmp_path / "a.npy", a)
    np.save(tmp_path / "b.npy", a * 3.0)
    pd.Series(["p", "q"] * 30).to_csv(tmp_path / "labels.csv", index=False)
    rc = main(
        [
            "embed-diff",
            str(tmp_path / "a.npy"),
            str(tmp_path / "b.npy"),
            "--metric",
            "cosine",
            "--labels",
            str(tmp_path / "labels.csv"),
            "--html",
            str(tmp_path / "e.html"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "neighbor_overlap=1.000" in out and "chance" in out and "label purity" in out
    assert "Label purity" in (tmp_path / "e.html").read_text()
