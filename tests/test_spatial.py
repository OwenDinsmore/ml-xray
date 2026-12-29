"""Tests for ml_xray.spatial."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import sparse

from ml_xray.spatial import SpatialEval, knn_weights, local_morans_i, morans_i


def _grid(n_side=25, seed=0):
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.arange(n_side), np.arange(n_side))
    c = np.column_stack([xs.ravel(), ys.ravel()]).astype(float)
    return c + rng.uniform(-0.2, 0.2, c.shape), rng


def _smooth_field(c, scale=4.0, seed=1):
    """Spatially smooth Gaussian field from random bumps."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(c.min(), c.max(), size=(40, 2))
    amp = rng.normal(size=40)
    d2 = ((c[:, None, :] - centers[None]) ** 2).sum(-1)
    return (amp * np.exp(-d2 / (2 * scale**2))).sum(1)


def test_morans_i_matches_brute_force():
    rng = np.random.default_rng(3)
    c = rng.uniform(size=(30, 2))
    x = rng.normal(size=30)
    w = knn_weights(c, k=4)
    dense = w.toarray()
    z = x - x.mean()
    brute = (
        30
        / dense.sum()
        * sum(dense[i, j] * z[i] * z[j] for i in range(30) for j in range(30))
        / (z @ z)
    )
    assert morans_i(x, w) == pytest.approx(brute)
    # Row-standardised, no self-neighbours.
    assert np.allclose(dense.sum(1), 1.0)
    assert np.all(np.diag(dense) == 0)
    li = local_morans_i(x, w)
    assert li.mean() == pytest.approx(morans_i(x, w))


def test_knn_weights_validation():
    with pytest.raises(ValueError):
        knn_weights(np.zeros((5, 3)))
    with pytest.raises(ValueError):
        knn_weights(np.random.rand(5, 2), k=5)
    with pytest.raises(ValueError):
        knn_weights([[100.0, 0.0], [0.0, 0.0]], k=1, metric="haversine")


def test_iid_residuals_are_clean():
    c, rng = _grid()
    r = rng.normal(size=len(c))
    rep = SpatialEval(n_permutations=199, n_bootstrap=200).fit(c, residuals=r)
    assert "spatial_autocorrelation" not in rep.codes()
    assert abs(rep.moran["I"] - rep.moran["expected"]) < 0.08
    assert rep.ok
    assert len(rep.hotspots) <= 3


def test_smooth_residual_field_detected():
    c, rng = _grid()
    field = _smooth_field(c)
    y = rng.normal(size=len(c))
    pred = y - (field / field.std() + 0.3 * rng.normal(size=len(c)))
    rep = SpatialEval(n_permutations=199, n_bootstrap=200).fit(c, y=y, pred=pred)
    assert rep.moran["I"] > 0.4
    assert rep.moran["p_perm"] < 0.01
    assert rep.moran["p_normal"] < 0.001
    assert "spatial_autocorrelation" in rep.codes()
    assert "residual_hotspot" in rep.codes()
    assert set(rep.hotspots["cluster"]) <= {"high-high", "low-low"}
    # Correlogram positive at short range and the range is finite.
    assert rep.correlogram["significant"].iloc[0]
    assert np.isfinite(rep.range) and rep.range > 0
    # Block CI wider than row CI under autocorrelation.
    assert rep.uncertainty["width_ratio"] > 1.2
    assert rep.uncertainty["n_eff"] < rep.n / 2


def test_regional_bias_block():
    c, rng = _grid(30)
    r = rng.normal(size=len(c))
    corner = (c[:, 0] < 7) & (c[:, 1] < 7)
    r[corner] += 1.5
    rep = SpatialEval(n_permutations=199, n_bootstrap=100).fit(c, residuals=r, block_size=7.5)
    assert "regional_bias" in rep.codes()
    top = rep.blocks.iloc[0]
    assert top["flag"] and top["mean_residual"] > 1.0
    assert top["x_center"] < 7 and top["y_center"] < 7
    hh = rep.hotspots[rep.hotspots["cluster"] == "high-high"]
    assert corner[hh["row"].to_numpy()].mean() > 0.8


def test_moran_permutation_null_rate():
    """Global permutation test holds its level on iid residuals."""
    c, _ = _grid(15)
    ev = SpatialEval(n_permutations=99, n_bootstrap=20, n_bands=2, max_correlogram_rows=50)
    rejections = 0
    trials = 60
    for s in range(trials):
        r = np.random.default_rng(100 + s).normal(size=len(c))
        rep = ev.fit(c, residuals=r)
        rejections += rep.moran["p_perm"] < 0.05
    assert rejections / trials < 0.15


def test_local_null_rate_controlled():
    c, rng = _grid(20)
    hits = 0
    for s in range(5):
        r = np.random.default_rng(s).normal(size=len(c))
        rep = SpatialEval(n_permutations=199, n_bootstrap=20).fit(c, residuals=r)
        hits += len(rep.hotspots)
    assert hits <= 10


def test_haversine_coords():
    rng = np.random.default_rng(5)
    lat = rng.uniform(40, 42, 400)
    lon = rng.uniform(-75, -72, 400)
    field = np.sin(lat * 3) + np.cos(lon * 2)
    r = field + 0.2 * rng.normal(size=400)
    rep = SpatialEval(n_permutations=99, n_bootstrap=100).fit(
        np.column_stack([lat, lon]), residuals=r, metric="haversine"
    )
    assert rep.metric == "haversine"
    assert rep.moran["I"] > 0.5
    # Correlogram distances are km (study area ~250 km across).
    assert 50 < rep.correlogram["d_hi"].max() < 300


def test_candidate_comparison():
    c, rng = _grid()
    y = rng.normal(size=len(c))
    good = y + 0.3 * rng.normal(size=len(c))
    bad = y + _smooth_field(c) + 0.3 * rng.normal(size=len(c))
    ev = SpatialEval(n_permutations=199, n_bootstrap=200)
    rep = ev.fit(c, y=y, pred=good, candidate=bad, block_size=5)
    assert rep.comparison["diff"] > 0
    assert rep.comparison["lo"] > 0
    assert "candidate_worse" in rep.codes()
    assert not rep.ok
    rep2 = ev.fit(c, y=y, pred=bad, candidate=good, block_size=5)
    assert "candidate_better" in rep2.codes()
    assert rep2.ok
    # Same predictions: no difference.
    rep3 = ev.fit(c, y=y, pred=good, candidate=good, block_size=5)
    assert rep3.comparison["diff"] == 0
    assert "candidate_worse" not in rep3.codes()


def test_input_validation():
    c, rng = _grid(5)
    r = rng.normal(size=len(c))
    ev = SpatialEval()
    with pytest.raises(ValueError):
        ev.fit(c, residuals=r[:-1])
    with pytest.raises(ValueError):
        ev.fit(c)
    with pytest.raises(ValueError):
        ev.fit(c, y=r, pred=r, residuals=r)
    with pytest.raises(ValueError):
        ev.fit(c, residuals=r, candidate=r)
    with pytest.raises(ValueError):
        ev.fit(c, residuals=np.where(np.arange(len(r)) == 0, np.nan, r))
    with pytest.raises(ValueError):
        ev.fit(c, residuals=r, metric="manhattan")
    with pytest.raises(ValueError):
        SpatialEval(alpha=0)


def test_constant_residuals_and_duplicates():
    c, _ = _grid(6)
    c = np.vstack([c, c[:5]])  # duplicate coordinates
    rep = SpatialEval(n_permutations=49, n_bootstrap=20).fit(c, residuals=np.ones(len(c)))
    assert np.isnan(rep.moran["I"])
    assert len(rep.hotspots) == 0
    w = knn_weights(c, k=3)
    assert isinstance(w, sparse.csr_matrix)
    assert np.all(w.diagonal() == 0)


def test_serialisation_and_summary():
    c, rng = _grid(12)
    r = _smooth_field(c) + 0.1 * rng.normal(size=len(c))
    rep = SpatialEval(n_permutations=99, n_bootstrap=50).fit(c, residuals=r)
    d = json.loads(rep.to_json())
    assert d["n"] == len(c)
    assert {f["code"] for f in d["findings"]} == set(rep.codes())
    s = rep.summary()
    assert "Moran's I" in s
    md = rep.to_markdown()
    assert md.startswith("## Spatial residual diagnostics")


def test_plot_smoke():
    plt = pytest.importorskip("matplotlib.pyplot")
    import matplotlib

    matplotlib.use("Agg")
    c, rng = _grid(10)
    rep = SpatialEval(n_permutations=49, n_bootstrap=20).fit(
        c, residuals=_smooth_field(c) + 0.1 * rng.normal(size=len(c))
    )
    rep.plot("map")
    rep.plot("correlogram")
    with pytest.raises(ValueError):
        rep.plot("nope")
    plt.close("all")
