"""Tests for the shared 2D projection used by the embedding-diff scatter."""

from __future__ import annotations

import numpy as np
import pytest

from ml_xray.embed import EmbeddingDiff
from ml_xray.embed.project import project_2d, validate_projection_options
from ml_xray.report import report_projector


def _orthonormal(rng: np.random.Generator, d_in: int, d_out: int) -> np.ndarray:
    """Return a ``(d_in, d_out)`` matrix with orthonormal rows (d_in <= d_out)."""
    q, _ = np.linalg.qr(rng.normal(size=(d_out, d_out)))
    return q[:d_in]


@pytest.fixture
def anisotropic():
    rng = np.random.default_rng(0)
    # Distinct per-axis scales so PCA's top components are well defined.
    return rng.normal(size=(80, 6)) * np.array([5.0, 3.0, 1.0, 0.5, 0.2, 0.1])


def _coincide(pa: np.ndarray, pb: np.ndarray) -> bool:
    return np.allclose(pa, pb, atol=1e-6)


def test_rotated_space_lands_on_same_points(anisotropic):
    rng = np.random.default_rng(1)
    b = anisotropic @ _orthonormal(rng, 6, 6)
    pa, pb = project_2d(anisotropic, b, projector="pca")
    assert _coincide(pa, pb)


def test_without_alignment_rotated_space_is_scrambled(anisotropic):
    rng = np.random.default_rng(1)
    b = anisotropic @ _orthonormal(rng, 6, 6)
    pa, pb = project_2d(anisotropic, b, projector="pca", align="none")
    # Same neighborhoods, but the unaligned scatter places points far apart.
    spread = np.linalg.norm(pa - pa.mean(axis=0), axis=1).mean()
    assert np.linalg.norm(pa - pb, axis=1).mean() > 0.5 * spread


def test_different_dimensionality_aligned(anisotropic):
    rng = np.random.default_rng(2)
    b = anisotropic @ _orthonormal(rng, 6, 16)
    pa, pb = project_2d(anisotropic, b, projector="pca")
    assert pa.shape == pb.shape == (80, 2)
    assert _coincide(pa, pb)


def test_moved_points_stand_out_after_alignment(anisotropic):
    rng = np.random.default_rng(3)
    b = anisotropic @ _orthonormal(rng, 6, 6)
    moved = np.arange(5)
    b[moved] += rng.normal(scale=8.0, size=(5, 6))
    pa, pb = project_2d(anisotropic, b, projector="pca")
    disp = np.linalg.norm(pa - pb, axis=1)
    still = np.setdiff1d(np.arange(80), moved)
    assert disp[moved].min() > np.median(disp[still])


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"projector": "tsne"}, "projector"),
        ({"projector": "PCA"}, "projector"),
        ({"align": "procrustes-ish"}, "align"),
    ],
)
def test_unknown_options_rejected(kwargs, match):
    a = np.zeros((4, 3))
    with pytest.raises(ValueError, match=match):
        project_2d(a, a, **kwargs)
    with pytest.raises(ValueError, match=match):
        EmbeddingDiff(**kwargs)


def test_validate_accepts_known_options():
    for projector in ("umap", "pca", "auto"):
        for align in ("procrustes", "none"):
            validate_projection_options(projector, align)


def test_shape_validation():
    with pytest.raises(ValueError, match="same number of rows"):
        project_2d(np.zeros((5, 3)), np.zeros((4, 3)), projector="pca")
    with pytest.raises(ValueError, match="2-D"):
        project_2d(np.zeros(5), np.zeros(5), projector="pca")


@pytest.mark.parametrize("n, d", [(1, 1), (1, 4), (3, 1), (2, 2)])
def test_tiny_inputs_still_two_columns(n, d):
    rng = np.random.default_rng(4)
    pa, pb = project_2d(rng.normal(size=(n, d)), rng.normal(size=(n, d)), projector="pca")
    assert pa.shape == pb.shape == (n, 2)
    assert np.isfinite(pa).all() and np.isfinite(pb).all()


def test_report_carries_projection_settings():
    rng = np.random.default_rng(5)
    a, b = rng.normal(size=(30, 4)), rng.normal(size=(30, 4))
    report = EmbeddingDiff(k=5, projector="pca", align="none").fit(a, b).report()
    assert report.projector == "pca"
    assert report.align == "none"
    assert report_projector(report) == "pca"

    default = EmbeddingDiff(k=5).fit(a, b).report()
    assert default.projector == "auto"
    assert default.align == "procrustes"


def test_projection_figure_uses_report_settings(monkeypatch):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import ml_xray.embed.project as project_mod

    seen = {}

    def fake_project(a, b, *, projector, align, seed):
        seen.update(projector=projector, align=align)
        return np.zeros((a.shape[0], 2)), np.zeros((b.shape[0], 2))

    monkeypatch.setattr(project_mod, "project_2d", fake_project)
    rng = np.random.default_rng(6)
    a, b = rng.normal(size=(20, 3)), rng.normal(size=(20, 3))
    report = EmbeddingDiff(k=4, projector="pca", align="none").fit(a, b).report()
    fig = report.plot_projection()
    assert seen == {"projector": "pca", "align": "none"}
    import matplotlib.pyplot as plt

    plt.close(fig)
