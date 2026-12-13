"""2D projection for embedding diff.

Projects two embedding matrices into a *shared* 2D basis so the before/after
scatter is visually comparable. Uses UMAP when the ``[embeddings]`` extra is
installed, and falls back to PCA (a core dependency) otherwise.

Two independently trained embedding spaces generally have arbitrary
orientations (and possibly different dimensionality), so fitting one basis on
their stacked rows would place the same item in unrelated positions even when
its neighborhood is unchanged. By default ``A`` is therefore first aligned onto
``B`` with orthogonal Procrustes on the shared rows; the basis is then fit on the
stacked, aligned rows and applied to each.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from .._optional import optional_import
from .align import orthogonal_procrustes, pad_to_common_dim

__all__ = ["project_2d", "validate_projection_options", "Projector", "Alignment"]

Projector = Literal["umap", "pca", "auto"]
Alignment = Literal["procrustes", "none"]

_PROJECTORS: tuple[str, ...] = ("umap", "pca", "auto")
_ALIGNMENTS: tuple[str, ...] = ("procrustes", "none")


def validate_projection_options(projector: str, align: str) -> None:
    """Raise ``ValueError`` for an unknown ``projector`` or ``align`` value.

    Parameters
    ----------
    projector : str
        Must be one of ``"umap"``, ``"pca"``, ``"auto"``.
    align : str
        Must be one of ``"procrustes"``, ``"none"``.

    Raises
    ------
    ValueError
        If either value is not recognised.
    """
    if projector not in _PROJECTORS:
        raise ValueError(f"projector must be one of {_PROJECTORS}, got {projector!r}")
    if align not in _ALIGNMENTS:
        raise ValueError(f"align must be one of {_ALIGNMENTS}, got {align!r}")


def project_2d(
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    *,
    projector: Projector = "auto",
    align: Alignment = "procrustes",
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project two embedding matrices into a shared 2D basis.

    Parameters
    ----------
    emb_a, emb_b : numpy.ndarray
        Row-aligned embedding matrices of shape ``(n, d_a)`` and ``(n, d_b)``
        (padded to a common dimension internally).
    projector : {"umap", "pca", "auto"}
        Projection method. ``"auto"`` prefers UMAP (``[embeddings]`` extra) and
        falls back to PCA.
    align : {"procrustes", "none"}
        ``"procrustes"`` (default) rotates/reflects ``A`` onto ``B`` before
        projecting, so a point whose position is unchanged up to an orthogonal
        transform lands in the same place in both panels. ``"none"`` projects the
        raw (padded) matrices.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    (numpy.ndarray, numpy.ndarray)
        ``(n, 2)`` projections of A and B in the same basis.

    Raises
    ------
    ValueError
        If ``projector``/``align`` is unknown, an input is not 2-D, or the
        matrices have different row counts.
    """
    validate_projection_options(projector, align)
    a = np.asarray(emb_a, float)
    b = np.asarray(emb_b, float)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("emb_a and emb_b must be 2-D arrays")
    if a.shape[0] != b.shape[0]:
        raise ValueError("emb_a and emb_b must have the same number of rows")

    if align == "procrustes":
        a, _ = orthogonal_procrustes(a, b)
    a, b = pad_to_common_dim(a, b)
    stacked = np.vstack([a, b])
    n = a.shape[0]

    backend = projector
    if backend == "auto":
        backend = "umap" if optional_import("umap") is not None else "pca"

    if backend == "umap":
        coords = _umap_project(stacked, seed)
    else:
        coords = _pca_project(stacked, seed)
    return coords[:n], coords[n:]


def _pca_project(stacked: np.ndarray, seed: int) -> np.ndarray:
    from sklearn.decomposition import PCA

    n_components = min(2, stacked.shape[0], stacked.shape[1])
    if n_components < 1:
        return np.zeros((stacked.shape[0], 2))
    coords = PCA(n_components=n_components, random_state=seed).fit_transform(stacked)
    if coords.shape[1] < 2:
        coords = np.hstack([coords, np.zeros((coords.shape[0], 2 - coords.shape[1]))])
    return coords


def _umap_project(stacked: np.ndarray, seed: int) -> np.ndarray:  # pragma: no cover - optional
    from .._optional import require_extra

    umap = require_extra("umap", "embeddings")
    # UMAP's default n_neighbors=15 fails on tiny inputs; clamp to the data size.
    n_neighbors = max(2, min(15, stacked.shape[0] - 1))
    reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors, random_state=seed)
    return reducer.fit_transform(stacked)
