"""Cross-space alignment for embedding diff.

Embedding spaces of different dimensionality/orientation are aligned with
orthogonal Procrustes on shared ids before neighborhood comparison. When
alignment is not meaningful, comparison can fall back to dimension-free
neighborhood-set overlap.
"""

from __future__ import annotations

import numpy as np

__all__ = ["orthogonal_procrustes", "pad_to_common_dim", "procrustes_disparity"]


def pad_to_common_dim(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zero-pad the narrower of two matrices so both share a column count.

    Parameters
    ----------
    a, b : numpy.ndarray
        Matrices of shape ``(n, d_a)`` and ``(n, d_b)``.

    Returns
    -------
    (numpy.ndarray, numpy.ndarray)
        ``a`` and ``b`` padded to ``max(d_a, d_b)`` columns.
    """
    d = max(a.shape[1], b.shape[1])
    if a.shape[1] < d:
        a = np.hstack([a, np.zeros((a.shape[0], d - a.shape[1]), dtype=a.dtype)])
    if b.shape[1] < d:
        b = np.hstack([b, np.zeros((b.shape[0], d - b.shape[1]), dtype=b.dtype)])
    return a, b


def _validate(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(source, dtype=float)
    b = np.asarray(target, dtype=float)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(
            f"source and target must be 2-D (n, d) matrices; got shapes {a.shape} and {b.shape}"
        )
    if a.shape[0] != b.shape[0]:
        raise ValueError(
            f"source and target must be row-aligned; got {a.shape[0]} and {b.shape[0]} rows"
        )
    if a.shape[0] == 0:
        raise ValueError("source and target must contain at least one row")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("source and target must not contain NaN or infinite values")
    return a, b


def orthogonal_procrustes(
    source: np.ndarray,
    target: np.ndarray,
    *,
    allow_reflection: bool = True,
    center: bool = False,
    scale: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Align ``source`` onto ``target`` with an optimal orthogonal transform.

    Solves ``min_R ||source @ R - target||_F`` over orthogonal ``R`` (the
    orthogonal Procrustes problem) via the SVD of ``source.T @ target``. When the
    spaces differ in dimensionality they are zero-padded to a common width first.

    By default the fit is rotation/reflection only, so two embeddings that differ
    by a translation (e.g. one was mean-centred, the other was not) or by an
    overall scale (e.g. one was L2-normalised) are aligned poorly. ``center=True``
    and ``scale=True`` turn this into a similarity Procrustes fit
    ``source -> s * (source - mu_s) @ R + mu_t``.

    Parameters
    ----------
    source, target : numpy.ndarray
        Row-aligned matrices of shape ``(n, d_a)`` and ``(n, d_b)``.
    allow_reflection : bool
        If ``False``, the transform is constrained to a proper rotation
        (``det(R) = +1``); otherwise reflections are permitted.
    center : bool
        Remove each matrix's column means before fitting ``R`` and translate the
        result onto the target's mean.
    scale : bool
        Also fit the least-squares isotropic scale ``s`` (after centring, if
        enabled). ``s`` is never negative; a zero-norm source gives ``s = 0``.

    Returns
    -------
    (numpy.ndarray, numpy.ndarray)
        The aligned source (padded to the common width) and the orthogonal
        transform ``R``. Translation and scale, when fitted, are already applied
        to the aligned source but are not folded into ``R``.

    Raises
    ------
    ValueError
        If the inputs are not 2-D, are not row-aligned, are empty, or contain
        non-finite values.
    """
    a, b = _validate(source, target)
    a, b = pad_to_common_dim(a, b)
    mu_a = a.mean(axis=0) if center else np.zeros(a.shape[1])
    mu_b = b.mean(axis=0) if center else np.zeros(b.shape[1])
    a0, b0 = a - mu_a, b - mu_b
    m = a0.T @ b0
    u, s, vt = np.linalg.svd(m)
    r = u @ vt
    if not allow_reflection and np.linalg.det(r) < 0:
        u = u.copy()
        u[:, -1] *= -1
        s = s.copy()
        s[-1] *= -1
        r = u @ vt
    factor = 1.0
    if scale:
        denom = float(np.sum(a0 * a0))
        factor = max(float(np.sum(s)) / denom, 0.0) if denom > 0 else 0.0
    aligned = factor * (a0 @ r) + mu_b
    return aligned, r


def procrustes_disparity(
    source: np.ndarray,
    target: np.ndarray,
    *,
    allow_reflection: bool = True,
    center: bool = True,
    scale: bool = True,
) -> float:
    """Normalised residual of a Procrustes fit of ``source`` onto ``target``.

    Computes ``||aligned - target||_F**2 / ||target - mean(target)||_F**2``
    using :func:`orthogonal_procrustes` with the same options. With the
    defaults (centring and scaling on) the value lies in ``[0, 1]``: ``0`` means
    the spaces are identical up to a similarity transform, ``1`` means the best
    fit explains none of the target's variance. Useful as a single
    "how different are these spaces globally" number next to the
    neighborhood-level diff.

    Returns
    -------
    float
        The disparity; ``0.0`` when the target has zero spread and the fit is
        exact, ``inf`` when it has zero spread and the fit is not exact.
    """
    aligned, _r = orthogonal_procrustes(
        source, target, allow_reflection=allow_reflection, center=center, scale=scale
    )
    _a, b = pad_to_common_dim(*_validate(source, target))
    resid = float(np.sum((aligned - b) ** 2))
    spread = float(np.sum((b - b.mean(axis=0)) ** 2))
    if spread == 0:
        return 0.0 if np.isclose(resid, 0.0) else float("inf")
    return resid / spread
