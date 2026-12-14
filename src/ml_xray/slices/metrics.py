"""Per-slice metrics and significance testing.

Provides:

- :func:`resolve_metric` -- turn a metric name (or ``"auto"``) into a scoring
  callable that knows whether higher is better and how to score each row;
- :func:`row_losses` -- the per-row loss behind a metric (0/1 error, squared or
  absolute error, per-row log loss or Brier score), so the significance test
  and error-guided binning look at the same quantity the metric averages;
- :func:`slice_pvalue` -- test whether a slice's per-row loss differs from the
  rest of the data (two-proportion z-test for classification, Welch's t-test for
  regression);
- :func:`benjamini_hochberg` -- FDR correction across the many slices tested,
  which is what keeps slice discovery from surfacing noise.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, ttest_ind
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)

__all__ = [
    "Metric",
    "resolve_metric",
    "row_losses",
    "slice_pvalue",
    "benjamini_hochberg",
]

_EPS = 1e-15


@dataclass
class Metric:
    """A named scoring function with an optimization direction.

    Attributes
    ----------
    name : str
        Metric name (``"accuracy"``, ``"f1"``, ``"mse"``, ``"mae"``, ``"custom"``).
    fn : callable
        ``(y_true, y_pred, y_proba) -> float``.
    greater_is_better : bool
        Whether a larger score means a better model on that slice.
    row_loss : callable, optional
        ``(y_true, y_pred, y_proba, classes) -> ndarray`` per-row loss (larger
        is worse). Drives slice significance and error-guided binning. When
        ``None`` the 0/1 error (classification) or absolute error (regression)
        is used.
    needs_proba : bool
        The metric is computed from predicted probabilities (``y_proba``) and
        is the mean of ``row_loss``; slice scores are then averaged from
        per-row losses computed once on the full data, so the class columns of
        a 2-D ``y_proba`` stay aligned even in slices that miss a class.
    """

    name: str
    fn: Callable[..., float]
    greater_is_better: bool
    row_loss: Callable[..., np.ndarray] | None = None
    needs_proba: bool = False

    def __call__(self, y_true, y_pred, y_proba=None) -> float:
        return float(self.fn(y_true, y_pred, y_proba))


def _f1(y_true, y_pred, _y_proba=None) -> float:
    average = "binary" if len(np.unique(y_true)) <= 2 else "macro"
    try:
        return float(f1_score(y_true, y_pred, average=average, zero_division=0))
    except ValueError:
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def _zero_one(y_true, y_pred, _y_proba=None, _classes=None) -> np.ndarray:
    return (np.asarray(y_true) != np.asarray(y_pred)).astype(float)


def _squared(y_true, y_pred, _y_proba=None, _classes=None) -> np.ndarray:
    return (np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)) ** 2


def _absolute(y_true, y_pred, _y_proba=None, _classes=None) -> np.ndarray:
    return np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))


def _proba_matrix(y_true, y_proba, classes) -> tuple[np.ndarray, np.ndarray]:
    """Validate ``y_proba`` and return ``(P, onehot)`` with matching columns.

    A 1-D ``y_proba`` is the probability of the positive class of a binary
    problem -- the larger of the (sorted) ``classes``. A 2-D ``y_proba`` has one
    column per class in ``classes`` order (``numpy.unique(y_true)`` by default,
    which is scikit-learn's ``predict_proba`` column order).
    """
    if y_proba is None:
        raise ValueError("this metric needs predicted probabilities: pass y_proba")
    y_true = np.asarray(y_true)
    proba = np.asarray(y_proba, dtype=float)
    n = len(y_true)
    if proba.shape[0] != n:
        raise ValueError(f"y_proba has {proba.shape[0]} rows but y_true has {n}")
    if not np.all(np.isfinite(proba)):
        raise ValueError("y_proba contains NaN or infinite values")
    if np.any(proba < 0) or np.any(proba > 1):
        raise ValueError("y_proba must lie in [0, 1]")
    classes = np.unique(y_true) if classes is None else np.asarray(classes)
    unknown = ~np.isin(y_true, classes)
    if unknown.any():
        bad = sorted({str(v) for v in y_true[unknown]})[:5]
        raise ValueError(f"y_true contains labels not in classes: {', '.join(bad)}")

    if proba.ndim == 1 or (proba.ndim == 2 and proba.shape[1] == 1):
        if len(classes) > 2:
            raise ValueError(
                f"1-D y_proba needs a binary target, got {len(classes)} classes; "
                "pass an (n, n_classes) probability matrix instead"
            )
        p1 = proba.reshape(-1)
        positive = classes[-1] if len(classes) else None
        y1 = (y_true == positive).astype(float)
        return np.column_stack([1.0 - p1, p1]), np.column_stack([1.0 - y1, y1])

    if proba.ndim != 2:
        raise ValueError("y_proba must be 1-D or 2-D")
    if proba.shape[1] != len(classes):
        raise ValueError(
            f"y_proba has {proba.shape[1]} columns but there are {len(classes)} classes "
            f"({', '.join(map(str, classes[:5]))}); pass classes= in column order"
        )
    onehot = (y_true[:, None] == classes[None, :]).astype(float)
    return proba, onehot


def _log_loss_rows(y_true, _y_pred, y_proba, classes=None) -> np.ndarray:
    proba, onehot = _proba_matrix(y_true, y_proba, classes)
    # Renormalise rows (as scikit-learn does) so the score is a true log loss.
    sums = proba.sum(axis=1, keepdims=True)
    proba = np.divide(proba, sums, out=np.full_like(proba, 1.0 / proba.shape[1]), where=sums > 0)
    p_true = np.clip((proba * onehot).sum(axis=1), _EPS, 1.0)
    return -np.log(p_true)


def _brier_rows(y_true, _y_pred, y_proba, classes=None) -> np.ndarray:
    proba, onehot = _proba_matrix(y_true, y_proba, classes)
    sq = ((proba - onehot) ** 2).sum(axis=1)
    # Binary: (p - y)^2, the usual definition; the two-column sum is twice that.
    # Multiclass: the original (unhalved) Brier score. Both match scikit-learn.
    return sq / 2.0 if proba.shape[1] == 2 else sq


def _mean_of(row_loss):
    def fn(y_true, y_pred, y_proba=None) -> float:
        return float(np.mean(row_loss(y_true, y_pred, y_proba)))

    return fn


_BUILTINS: dict[str, Metric] = {
    "accuracy": Metric("accuracy", lambda yt, yp, pp=None: accuracy_score(yt, yp), True, _zero_one),
    "f1": Metric("f1", _f1, True, _zero_one),
    "mse": Metric("mse", lambda yt, yp, pp=None: mean_squared_error(yt, yp), False, _squared),
    "mae": Metric("mae", lambda yt, yp, pp=None: mean_absolute_error(yt, yp), False, _absolute),
    "log_loss": Metric("log_loss", _mean_of(_log_loss_rows), False, _log_loss_rows, True),
    "brier": Metric("brier", _mean_of(_brier_rows), False, _brier_rows, True),
}


def row_losses(
    metric: Metric,
    y_true,
    y_pred,
    y_proba=None,
    *,
    task: str = "classification",
    classes=None,
) -> np.ndarray:
    """Per-row loss (larger is worse) consistent with ``metric``.

    Parameters
    ----------
    metric : Metric
        Resolved metric (see :func:`resolve_metric`).
    y_true, y_pred : array-like
        Labels and predictions.
    y_proba : array-like, optional
        Predicted probabilities, required when ``metric.needs_proba``.
    task : {"classification", "regression"}
        Fallback when the metric has no ``row_loss`` (custom callables): 0/1
        error for classification, absolute error for regression.
    classes : array-like, optional
        Class labels in ``y_proba`` column order.

    Returns
    -------
    numpy.ndarray
        Float array of length ``len(y_true)``.
    """
    if metric.row_loss is not None:
        return np.asarray(metric.row_loss(y_true, y_pred, y_proba, classes), dtype=float)
    if task == "classification":
        return _zero_one(y_true, y_pred)
    return _absolute(y_true, y_pred)


def resolve_metric(metric: str | Callable, task: str | None) -> Metric:
    """Resolve a metric name (or ``"auto"``/callable) to a :class:`Metric`.

    Parameters
    ----------
    metric : str or callable
        ``"accuracy"`` / ``"f1"`` / ``"mse"`` / ``"mae"`` / ``"log_loss"`` /
        ``"brier"`` / ``"auto"``, or a
        callable ``(y_true, y_pred, y_proba) -> float`` (assumed higher-is-better).
    task : {"classification", "regression"}, optional
        Used to resolve ``"auto"`` (accuracy for classification, MSE otherwise).

    Returns
    -------
    Metric
        The resolved metric.

    Raises
    ------
    ValueError
        If ``metric`` is an unknown name.
    """
    if isinstance(metric, Metric):
        return metric
    if callable(metric):
        return Metric("custom", lambda yt, yp, pp=None: float(metric(yt, yp, pp)), True)
    name = metric.lower()
    if name == "auto":
        name = "accuracy" if (task or "classification") == "classification" else "mse"
    if name not in _BUILTINS:
        valid = ", ".join(sorted(_BUILTINS))
        raise ValueError(f"unknown metric {metric!r}; expected one of: {valid}, auto")
    return _BUILTINS[name]


def _two_proportion_pvalue(x1: int, n1: int, x2: int, n2: int) -> float:
    """Two-sided two-proportion z-test p-value for error rates."""
    if n1 == 0 or n2 == 0:
        return 1.0
    p1, p2 = x1 / n1, x2 / n2
    pooled = (x1 + x2) / (n1 + n2)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = (p1 - p2) / se
    return float(2 * norm.sf(abs(z)))


def slice_pvalue(in_slice: np.ndarray, loss: np.ndarray, task: str | None = None) -> float:
    """Significance of a slice's per-row loss vs the rest of the data.

    Parameters
    ----------
    in_slice : numpy.ndarray
        Boolean mask selecting the slice's rows.
    loss : numpy.ndarray
        Per-row loss where larger is worse: a 0/1 error indicator, or a
        continuous loss (absolute/squared error, per-row log loss, Brier).
    task : {"classification", "regression"}, optional
        Kept for backward compatibility. The test is chosen from the loss
        itself: a two-proportion z-test when every loss is 0 or 1, Welch's
        t-test otherwise -- so probabilistic metrics on a classification task
        are tested as the continuous losses they are.

    Returns
    -------
    float
        Two-sided p-value. ``1.0`` when the test is degenerate (empty rest,
        zero variance, etc.).
    """
    rest = ~in_slice
    n1, n2 = int(in_slice.sum()), int(rest.sum())
    if n1 == 0 or n2 == 0:
        return 1.0
    loss = np.asarray(loss, dtype=float)
    if np.isin(loss, (0.0, 1.0)).all():
        x1 = int(loss[in_slice].sum())
        x2 = int(loss[rest].sum())
        return _two_proportion_pvalue(x1, n1, x2, n2)
    a, b = loss[in_slice], loss[rest]
    if np.std(a) == 0 and np.std(b) == 0:
        return 1.0
    result = ttest_ind(a, b, equal_var=False)
    p = float(result.pvalue)
    return p if np.isfinite(p) else 1.0


def benjamini_hochberg(p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg FDR correction over many p-values.

    Parameters
    ----------
    p_values : numpy.ndarray
        Raw per-hypothesis p-values.
    alpha : float
        Target false-discovery rate.

    Returns
    -------
    numpy.ndarray
        Boolean mask of hypotheses that remain significant after correction.
    """
    p = np.asarray(p_values, dtype=float)
    n = p.size
    if n == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    ranked = p[order]
    thresholds = alpha * (np.arange(1, n + 1) / n)
    passed = ranked <= thresholds
    mask = np.zeros(n, dtype=bool)
    if passed.any():
        cutoff = np.max(np.flatnonzero(passed))
        mask[order[: cutoff + 1]] = True
    return mask
