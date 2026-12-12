"""Mislabel-candidate detection.

The core implementation trains an out-of-fold classifier and flags rows that are
*confidently wrong*: the model's predicted class disagrees with the given label
and the predicted probability of the given label is low. When the ``[noise]``
extra (``cleanlab``) is installed, the out-of-fold probabilities are handed to
its stronger confident-learning routine (``find_label_issues``).

Out-of-fold probabilities from gradient boosting are badly over-confident on
classes that genuinely overlap: a clean dataset whose classes are only weakly
separable would otherwise have a large share of its rows flagged as
"confidently wrong". Two things keep that in check:

- the out-of-fold model is regularized (L2, a minimum leaf size scaled to the
  data, and early stopping on larger datasets), and
- the out-of-fold probabilities are **temperature-scaled** (a single scalar
  ``T`` fit by minimizing the out-of-fold log loss) before any row is flagged,
  so "P(given label) < 0.2" means roughly what it says.

Every finding also reports, for each flagged row, the label the model suggests
instead, plus the most common ``given -> suggested`` confusions.

Only classification targets are supported; regression targets are skipped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from ..._optional import optional_import
from .._util import design_matrix, infer_task
from ..base import Check, Finding, LintContext, Severity, register_check

__all__ = ["LabelNoiseCheck", "temperature_scale"]

# Flag a row when P(given label) falls below this and another class wins.
_MARGIN_THRESHOLD = 0.2
_MIN_ROWS = 40
# Temperature is searched over log(T) in [-_LOG_T_BOUND, _LOG_T_BOUND].
_LOG_T_BOUND = 3.0
# Early stopping needs an internal stratified validation split, so only use it
# when every class has comfortably enough rows for one.
_EARLY_STOP_MIN_ROWS = 500
_EARLY_STOP_MIN_CLASS = 20
_MAX_CONFUSIONS = 10


def _softmax_logp(logp: np.ndarray, temperature: float) -> np.ndarray:
    z = logp / temperature
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def temperature_scale(proba: np.ndarray, y_codes: np.ndarray) -> tuple[np.ndarray, float]:
    """Calibrate class probabilities with a single fitted temperature.

    Treats ``log(proba)`` as logits and finds the scalar ``T`` minimizing the
    mean negative log-likelihood of ``y_codes`` under ``softmax(log(proba) / T)``
    (Guo et al., 2017). ``T > 1`` softens over-confident predictions, ``T < 1``
    sharpens under-confident ones; the argmax of every row is unchanged.

    Parameters
    ----------
    proba : numpy.ndarray
        ``(n, k)`` predicted probabilities (rows sum to one).
    y_codes : numpy.ndarray
        ``(n,)`` integer class codes in ``[0, k)``.

    Returns
    -------
    (numpy.ndarray, float)
        The calibrated probabilities and the fitted temperature.
    """
    proba = np.asarray(proba, dtype=float)
    y_codes = np.asarray(y_codes, dtype=int)
    if proba.ndim != 2 or proba.shape[0] == 0 or proba.shape[1] < 2:
        return proba, 1.0
    logp = np.log(np.clip(proba, 1e-12, 1.0))
    rows = np.arange(len(y_codes))

    def nll(log_t: float) -> float:
        p = _softmax_logp(logp, float(np.exp(log_t)))
        return float(-np.log(np.clip(p[rows, y_codes], 1e-12, 1.0)).mean())

    res = minimize_scalar(nll, bounds=(-_LOG_T_BOUND, _LOG_T_BOUND), method="bounded")
    log_t = float(res.x) if res.success and np.isfinite(res.x) else 0.0
    # Never accept a temperature that fits worse than leaving the model alone.
    if nll(log_t) > nll(0.0):
        log_t = 0.0
    temperature = float(np.exp(log_t))
    return _softmax_logp(logp, temperature), temperature


@register_check
class LabelNoiseCheck(Check):
    """Detect likely-mislabeled rows via out-of-fold predictions."""

    name = "label_noise"
    description = "Mislabel candidates via out-of-fold confident-learning / low-margin flagging."

    def run(self, ctx: LintContext) -> list[Finding]:
        y = ctx.target_series
        if y is None:
            return []
        task = ctx.task or infer_task(y)
        if task != "classification":
            return []

        mask = y.notna()
        if int(mask.sum()) < _MIN_ROWS:
            return []

        features = ctx.df.loc[mask, ctx.feature_columns]
        labels = y[mask].astype("object")
        if labels.nunique() < 2 or labels.value_counts().min() < 3:
            return []

        X, names = design_matrix(features)
        if X.shape[1] == 0:
            return []

        classes = np.array(sorted(labels.unique(), key=str))
        y_codes = pd.Categorical(labels, categories=classes).codes
        positions = np.flatnonzero(mask.to_numpy())

        proba = self._oof_proba(X, y_codes, len(classes), ctx.seed)
        if proba is None:
            return []
        proba, temperature = temperature_scale(proba, y_codes)

        issue_local, backend = self._find_issues(proba, y_codes)
        offending = positions[issue_local].tolist()
        if not offending:
            return []

        given_proba = proba[np.arange(len(y_codes)), y_codes]
        suggested = proba.argmax(axis=1)
        # A flagged row whose given label is still the model's top class (possible
        # with the cleanlab backend) gets the best *other* class as suggestion.
        alt = proba.copy()
        alt[np.arange(len(y_codes)), y_codes] = -np.inf
        suggested = np.where(suggested == y_codes, alt.argmax(axis=1), suggested)
        frac = len(offending) / len(y_codes)
        # The margin heuristic has an inherent low false-positive rate near any
        # decision boundary, so only a substantial fraction escalates to ERROR.
        sev = Severity.ERROR if frac >= 0.05 else Severity.WARN
        issue_idx = np.flatnonzero(issue_local)
        worst_local = issue_idx[np.argsort(given_proba[issue_idx], kind="stable")[:10]]
        worst = positions[worst_local]
        pairs = pd.Series(
            list(zip(classes[y_codes[issue_idx]], classes[suggested[issue_idx]]))
        ).value_counts(sort=True)
        confusions = [
            {"given": _py(g), "suggested": _py(s_), "count": int(c)}
            for (g, s_), c in pairs.head(_MAX_CONFUSIONS).items()
        ]
        return [
            Finding(
                check=self.name,
                severity=sev,
                message=(
                    f"{len(offending)} rows ({frac:.1%}) look mislabeled: the model "
                    f"disagrees with the given label for column '{y.name}'."
                ),
                column=y.name,
                detail={
                    "n_candidates": len(offending),
                    "fraction": frac,
                    "backend": backend,
                    "margin_threshold": _MARGIN_THRESHOLD,
                    "temperature": temperature,
                    "example_rows": [int(i) for i in worst],
                    "examples": [
                        {
                            "row": int(positions[i]),
                            "given": _py(classes[y_codes[i]]),
                            "suggested": _py(classes[suggested[i]]),
                            "p_given": float(given_proba[i]),
                            "p_suggested": float(proba[i, suggested[i]]),
                        }
                        for i in worst_local
                    ],
                    "confusions": confusions,
                    "n_features": len(names),
                },
                rows=[int(i) for i in offending],
            )
        ]

    def _find_issues(self, proba: np.ndarray, y_codes: np.ndarray) -> tuple[np.ndarray, str]:
        """Return (boolean issue mask, backend name)."""
        cleanlab = optional_import("cleanlab")
        if cleanlab is not None:  # pragma: no cover - exercised only with [noise] extra
            try:
                from cleanlab.filter import find_label_issues

                mask = find_label_issues(
                    labels=y_codes,
                    pred_probs=proba,
                    return_indices_ranked_by="self_confidence",
                )
                issue = np.zeros(len(y_codes), dtype=bool)
                issue[np.asarray(mask, dtype=int)] = True
                return issue, "cleanlab"
            except Exception:
                pass
        given = proba[np.arange(len(y_codes)), y_codes]
        pred = proba.argmax(axis=1)
        return (pred != y_codes) & (given < _MARGIN_THRESHOLD), "out_of_fold"

    @staticmethod
    def _oof_proba(
        X: np.ndarray, y_codes: np.ndarray, n_classes: int, seed: int
    ) -> np.ndarray | None:
        n_splits = int(min(5, np.bincount(y_codes).min()))
        if n_splits < 2:
            return None
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        n = len(y_codes)
        # Regularize so out-of-fold probabilities are not near-0/1 on rows the
        # model cannot actually separate (the source of false "mislabels").
        params = dict(
            random_state=seed,
            max_iter=100,
            l2_regularization=1.0,
            min_samples_leaf=int(np.clip(n // 40, 5, 40)),
            early_stopping=False,
        )
        if n >= _EARLY_STOP_MIN_ROWS and np.bincount(y_codes).min() >= _EARLY_STOP_MIN_CLASS:
            params.update(early_stopping=True, validation_fraction=0.15, n_iter_no_change=10)
        proba = None
        for attempt in (params, {**params, "early_stopping": False}):
            model = HistGradientBoostingClassifier(**attempt)
            try:
                proba = cross_val_predict(model, X, y_codes, cv=cv, method="predict_proba")
                break
            except Exception:  # pragma: no cover - defensive against degenerate folds
                continue
        if proba is None:  # pragma: no cover
            return None
        proba = np.asarray(proba, dtype=float)
        if proba.shape[1] != n_classes:
            full = np.zeros((proba.shape[0], n_classes), dtype=float)
            full[:, : proba.shape[1]] = proba
            proba = full
        return proba


def _py(value: object) -> object:
    """Convert numpy scalars to plain Python so findings stay JSON-serializable."""
    return value.item() if isinstance(value, np.generic) else value
