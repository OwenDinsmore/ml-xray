"""Adversarial validation: can a classifier tell two datasets apart?

Per-column drift tests (``ml_xray.lint`` ``drift``) look at one feature at a
time. A model trained on train and evaluated on test is hurt by *joint* shift
too: interactions, a combination of small marginal moves, or an ID / timestamp
column that silently encodes which split a row came from. Adversarial
validation asks the multivariate question directly: label reference rows ``0``
and comparison rows ``1``, fit a classifier with cross-fitting, and measure how
well the out-of-fold scores separate the two. An AUC near 0.5 means the
datasets are exchangeable for that model class; an AUC near 1 means they are
not, and the per-column attribution says why.

:class:`AdversarialValidation` reports

- the out-of-fold **domain AUC** with a Hanley-McNeil interval and a one-sided
  p-value (per-fold Mann-Whitney, Bonferroni across folds; H0: the rows'
  features carry no information about which dataset they came from);
- **per-column attribution**: drop in held-out AUC when a source column (all of
  its encoded parts together) is permuted inside each test fold, plus that
  column's own single-feature AUC, so "one column gives it away" and "many
  small shifts add up" are distinguishable;
- **identifier-like columns** (monotone row ids, unique-per-row keys) that
  separate the splits by construction;
- :meth:`AdversarialResult.suggest_drops` — greedy refits dropping the most
  separating column until the AUC falls under a target;
- :meth:`AdversarialResult.importance_weights` — density-ratio weights
  ``p/(1-p) * n_ref/n_cmp`` for the reference rows (covariate-shift
  correction), clipped, normalised to mean 1, with Kish effective sample size;
- :meth:`AdversarialResult.most_comparison_like` — reference rows the model
  thinks look most like the comparison set (a shift-aware validation split).

Example
-------
>>> from ml_xray.adversarial import AdversarialValidation
>>> res = AdversarialValidation(random_state=0).fit(train_df, test_df)  # doctest: +SKIP
>>> print(res.summary())  # doctest: +SKIP
>>> res.top_columns(5)  # doctest: +SKIP
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

__all__ = [
    "AdversarialValidation",
    "AdversarialResult",
    "ColumnShift",
    "encode_frame",
]

_VERDICTS = ("indistinguishable", "mild", "moderate", "severe")


# --------------------------------------------------------------------------- #
# Encoding
# --------------------------------------------------------------------------- #


def encode_frame(
    df: pd.DataFrame, *, max_onehot: int = 20
) -> tuple[np.ndarray, list[str], list[str]]:
    """Encode a mixed frame into a float matrix for the domain classifier.

    Missing values are **kept as NaN** (the default gradient-boosting model
    handles them natively), so a change in missingness between splits stays
    visible instead of being imputed away.

    - numeric / boolean columns: cast to float;
    - datetimes (naive or tz-aware) and timedeltas: seconds as float;
    - categoricals with ``<= max_onehot`` levels: one-hot (plus a missing
      indicator when the column has nulls);
    - higher-cardinality categoricals: frequency encoding (share of rows with
      that value), which is what exposes a key column whose values never repeat
      across splits.

    Parameters
    ----------
    df : pandas.DataFrame
        The combined (reference + comparison) feature frame.
    max_onehot : int
        Largest category count that is one-hot encoded.

    Returns
    -------
    (numpy.ndarray, list of str, list of str)
        The matrix, the encoded column names, and for each encoded column the
        name of the source column it came from.
    """
    blocks: list[np.ndarray] = []
    names: list[str] = []
    sources: list[str] = []
    n = len(df)
    for col in df.columns:
        s = df[col]
        key = str(col)
        if pd.api.types.is_bool_dtype(s) or (
            pd.api.types.is_numeric_dtype(s) and not isinstance(s.dtype, pd.CategoricalDtype)
        ):
            vals = pd.to_numeric(s, errors="coerce").astype(float).to_numpy(copy=True)
            vals[~np.isfinite(vals)] = np.nan
            blocks.append(vals.reshape(-1, 1))
            names.append(key)
            sources.append(key)
        elif pd.api.types.is_datetime64_any_dtype(s):
            ts = pd.to_datetime(s)
            if getattr(ts.dt, "tz", None) is not None:
                ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
            # Unit-agnostic (pandas >= 2 may store s/ms/us, not ns).
            vals = (
                (ts - pd.Timestamp("1970-01-01"))
                .dt.total_seconds()
                .to_numpy(dtype=float, copy=True)
            )
            blocks.append(vals.reshape(-1, 1))
            names.append(key)
            sources.append(key)
        elif pd.api.types.is_timedelta64_dtype(s):
            vals = s.dt.total_seconds().astype(float).to_numpy(copy=True)
            blocks.append(vals.reshape(-1, 1))
            names.append(key)
            sources.append(key)
        else:
            obj = (
                s.astype("object").where(s.notna(), None).map(lambda v: v if v is None else str(v))
            )
            n_levels = obj.nunique(dropna=True)
            if n_levels == 0:
                continue
            if n_levels <= max_onehot:
                levels = sorted(obj.dropna().unique())
                arr = np.column_stack([(obj == lv).to_numpy(dtype=float) for lv in levels])
                blocks.append(arr)
                names.extend(f"{key}={lv}" for lv in levels)
                sources.extend([key] * len(levels))
                if obj.isna().any():
                    blocks.append(obj.isna().to_numpy(dtype=float).reshape(-1, 1))
                    names.append(f"{key}=<missing>")
                    sources.append(key)
            else:
                freq = obj.map(obj.value_counts(dropna=True) / max(n, 1)).astype(float)
                blocks.append(freq.to_numpy().reshape(-1, 1))
                names.append(f"{key}<freq>")
                sources.append(key)
    if not blocks:
        return np.zeros((n, 0)), [], []
    return np.hstack(blocks).astype(float), names, sources


def _id_like(s: pd.Series, is_cmp: np.ndarray) -> str | None:
    """Return a reason string if ``s`` looks like a row identifier.

    A column is id-like when its values are (almost) unique within each side
    separately: integer keys or strings that name rows rather than describe
    them. Such columns separate splits whenever ids are assigned in time or
    batch order, and are almost never valid model features.
    """
    sides = [s[~is_cmp].dropna(), s[is_cmp].dropna()]
    if min(len(x) for x in sides) < 20:
        return None
    numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    if numeric:
        vals = pd.to_numeric(s.dropna(), errors="coerce").to_numpy(dtype=float)
        if not np.all(np.isfinite(vals)) or not np.allclose(vals, np.round(vals)):
            return None
    elif not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
        return None
    keys = [x.astype(str) if not numeric else x for x in sides]
    if any(k.nunique() / len(k) <= 0.99 for k in keys):
        return None
    if not numeric:
        return "unique string key (one value per row)"
    ref = keys[0].to_numpy(dtype=float)
    cmp_ = keys[1].to_numpy(dtype=float)
    if ref.max() < cmp_.min() or cmp_.max() < ref.min():
        return "unique integer key with non-overlapping ranges across splits"
    if all(np.all(np.diff(k.to_numpy(dtype=float)) > 0) for k in keys):
        return "unique, increasing integer key (row id)"
    return "unique integer key (one value per row)"


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #


@dataclass
class ColumnShift:
    """How much one source column contributes to telling the datasets apart.

    Attributes
    ----------
    column : str
        Source column name.
    importance : float
        Mean drop in held-out domain AUC when the column is permuted within
        each test fold (all its encoded parts permuted together).
    importance_std : float
        Standard deviation of that drop across folds x repeats.
    univariate_auc : float
        Out-of-fold domain AUC of the same model class using only this column
        (0.5 = no information; catches location, scale and missingness shifts).
    share : float
        ``importance`` as a share of the summed positive importances.
    id_like : str or None
        Reason the column looks like a row identifier, if it does.
    """

    column: str
    importance: float
    importance_std: float
    univariate_auc: float
    share: float
    id_like: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "importance": self.importance,
            "importance_std": self.importance_std,
            "univariate_auc": self.univariate_auc,
            "share": self.share,
            "id_like": self.id_like,
        }


@dataclass
class AdversarialResult:
    """Output of :meth:`AdversarialValidation.fit`.

    Attributes
    ----------
    auc : float
        Out-of-fold domain AUC (P(score_comparison > score_reference)).
    auc_ci : (float, float)
        Hanley-McNeil normal-approximation interval at level ``1 - alpha``.
        It ignores the extra variance from cross-fitting, so treat it as
        optimistic; ``fold_aucs`` shows the fold-to-fold spread.
    p_value : float
        One-sided test of ``auc > 0.5``: the smallest per-fold Mann-Whitney
        p-value times the number of folds (Bonferroni; valid because each
        fold is scored by a model that never saw its labels).
    fold_aucs : list of float
        Held-out domain AUC within each fold.
    verdict : str
        ``"indistinguishable"``, ``"mild"``, ``"moderate"`` or ``"severe"``.
    n_reference, n_comparison : int
        Row counts.
    scores : numpy.ndarray
        Out-of-fold P(comparison) for every row (reference rows first).
    columns : list of ColumnShift
        Per-column attribution sorted by importance (descending).
    """

    auc: float
    auc_ci: tuple[float, float]
    p_value: float
    verdict: str
    n_reference: int
    n_comparison: int
    scores: np.ndarray
    columns: list[ColumnShift]
    alpha: float
    thresholds: tuple[float, float, float]
    fold_aucs: list[float] = field(default_factory=list)
    _validator: AdversarialValidation | None = field(default=None, repr=False)
    _reference: pd.DataFrame | None = field(default=None, repr=False)
    _comparison: pd.DataFrame | None = field(default=None, repr=False)

    # ---- convenience ------------------------------------------------------ #

    @property
    def ok(self) -> bool:
        """``True`` when the datasets are indistinguishable or only mildly so."""
        return self.verdict in ("indistinguishable", "mild")

    @property
    def reference_scores(self) -> np.ndarray:
        """Out-of-fold P(comparison) for the reference rows (input order)."""
        return self.scores[: self.n_reference]

    @property
    def comparison_scores(self) -> np.ndarray:
        """Out-of-fold P(comparison) for the comparison rows (input order)."""
        return self.scores[self.n_reference :]

    def top_columns(self, k: int = 10) -> list[ColumnShift]:
        """The ``k`` columns with the largest permutation importance."""
        return self.columns[:k]

    def to_frame(self) -> pd.DataFrame:
        """Per-column attribution as a DataFrame (one row per source column)."""
        cols = ["column", "importance", "importance_std", "univariate_auc", "share", "id_like"]
        return pd.DataFrame([c.to_dict() for c in self.columns], columns=cols)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe summary (no per-row scores)."""
        return {
            "auc": self.auc,
            "auc_ci": list(self.auc_ci),
            "p_value": self.p_value,
            "verdict": self.verdict,
            "ok": self.ok,
            "n_reference": self.n_reference,
            "n_comparison": self.n_comparison,
            "fold_aucs": list(self.fold_aucs),
            "alpha": self.alpha,
            "thresholds": {
                "mild": self.thresholds[0],
                "moderate": self.thresholds[1],
                "severe": self.thresholds[2],
            },
            "columns": [c.to_dict() for c in self.columns],
        }

    def to_json(self, **kwargs: Any) -> str:
        """:meth:`to_dict` serialised with :func:`json.dumps`."""
        return json.dumps(self.to_dict(), **kwargs)

    def summary(self, k: int = 5) -> str:
        """Short human-readable report."""
        lo, hi = self.auc_ci
        lines = [
            f"Adversarial validation: {self.verdict.upper()} "
            f"(domain AUC={self.auc:.3f}, {1 - self.alpha:.0%} CI [{lo:.3f}, {hi:.3f}], "
            f"p={self.p_value:.3g}; "
            f"reference n={self.n_reference}, comparison n={self.n_comparison})"
        ]
        if self.verdict == "indistinguishable":
            lines.append("  The classifier cannot tell the datasets apart.")
        top = [c for c in self.columns[:k] if c.importance > 0]
        if top:
            lines.append("  Most separating columns:")
            for c in top:
                tag = f"  [id-like: {c.id_like}]" if c.id_like else ""
                lines.append(
                    f"    {c.column}: AUC drop {c.importance:.3f} ({c.share:.0%} of total), "
                    f"alone AUC {c.univariate_auc:.3f}{tag}"
                )
        flagged = [c for c in self.columns if c.id_like and c not in top]
        for c in flagged:
            lines.append(f"  Note: '{c.column}' looks like an identifier ({c.id_like}).")
        return "\n".join(lines)

    # ---- follow-ups ------------------------------------------------------- #

    def importance_weights(
        self, *, clip: float = 0.01, max_weight: float | None = 20.0
    ) -> tuple[np.ndarray, float]:
        """Covariate-shift weights for the reference rows.

        ``w_i = p_i / (1 - p_i) * n_ref / n_cmp`` estimates the density ratio
        ``p_comparison(x) / p_reference(x)`` from the out-of-fold scores.
        Probabilities are clipped to ``[clip, 1 - clip]``, weights capped at
        ``max_weight`` (``None`` = no cap) and normalised to mean 1.

        Returns
        -------
        (numpy.ndarray, float)
            The weights (reference-row order) and the Kish effective sample
            size ``(sum w)^2 / sum w^2``. A small ESS relative to
            ``n_reference`` means reweighting cannot rescue the shift: the
            comparison set lives where the reference has few rows.
        """
        if not 0 < clip < 0.5:
            raise ValueError("clip must be in (0, 0.5)")
        p = np.clip(self.reference_scores, clip, 1 - clip)
        w = p / (1 - p) * (self.n_reference / self.n_comparison)
        if max_weight is not None:
            if max_weight <= 0:
                raise ValueError("max_weight must be positive")
            w = np.minimum(w, max_weight * w.mean())
        w = w / w.mean()
        ess = float(w.sum() ** 2 / np.sum(w**2))
        return w, ess

    def most_comparison_like(self, k: int | float = 0.2) -> np.ndarray:
        """Positions of the reference rows that look most like the comparison set.

        Parameters
        ----------
        k : int or float
            Number of rows, or a fraction of ``n_reference`` if in ``(0, 1)``.

        Returns
        -------
        numpy.ndarray
            Integer positions into the reference frame, most comparison-like
            first. Useful as a validation split that mimics the test set.
        """
        if isinstance(k, float) and 0 < k < 1:
            k = max(1, int(round(k * self.n_reference)))
        k = int(k)
        if k < 1:
            raise ValueError("k must be a positive count or a fraction in (0, 1)")
        order = np.argsort(-self.reference_scores, kind="mergesort")
        return order[: min(k, self.n_reference)]

    def suggest_drops(
        self, *, target_auc: float | None = None, max_steps: int = 5
    ) -> list[dict[str, Any]]:
        """Greedily drop the most separating column and refit.

        Stops when the AUC is at or below ``target_auc`` (default: the
        ``mild`` threshold), when no column has positive importance, or after
        ``max_steps`` drops. Each step re-runs the full cross-fitted model, so
        cost is ``max_steps`` x a normal :meth:`AdversarialValidation.fit`.

        Returns
        -------
        list of dict
            One entry per step: ``{"dropped": [...], "auc": ..., "verdict": ...}``.
            The first entry (``dropped=[]``) is the current fit.
        """
        if self._validator is None or self._reference is None or self._comparison is None:
            raise RuntimeError("suggest_drops needs a result produced by AdversarialValidation.fit")
        target = self.thresholds[0] if target_auc is None else float(target_auc)
        steps = [{"dropped": [], "auc": self.auc, "verdict": self.verdict}]
        dropped: list[str] = []
        current = self
        for _ in range(max_steps):
            if current.auc <= target:
                break
            cand = [c for c in current.columns if c.importance > 0]
            if not cand:
                break
            dropped.append(cand[0].column)
            keep = [c for c in self._reference.columns if str(c) not in set(dropped)]
            if not keep:
                break
            current = self._validator._fit(
                self._reference[keep], self._comparison[keep], attribution=True
            )
            steps.append({"dropped": list(dropped), "auc": current.auc, "verdict": current.verdict})
        return steps


# --------------------------------------------------------------------------- #
# Validator
# --------------------------------------------------------------------------- #


def _hanley_mcneil_ci(auc: float, n1: int, n0: int, z: float) -> tuple[float, float]:
    q1 = auc / (2 - auc)
    q2 = 2 * auc**2 / (1 + auc)
    var = (auc * (1 - auc) + (n1 - 1) * (q1 - auc**2) + (n0 - 1) * (q2 - auc**2)) / (n1 * n0)
    se = math.sqrt(max(var, 0.0))
    return max(0.0, auc - z * se), min(1.0, auc + z * se)


class AdversarialValidation:
    """Cross-fitted domain classifier between a reference and comparison frame.

    Parameters
    ----------
    model : sklearn classifier, optional
        Any estimator with ``fit`` / ``predict_proba``. Defaults to a small
        :class:`~sklearn.ensemble.HistGradientBoostingClassifier` (handles
        NaN, so missingness shift is visible). Pass a NaN-tolerant model or
        impute your own inputs if you override it.
    n_splits : int
        Stratified folds for out-of-fold scores.
    n_repeats : int
        Permutations per column per fold for attribution.
    thresholds : (float, float, float)
        AUC cut-offs for ``mild`` / ``moderate`` / ``severe``. A verdict above
        ``indistinguishable`` also needs ``p < alpha``.
    alpha : float
        Significance level for the Mann-Whitney test and the CI.
    max_onehot : int
        See :func:`encode_frame`.
    max_rows : int, optional
        Subsample each side to at most this many rows (stratified, seeded) to
        bound runtime. ``None`` uses everything.
    detect_ids : bool
        Flag identifier-like columns in the attribution.
    random_state : int
        Seed for folds, permutations, subsampling and the default model.
    """

    def __init__(
        self,
        *,
        model: Any = None,
        n_splits: int = 5,
        n_repeats: int = 3,
        thresholds: tuple[float, float, float] = (0.55, 0.65, 0.8),
        alpha: float = 0.01,
        max_onehot: int = 20,
        max_rows: int | None = 50_000,
        detect_ids: bool = True,
        random_state: int = 0,
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        if n_repeats < 1:
            raise ValueError("n_repeats must be >= 1")
        t = tuple(float(x) for x in thresholds)
        if len(t) != 3 or not (0.5 <= t[0] <= t[1] <= t[2] <= 1.0):
            raise ValueError("thresholds must be three increasing AUCs in [0.5, 1]")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if max_rows is not None and max_rows < n_splits:
            raise ValueError("max_rows must be >= n_splits")
        self.model = model
        self.n_splits = n_splits
        self.n_repeats = n_repeats
        self.thresholds: tuple[float, float, float] = t  # type: ignore[assignment]
        self.alpha = alpha
        self.max_onehot = max_onehot
        self.max_rows = max_rows
        self.detect_ids = detect_ids
        self.random_state = random_state

    # ------------------------------------------------------------------ #

    def _make_model(self) -> Any:
        if self.model is not None:
            return clone(self.model)
        return HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.1,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=self.random_state,
        )

    def fit(
        self,
        reference: pd.DataFrame,
        comparison: pd.DataFrame,
        *,
        columns: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
    ) -> AdversarialResult:
        """Fit the domain classifier and attribute the separation to columns.

        Parameters
        ----------
        reference, comparison : pandas.DataFrame
            E.g. train and test (or last month and this month). Only columns
            present in both are used.
        columns : sequence of str, optional
            Restrict to these columns.
        exclude : sequence of str, optional
            Columns to leave out (e.g. the target or a known split column).

        Returns
        -------
        AdversarialResult
        """
        if not isinstance(reference, pd.DataFrame) or not isinstance(comparison, pd.DataFrame):
            raise TypeError("reference and comparison must be pandas DataFrames")
        for name, df in (("reference", reference), ("comparison", comparison)):
            if df.columns.duplicated().any():
                dup = df.columns[df.columns.duplicated()].tolist()
                raise ValueError(f"{name} has duplicate column names: {dup}")
        shared = [c for c in reference.columns if c in set(comparison.columns)]
        if columns is not None:
            missing = [c for c in columns if c not in shared]
            if missing:
                raise ValueError(f"columns not present in both frames: {missing}")
            shared = [c for c in shared if c in set(columns)]
        if exclude is not None:
            shared = [c for c in shared if c not in set(exclude)]
        if not shared:
            raise ValueError("no shared feature columns to compare")
        rng = np.random.default_rng(self.random_state)
        ref = self._subsample(reference[shared].reset_index(drop=True), rng)
        cmp_ = self._subsample(comparison[shared].reset_index(drop=True), rng)
        min_n = min(len(ref), len(cmp_))
        if min_n < self.n_splits:
            raise ValueError(
                f"need at least n_splits={self.n_splits} rows on each side (got {min_n})"
            )
        return self._fit(ref, cmp_, attribution=True)

    def _subsample(self, df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        if self.max_rows is None or len(df) <= self.max_rows:
            return df
        idx = np.sort(rng.choice(len(df), size=self.max_rows, replace=False))
        return df.iloc[idx].reset_index(drop=True)

    def _oof(
        self, X: np.ndarray, y: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]
    ) -> tuple[np.ndarray, list[Any]]:
        scores = np.empty(len(y), dtype=float)
        models = []
        for tr, te in folds:
            m = self._make_model()
            m.fit(X[tr], y[tr])
            scores[te] = m.predict_proba(X[te])[:, 1]
            models.append(m)
        return scores, models

    def _fit(
        self, ref: pd.DataFrame, cmp_: pd.DataFrame, *, attribution: bool
    ) -> AdversarialResult:
        n0, n1 = len(ref), len(cmp_)
        combined = pd.concat([ref, cmp_], axis=0, ignore_index=True)
        y = np.r_[np.zeros(n0, dtype=int), np.ones(n1, dtype=int)]
        X, _names, sources = encode_frame(combined, max_onehot=self.max_onehot)
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        folds = list(skf.split(np.zeros(len(y)), y))

        if X.shape[1] == 0:
            scores = np.full(len(y), 0.5)
            models: list[Any] = []
        else:
            scores, models = self._oof(X, y, folds)

        auc = float(roc_auc_score(y, scores))
        # Pooled out-of-fold scores come from K different models, and their
        # Mann-Whitney p-value is anti-conservative under H0 (~4-5% rejections
        # at alpha=0.01 in simulation). Each fold's held-out test is exact
        # (its model never saw those labels); Bonferroni over folds is valid
        # under any dependence between them.
        fold_aucs: list[float] = []
        fold_ps: list[float] = []
        for _tr, te in folds:
            s_te, y_te = scores[te], y[te]
            fold_aucs.append(float(roc_auc_score(y_te, s_te)))
            mw = mannwhitneyu(s_te[y_te == 1], s_te[y_te == 0], alternative="greater")
            fold_ps.append(float(mw.pvalue))
        p_value = float(min(1.0, len(folds) * min(fold_ps)))
        z = float(norm.ppf(1 - self.alpha / 2))
        ci = _hanley_mcneil_ci(auc, n1, n0, z)
        verdict = self._verdict(auc, p_value)

        columns: list[ColumnShift] = []
        if attribution and X.shape[1] > 0:
            columns = self._attribute(combined, X, y, sources, folds, models, scores)

        return AdversarialResult(
            auc=auc,
            auc_ci=ci,
            p_value=p_value,
            verdict=verdict,
            n_reference=n0,
            n_comparison=n1,
            scores=scores,
            columns=columns,
            alpha=self.alpha,
            thresholds=self.thresholds,
            fold_aucs=fold_aucs,
            _validator=self,
            _reference=ref,
            _comparison=cmp_,
        )

    def _verdict(self, auc: float, p_value: float) -> str:
        if p_value >= self.alpha or auc < self.thresholds[0]:
            return "indistinguishable"
        if auc < self.thresholds[1]:
            return "mild"
        if auc < self.thresholds[2]:
            return "moderate"
        return "severe"

    def _attribute(
        self,
        combined: pd.DataFrame,
        X: np.ndarray,
        y: np.ndarray,
        sources: list[str],
        folds: list[tuple[np.ndarray, np.ndarray]],
        models: list[Any],
        scores: np.ndarray,
    ) -> list[ColumnShift]:
        rng = np.random.default_rng(self.random_state + 1)
        src_arr = np.asarray(sources)
        order: list[str] = list(dict.fromkeys(sources))
        drops: dict[str, list[float]] = {c: [] for c in order}
        for (_tr, te), m in zip(folds, models):
            Xte, yte = X[te], y[te]
            if len(np.unique(yte)) < 2:
                continue
            base = roc_auc_score(yte, scores[te])
            for col in order:
                idx = np.flatnonzero(src_arr == col)
                for _ in range(self.n_repeats):
                    Xp = Xte.copy()
                    perm = rng.permutation(len(te))
                    Xp[:, idx] = Xte[perm][:, idx]
                    drops[col].append(base - roc_auc_score(yte, m.predict_proba(Xp)[:, 1]))

        is_cmp = y == 1
        out: list[ColumnShift] = []
        for col in order:
            d = np.asarray(drops[col], dtype=float)
            idx = np.flatnonzero(src_arr == col)
            uni = self._univariate_auc(X[:, idx], y, folds)
            orig = col if col in combined.columns else _lookup(combined, col)
            id_reason = _id_like(combined[orig], is_cmp) if self.detect_ids else None
            out.append(
                ColumnShift(
                    column=col,
                    importance=float(d.mean()) if d.size else 0.0,
                    importance_std=float(d.std(ddof=1)) if d.size > 1 else 0.0,
                    univariate_auc=uni,
                    share=0.0,
                    id_like=id_reason,
                )
            )
        total = sum(max(c.importance, 0.0) for c in out)
        for c in out:
            c.share = max(c.importance, 0.0) / total if total > 0 else 0.0
        out.sort(key=lambda c: (-c.importance, -c.univariate_auc, c.column))
        return out

    def _univariate_auc(
        self, Xc: np.ndarray, y: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]
    ) -> float:
        if np.all(np.isnan(Xc)):
            return 0.5
        scores, _ = self._oof(Xc, y, folds)
        return float(roc_auc_score(y, scores))


def _lookup(df: pd.DataFrame, key: str) -> Any:
    for c in df.columns:
        if str(c) == key:
            return c
    raise KeyError(key)  # pragma: no cover - sources always come from df.columns
