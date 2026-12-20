"""Permutation importance you can trust: repeats, significance, correlated groups.

Plain permutation importance has three well-known failure modes:

1. **Noise read as signal.** One shuffle per feature gives a single number; a
   feature whose "importance" is 0.002 may just be permutation noise. Here
   every feature is permuted ``n_repeats`` times and its mean drop is tested
   against zero (one-sided t-test across repeats), with Benjamini–Hochberg
   q-values across all features.
2. **Correlated features hide each other.** If two columns carry the same
   information, shuffling either one alone barely hurts the model, so both
   look unimportant. :func:`correlated_groups` clusters columns by absolute
   Spearman correlation and :class:`PermutationImportance` can permute each
   group *jointly* (one row permutation applied to all of the group's
   columns, which keeps the within-group joint distribution intact).
3. **Harmful features go unnoticed.** A feature whose permutation *improves*
   the score significantly is reported as ``harmful`` rather than silently
   ranked last.

The scorer is always "higher is better": loss metrics (``log_loss``, ``mse``,
``mae``) are negated internally, so ``importance`` is always
``baseline_score - permuted_score`` and positive means "the model needs it".

Note that the t-test is across permutation repeats on a fixed evaluation set:
it answers "is this drop distinguishable from shuffling noise on this data",
not "would it replicate on a new sample". A feature the model gives a small
non-zero weight will show a tiny but perfectly consistent drop (and so be
"significant"); use ``min_importance`` to require a material effect, and
evaluate on held-out data.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "PermutationImportance",
    "ImportanceReport",
    "correlated_groups",
]

_LOSSES = {"log_loss", "mse", "mae"}
_PROBA_METRICS = {"roc_auc", "log_loss", "brier"}
_METRICS = {"accuracy", "roc_auc", "log_loss", "brier", "r2", "mse", "mae"}


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg q-values (NaN-aware)."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def correlated_groups(
    X: pd.DataFrame, threshold: float = 0.7, columns: Sequence[str] | None = None
) -> list[list[str]]:
    """Group columns whose absolute Spearman correlation reaches ``threshold``.

    Average-linkage hierarchical clustering on ``1 - |rho|``; numeric columns
    only (non-numeric columns become singleton groups). Pairwise-complete
    correlations; a pair with no overlap counts as uncorrelated. Groups are
    returned in the original column order.
    """
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    cols = list(columns) if columns is not None else list(X.columns)
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(X[c])]
    numeric = [c for c in numeric if X[c].nunique(dropna=True) > 1]
    label: dict[str, int] = {}
    if len(numeric) >= 2:
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform

        rho = X[numeric].corr(method="spearman").abs().fillna(0.0).to_numpy(copy=True)
        np.fill_diagonal(rho, 1.0)
        dist = np.clip(1.0 - rho, 0.0, 1.0)
        dist = (dist + dist.T) / 2
        Z = linkage(squareform(dist, checks=False), method="average")
        lab = fcluster(Z, t=1.0 - threshold + 1e-12, criterion="distance")
        label = {c: int(v) for c, v in zip(numeric, lab)}
    groups: dict[Any, list[str]] = {}
    for c in cols:
        key = ("n", label[c]) if c in label else ("s", c)
        groups.setdefault(key, []).append(c)
    return list(groups.values())


def _make_scorer(metric: str | Callable) -> tuple[Callable, bool, str]:
    """Return (score_fn(y, pred) -> higher-better float, needs_proba, name)."""
    if callable(metric):
        return metric, False, getattr(metric, "__name__", "custom")
    if metric not in _METRICS:
        raise ValueError(f"unknown metric {metric!r}; choose from {sorted(_METRICS)}")
    from sklearn import metrics as skm

    def fn(y, pred):
        if metric == "accuracy":
            return skm.accuracy_score(y, pred)
        if metric == "roc_auc":
            if pred.ndim == 2 and pred.shape[1] == 2:
                pred = pred[:, 1]
            if pred.ndim == 2:
                return skm.roc_auc_score(y, pred, multi_class="ovr")
            return skm.roc_auc_score(y, pred)
        if metric == "log_loss":
            return -skm.log_loss(y, pred, labels=_labels_for(pred, y))
        if metric == "brier":
            if pred.ndim == 2:
                pred = pred[:, -1]
            return -skm.brier_score_loss(y, pred)
        if metric == "r2":
            return skm.r2_score(y, pred)
        if metric == "mse":
            return -skm.mean_squared_error(y, pred)
        return -skm.mean_absolute_error(y, pred)

    return fn, metric in _PROBA_METRICS, metric


def _labels_for(pred: np.ndarray, y: np.ndarray):
    if pred.ndim == 2 and pred.shape[1] > len(np.unique(y)):
        return list(range(pred.shape[1]))
    return None


@dataclass
class ImportanceReport:
    """Result of :meth:`PermutationImportance.fit`."""

    metric: str
    baseline_score: float
    n_repeats: int
    n_rows: int
    alpha: float
    groups: list[list[str]]
    table: pd.DataFrame
    raw: dict[str, np.ndarray] = field(repr=False, default_factory=dict)

    @property
    def important(self) -> list[str]:
        return list(self.table.loc[self.table["verdict"] == "important", "feature"])

    @property
    def harmful(self) -> list[str]:
        return list(self.table.loc[self.table["verdict"] == "harmful", "feature"])

    @property
    def negligible(self) -> list[str]:
        return list(self.table.loc[self.table["verdict"] == "negligible", "feature"])

    def to_frame(self) -> pd.DataFrame:
        return self.table.copy()

    def to_dict(self) -> dict[str, Any]:
        rows = json.loads(self.table.to_json(orient="records"))
        return {
            "metric": self.metric,
            "baseline_score": float(self.baseline_score),
            "n_repeats": self.n_repeats,
            "n_rows": self.n_rows,
            "alpha": self.alpha,
            "groups": [list(g) for g in self.groups if len(g) > 1],
            "features": rows,
        }

    def to_json(self, **kw: Any) -> str:
        return json.dumps(self.to_dict(), **kw)

    def summary(self, top: int = 10) -> str:
        lines = [
            f"Permutation importance ({self.metric}, baseline {self.baseline_score:.4f}, "
            f"{self.n_repeats} repeats, n={self.n_rows})"
        ]
        for r in self.table.head(top).itertuples(index=False):
            lines.append(
                f"  {r.feature:<30} {r.importance:+.4f} "
                f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}] q={r.q_value:.3g} {r.verdict}"
            )
        if self.harmful:
            lines.append(f"Harmful (permuting improves the score): {', '.join(self.harmful)}")
        multi = [g for g in self.groups if len(g) > 1]
        if multi:
            lines.append(
                "Correlated groups permuted jointly: "
                + "; ".join("{" + ", ".join(g) + "}" for g in multi)
            )
        return "\n".join(lines)


class PermutationImportance:
    """Repeated, significance-tested permutation importance.

    Parameters
    ----------
    metric:
        ``"accuracy"``, ``"roc_auc"``, ``"log_loss"``, ``"brier"``, ``"r2"``,
        ``"mse"``, ``"mae"`` or a callable ``f(y_true, prediction) -> float``
        where higher is better (it receives ``predict`` output unless
        ``use_proba=True``).
    n_repeats:
        Permutations per feature (or group). At least 2.
    groups:
        ``None`` (each column alone), ``"correlated"`` (cluster with
        :func:`correlated_groups` at ``corr_threshold``), or an explicit list
        of column lists. Columns not mentioned in an explicit list stay
        singletons.
    alpha:
        Significance level applied to BH q-values for the verdict.
    min_importance:
        Smallest absolute mean drop that counts as material; a significant
        but tiny drop is still ``negligible``.
    """

    def __init__(
        self,
        metric: str | Callable = "accuracy",
        n_repeats: int = 20,
        groups: None | str | Sequence[Sequence[str]] = None,
        corr_threshold: float = 0.7,
        alpha: float = 0.05,
        min_importance: float = 0.0,
        use_proba: bool | None = None,
        random_state: int | None = 0,
    ) -> None:
        if n_repeats < 2:
            raise ValueError("n_repeats must be >= 2 to test significance")
        if isinstance(groups, str) and groups != "correlated":
            raise ValueError("groups must be None, 'correlated' or a list of column lists")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.metric = metric
        self.n_repeats = int(n_repeats)
        self.groups = groups
        self.corr_threshold = corr_threshold
        self.alpha = alpha
        self.min_importance = float(min_importance)
        self.use_proba = use_proba
        self.random_state = random_state

    def _resolve_groups(self, X: pd.DataFrame) -> list[list[str]]:
        cols = list(X.columns)
        if self.groups is None:
            return [[c] for c in cols]
        if isinstance(self.groups, str):
            return correlated_groups(X, threshold=self.corr_threshold)
        seen: set[str] = set()
        out: list[list[str]] = []
        for g in self.groups:
            g = list(g)
            if not g:
                raise ValueError("empty group")
            missing = [c for c in g if c not in X.columns]
            if missing:
                raise ValueError(f"group columns not in X: {missing}")
            dup = seen.intersection(g)
            if dup:
                raise ValueError(f"columns in more than one group: {sorted(dup)}")
            seen.update(g)
            out.append(g)
        out.extend([c] for c in cols if c not in seen)
        return out

    def fit(
        self,
        model: Any,
        X: pd.DataFrame,
        y: Any,
    ) -> ImportanceReport:
        """Score ``model`` on ``(X, y)`` and on column-permuted copies.

        ``model`` is anything with ``predict`` (and ``predict_proba`` for
        probability metrics), or a plain callable ``f(X) -> predictions``.
        """
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(np.asarray(X), columns=[f"x{i}" for i in range(np.shape(X)[1])])
        if X.columns.duplicated().any():
            raise ValueError("X has duplicate column names")
        y = np.asarray(y)
        if len(y) != len(X):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)}")
        if len(X) < 2:
            raise ValueError("need at least 2 rows")

        score_fn, needs_proba, name = _make_scorer(self.metric)
        use_proba = needs_proba if self.use_proba is None else bool(self.use_proba)
        if callable(model) and not hasattr(model, "predict"):
            predict = model
        elif use_proba:
            if not hasattr(model, "predict_proba"):
                raise TypeError(f"metric {name!r} needs a model with predict_proba")
            predict = model.predict_proba
        else:
            predict = model.predict

        def score(frame: pd.DataFrame) -> float:
            return float(score_fn(y, np.asarray(predict(frame))))

        baseline = score(X)
        groups = self._resolve_groups(X)
        rng = np.random.default_rng(self.random_state)
        n = len(X)
        rows = []
        raw: dict[str, np.ndarray] = {}
        for g in groups:
            drops = np.empty(self.n_repeats)
            for r in range(self.n_repeats):
                perm = rng.permutation(n)
                Xp = X.copy()
                for c in g:
                    Xp[c] = X[c].to_numpy()[perm]
                drops[r] = baseline - score(Xp)
            key = " + ".join(g)
            raw[key] = drops
            mean = float(drops.mean())
            sd = float(drops.std(ddof=1))
            se = sd / np.sqrt(self.n_repeats)
            tcrit = float(stats.t.ppf(0.975, self.n_repeats - 1))
            if se > 0:
                t = mean / se
                p_pos = float(stats.t.sf(t, self.n_repeats - 1))
                p_neg = float(stats.t.cdf(t, self.n_repeats - 1))
            else:  # every permutation gave the identical score
                p_pos = 0.0 if mean > 0 else 1.0
                p_neg = 0.0 if mean < 0 else 1.0
            rows.append(
                {
                    "feature": key,
                    "columns": list(g),
                    "n_columns": len(g),
                    "importance": mean,
                    "std": sd,
                    "ci_low": mean - tcrit * se,
                    "ci_high": mean + tcrit * se,
                    "relative": mean / abs(baseline) if baseline != 0 else np.nan,
                    "p_value": p_pos,
                    "_p_neg": p_neg,
                }
            )
        table = pd.DataFrame(rows)
        table["q_value"] = _bh(table["p_value"].to_numpy())
        q_neg = _bh(table["_p_neg"].to_numpy())
        big = table["importance"].abs() >= self.min_importance
        verdict = np.where(
            (table["q_value"] <= self.alpha) & big & (table["importance"] > 0),
            "important",
            np.where(
                (q_neg <= self.alpha) & big & (table["importance"] < 0), "harmful", "negligible"
            ),
        )
        table["verdict"] = verdict
        table = table.drop(columns="_p_neg")
        table = table.sort_values(
            ["importance", "feature"], ascending=[False, True], kind="mergesort"
        ).reset_index(drop=True)
        table.insert(0, "rank", np.arange(1, len(table) + 1))
        return ImportanceReport(
            metric=name,
            baseline_score=baseline,
            n_repeats=self.n_repeats,
            n_rows=n,
            alpha=self.alpha,
            groups=groups,
            table=table,
            raw=raw,
        )


def permutation_importance(model: Any, X: pd.DataFrame, y: Any, **kwargs: Any) -> ImportanceReport:
    """Functional shortcut for ``PermutationImportance(**kwargs).fit(model, X, y)``."""
    return PermutationImportance(**kwargs).fit(model, X, y)


__all__.append("permutation_importance")
