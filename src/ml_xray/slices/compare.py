"""Model comparison: find the slices where a candidate model regressed.

A new model that wins on the aggregate metric can still be worse for a specific
group of rows -- e.g. *"v2 is +1.8 pts accuracy overall but -9 pts on
``region=EU & tenure<3mo`` (n=412)"*. :class:`ModelComparison` scores two
models' predictions on the **same rows** and searches the same slice lattice as
:class:`~ml_xray.slices.SliceFinder` for slices where model B is significantly
worse (a *regression*) or better (an *improvement*) than model A.

Because both models are scored on identical rows, every test is **paired**,
which is far more sensitive than comparing two slice metrics independently:

- classification: exact McNemar test on the discordant rows (rows that A got
  right and B got wrong, and vice versa);
- regression: paired t-test on the per-row loss difference (squared error for
  ``metric="mse"``, absolute error otherwise).

The p-values of every slice tested are corrected with Benjamini-Hochberg, and a
slice is dropped when a more general parent slice already shows at least as
large a change in the same direction (the same pruning rule ``SliceFinder``
uses). Only rows are compared -- like the rest of ml-xray, no model objects.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from math import log

import numpy as np
import pandas as pd
from scipy.stats import binomtest, ttest_1samp

from ..lint._util import infer_task
from .binning import discretize
from .metrics import Metric, benjamini_hochberg, resolve_metric

__all__ = ["SliceDelta", "ComparisonReport", "ModelComparison", "paired_pvalue"]


def paired_pvalue(loss_a: np.ndarray, loss_b: np.ndarray, task: str) -> float:
    """Two-sided paired test that model B's per-row loss differs from model A's.

    Parameters
    ----------
    loss_a, loss_b : numpy.ndarray
        Per-row losses of the two models on the same rows (larger = worse). For
        classification these are 0/1 error indicators.
    task : {"classification", "regression"}
        ``"classification"`` runs an exact McNemar test (binomial test on the
        discordant rows); ``"regression"`` a paired t-test on ``loss_b - loss_a``.

    Returns
    -------
    float
        Two-sided p-value; ``1.0`` when the test is degenerate (no discordant
        rows, fewer than two rows, or identical losses everywhere).
    """
    loss_a = np.asarray(loss_a, dtype=float)
    loss_b = np.asarray(loss_b, dtype=float)
    if loss_a.shape != loss_b.shape:
        raise ValueError("loss_a and loss_b must have the same shape")
    if task == "classification":
        fixed = int(np.sum((loss_a > 0) & (loss_b == 0)))
        broken = int(np.sum((loss_a == 0) & (loss_b > 0)))
        n_disc = fixed + broken
        if n_disc == 0:
            return 1.0
        return float(binomtest(broken, n_disc, 0.5).pvalue)
    diff = loss_b - loss_a
    if diff.size < 2 or np.all(diff == diff[0]):
        # Constant differences: zero variance. A non-zero constant shift is a
        # real, perfectly consistent change, but a t-test is undefined; treat a
        # constant non-zero shift over >= 2 rows as maximally significant.
        if diff.size >= 2 and diff[0] != 0:
            return 0.0
        return 1.0
    p = float(ttest_1samp(diff, 0.0).pvalue)
    return p if np.isfinite(p) else 1.0


@dataclass
class SliceDelta:
    """How a slice's metric changed from model A to model B.

    Attributes
    ----------
    predicate : dict
        The slice definition, e.g. ``{"region": "EU"}``. Empty for the overall
        (whole-dataset) comparison.
    support : int
        Rows in the slice.
    metric_a, metric_b : float
        The metric for model A and model B on the slice.
    delta : float
        ``metric_b - metric_a`` (raw, in the metric's own direction).
    change : float
        Signed improvement of B over A: ``delta`` for higher-is-better metrics,
        ``-delta`` otherwise. Negative means B regressed.
    fixed : int
        Rows where B's loss is lower than A's (classification: A wrong, B right).
    broken : int
        Rows where B's loss is higher than A's (classification: A right, B wrong).
    p_value : float
        Paired-test p-value (see :func:`paired_pvalue`), uncorrected.
    """

    predicate: dict[str, object]
    support: int
    metric_a: float
    metric_b: float
    delta: float
    change: float
    fixed: int
    broken: int
    p_value: float

    @property
    def is_regression(self) -> bool:
        """True when model B is worse than model A on this slice."""
        return self.change < 0

    def describe(self) -> str:
        """Readable ``feat=level & feat=level`` predicate (``"<all rows>"`` if empty)."""
        if not self.predicate:
            return "<all rows>"
        return " & ".join(f"{k}={v}" for k, v in self.predicate.items())

    def to_dict(self) -> dict:
        """JSON-serializable dict of this slice delta."""
        return {
            "predicate": {str(k): _jsonable(v) for k, v in self.predicate.items()},
            "support": int(self.support),
            "metric_a": float(self.metric_a),
            "metric_b": float(self.metric_b),
            "delta": float(self.delta),
            "change": float(self.change),
            "fixed": int(self.fixed),
            "broken": int(self.broken),
            "p_value": float(self.p_value),
        }


def _jsonable(v: object) -> object:
    if isinstance(v, np.generic):
        return v.item()
    return v


@dataclass
class ComparisonReport:
    """Slices where model B regressed or improved relative to model A.

    Attributes
    ----------
    overall : SliceDelta
        Whole-dataset comparison (empty predicate).
    regressions : list of SliceDelta
        Significant slices where B is worse, ranked by
        ``|change| * log(support)``, worst first.
    improvements : list of SliceDelta
        Significant slices where B is better, ranked the same way.
    metric : str
        Name of the metric used.
    name_a, name_b : str
        Display names of the two models.
    n_tested : int
        Number of slices tested (the size of the BH family).
    """

    overall: SliceDelta
    regressions: list[SliceDelta] = field(default_factory=list)
    improvements: list[SliceDelta] = field(default_factory=list)
    metric: str = ""
    name_a: str = "A"
    name_b: str = "B"
    n_tested: int = 0

    @property
    def hidden_regressions(self) -> list[SliceDelta]:
        """Regressed slices when B is *not worse* overall -- the ones an aggregate
        metric hides. Empty when B already regressed overall."""
        if self.overall.change < 0:
            return []
        return list(self.regressions)

    def __bool__(self) -> bool:
        """False when B has any significant regressed slice (handy as a CI gate)."""
        return not self.regressions

    def summary(self) -> str:
        """Short multi-line plain-text summary."""
        o = self.overall
        lines = [
            f"{self.name_b} vs {self.name_a} ({self.metric}): "
            f"{o.metric_a:.4g} -> {o.metric_b:.4g} ({o.delta:+.4g}, p={o.p_value:.3g}, "
            f"n={o.support}, fixed {o.fixed} / broke {o.broken} rows)",
            f"  {len(self.regressions)} regressed slices, {len(self.improvements)} improved "
            f"slices ({self.n_tested} tested, BH-corrected)",
        ]
        for s in self.regressions[:10]:
            lines.append(
                f"  - {s.describe()}  n={s.support}  {s.metric_a:.3g} -> {s.metric_b:.3g} "
                f"({s.delta:+.3g}, p={s.p_value:.3g})"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """JSON-serializable dict of the report."""
        return {
            "metric": self.metric,
            "name_a": self.name_a,
            "name_b": self.name_b,
            "n_tested": int(self.n_tested),
            "overall": self.overall.to_dict(),
            "regressions": [s.to_dict() for s in self.regressions],
            "improvements": [s.to_dict() for s in self.improvements],
            "hidden_regression": bool(self.hidden_regressions),
        }

    def to_frame(self) -> pd.DataFrame:
        """One row per reported slice (regressions first), with a ``kind`` column."""
        cols = [
            "kind",
            "slice",
            "support",
            "metric_a",
            "metric_b",
            "delta",
            "change",
            "fixed",
            "broken",
            "p_value",
        ]
        rows = []
        for kind, items in (("regression", self.regressions), ("improvement", self.improvements)):
            for s in items:
                d = s.to_dict()
                rows.append({"kind": kind, "slice": s.describe(), **d})
        if not rows:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame(rows)[cols]


class ModelComparison:
    """Compare two models' predictions on the same rows, slice by slice.

    Parameters
    ----------
    metric : str or callable
        ``"accuracy"`` / ``"f1"`` / ``"mse"`` / ``"mae"`` / ``"auto"`` or a
        callable ``(y_true, y_pred, y_proba) -> float`` (higher is better). The
        metric is what is *reported*; significance always uses the per-row loss
        (0/1 error for classification, squared error for ``"mse"``, absolute
        error for other regression metrics).
    max_depth : int
        Maximum number of features combined per slice predicate.
    min_support : int
        Minimum rows for a slice to be tested.
    top_k : int
        Maximum regressions (and, separately, improvements) to report.
    significance : float
        Benjamini-Hochberg false-discovery rate across all slices tested.
    min_change : float
        Ignore significant slices whose absolute metric change is below this.
    n_bins : int
        Target bins per numeric feature.
    """

    def __init__(
        self,
        *,
        metric: str | Callable[..., float] = "auto",
        max_depth: int = 2,
        min_support: int = 30,
        top_k: int = 20,
        significance: float = 0.05,
        min_change: float = 0.0,
        n_bins: int = 4,
    ) -> None:
        if max_depth < 1:
            raise ValueError("max_depth must be >= 1")
        if min_support < 1:
            raise ValueError("min_support must be >= 1")
        if not 0 < significance < 1:
            raise ValueError("significance must be in (0, 1)")
        if min_change < 0:
            raise ValueError("min_change must be >= 0")
        self.metric = metric
        self.max_depth = max_depth
        self.min_support = min_support
        self.top_k = top_k
        self.significance = significance
        self.min_change = min_change
        self.n_bins = n_bins
        self._report: ComparisonReport | None = None

    def fit(
        self,
        X: pd.DataFrame,
        y_true: Sequence | np.ndarray,
        pred_a: Sequence | np.ndarray,
        pred_b: Sequence | np.ndarray,
        proba_a: Sequence | np.ndarray | None = None,
        proba_b: Sequence | np.ndarray | None = None,
        *,
        task: str | None = None,
        names: tuple[str, str] = ("A", "B"),
    ) -> ModelComparison:
        """Score both models on every slice of ``X`` and keep the significant changes.

        Parameters
        ----------
        X : pandas.DataFrame
            Features to slice on (discretized internally).
        y_true : array-like
            Ground truth, row-aligned to ``X``.
        pred_a, pred_b : array-like
            Predictions of the baseline model A and the candidate model B.
        proba_a, proba_b : array-like, optional
            Scores/probabilities, passed through to a callable metric.
        task : {"classification", "regression"}, optional
            Inferred from ``y_true`` when omitted.
        names : (str, str)
            Display names for A and B.

        Returns
        -------
        ModelComparison
            ``self``; call :meth:`report` for results.
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        X = X.reset_index(drop=True)
        y_true = np.asarray(y_true)
        pred_a = np.asarray(pred_a)
        pred_b = np.asarray(pred_b)
        pa = None if proba_a is None else np.asarray(proba_a)
        pb = None if proba_b is None else np.asarray(proba_b)
        n = len(X)
        lengths = {len(y_true), len(pred_a), len(pred_b)}
        lengths |= {len(p) for p in (pa, pb) if p is not None}
        if lengths != {n}:
            raise ValueError("X, y_true, pred_a, pred_b (and probas) must be the same length")
        if n == 0:
            raise ValueError("cannot compare models on zero rows")
        if pd.isna(pd.Series(y_true)).any():
            raise ValueError("y_true contains missing values; drop those rows first")

        task = task or infer_task(pd.Series(y_true))
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")
        metric = resolve_metric(self.metric, task)
        loss_a, loss_b = self._row_losses(y_true, pred_a, pred_b, task, metric)

        def score(mask: np.ndarray | None) -> SliceDelta:
            sel = slice(None) if mask is None else mask
            ma = metric(y_true[sel], pred_a[sel], None if pa is None else pa[sel])
            mb = metric(y_true[sel], pred_b[sel], None if pb is None else pb[sel])
            la, lb = loss_a[sel], loss_b[sel]
            delta = mb - ma
            return SliceDelta(
                predicate={},
                support=int(la.size),
                metric_a=float(ma),
                metric_b=float(mb),
                delta=float(delta),
                change=float(delta if metric.greater_is_better else -delta),
                fixed=int(np.sum(lb < la)),
                broken=int(np.sum(lb > la)),
                p_value=paired_pvalue(la, lb, task),
            )

        overall = score(None)

        diff = loss_b - loss_a
        binned = discretize(X, n_bins=self.n_bins, rare_min_count=self.min_support, error=diff)
        items = []
        for col in binned.columns:
            values = binned[col]
            for level, count in values.value_counts().items():
                if count >= self.min_support:
                    items.append((col, level, (values == level).to_numpy()))

        tested: dict[frozenset, SliceDelta] = {}

        def evaluate(pred: frozenset, mask: np.ndarray) -> None:
            sd = score(mask)
            sd.predicate = dict(sorted(pred, key=lambda kv: str(kv[0])))
            tested[pred] = sd

        frontier = []
        for col, level, mask in items:
            pred = frozenset({(col, level)})
            evaluate(pred, mask)
            frontier.append((pred, mask))
        for _depth in range(2, self.max_depth + 1):
            nxt = []
            for pred, mask in frontier:
                used = {c for c, _ in pred}
                for col, level, imask in items:
                    if col in used:
                        continue
                    new_pred = pred | {(col, level)}
                    if new_pred in tested:
                        continue
                    new_mask = mask & imask
                    if int(new_mask.sum()) < self.min_support:
                        continue
                    evaluate(new_pred, new_mask)
                    nxt.append((new_pred, new_mask))
            if not nxt:
                break
            frontier = nxt

        self._report = self._build_report(tested, overall, metric, names)
        return self

    def report(self) -> ComparisonReport:
        """Return the :class:`ComparisonReport` produced by :meth:`fit`."""
        if self._report is None:
            raise RuntimeError("call fit() before report()")
        return self._report

    # -- internals --------------------------------------------------------

    @staticmethod
    def _row_losses(y_true, pred_a, pred_b, task: str, metric: Metric):
        if task == "classification":
            return (pred_a != y_true).astype(float), (pred_b != y_true).astype(float)
        try:
            yt = y_true.astype(float)
            ea = pred_a.astype(float) - yt
            eb = pred_b.astype(float) - yt
        except (TypeError, ValueError) as exc:
            raise ValueError("regression comparison needs numeric y_true and predictions") from exc
        if not (np.all(np.isfinite(ea)) and np.all(np.isfinite(eb))):
            raise ValueError("predictions contain NaN/inf; drop those rows first")
        if metric.name == "mse":
            return ea**2, eb**2
        return np.abs(ea), np.abs(eb)

    def _build_report(self, tested, overall, metric, names) -> ComparisonReport:
        name_a, name_b = names
        if not tested:
            return ComparisonReport(
                overall=overall, metric=metric.name, name_a=name_a, name_b=name_b, n_tested=0
            )
        keys = list(tested)
        pvals = np.array([tested[k].p_value for k in keys])
        sig = benjamini_hochberg(pvals, alpha=self.significance)
        sig_keys = {
            k
            for k, ok in zip(keys, sig)
            if ok and tested[k].change != 0 and abs(tested[k].change) >= self.min_change
        }
        kept = self._prune_by_parents(sig_keys, tested)

        def rank(k):
            return abs(tested[k].change) * log(max(tested[k].support, 2))

        reg = sorted((k for k in kept if tested[k].change < 0), key=rank, reverse=True)
        imp = sorted((k for k in kept if tested[k].change > 0), key=rank, reverse=True)
        return ComparisonReport(
            overall=overall,
            regressions=[tested[k] for k in reg[: self.top_k]],
            improvements=[tested[k] for k in imp[: self.top_k]],
            metric=metric.name,
            name_a=name_a,
            name_b=name_b,
            n_tested=len(keys),
        )

    @staticmethod
    def _prune_by_parents(sig_keys: set, tested: dict) -> set:
        """Drop a slice when a significant parent changed at least as much in the
        same direction -- the extra condition adds nothing."""
        kept = set()
        for key in sig_keys:
            change = tested[key].change
            redundant = False
            for item in key:
                parent = key - {item}
                if not parent or parent not in sig_keys:
                    continue
                pc = tested[parent].change
                if np.sign(pc) == np.sign(change) and abs(pc) >= abs(change):
                    redundant = True
                    break
            if not redundant:
                kept.add(key)
        return kept
