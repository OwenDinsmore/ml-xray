"""Decision-threshold analysis for binary classifiers.

A binary model outputs a score; the *decision* is ``score >= threshold``. The
threshold is usually left at 0.5 even though the right one depends on class
balance and on what a false positive costs relative to a false negative. This
module answers three questions from ``y_true`` and the scores alone:

1. **What does every threshold do?** :attr:`ThresholdReport.table` holds the
   exact confusion counts and precision / recall / specificity / F1 / Youden's J
   / expected cost at every distinct score (one row per achievable operating
   point, plus the "predict nothing" row).
2. **Which threshold should I deploy?** :attr:`ThresholdReport.points` holds the
   operating point chosen by each criterion: max F1, max Youden's J, minimum
   expected cost (``cost_fp * FP + cost_fn * FN``), and optionally the best
   precision subject to ``recall >= min_recall`` or the best recall subject to
   ``precision >= min_precision``. The fixed 0.5 cut-off is reported alongside
   for comparison when the scores look like probabilities.
3. **How much of that is real?** A threshold tuned on the same rows it is scored
   on is optimistic. Each criterion is re-run on ``n_bootstrap`` bootstrap
   resamples and the tuned threshold is scored on the *out-of-bag* rows, giving
   an honest estimate of the metric you will actually get (``oob``), the
   ``optimism`` of the in-sample number, a percentile interval for the threshold
   itself, and — for the recall / precision constraints — how often the
   constraint still holds on unseen rows (``constraint_met_rate``).

Like the rest of ml-xray it takes arrays, never a model object::

    from ml_xray.threshold import ThresholdAnalysis

    report = ThresholdAnalysis(cost_fp=1, cost_fn=5, min_recall=0.9).fit(y, proba).report()
    print(report.summary())
    report.points["min_cost"].threshold
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "ThresholdAnalysis",
    "ThresholdReport",
    "OperatingPoint",
    "threshold_table",
    "confusion_at",
    "threshold_section",
]

#: Metrics carried on every operating point, in display order.
METRICS = (
    "precision",
    "recall",
    "specificity",
    "f1",
    "youden",
    "accuracy",
    "cost",
    "predicted_positive_rate",
)

#: Criteria where larger metric values are better (``cost`` is minimised).
_HIGHER_IS_BETTER = {m: m != "cost" for m in METRICS}

#: Metric each criterion optimises (used for the out-of-bag optimism figure).
_CRITERION_METRIC = {
    "f1": "f1",
    "youden": "youden",
    "min_cost": "cost",
    "min_recall": "precision",
    "min_precision": "recall",
    "default_0.5": "f1",
}


# --------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------


def _as_binary(y_true, pos_label) -> tuple[np.ndarray, Any]:
    """Encode labels as 0/1 and return ``(y01, pos_label)``."""
    y = pd.Series(np.asarray(y_true).ravel() if not isinstance(y_true, pd.Series) else y_true)
    y = y.reset_index(drop=True)
    if y.isna().any():
        raise ValueError("y_true contains missing values; drop those rows first")
    levels = pd.unique(y)
    if len(levels) > 2:
        raise ValueError(
            f"threshold analysis needs a binary target; y_true has {len(levels)} classes"
        )
    if pos_label is None:
        as_set = {v.item() if hasattr(v, "item") else v for v in levels}
        if as_set <= {0, 1} or as_set <= {-1, 1}:
            pos_label = 1
        else:
            raise ValueError(
                f"cannot infer the positive class from labels {sorted(map(str, levels))}; "
                "pass pos_label="
            )
    y01 = (y == pos_label).to_numpy().astype(np.int8)
    if y01.sum() == 0 or y01.sum() == len(y01):
        raise ValueError(
            "y_true must contain both classes "
            f"(positive class {pos_label!r} is {'absent' if y01.sum() == 0 else 'everything'})"
        )
    return y01, pos_label


def _as_scores(y_score, n: int) -> np.ndarray:
    s = np.asarray(y_score, dtype=float)
    if s.ndim == 2:
        if s.shape[1] == 1:
            s = s[:, 0]
        elif s.shape[1] == 2:
            s = s[:, 1]
        else:
            raise ValueError(
                f"y_score has {s.shape[1]} columns; pass the positive-class column "
                "(threshold analysis is binary)"
            )
    if s.ndim != 1:
        raise ValueError("y_score must be 1-D (or (n, 2) class probabilities)")
    if s.shape[0] != n:
        raise ValueError(f"y_true has {n} rows but y_score has {s.shape[0]}")
    if not np.all(np.isfinite(s)):
        raise ValueError("y_score contains NaN or infinite values")
    return s


# --------------------------------------------------------------------------
# Core computations
# --------------------------------------------------------------------------


def _metrics_from_counts(tp, fp, tn, fn, cost_fp: float, cost_fn: float) -> dict[str, Any]:
    """Vectorised metrics from confusion counts (arrays or scalars)."""
    tp, fp, tn, fn = (np.asarray(v, dtype=float) for v in (tp, fp, tn, fn))
    n = tp + fp + tn + fn
    pos = tp + fn
    neg = fp + tn
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        recall = np.where(pos > 0, tp / pos, np.nan)
        specificity = np.where(neg > 0, tn / neg, np.nan)
        denom = 2 * tp + fp + fn
        f1 = np.where(denom > 0, 2 * tp / denom, 0.0)
        accuracy = (tp + tn) / n
        cost = (cost_fp * fp + cost_fn * fn) / n
        ppr = (tp + fp) / n
    return {
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "youden": recall + specificity - 1.0,
        "accuracy": accuracy,
        "cost": cost,
        "predicted_positive_rate": ppr,
    }


def _curve(y01: np.ndarray, score: np.ndarray):
    """Thresholds (descending, starting at +inf) and cumulative tp/fp counts."""
    order = np.argsort(-score, kind="mergesort")
    s = score[order]
    y = y01[order].astype(np.int64)
    tps = np.cumsum(y)
    fps = np.cumsum(1 - y)
    last = np.r_[np.flatnonzero(np.diff(s)), s.size - 1]
    thresholds = np.r_[np.inf, s[last]]
    tp = np.r_[0, tps[last]]
    fp = np.r_[0, fps[last]]
    return thresholds, tp, fp, int(y.sum()), int(y.size - y.sum())


def threshold_table(
    y_true, y_score, *, cost_fp: float = 1.0, cost_fn: float = 1.0, pos_label=None
) -> pd.DataFrame:
    """Confusion counts and metrics at every distinct threshold.

    Row ``i`` describes the rule ``predict positive iff score >= threshold``.
    The first row (``threshold = inf``) predicts nothing positive; the last
    (the smallest score) predicts everything positive.

    Parameters
    ----------
    y_true : array-like
        Binary labels (0/1, bool, -1/1, or any two values with ``pos_label``).
    y_score : array-like
        Scores or probabilities for the positive class; ``(n, 2)`` probability
        matrices use column 1.
    cost_fp, cost_fn : float
        Cost of one false positive / false negative. ``cost`` is the expected
        cost per row, ``(cost_fp * FP + cost_fn * FN) / n``.
    pos_label : optional
        The positive class (inferred for 0/1, bool and -1/1 labels).

    Returns
    -------
    pandas.DataFrame
        Columns ``threshold, tp, fp, tn, fn`` and the metrics in :data:`METRICS`.
        Precision is NaN where nothing is predicted positive.
    """
    y01, _ = _as_binary(y_true, pos_label)
    score = _as_scores(y_score, y01.size)
    _check_costs(cost_fp, cost_fn)
    return _table(y01, score, cost_fp, cost_fn)


def _table(y01, score, cost_fp, cost_fn) -> pd.DataFrame:
    thresholds, tp, fp, n_pos, n_neg = _curve(y01, score)
    fn = n_pos - tp
    tn = n_neg - fp
    frame = pd.DataFrame({"threshold": thresholds, "tp": tp, "fp": fp, "tn": tn, "fn": fn})
    for name, values in _metrics_from_counts(tp, fp, tn, fn, cost_fp, cost_fn).items():
        frame[name] = values
    return frame


def confusion_at(
    y_true, y_score, threshold: float, *, cost_fp: float = 1.0, cost_fn: float = 1.0, pos_label=None
) -> dict[str, float]:
    """Confusion counts and metrics for ``predict positive iff score >= threshold``."""
    y01, _ = _as_binary(y_true, pos_label)
    score = _as_scores(y_score, y01.size)
    _check_costs(cost_fp, cost_fn)
    return _confusion_at(y01, score, float(threshold), cost_fp, cost_fn)


def _confusion_at(y01, score, threshold, cost_fp, cost_fn) -> dict[str, float]:
    pred = score >= threshold
    pos = y01 == 1
    tp = int(np.sum(pred & pos))
    fp = int(np.sum(pred & ~pos))
    fn = int(np.sum(~pred & pos))
    tn = int(np.sum(~pred & ~pos))
    out: dict[str, float] = {"tp": tp, "fp": fp, "tn": tn, "fn": fn}
    for name, value in _metrics_from_counts(tp, fp, tn, fn, cost_fp, cost_fn).items():
        out[name] = float(value)
    return out


def _check_costs(cost_fp, cost_fn) -> None:
    for name, value in (("cost_fp", cost_fp), ("cost_fn", cost_fn)):
        if not (np.isfinite(value) and value >= 0):
            raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    if cost_fp == 0 and cost_fn == 0:
        raise ValueError("cost_fp and cost_fn cannot both be zero")


def _select(table: pd.DataFrame, criterion: str, target: float | None) -> int | None:
    """Index of the row a criterion picks, or None if infeasible.

    Ties go to the *highest* threshold (fewest positive predictions), which is
    the conservative choice and makes the result independent of row order.
    """
    if criterion == "f1":
        values = table["f1"].to_numpy()
        return int(np.flatnonzero(values == np.nanmax(values))[0])
    if criterion == "youden":
        values = table["youden"].to_numpy()
        return int(np.flatnonzero(values == np.nanmax(values))[0])
    if criterion == "min_cost":
        values = table["cost"].to_numpy()
        return int(np.flatnonzero(values == np.nanmin(values))[0])
    if criterion == "min_recall":
        ok = table["recall"].to_numpy() >= target - 1e-12
        prec = np.where(ok, table["precision"].fillna(-np.inf).to_numpy(), -np.inf)
        if not ok.any() or not np.isfinite(prec.max()):
            return None
        return int(np.flatnonzero(prec == prec.max())[0])
    if criterion == "min_precision":
        prec = table["precision"].to_numpy()
        ok = np.nan_to_num(prec, nan=-1.0) >= target - 1e-12
        rec = np.where(ok, table["recall"].to_numpy(), -np.inf)
        if not ok.any():
            return None
        return int(np.flatnonzero(rec == rec.max())[0])
    raise ValueError(f"unknown criterion {criterion!r}")


# --------------------------------------------------------------------------
# Result objects
# --------------------------------------------------------------------------


@dataclass
class OperatingPoint:
    """The threshold one criterion picks, with in-sample and out-of-bag metrics.

    Attributes
    ----------
    criterion : str
        ``"f1"``, ``"youden"``, ``"min_cost"``, ``"min_recall"``,
        ``"min_precision"`` or ``"default_0.5"``.
    threshold : float or None
        Predict positive iff ``score >= threshold``. ``None`` when a recall /
        precision constraint cannot be met by any threshold.
    metrics : dict
        In-sample confusion counts and metrics at ``threshold``.
    target : float, optional
        The constraint level for ``min_recall`` / ``min_precision``.
    threshold_ci : (float, float), optional
        2.5% / 97.5% percentiles of the threshold re-tuned on bootstrap samples.
    oob : dict, optional
        Mean out-of-bag metrics of the bootstrap-tuned thresholds — what the
        tuning procedure delivers on rows it did not see.
    optimism : float, optional
        In-sample minus out-of-bag value of the criterion's own metric
        (positive = the in-sample number flatters; for ``cost`` it is negative).
    constraint_met_rate : float, optional
        For constraints, the share of bootstrap rounds whose tuned threshold
        still satisfied the constraint on the out-of-bag rows.
    n_bootstrap : int
        Bootstrap rounds that contributed (rounds where a class was missing in
        the sample or the out-of-bag rows, or the constraint was infeasible, are
        skipped).
    """

    criterion: str
    threshold: float | None
    metrics: dict[str, float]
    target: float | None = None
    threshold_ci: tuple[float, float] | None = None
    oob: dict[str, float] | None = None
    optimism: float | None = None
    constraint_met_rate: float | None = None
    n_bootstrap: int = 0

    @property
    def feasible(self) -> bool:
        """Whether some threshold satisfies the criterion."""
        return self.threshold is not None

    def describe(self) -> str:
        """One-line human-readable description."""
        label = self.criterion
        if self.target is not None:
            label = f"{self.criterion}={self.target:g}"
        if not self.feasible:
            return f"{label}: infeasible (no threshold reaches the target)"
        m = self.metrics
        text = (
            f"{label}: threshold {self.threshold:.4g} -> precision {_fmt(m['precision'])}, "
            f"recall {_fmt(m['recall'])}, F1 {_fmt(m['f1'])}, cost {_fmt(m['cost'])}"
        )
        if self.threshold_ci is not None:
            text += f"; threshold 95% CI [{self.threshold_ci[0]:.3g}, {self.threshold_ci[1]:.3g}]"
        metric = _CRITERION_METRIC[self.criterion]
        if self.oob is not None and metric in self.oob:
            text += f"; out-of-bag {metric} {_fmt(self.oob[metric])}"
        if self.constraint_met_rate is not None:
            text += f"; constraint held out-of-bag {self.constraint_met_rate:.0%}"
        return text

    def to_dict(self) -> dict[str, Any]:
        return {
            "criterion": self.criterion,
            "threshold": _jsonable(self.threshold),
            "target": self.target,
            "feasible": self.feasible,
            "metrics": {k: _jsonable(v) for k, v in self.metrics.items()},
            "threshold_ci": (
                None if self.threshold_ci is None else [float(v) for v in self.threshold_ci]
            ),
            "oob": None if self.oob is None else {k: _jsonable(v) for k, v in self.oob.items()},
            "optimism": _jsonable(self.optimism),
            "constraint_met_rate": _jsonable(self.constraint_met_rate),
            "n_bootstrap": self.n_bootstrap,
        }


@dataclass
class ThresholdReport:
    """Result of :class:`ThresholdAnalysis`.

    Attributes
    ----------
    table : pandas.DataFrame
        Metrics at every distinct threshold (see :func:`threshold_table`).
    points : dict[str, OperatingPoint]
        The operating point chosen by each criterion.
    n, n_positive : int
        Rows and positive rows analysed.
    pos_label : object
        The positive class.
    cost_fp, cost_fn : float
        Error costs used for ``cost`` / ``min_cost``.
    probability_scores : bool
        Whether all scores lie in [0, 1] (the ``default_0.5`` point is only
        reported when they do).
    """

    table: pd.DataFrame
    points: dict[str, OperatingPoint]
    n: int
    n_positive: int
    pos_label: Any
    cost_fp: float
    cost_fn: float
    probability_scores: bool
    _y01: np.ndarray = field(repr=False, default=None)
    _score: np.ndarray = field(repr=False, default=None)

    @property
    def prevalence(self) -> float:
        return self.n_positive / self.n

    def at(self, threshold: float) -> dict[str, float]:
        """In-sample counts and metrics at an arbitrary threshold."""
        return _confusion_at(self._y01, self._score, float(threshold), self.cost_fp, self.cost_fn)

    def to_frame(self) -> pd.DataFrame:
        """One row per operating point (criterion, threshold, metrics, OOB columns)."""
        rows = []
        for p in self.points.values():
            row: dict[str, Any] = {
                "criterion": p.criterion,
                "target": p.target,
                "threshold": p.threshold,
            }
            row.update({m: p.metrics.get(m, np.nan) for m in METRICS})
            row["threshold_ci_low"] = p.threshold_ci[0] if p.threshold_ci else np.nan
            row["threshold_ci_high"] = p.threshold_ci[1] if p.threshold_ci else np.nan
            for m in METRICS:
                row[f"oob_{m}"] = p.oob.get(m, np.nan) if p.oob else np.nan
            row["optimism"] = p.optimism if p.optimism is not None else np.nan
            row["constraint_met_rate"] = (
                p.constraint_met_rate if p.constraint_met_rate is not None else np.nan
            )
            rows.append(row)
        return pd.DataFrame(rows)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dictionary of the report (the full table is omitted)."""
        return {
            "n": self.n,
            "n_positive": self.n_positive,
            "prevalence": self.prevalence,
            "pos_label": _jsonable(self.pos_label),
            "cost_fp": self.cost_fp,
            "cost_fn": self.cost_fn,
            "n_thresholds": int(len(self.table)),
            "points": {k: p.to_dict() for k, p in self.points.items()},
        }

    def summary(self) -> str:
        """Multi-line plain-text summary."""
        lines = [
            f"ml-xray threshold: n={self.n}, positives={self.n_positive} "
            f"({self.prevalence:.1%}), cost_fp={self.cost_fp:g}, cost_fn={self.cost_fn:g}"
        ]
        lines += [f"  {p.describe()}" for p in self.points.values()]
        return "\n".join(lines)

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.summary()

    def to_html(self, path: str | None = None) -> str:
        """Render a self-contained HTML document (and write it if ``path`` given)."""
        from .report import _document

        html = _document("ml-xray — decision threshold report", threshold_section(self))
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(html)
        return html


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------


class ThresholdAnalysis:
    """Pick and validate a decision threshold for a binary classifier.

    Parameters
    ----------
    cost_fp, cost_fn : float
        Cost of a false positive / false negative for the ``min_cost``
        criterion (only their ratio matters for which threshold wins). With the
        default 1/1, ``min_cost`` minimises the error rate.
    min_recall : float, optional
        Adds a ``min_recall`` point: the highest-precision threshold whose
        recall is at least this.
    min_precision : float, optional
        Adds a ``min_precision`` point: the highest-recall threshold whose
        precision is at least this.
    n_bootstrap : int
        Bootstrap rounds for threshold intervals and out-of-bag metrics
        (0 disables; then only in-sample numbers are reported).
    seed : int
        Seed for the bootstrap.
    pos_label : optional
        The positive class (inferred for 0/1, bool and -1/1 labels).
    """

    def __init__(
        self,
        *,
        cost_fp: float = 1.0,
        cost_fn: float = 1.0,
        min_recall: float | None = None,
        min_precision: float | None = None,
        n_bootstrap: int = 200,
        seed: int = 0,
        pos_label=None,
    ) -> None:
        _check_costs(cost_fp, cost_fn)
        for name, value in (("min_recall", min_recall), ("min_precision", min_precision)):
            if value is not None and not (0.0 < value <= 1.0):
                raise ValueError(f"{name} must be in (0, 1], got {value!r}")
        if int(n_bootstrap) < 0:
            raise ValueError("n_bootstrap must be >= 0")
        self.cost_fp = float(cost_fp)
        self.cost_fn = float(cost_fn)
        self.min_recall = min_recall
        self.min_precision = min_precision
        self.n_bootstrap = int(n_bootstrap)
        self.seed = seed
        self.pos_label = pos_label
        self._report: ThresholdReport | None = None

    def _criteria(self) -> list[tuple[str, float | None]]:
        crit: list[tuple[str, float | None]] = [("f1", None), ("youden", None), ("min_cost", None)]
        if self.min_recall is not None:
            crit.append(("min_recall", float(self.min_recall)))
        if self.min_precision is not None:
            crit.append(("min_precision", float(self.min_precision)))
        return crit

    def fit(self, y_true, y_score) -> ThresholdAnalysis:
        """Analyse ``y_true`` against positive-class scores ``y_score``."""
        y01, pos_label = _as_binary(y_true, self.pos_label)
        score = _as_scores(y_score, y01.size)
        table = _table(y01, score, self.cost_fp, self.cost_fn)
        criteria = self._criteria()

        points: dict[str, OperatingPoint] = {}
        for name, target in criteria:
            idx = _select(table, name, target)
            if idx is None:
                points[name] = OperatingPoint(name, None, {}, target=target)
                continue
            thr = float(table["threshold"].iat[idx])
            points[name] = OperatingPoint(
                name,
                thr,
                _confusion_at(y01, score, thr, self.cost_fp, self.cost_fn),
                target=target,
            )

        probability_scores = bool(score.min() >= 0.0 and score.max() <= 1.0)
        if probability_scores:
            points["default_0.5"] = OperatingPoint(
                "default_0.5", 0.5, _confusion_at(y01, score, 0.5, self.cost_fp, self.cost_fn)
            )

        if self.n_bootstrap:
            self._bootstrap(y01, score, criteria, points)

        self._report = ThresholdReport(
            table=table,
            points=points,
            n=int(y01.size),
            n_positive=int(y01.sum()),
            pos_label=pos_label,
            cost_fp=self.cost_fp,
            cost_fn=self.cost_fn,
            probability_scores=probability_scores,
            _y01=y01,
            _score=score,
        )
        return self

    def _bootstrap(self, y01, score, criteria, points) -> None:
        rng = np.random.default_rng(self.seed)
        n = y01.size
        chosen: dict[str, list[float]] = {name: [] for name, _ in criteria}
        oob: dict[str, list[dict[str, float]]] = {name: [] for name, _ in criteria}
        default_oob: list[dict[str, float]] = []
        for _ in range(self.n_bootstrap):
            idx = rng.integers(0, n, n)
            in_bag = np.zeros(n, dtype=bool)
            in_bag[idx] = True
            out = ~in_bag
            yb, sb = y01[idx], score[idx]
            yo, so = y01[out], score[out]
            if yb.min() == yb.max() or yo.size == 0 or yo.min() == yo.max():
                continue
            tb = _table(yb, sb, self.cost_fp, self.cost_fn)
            for name, target in criteria:
                j = _select(tb, name, target)
                if j is None:
                    continue
                thr = float(tb["threshold"].iat[j])
                chosen[name].append(thr)
                oob[name].append(_confusion_at(yo, so, thr, self.cost_fp, self.cost_fn))
            if "default_0.5" in points:
                default_oob.append(_confusion_at(yo, so, 0.5, self.cost_fp, self.cost_fn))

        for name, target in criteria:
            p = points[name]
            p.n_bootstrap = len(chosen[name])
            if not chosen[name]:
                continue
            thr = np.asarray(chosen[name])
            finite = thr[np.isfinite(thr)]
            if finite.size:
                p.threshold_ci = (
                    float(np.percentile(finite, 2.5)),
                    float(np.percentile(finite, 97.5)),
                )
            p.oob = _mean_metrics(oob[name])
            metric = _CRITERION_METRIC[name]
            if p.feasible and metric in p.oob and np.isfinite(p.oob[metric]):
                p.optimism = float(p.metrics[metric] - p.oob[metric])
            if name == "min_recall":
                p.constraint_met_rate = float(
                    np.mean([m["recall"] >= target - 1e-12 for m in oob[name]])
                )
            elif name == "min_precision":
                p.constraint_met_rate = float(
                    np.mean(
                        [
                            np.isfinite(m["precision"]) and m["precision"] >= target - 1e-12
                            for m in oob[name]
                        ]
                    )
                )
        if default_oob:
            p = points["default_0.5"]
            p.n_bootstrap = len(default_oob)
            p.oob = _mean_metrics(default_oob)
            if np.isfinite(p.oob["f1"]):
                p.optimism = float(p.metrics["f1"] - p.oob["f1"])

    def report(self) -> ThresholdReport:
        """Return the :class:`ThresholdReport` from the last :meth:`fit`."""
        if self._report is None:
            raise RuntimeError("call fit(y_true, y_score) before report()")
        return self._report


def _mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    out = {}
    for m in METRICS:
        values = np.array([r[m] for r in rows], dtype=float)
        out[m] = float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")
    return out


def _fmt(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.3f}"


def _jsonable(value):
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


# --------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------

_SECTION_TEMPLATE = """<div class="summary">
  <span class="pill metric">n = {{ n }}</span>
  <span class="pill metric">positives: {{ n_positive }}
    ({{ "%.1f"|format(100 * prevalence) }}%)</span>
  <span class="pill metric">cost FP : FN =
    {{ "%g"|format(cost_fp) }} : {{ "%g"|format(cost_fn) }}</span>
</div>
<h2>Decision thresholds</h2>
<p class="subtitle">Predict positive when score &ge; threshold. Out-of-bag columns
re-tune the threshold on bootstrap samples and score it on the rows left out.</p>
<table>
  <thead><tr>
    <th>Criterion</th><th>Threshold</th><th>95% CI</th><th>Precision</th><th>Recall</th>
    <th>F1</th><th>Cost</th><th>Out-of-bag</th>
  </tr></thead>
  <tbody>
  {% for p in points %}
    <tr>
      <td class="col">{{ p.label }}</td>
      {% if p.feasible %}
      <td>{{ "%.4g"|format(p.threshold) }}</td>
      <td class="detail">{{ p.ci }}</td>
      <td>{{ p.precision }}</td><td>{{ p.recall }}</td><td>{{ p.f1 }}</td><td>{{ p.cost }}</td>
      <td class="detail">{{ p.oob }}</td>
      {% else %}
      <td colspan="7" class="neg">infeasible &mdash; no threshold reaches the target</td>
      {% endif %}
    </tr>
  {% endfor %}
  </tbody>
</table>
"""


def threshold_section(report: ThresholdReport) -> str:
    """Render a :class:`ThresholdReport` as an HTML body fragment."""
    from .report import _ENV

    template = _ENV.from_string(_SECTION_TEMPLATE)
    views = []
    for p in report.points.values():
        label = p.criterion if p.target is None else f"{p.criterion} = {p.target:g}"
        ci = "" if p.threshold_ci is None else f"[{p.threshold_ci[0]:.3g}, {p.threshold_ci[1]:.3g}]"
        oob = ""
        metric = _CRITERION_METRIC[p.criterion]
        if p.oob is not None:
            oob = f"{metric} {_fmt(p.oob.get(metric))}"
            if p.constraint_met_rate is not None:
                oob += f"; target held {p.constraint_met_rate:.0%}"
        views.append(
            {
                "label": label,
                "feasible": p.feasible,
                "threshold": p.threshold,
                "ci": ci,
                "precision": _fmt(p.metrics.get("precision")),
                "recall": _fmt(p.metrics.get("recall")),
                "f1": _fmt(p.metrics.get("f1")),
                "cost": _fmt(p.metrics.get("cost")),
                "oob": oob,
            }
        )
    return template.render(
        n=report.n,
        n_positive=report.n_positive,
        prevalence=report.prevalence,
        cost_fp=report.cost_fp,
        cost_fn=report.cost_fn,
        points=views,
    )
