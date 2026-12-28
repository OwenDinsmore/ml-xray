"""Is acting on the model worth it? Decision curve analysis (net benefit).

A classifier with a good AUC can still be useless — or harmful — as a basis for
action. Decision curve analysis (Vickers & Elkin, 2006) asks, for every
threshold probability ``t`` at which someone would act, whether acting on the
model beats the two default strategies: *act on everyone* ("treat all") and
*act on no one* ("treat none"). The threshold encodes the cost of a false
positive relative to a true positive: at ``t`` the exchange rate is
``t / (1 - t)`` false positives per true positive. The net benefit is::

    NB(t) = TP/n - FP/n * t / (1 - t)

measured in true positives per row, net of the harm of false positives.
:class:`DecisionCurve` answers, for predicted probabilities already scored on
an evaluation set:

- **Where is the model useful?** Net benefit with row-bootstrap confidence
  intervals across a threshold grid, the gain over the best default
  ``max(treat all, treat none)`` with a paired bootstrap test, and the
  contiguous threshold ranges where the model is significantly *useful* or
  significantly *harmful* (worse than a default — the usual sign of
  miscalibrated probabilities).
- **How big is the benefit in plain terms?** Standardised net benefit
  (``NB / prevalence``, the fraction of the maximum attainable) and net
  interventions avoided per 100 rows compared with acting on everyone.
- **Are the probabilities trustworthy at the thresholds that matter?** The net
  benefit the model *claims* if its probabilities were calibrated
  (``mean[(p - (1 - p) t/(1-t)) 1{p >= t}]``) against the observed one, and a
  cross-fitted cutoff check: if acting at a score cutoff other than ``t``
  (chosen on held-out folds) gives significantly more net benefit at exchange
  rate ``t``, the probabilities are miscalibrated there and the better cutoff
  is reported.
- **Which model is better where it matters?** With several models, a paired
  bootstrap comparison of their mean net-benefit gain over ``threshold_range``
  and the probability each one is best.
- **Is the model harmful for some group?** With ``groups``, per-group net
  benefit at ``key_thresholds`` against that group's own treat-all.

For case-control or otherwise resampled evaluation sets pass the population
``prevalence``: rows are re-weighted so net benefit refers to the population
(and the bootstrap is stratified by class).

The tool never trains anything; it only inspects predictions.

Example
-------
>>> from ml_xray.decision import DecisionCurve
>>> report = DecisionCurve(threshold_range=(0.05, 0.3)).fit(
...     y_true, {"v1": p_v1, "v2": p_v2}, groups=X_eval["site"]
... )
>>> print(report.summary())
>>> report.curves, report.ranges, report.comparison
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

__all__ = [
    "DecisionCurve",
    "DecisionCurveReport",
    "DecisionFinding",
    "net_benefit",
    "treat_all_net_benefit",
    "contiguous_ranges",
]


# --------------------------------------------------------------------------- #
# Closed-form helpers
# --------------------------------------------------------------------------- #


def _odds(thresholds: np.ndarray) -> np.ndarray:
    return thresholds / (1.0 - thresholds)


def net_benefit(
    y_true: Sequence[int] | np.ndarray,
    proba: Sequence[float] | np.ndarray,
    thresholds: Sequence[float] | np.ndarray | float,
    *,
    sample_weight: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Net benefit of acting when ``proba >= t`` for each threshold ``t``.

    ``NB(t) = (sum w y 1{p>=t} - t/(1-t) sum w (1-y) 1{p>=t}) / n``. With
    ``sample_weight`` (mean 1) rows are re-weighted, e.g. to a population
    prevalence.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(proba, dtype=float)
    t = np.atleast_1d(np.asarray(thresholds, dtype=float))
    r = np.ones_like(y) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    act = p[:, None] >= t[None, :]
    tp = (r * y) @ act
    fp = (r * (1 - y)) @ act
    return (tp - fp * _odds(t)) / len(y)


def treat_all_net_benefit(
    prevalence: float, thresholds: Sequence[float] | np.ndarray | float
) -> np.ndarray:
    """Net benefit of acting on everyone: ``prevalence - (1 - prevalence) t/(1-t)``."""
    t = np.atleast_1d(np.asarray(thresholds, dtype=float))
    return prevalence - (1 - prevalence) * _odds(t)


def contiguous_ranges(thresholds: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    """Collapse a boolean mask over a sorted grid into ``(lo, hi)`` threshold runs."""
    out: list[tuple[float, float]] = []
    start = None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append((float(thresholds[start]), float(thresholds[i - 1])))
            start = None
    if start is not None:
        out.append((float(thresholds[start]), float(thresholds[len(mask) - 1])))
    return out


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values (NaNs passed through)."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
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


def _boot_p(d: np.ndarray) -> np.ndarray:
    """Two-sided bootstrap p-value that the mean of ``d`` (axis 0) is zero."""
    b = d.shape[0]
    lo = (np.sum(d <= 0, axis=0) + 1) / (b + 1)
    hi = (np.sum(d >= 0, axis=0) + 1) / (b + 1)
    return np.minimum(1.0, 2 * np.minimum(lo, hi))


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if not math.isfinite(v) else v
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return [_jsonable(v) for v in x.tolist()]
    return x


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #


@dataclass
class DecisionFinding:
    """One actionable observation from the decision curve analysis."""

    severity: str  # "info" | "warning" | "error"
    kind: str
    message: str
    model: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            {
                "severity": self.severity,
                "kind": self.kind,
                "model": self.model,
                "message": self.message,
                "detail": self.detail,
            }
        )


@dataclass
class DecisionCurveReport:
    """Result of :meth:`DecisionCurve.fit`.

    Attributes
    ----------
    curves : DataFrame
        One row per (model, threshold): ``net_benefit`` with CI, ``treat_all``,
        ``gain`` over the best default with CI / p / BH q, ``standardized_nb``,
        ``interventions_avoided_per_100``, ``expected_nb`` (if calibrated) with
        the observed-minus-expected ``calibration_gap`` CI, the cross-fitted
        ``cv_net_benefit``, ``recal_gain`` with p / q and the ``best_cutoff``.
    ranges : DataFrame
        Contiguous threshold runs per model where it is significantly
        ``useful`` or ``harmful`` versus the best default.
    comparison : DataFrame
        Pairwise model comparison of the mean gain over ``threshold_range``.
    model_summary : DataFrame
        Per model: mean gain over the range with CI, P(best), max gain.
    groups : DataFrame or None
        Per (group, model, key threshold) net benefit versus the group's own
        defaults.
    findings : list of DecisionFinding
    """

    curves: pd.DataFrame
    ranges: pd.DataFrame
    comparison: pd.DataFrame
    model_summary: pd.DataFrame
    groups: pd.DataFrame | None
    findings: list[DecisionFinding]
    n: int
    n_events: int
    prevalence: float
    sample_prevalence: float
    threshold_range: tuple[float, float]
    confidence: float
    n_bootstrap: int

    @property
    def models(self) -> list[str]:
        return list(self.model_summary["model"])

    def useful_ranges(self, model: str | None = None) -> list[tuple[float, float]]:
        """Threshold runs where ``model`` (default: the first) is significantly useful."""
        model = model or self.models[0]
        r = self.ranges[(self.ranges["model"] == model) & (self.ranges["kind"] == "useful")]
        return list(zip(r["lo"].astype(float), r["hi"].astype(float)))

    def harmful_ranges(self, model: str | None = None) -> list[tuple[float, float]]:
        """Threshold runs where ``model`` is significantly worse than a default strategy."""
        model = model or self.models[0]
        r = self.ranges[(self.ranges["model"] == model) & (self.ranges["kind"] == "harmful")]
        return list(zip(r["lo"].astype(float), r["hi"].astype(float)))

    def at(self, threshold: float, model: str | None = None) -> pd.Series:
        """The ``curves`` row nearest to ``threshold`` for ``model``."""
        model = model or self.models[0]
        c = self.curves[self.curves["model"] == model]
        i = int(np.argmin(np.abs(c["threshold"].to_numpy() - threshold)))
        return c.iloc[i]

    # ------------------------------------------------------------------ text
    def summary(self) -> str:
        lo, hi = self.threshold_range
        pct = int(round(self.confidence * 100))
        lines = [
            f"Decision curve analysis: n={self.n}, events={self.n_events}, "
            f"prevalence={self.prevalence:.3f}"
            + (
                f" (sample {self.sample_prevalence:.3f}, re-weighted)"
                if abs(self.prevalence - self.sample_prevalence) > 1e-12
                else ""
            ),
            f"Threshold range of interest: {lo:.2f}-{hi:.2f}; {pct}% bootstrap CIs "
            f"(B={self.n_bootstrap}).",
        ]
        for _, row in self.model_summary.iterrows():
            m = row["model"]
            useful = ", ".join(f"{a:.2f}-{b:.2f}" for a, b in self.useful_ranges(m)) or "none"
            harmful = ", ".join(f"{a:.2f}-{b:.2f}" for a, b in self.harmful_ranges(m)) or "none"
            lines.append(
                f"- {m}: mean gain over best default {row['mean_gain']:+.4f} "
                f"[{row['mean_gain_lo']:+.4f}, {row['mean_gain_hi']:+.4f}] in range, "
                f"P(best)={row['p_best']:.2f}; useful at {useful}; harmful at {harmful}"
            )
        if self.findings:
            lines.append("Findings:")
            for f in self.findings:
                lines.append(f"  [{f.severity}] {f.message}")
        return "\n".join(lines)

    def to_markdown(self, max_rows: int = 12) -> str:
        pct = int(round(self.confidence * 100))
        out = ["## Decision curve analysis", ""]
        out.append(
            f"n = {self.n}, events = {self.n_events}, prevalence = {self.prevalence:.3f}; "
            f"threshold range {self.threshold_range[0]:.2f}-{self.threshold_range[1]:.2f}; "
            f"{pct}% bootstrap CIs."
        )
        out += [
            "",
            "| model | mean gain | CI | P(best) | useful | harmful |",
            "|---|---|---|---|---|---|",
        ]
        for _, row in self.model_summary.iterrows():
            m = row["model"]
            useful = ", ".join(f"{a:.2f}-{b:.2f}" for a, b in self.useful_ranges(m)) or "—"
            harmful = ", ".join(f"{a:.2f}-{b:.2f}" for a, b in self.harmful_ranges(m)) or "—"
            out.append(
                f"| {m} | {row['mean_gain']:+.4f} | [{row['mean_gain_lo']:+.4f}, "
                f"{row['mean_gain_hi']:+.4f}] | {row['p_best']:.2f} | {useful} | {harmful} |"
            )
        if self.findings:
            out += ["", "### Findings", ""]
            for f in self.findings[:max_rows]:
                out.append(f"- **{f.severity}** `{f.kind}` — {f.message}")
        return "\n".join(out) + "\n"

    def to_dict(self) -> dict[str, Any]:
        def frame(df: pd.DataFrame | None) -> list[dict[str, Any]] | None:
            if df is None:
                return None
            return [_jsonable(r) for r in df.to_dict(orient="records")]

        return _jsonable(
            {
                "n": self.n,
                "n_events": self.n_events,
                "prevalence": self.prevalence,
                "sample_prevalence": self.sample_prevalence,
                "threshold_range": list(self.threshold_range),
                "confidence": self.confidence,
                "n_bootstrap": self.n_bootstrap,
                "model_summary": frame(self.model_summary),
                "ranges": frame(self.ranges),
                "comparison": frame(self.comparison),
                "curves": frame(self.curves),
                "groups": frame(self.groups),
                "findings": [f.to_dict() for f in self.findings],
            }
        )

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    # ------------------------------------------------------------------ plot
    def plot(self, ax: Any = None, *, ci: bool = True, ylim_floor: float | None = None) -> Any:
        """Matplotlib decision curve: models, treat all, treat none (``matplotlib`` needed)."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4.5))
        first = self.curves[self.curves["model"] == self.models[0]]
        t = first["threshold"].to_numpy()
        ax.plot(t, first["treat_all"], color="0.5", lw=1, label="treat all")
        ax.axhline(0.0, color="0.2", lw=1, ls="--", label="treat none")
        for m in self.models:
            c = self.curves[self.curves["model"] == m]
            (line,) = ax.plot(c["threshold"], c["net_benefit"], lw=1.8, label=m)
            if ci:
                ax.fill_between(
                    c["threshold"], c["nb_lo"], c["nb_hi"], color=line.get_color(), alpha=0.15
                )
        lo, hi = self.threshold_range
        ax.axvspan(lo, hi, color="0.9", zorder=0)
        floor = ylim_floor if ylim_floor is not None else -0.05 * max(self.prevalence, 1e-3)
        ax.set_ylim(floor, max(self.prevalence, float(self.curves["nb_hi"].max())) * 1.05)
        ax.set_xlabel("threshold probability")
        ax.set_ylabel("net benefit")
        ax.legend(frameon=False, fontsize=8)
        return ax


# --------------------------------------------------------------------------- #
# Analyzer
# --------------------------------------------------------------------------- #


class DecisionCurve:
    """Decision curve analysis for one or more binary probability models.

    Parameters
    ----------
    thresholds : sequence of float, optional
        Threshold grid in (0, 1). Default ``0.01, 0.02, ..., 0.99``.
    threshold_range : (float, float), optional
        Clinically / operationally relevant thresholds, used for the model
        summary, model comparison and range findings. Default: the whole grid.
    key_thresholds : sequence of float, optional
        Thresholds reported per group. Default: up to five grid points spread
        over ``threshold_range``.
    prevalence : float, optional
        Population prevalence for case-control / resampled evaluation sets.
        Rows are re-weighted so that net benefit refers to this prevalence.
    n_bootstrap : int
        Row-bootstrap replicates (stratified by class when ``prevalence`` is
        given). Paired across models and thresholds. Memory is
        ``O(n_bootstrap x n)`` (about 400 MB for 1000 x 50k rows).
    confidence : float
        Confidence level of the reported intervals.
    alpha : float
        Significance level for findings (BH-adjusted across thresholds).
    n_folds : int
        Folds for the cross-fitted cutoff (miscalibration) check; ``0`` disables.
    min_group_size : int
        Groups smaller than this are skipped.
    min_events : int
        Fewer positives than this triggers a ``few_events`` warning.
    random_state : int, optional
    """

    def __init__(
        self,
        thresholds: Sequence[float] | np.ndarray | None = None,
        *,
        threshold_range: tuple[float, float] | None = None,
        key_thresholds: Sequence[float] | None = None,
        prevalence: float | None = None,
        n_bootstrap: int = 1000,
        confidence: float = 0.95,
        alpha: float = 0.05,
        n_folds: int = 5,
        min_group_size: int = 50,
        min_events: int = 20,
        random_state: int | None = 0,
    ) -> None:
        grid = (
            np.round(np.arange(1, 100) / 100.0, 10)
            if thresholds is None
            else np.unique(np.asarray(thresholds, dtype=float))
        )
        if grid.size == 0 or np.any(~np.isfinite(grid)) or grid.min() <= 0 or grid.max() >= 1:
            raise ValueError("thresholds must be a non-empty set of values in (0, 1)")
        self.thresholds = grid
        if threshold_range is not None:
            lo, hi = map(float, threshold_range)
            if not 0 < lo <= hi < 1:
                raise ValueError("threshold_range must satisfy 0 < lo <= hi < 1")
            if not np.any((grid >= lo) & (grid <= hi)):
                raise ValueError("threshold_range contains no grid thresholds")
            self.threshold_range = (lo, hi)
        else:
            self.threshold_range = (float(grid.min()), float(grid.max()))
        self.key_thresholds = None if key_thresholds is None else [float(k) for k in key_thresholds]
        if self.key_thresholds is not None and any(not 0 < k < 1 for k in self.key_thresholds):
            raise ValueError("key_thresholds must be in (0, 1)")
        if prevalence is not None and not 0 < prevalence < 1:
            raise ValueError("prevalence must be in (0, 1)")
        self.prevalence = prevalence
        if n_bootstrap < 50:
            raise ValueError("n_bootstrap must be >= 50")
        if not 0 < confidence < 1:
            raise ValueError("confidence must be in (0, 1)")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if n_folds == 1 or n_folds < 0:
            raise ValueError("n_folds must be 0 (disabled) or >= 2")
        self.n_bootstrap = int(n_bootstrap)
        self.confidence = float(confidence)
        self.alpha = float(alpha)
        self.n_folds = int(n_folds)
        self.min_group_size = int(min_group_size)
        self.min_events = int(min_events)
        self.random_state = random_state

    # ------------------------------------------------------------- validation
    @staticmethod
    def _models(proba: Any, n: int | None) -> dict[str, np.ndarray]:
        if isinstance(proba, pd.DataFrame):
            models = {str(c): proba[c].to_numpy() for c in proba.columns}
        elif isinstance(proba, Mapping):
            models = {str(k): np.asarray(v) for k, v in proba.items()}
        else:
            arr = np.asarray(proba)
            if arr.ndim == 2 and arr.shape[1] == 2:
                arr = arr[:, 1]
            if arr.ndim != 1:
                raise ValueError(
                    "proba must be 1-D positive-class probabilities, an (n, 2) array, "
                    "a dict of name -> probabilities or a DataFrame of model columns"
                )
            models = {"model": arr}
        if not models:
            raise ValueError("no models given")
        out = {}
        for k, v in models.items():
            v = np.asarray(v, dtype=float).ravel()
            if n is not None and len(v) != n:
                raise ValueError(f"proba for {k!r} has {len(v)} rows, y_true has {n}")
            if not np.all(np.isfinite(v)):
                raise ValueError(f"proba for {k!r} contains non-finite values")
            if v.min() < 0 or v.max() > 1:
                raise ValueError(f"proba for {k!r} must be probabilities in [0, 1]")
            out[k] = v
        return out

    @staticmethod
    def _labels(y_true: Any, pos_label: Any) -> np.ndarray:
        y = np.asarray(y_true).ravel()
        if pd.isna(pd.Series(y)).any():
            raise ValueError("y_true contains missing values")
        if pos_label is not None:
            return (y == pos_label).astype(float)
        vals = set(pd.unique(pd.Series(y)).tolist())
        if not vals <= {0, 1}:
            raise ValueError(
                f"y_true must be binary 0/1 (got {sorted(map(str, vals))[:5]}); pass pos_label"
            )
        return y.astype(float)

    # -------------------------------------------------------------------- fit
    def fit(
        self,
        y_true: Sequence[Any] | np.ndarray | pd.Series,
        proba: Any,
        *,
        groups: Sequence[Any] | np.ndarray | pd.Series | None = None,
        pos_label: Any = None,
    ) -> DecisionCurveReport:
        """Run the analysis on scored predictions.

        Parameters
        ----------
        y_true : array-like of 0/1 (or any labels with ``pos_label``)
        proba : array-like, (n, 2) array, dict of name -> array or DataFrame
            Predicted probability of the positive class, per model.
        groups : array-like, optional
            Group label per row for the per-group harm check.
        pos_label : optional
            Label treated as positive.
        """
        y = self._labels(y_true, pos_label)
        n = len(y)
        if n < 10:
            raise ValueError("need at least 10 rows")
        n_pos = int(y.sum())
        if n_pos == 0 or n_pos == n:
            raise ValueError("y_true must contain both classes")
        models = self._models(proba, n)
        names = list(models)
        t = self.thresholds
        T = len(t)
        w = _odds(t)
        rng = np.random.default_rng(self.random_state)

        sample_prev = n_pos / n
        if self.prevalence is None:
            r = np.ones(n)
            prev = sample_prev
        else:
            prev = self.prevalence
            r = np.where(y == 1, prev / sample_prev, (1 - prev) / (1 - sample_prev))
        ry, rn = r * y, r * (1 - y)

        # Bootstrap counts (B x n), stratified by class when re-weighting.
        W = self._boot_counts(y, rng)
        B = W.shape[0]
        a = (1 - self.confidence) / 2

        all_obs = (ry.sum() - rn.sum() * w) / n
        all_boot = (W @ ry)[:, None] / n - (W @ rn)[:, None] * w[None, :] / n
        default_obs = np.maximum(all_obs, 0.0)
        default_boot = np.maximum(all_boot, 0.0)

        in_range = (t >= self.threshold_range[0]) & (t <= self.threshold_range[1])
        t_rng = t[in_range]
        width = t_rng[-1] - t_rng[0]

        def range_mean(curve: np.ndarray) -> np.ndarray:
            # Mean over the range (trapezoid / width, or plain value at one point).
            c = curve[..., in_range]
            if width <= 0:
                return c[..., 0]
            return np.sum((c[..., 1:] + c[..., :-1]) * np.diff(t_rng), axis=-1) / (2 * width)

        frames = []
        gains_boot: dict[str, np.ndarray] = {}
        mean_gain_boot: dict[str, np.ndarray] = {}
        findings: list[DecisionFinding] = []
        range_rows = []
        summary_rows = []

        for name in names:
            p = models[name]
            act = p[:, None] >= t[None, :]
            A1 = ry[:, None] * act
            A0 = rn[:, None] * act
            nb = (A1.sum(0) - A0.sum(0) * w) / n
            nb_boot = (W @ A1 - (W @ A0) * w[None, :]) / n
            gain = nb - default_obs
            gain_boot = nb_boot - default_boot
            gains_boot[name] = gain_boot
            g_p = _boot_p(gain_boot)
            g_q = _bh(g_p)
            if self.prevalence is None:
                ex = ((p[:, None] - (1 - p[:, None]) * w[None, :]) * act).sum(0) / n
                ex_contrib = (p[:, None] - (1 - p[:, None]) * w[None, :]) * act
                gap_boot = nb_boot - (W @ ex_contrib) / n
                gap = nb - ex
                gap_lo, gap_hi = np.quantile(gap_boot, [a, 1 - a], axis=0)
                gap_q = _bh(_boot_p(gap_boot))
            else:
                ex = gap = gap_lo = gap_hi = gap_q = np.full(T, np.nan)

            cv_nb, rec_gain, rec_p, best_cut = self._cutoff_check(y, r, p, rng)
            rec_q = _bh(rec_p)

            nb_lo, nb_hi = np.quantile(nb_boot, [a, 1 - a], axis=0)
            g_lo, g_hi = np.quantile(gain_boot, [a, 1 - a], axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                avoided = (nb - all_obs) / w * 100.0
            frames.append(
                pd.DataFrame(
                    {
                        "model": name,
                        "threshold": t,
                        "net_benefit": nb,
                        "nb_lo": nb_lo,
                        "nb_hi": nb_hi,
                        "treat_all": all_obs,
                        "treat_none": 0.0,
                        "gain": gain,
                        "gain_lo": g_lo,
                        "gain_hi": g_hi,
                        "gain_p": g_p,
                        "gain_q": g_q,
                        "standardized_nb": nb / prev,
                        "interventions_avoided_per_100": avoided,
                        "act_rate": (r[:, None] * act).sum(0) / n,
                        "expected_nb": ex,
                        "calibration_gap": gap,
                        "calibration_gap_lo": gap_lo,
                        "calibration_gap_hi": gap_hi,
                        "calibration_gap_q": gap_q,
                        "cv_net_benefit": cv_nb,
                        "recal_gain": rec_gain,
                        "recal_p": rec_p,
                        "recal_q": rec_q,
                        "best_cutoff": best_cut,
                    }
                )
            )

            sig = g_q < self.alpha
            useful = sig & (gain > 0)
            harmful = sig & (gain < 0)
            for kind, mask in (("useful", useful), ("harmful", harmful)):
                for lo, hi in contiguous_ranges(t, mask):
                    range_rows.append({"model": name, "kind": kind, "lo": lo, "hi": hi})

            mg_boot = range_mean(gain_boot)
            mean_gain_boot[name] = mg_boot
            mg = float(range_mean(gain))
            mg_lo, mg_hi = np.quantile(mg_boot, [a, 1 - a])
            i_max = int(np.argmax(np.where(in_range, gain, -np.inf)))
            summary_rows.append(
                {
                    "model": name,
                    "mean_gain": mg,
                    "mean_gain_lo": float(mg_lo),
                    "mean_gain_hi": float(mg_hi),
                    "mean_gain_p": float(_boot_p(mg_boot[:, None])[0]),
                    "max_gain": float(gain[i_max]),
                    "max_gain_threshold": float(t[i_max]),
                    "useful_share_of_range": float(useful[in_range].mean()),
                    "harmful_share_of_range": float(harmful[in_range].mean()),
                }
            )
            findings += self._model_findings(
                name, t, in_range, useful, harmful, gain, all_obs, gap, gap_q, rec_gain, rec_q,
                best_cut, mg, mg_lo, mg_hi,
            )  # fmt: skip

        curves = pd.concat(frames, ignore_index=True)
        ranges = pd.DataFrame(range_rows, columns=["model", "kind", "lo", "hi"])
        model_summary = pd.DataFrame(summary_rows)

        # P(best) on the range-mean gain, ties split.
        stack = np.column_stack([mean_gain_boot[m] for m in names])
        best = stack == stack.max(axis=1, keepdims=True)
        model_summary["p_best"] = (best / best.sum(axis=1, keepdims=True)).mean(axis=0)

        comp_rows = []
        for i, m1 in enumerate(names):
            for m2 in names[i + 1 :]:
                d = mean_gain_boot[m1] - mean_gain_boot[m2]
                d_obs = float(
                    model_summary.loc[model_summary.model == m1, "mean_gain"].iloc[0]
                    - model_summary.loc[model_summary.model == m2, "mean_gain"].iloc[0]
                )
                pt = gains_boot[m1] - gains_boot[m2]
                pt_q = _bh(_boot_p(pt))
                c1 = curves[curves.model == m1]["net_benefit"].to_numpy()
                c2 = curves[curves.model == m2]["net_benefit"].to_numpy()
                comp_rows.append(
                    {
                        "model_a": m1,
                        "model_b": m2,
                        "mean_diff": d_obs,
                        "diff_lo": float(np.quantile(d, a)),
                        "diff_hi": float(np.quantile(d, 1 - a)),
                        "p_value": float(_boot_p(d[:, None])[0]),
                        "a_better_share": float(((pt_q < self.alpha) & (c1 > c2))[in_range].mean()),
                        "b_better_share": float(((pt_q < self.alpha) & (c2 > c1))[in_range].mean()),
                    }
                )
        comparison = pd.DataFrame(
            comp_rows,
            columns=[
                "model_a",
                "model_b",
                "mean_diff",
                "diff_lo",
                "diff_hi",
                "p_value",
                "a_better_share",
                "b_better_share",
            ],
        )
        if len(comparison):
            comparison["q_value"] = _bh(comparison["p_value"].to_numpy())
            for _, row in comparison.iterrows():
                if row["q_value"] < self.alpha:
                    win, lose = (
                        (row["model_a"], row["model_b"])
                        if row["mean_diff"] > 0
                        else (row["model_b"], row["model_a"])
                    )
                    findings.append(
                        DecisionFinding(
                            "info",
                            "model_better",
                            f"{win} gives more net benefit than {lose} over thresholds "
                            f"{self.threshold_range[0]:.2f}-{self.threshold_range[1]:.2f} "
                            f"(mean diff {abs(row['mean_diff']):.4f}, q={row['q_value']:.3g}).",
                            model=win,
                            detail={"other": lose, "mean_diff": abs(row["mean_diff"])},
                        )
                    )
        else:
            comparison["q_value"] = pd.Series(dtype=float)

        group_df = None
        if groups is not None:
            group_df, gf = self._group_check(y, r, models, groups, rng)
            findings += gf

        if n_pos < self.min_events or (n - n_pos) < self.min_events:
            findings.insert(
                0,
                DecisionFinding(
                    "warning",
                    "few_events",
                    f"Only {min(n_pos, n - n_pos)} rows in the minority class; net benefit "
                    "intervals are wide and ranges may be missed.",
                    detail={"n_events": n_pos, "n": n},
                ),
            )

        order = {"error": 0, "warning": 1, "info": 2}
        findings.sort(key=lambda f: order.get(f.severity, 3))
        return DecisionCurveReport(
            curves=curves,
            ranges=ranges,
            comparison=comparison,
            model_summary=model_summary,
            groups=group_df,
            findings=findings,
            n=n,
            n_events=n_pos,
            prevalence=float(prev),
            sample_prevalence=float(sample_prev),
            threshold_range=self.threshold_range,
            confidence=self.confidence,
            n_bootstrap=B,
        )

    # ---------------------------------------------------------------- helpers
    def _boot_counts(self, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = len(y)
        B = self.n_bootstrap
        W = np.zeros((B, n))
        if self.prevalence is None:
            for b in range(B):
                W[b] = np.bincount(rng.integers(0, n, n), minlength=n)
        else:
            pos = np.flatnonzero(y == 1)
            neg = np.flatnonzero(y == 0)
            for b in range(B):
                idx = np.concatenate(
                    [
                        pos[rng.integers(0, len(pos), len(pos))],
                        neg[rng.integers(0, len(neg), len(neg))],
                    ]
                )
                W[b] = np.bincount(idx, minlength=n)
        return W

    def _choose_cutoffs(self, y: np.ndarray, r: np.ndarray, p: np.ndarray) -> np.ndarray:
        """For each exchange rate t, the grid cutoff maximising NB_t (ties -> nearest t)."""
        t = self.thresholds
        w = _odds(t)
        act = p[:, None] >= t[None, :]  # rows x cutoffs
        b1 = (r * y) @ act
        b0 = (r * (1 - y)) @ act
        score = b1[None, :] - w[:, None] * b0[None, :]  # exchange rate x cutoff
        score = score - 1e-9 * np.abs(t[None, :] - t[:, None]) * max(1.0, float(np.sum(r)))
        return t[np.argmax(score, axis=1)]

    _N_MC = 2000
    _MC_MAX_ROWS = 1500

    def _sample_scale(self, p: np.ndarray, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Map population-scale probabilities to the evaluation sample's class mix."""
        if self.prevalence is None:
            return p
        sp = y.mean()
        k = (sp / (1 - sp)) / (self.prevalence / (1 - self.prevalence))
        pc = np.clip(p, 1e-12, 1 - 1e-12)
        odds = pc / (1 - pc) * k
        return odds / (1 + odds)

    def _cutoff_check(
        self, y: np.ndarray, r: np.ndarray, p: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t = self.thresholds
        T = len(t)
        n = len(y)
        w = _odds(t)
        best = self._choose_cutoffs(y, r, p)
        nan = np.full(T, np.nan)
        if self.n_folds == 0 or min(y.sum(), n - y.sum()) < self.n_folds:
            return nan, nan, nan, best
        from sklearn.model_selection import StratifiedKFold

        skf = StratifiedKFold(
            n_splits=self.n_folds, shuffle=True, random_state=int(rng.integers(0, 2**31 - 1))
        )
        per_row = r[:, None] * (y[:, None] - (1 - y[:, None]) * w[None, :])  # n x T
        cv_act = np.zeros((n, T), dtype=bool)
        for tr, te in skf.split(np.zeros(n), y.astype(int)):
            cut = self._choose_cutoffs(y[tr], r[tr], p[tr])
            cv_act[te] = p[te, None] >= cut[None, :]
        base_act = p[:, None] >= t[None, :]
        cv = per_row * cv_act
        mean = (cv - per_row * base_act).mean(0)

        # Null: the probabilities are calibrated. Rows the cross-fitted rule adds (+1) or
        # drops (-1) relative to acting at p >= t then have y ~ Bernoulli(p) (on the sample
        # scale when re-weighting), so the gain's null distribution is simulated exactly
        # for few affected rows and moment-matched (normal) for many. Expected gain <= 0.
        p0 = self._sample_scale(p, y, r)
        pval = np.ones(T)
        for j in range(T):
            sign = cv_act[:, j].astype(int) - base_act[:, j].astype(int)
            idx = np.flatnonzero(sign)
            if idx.size == 0:
                continue
            coef = sign[idx] * r[idx] / n  # gain = sum coef * (y (1 + w) - w)
            pj = p0[idx]
            if idx.size <= self._MC_MAX_ROWS:
                sims = rng.random((self._N_MC, idx.size)) < pj[None, :]
                null = (sims * (1 + w[j]) - w[j]) @ coef
                pval[j] = (1 + np.sum(null >= mean[j] - 1e-15)) / (self._N_MC + 1)
            else:
                mu = float(np.sum(coef * (pj * (1 + w[j]) - w[j])))
                sd = float(np.sqrt(np.sum(coef**2 * (1 + w[j]) ** 2 * pj * (1 - pj))))
                pval[j] = float(norm.sf((mean[j] - mu) / sd)) if sd > 0 else 1.0
        return cv.mean(0), mean, pval, best

    def _model_findings(
        self,
        name: str,
        t: np.ndarray,
        in_range: np.ndarray,
        useful: np.ndarray,
        harmful: np.ndarray,
        gain: np.ndarray,
        all_obs: np.ndarray,
        gap: np.ndarray,
        gap_q: np.ndarray,
        rec_gain: np.ndarray,
        rec_q: np.ndarray,
        best_cut: np.ndarray,
        mg: float,
        mg_lo: float,
        mg_hi: float,
    ) -> list[DecisionFinding]:
        out: list[DecisionFinding] = []
        lo_r, hi_r = self.threshold_range
        fmt = ", ".join

        h = harmful & in_range
        if h.any():
            runs = contiguous_ranges(t, h)
            i = int(np.argmin(np.where(h, gain, np.inf)))
            default = "treat all" if all_obs[i] > 0 else "treat none"
            out.append(
                DecisionFinding(
                    "error",
                    "harmful",
                    f"{name} is significantly worse than {default} at thresholds "
                    f"{fmt(f'{a:.2f}-{b:.2f}' for a, b in runs)} (worst {gain[i]:+.4f} at "
                    f"t={t[i]:.2f}); acting on it there costs net benefit — check calibration.",
                    model=name,
                    detail={"ranges": runs, "worst_gain": gain[i], "worst_threshold": t[i]},
                )
            )
        u = useful & in_range
        if u.any():
            runs = contiguous_ranges(t, u)
            out.append(
                DecisionFinding(
                    "info",
                    "useful",
                    f"{name} beats both default strategies at thresholds "
                    f"{fmt(f'{a:.2f}-{b:.2f}' for a, b in runs)} "
                    f"(mean gain {mg:+.4f} [{mg_lo:+.4f}, {mg_hi:+.4f}] "
                    f"over {lo_r:.2f}-{hi_r:.2f}).",
                    model=name,
                    detail={"ranges": runs, "mean_gain": mg},
                )
            )
        else:
            out.append(
                DecisionFinding(
                    "warning",
                    "not_useful",
                    f"{name} never significantly beats treat-all / treat-none in "
                    f"{lo_r:.2f}-{hi_r:.2f} (mean gain {mg:+.4f} [{mg_lo:+.4f}, {mg_hi:+.4f}]).",
                    model=name,
                    detail={"mean_gain": mg},
                )
            )
        if np.isfinite(gap_q).any():
            over = in_range & (gap_q < self.alpha) & (gap < 0)
            if over.any():
                i = int(np.argmin(np.where(over, gap, np.inf)))
                out.append(
                    DecisionFinding(
                        "warning",
                        "overstated_benefit",
                        f"{name}'s probabilities promise more net benefit than observed at "
                        f"{over.sum()} thresholds in range (largest shortfall {gap[i]:+.4f} at "
                        f"t={t[i]:.2f}) — the model is over-confident where decisions are made.",
                        model=name,
                        detail={"n_thresholds": int(over.sum()), "worst_gap": gap[i]},
                    )
                )
        if np.isfinite(rec_q).any():
            rec = in_range & (rec_q < self.alpha) & (rec_gain > 0)
            if rec.any():
                i = int(np.argmax(np.where(rec, rec_gain, -np.inf)))
                out.append(
                    DecisionFinding(
                        "warning",
                        "miscalibrated_cutoff",
                        f"At t={t[i]:.2f}, acting when {name}'s score >= {best_cut[i]:.2f} "
                        f"instead of >= {t[i]:.2f} gains {rec_gain[i]:+.4f} net benefit "
                        f"(cross-fitted; {rec.sum()} thresholds affected) — recalibrate the "
                        "probabilities or use the shifted cutoff.",
                        model=name,
                        detail={
                            "threshold": t[i],
                            "better_cutoff": best_cut[i],
                            "gain": rec_gain[i],
                            "n_thresholds": int(rec.sum()),
                        },
                    )
                )
        return out

    def _key_thresholds(self) -> np.ndarray:
        t = self.thresholds
        if self.key_thresholds is not None:
            return np.array(sorted(set(self.key_thresholds)))
        cand = t[(t >= self.threshold_range[0]) & (t <= self.threshold_range[1])]
        if len(cand) <= 5:
            return cand
        return cand[np.unique(np.linspace(0, len(cand) - 1, 5).round().astype(int))]

    def _group_check(
        self,
        y: np.ndarray,
        r: np.ndarray,
        models: dict[str, np.ndarray],
        groups: Any,
        rng: np.random.Generator,
    ) -> tuple[pd.DataFrame, list[DecisionFinding]]:
        g = pd.Series(np.asarray(groups, dtype=object).ravel())
        if len(g) != len(y):
            raise ValueError(f"groups has {len(g)} rows, y_true has {len(y)}")
        g = g.where(g.notna(), "<missing>").astype(str)
        kt = self._key_thresholds()
        w = _odds(kt)
        a = (1 - self.confidence) / 2
        B = min(self.n_bootstrap, 500)
        rows = []
        findings: list[DecisionFinding] = []
        for level, idx in g.groupby(g).groups.items():
            idx = np.asarray(list(idx), dtype=int)
            m = len(idx)
            yg, rg = y[idx], r[idx]
            if m < self.min_group_size or yg.sum() == 0:
                continue
            Wg = np.zeros((B, m))
            for b in range(B):
                Wg[b] = np.bincount(rng.integers(0, m, m), minlength=m)
            ry, rn = rg * yg, rg * (1 - yg)
            all_g = (ry.sum() - rn.sum() * w) / m
            all_b = (Wg @ ry)[:, None] / m - (Wg @ rn)[:, None] * w[None, :] / m
            for name, p in models.items():
                act = p[idx, None] >= kt[None, :]
                A1, A0 = ry[:, None] * act, rn[:, None] * act
                nb = (A1.sum(0) - A0.sum(0) * w) / m
                nb_b = (Wg @ A1 - (Wg @ A0) * w[None, :]) / m
                gain = nb - np.maximum(all_g, 0)
                gain_b = nb_b - np.maximum(all_b, 0)
                lo, hi = np.quantile(gain_b, [a, 1 - a], axis=0)
                pv = _boot_p(gain_b)
                for j, tk in enumerate(kt):
                    rows.append(
                        {
                            "group": level,
                            "model": name,
                            "threshold": float(tk),
                            "n": m,
                            "events": int(yg.sum()),
                            "net_benefit": nb[j],
                            "treat_all": all_g[j],
                            "gain": gain[j],
                            "gain_lo": lo[j],
                            "gain_hi": hi[j],
                            "p_value": pv[j],
                        }
                    )
        cols = [
            "group",
            "model",
            "threshold",
            "n",
            "events",
            "net_benefit",
            "treat_all",
            "gain",
            "gain_lo",
            "gain_hi",
            "p_value",
        ]
        df = pd.DataFrame(rows, columns=cols)
        if len(df):
            df["q_value"] = _bh(df["p_value"].to_numpy())
            harm = df[(df["q_value"] < self.alpha) & (df["gain"] < 0)]
            for (level, name), sub in harm.groupby(["group", "model"]):
                ts = ", ".join(f"{x:.2f}" for x in sub["threshold"])
                findings.append(
                    DecisionFinding(
                        "warning",
                        "group_harm",
                        f"In group {level!r}, acting on {name} is significantly worse than "
                        f"that group's best default at t={ts} (worst gain "
                        f"{sub['gain'].min():+.4f}).",
                        model=name,
                        detail={"group": level, "thresholds": list(sub["threshold"])},
                    )
                )
        else:
            df["q_value"] = pd.Series(dtype=float)
        return df, findings
