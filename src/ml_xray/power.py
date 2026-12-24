"""Is the evaluation set big enough? Precision, power and sample size for metrics.

A test set of 300 rows gives an accuracy with a ±5-point confidence interval; a
slice of 40 rows gives one of ±15. Two models that differ by one point cannot
be told apart on a few thousand rows unless their errors are highly
correlated. :class:`EvaluationPower` answers, for predictions already scored on
an evaluation set:

- **How precise is each metric?** Confidence interval and half-width for
  accuracy (Wilson), recall / precision / F-independent rates (Wilson on their
  *effective* denominator, i.e. positives or predicted positives), ROC-AUC
  (Hanley-McNeil standard error) and, for regression, MAE / RMSE (normal
  approximation; RMSE by the delta method on the MSE).
- **How many rows would be needed?** For a target CI half-width, the required
  number of evaluation rows per metric, assuming the observed rates and class
  mix stay the same (for recall this counts total rows at the observed
  prevalence, not just positives).
- **What difference could be detected?** The minimum detectable difference
  (MDD) in accuracy / MAE between two models at the chosen ``alpha`` and
  ``power``. With a second model's predictions the paired per-row loss
  difference is used (so correlated errors buy power), together with the
  observed difference, its paired test and the rows needed to detect
  ``target_difference``. Without a second model a planning bound assuming
  independent errors is reported.
- **Which slices are too small to trust?** With ``groups``, each slice's
  support, metric, half-width and the rows it would need; slices whose
  half-width exceeds the target are flagged.

The tool never trains anything; it only inspects predictions.

Example
-------
>>> from ml_xray.power import EvaluationPower
>>> report = EvaluationPower(target_half_width=0.02).fit(
...     y_true, y_pred, proba=p, groups=X_eval["region"], y_pred_b=pred_v2
... )
>>> print(report.summary())
>>> report.metrics, report.slices.head()
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, t

__all__ = [
    "EvaluationPower",
    "PowerReport",
    "PowerFinding",
    "wilson_interval",
    "required_n_proportion",
    "minimum_detectable_difference",
    "required_n_difference",
    "paired_power",
    "hanley_mcneil_se",
]


# --------------------------------------------------------------------------- #
# Closed-form helpers
# --------------------------------------------------------------------------- #


def _z(confidence: float) -> float:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    return float(norm.ppf(0.5 + confidence / 2))


def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion ``k / n``."""
    if n <= 0:
        return (float("nan"), float("nan"))
    z = _z(confidence)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return (float(lo), float(hi))


def required_n_proportion(p: float, half_width: float, confidence: float = 0.95) -> int:
    """Rows needed for a normal-approximation CI of ``±half_width`` on a rate ``p``.

    ``p`` is clipped to ``[0.5 / n_guess, ...]`` implicitly by flooring the
    variance at that of ``p = 0.01`` so rates of exactly 0 or 1 don't claim a
    single row is enough.
    """
    if not half_width > 0:
        raise ValueError("half_width must be > 0")
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")
    var = max(p * (1 - p), 0.01 * 0.99)
    z = _z(confidence)
    return int(math.ceil(z * z * var / (half_width * half_width)))


def minimum_detectable_difference(
    sd: float, n: int, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Smallest true mean difference a two-sided level-``alpha`` test detects
    with probability ``power``, for ``n`` paired rows whose per-row difference
    has standard deviation ``sd``."""
    if n <= 0:
        return float("nan")
    _check_alpha_power(alpha, power)
    return float((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * sd / math.sqrt(n))


def required_n_difference(delta: float, sd: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Paired rows needed to detect a true mean difference ``delta``."""
    if delta == 0:
        raise ValueError("delta must be non-zero")
    _check_alpha_power(alpha, power)
    k = (norm.ppf(1 - alpha / 2) + norm.ppf(power)) * sd / abs(delta)
    return max(2, int(math.ceil(k * k)))


def paired_power(delta: float, sd: float, n: int, alpha: float = 0.05) -> float:
    """Power of a two-sided level-``alpha`` z-test to detect mean difference
    ``delta`` with ``n`` paired rows (per-row sd ``sd``)."""
    if n <= 0 or sd <= 0:
        return float("nan")
    za = norm.ppf(1 - alpha / 2)
    shift = abs(delta) * math.sqrt(n) / sd
    return float(norm.cdf(shift - za) + norm.cdf(-shift - za))


def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    """Hanley & McNeil (1982) standard error of ROC-AUC."""
    if n_pos <= 0 or n_neg <= 0:
        return float("nan")
    q1 = auc / (2 - auc)
    q2 = 2 * auc * auc / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc * auc) + (n_neg - 1) * (q2 - auc * auc)) / (
        n_pos * n_neg
    )
    return float(math.sqrt(max(var, 0.0)))


def _check_alpha_power(alpha: float, power: float) -> None:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if not 0 < power < 1:
        raise ValueError("power must be in (0, 1)")


def _auc(y: np.ndarray, score: np.ndarray) -> float:
    """Tie-aware Mann-Whitney ROC-AUC for binary ``y`` in {0, 1}."""
    from scipy.stats import rankdata

    ranks = rankdata(score)
    n_pos = int(y.sum())
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# --------------------------------------------------------------------------- #
# Report objects
# --------------------------------------------------------------------------- #


@dataclass
class PowerFinding:
    """One issue surfaced by :class:`EvaluationPower`.

    ``severity`` is ``"error"`` for issues that fail :attr:`PowerReport.ok`
    and ``"warning"`` for issues worth a look that don't.
    """

    kind: str
    severity: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "message": self.message,
            "details": _jsonable(self.details),
        }


@dataclass
class PowerReport:
    """Result of :meth:`EvaluationPower.fit`.

    Attributes
    ----------
    task : "classification" or "regression".
    n : evaluation rows used.
    metrics : one row per metric — ``metric, value, n_effective, ci_low,
        ci_high, half_width, target_half_width, required_n, adequate``.
    comparison : dict describing the two-model comparison (or the planning
        bound when no second model is given).
    slices : one row per group level — ``group, n, metric, value, ci_low,
        ci_high, half_width, required_n, adequate`` (empty without groups).
    findings : list of :class:`PowerFinding`.
    """

    task: str
    n: int
    confidence: float
    alpha: float
    power: float
    target_half_width: float
    metrics: pd.DataFrame
    comparison: dict[str, Any]
    slices: pd.DataFrame
    findings: list[PowerFinding]

    @property
    def ok(self) -> bool:
        return not any(f.severity == "error" for f in self.findings)

    def summary(self) -> str:
        pct = self.task == "classification"
        lines = [
            f"Evaluation power ({self.task}, n={self.n}, "
            f"{self.confidence:.0%} CIs, target ±{_fmt(self.target_half_width, pct)})",
        ]
        for r in self.metrics.itertuples(index=False):
            is_rate = r.metric not in ("mae", "rmse")
            lines.append(
                f"  {r.metric:<11} {_fmt(r.value, is_rate)} "
                f"[{_fmt(r.ci_low, is_rate)}, {_fmt(r.ci_high, is_rate)}] "
                f"±{_fmt(r.half_width, is_rate)} on n_eff={r.n_effective}; "
                f"needs n≈{r.required_n}" + ("" if r.adequate else "  <- too imprecise")
            )
        c = self.comparison
        if c:
            rate = c["metric"] == "accuracy"
            mdd = _fmt(c["minimum_detectable_difference"], rate)
            if c["paired"]:
                lines.append(
                    f"  compare B vs A on {c['metric']}: observed Δ="
                    f"{_fmt(c['observed_difference'], rate, signed=True)} "
                    f"(p={c['p_value']:.3g}); MDD at {self.power:.0%} power = {mdd}"
                )
            else:
                lines.append(
                    f"  MDD between two models on {c['metric']} "
                    f"(independent-errors bound) at {self.power:.0%} power = {mdd}"
                )
            if c.get("required_n_for_target") is not None:
                lines.append(
                    f"  rows to detect Δ={_fmt(c['target_difference'], rate)}: "
                    f"{c['required_n_for_target']}"
                )
        if not self.slices.empty:
            bad = self.slices[~self.slices["adequate"]]
            lines.append(
                f"  slices: {len(self.slices)} levels, {len(bad)} too small for "
                f"±{_fmt(self.target_half_width, pct)}"
            )
        for f in self.findings:
            lines.append(f"  [{f.severity}] {f.message}")
        lines.append("  OK" if self.ok else "  FAIL")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "n": self.n,
            "confidence": self.confidence,
            "alpha": self.alpha,
            "power": self.power,
            "target_half_width": self.target_half_width,
            "ok": self.ok,
            "metrics": _jsonable(self.metrics.to_dict(orient="records")),
            "comparison": _jsonable(self.comparison),
            "slices": _jsonable(self.slices.to_dict(orient="records")),
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)


# --------------------------------------------------------------------------- #
# Analyzer
# --------------------------------------------------------------------------- #


class EvaluationPower:
    """Precision, power and sample-size diagnostics for an evaluation set.

    Parameters
    ----------
    target_half_width : desired CI half-width. For classification it is on the
        rate scale (0.02 = ±2 points); for regression it is *relative* to the
        metric value (0.05 = ±5% of the MAE/RMSE).
    confidence : CI level.
    alpha, power : significance level and power for the minimum detectable
        difference and the required-rows calculation.
    target_difference : difference in the comparison metric you want to be
        able to detect (accuracy points, or MAE units for regression). When
        given, the rows needed to detect it are reported, and a finding is
        raised if the current set is underpowered for it.
    min_slice_n : slices with fewer rows are always flagged.
    fail_on_imprecise : if True, overall metrics with half-width above the
        target are errors (fail :attr:`PowerReport.ok`); otherwise warnings.
    task : "auto", "classification" or "regression".
    """

    def __init__(
        self,
        target_half_width: float | None = None,
        confidence: float = 0.95,
        alpha: float = 0.05,
        power: float = 0.8,
        target_difference: float | None = None,
        min_slice_n: int = 30,
        fail_on_imprecise: bool = False,
        task: str = "auto",
    ) -> None:
        _z(confidence)
        _check_alpha_power(alpha, power)
        if target_half_width is not None and not target_half_width > 0:
            raise ValueError("target_half_width must be > 0")
        if target_difference is not None and target_difference == 0:
            raise ValueError("target_difference must be non-zero")
        if task not in ("auto", "classification", "regression"):
            raise ValueError("task must be 'auto', 'classification' or 'regression'")
        self.target_half_width = target_half_width
        self.confidence = confidence
        self.alpha = alpha
        self.power = power
        self.target_difference = target_difference
        self.min_slice_n = int(min_slice_n)
        self.fail_on_imprecise = fail_on_imprecise
        self.task = task

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        y_true: Sequence[Any] | np.ndarray | pd.Series,
        y_pred: Sequence[Any] | np.ndarray | pd.Series,
        proba: Sequence[float] | np.ndarray | pd.Series | None = None,
        groups: Sequence[Any] | np.ndarray | pd.Series | None = None,
        y_pred_b: Sequence[Any] | np.ndarray | pd.Series | None = None,
        positive_label: Any = None,
    ) -> PowerReport:
        """Analyse one evaluation set.

        Parameters
        ----------
        y_true, y_pred : labels and predictions (classification) or targets
            and predicted values (regression).
        proba : positive-class score for binary classification (enables AUC).
        groups : slice labels per row (e.g. a feature column).
        y_pred_b : a second model's predictions on the same rows; the paired
            comparison is B minus A (accuracy gain or MAE change).
        positive_label : the positive class for binary recall/precision; by
            default the larger of the two sorted labels (``1`` for 0/1).
        """
        y = _as_array(y_true, "y_true")
        yp = _as_array(y_pred, "y_pred")
        n = y.size
        if yp.size != n:
            raise ValueError("y_true and y_pred must have the same length")
        if n < 2:
            raise ValueError("need at least 2 rows")
        if pd.isna(pd.Series(y)).any() or pd.isna(pd.Series(yp)).any():
            raise ValueError("y_true / y_pred contain missing values")
        pb = None
        if proba is not None:
            pb = np.asarray(proba, dtype=float).ravel()
            if pb.size != n:
                raise ValueError("proba must have the same length as y_true")
            if not np.isfinite(pb).all():
                raise ValueError("proba contains non-finite values")
        g = None
        if groups is not None:
            g = _as_array(groups, "groups")
            if g.size != n:
                raise ValueError("groups must have the same length as y_true")
        yb = None
        if y_pred_b is not None:
            yb = _as_array(y_pred_b, "y_pred_b")
            if yb.size != n:
                raise ValueError("y_pred_b must have the same length as y_true")
            if pd.isna(pd.Series(yb)).any():
                raise ValueError("y_pred_b contains missing values")

        task = self.task if self.task != "auto" else _infer_task(y, yp)
        if task == "regression":
            y = y.astype(float)
            yp = yp.astype(float)
            if yb is not None:
                yb = yb.astype(float)
        target = self.target_half_width
        if target is None:
            target = 0.02 if task == "classification" else 0.05

        findings: list[PowerFinding] = []
        if task == "classification":
            metrics = self._classification_metrics(y, yp, pb, positive_label, target)
        else:
            if pb is not None:
                raise ValueError("proba is only used for classification")
            metrics = self._regression_metrics(y, yp, target)

        for r in metrics.itertuples(index=False):
            if not r.adequate:
                findings.append(
                    PowerFinding(
                        kind="imprecise_metric",
                        severity="error" if self.fail_on_imprecise else "warning",
                        message=(
                            f"{r.metric} CI half-width {r.half_width:.3g} exceeds target "
                            f"{r.target_half_width:.3g}; about {r.required_n} rows needed "
                            f"(have {n})"
                        ),
                        details={
                            "metric": r.metric,
                            "half_width": r.half_width,
                            "required_n": r.required_n,
                        },
                    )
                )

        comparison = self._comparison(task, y, yp, yb, findings)
        slices = self._slices(task, y, yp, g, target)
        if not slices.empty:
            bad = slices[~slices["adequate"]]
            if len(bad):
                findings.append(
                    PowerFinding(
                        kind="small_slices",
                        severity="warning",
                        message=(
                            f"{len(bad)} of {len(slices)} slices are too small for a "
                            f"±{target:.3g} {slices['metric'].iloc[0]} estimate "
                            f"(smallest n={int(bad['n'].min())})"
                        ),
                        details={"groups": bad["group"].tolist()},
                    )
                )

        return PowerReport(
            task=task,
            n=n,
            confidence=self.confidence,
            alpha=self.alpha,
            power=self.power,
            target_half_width=target,
            metrics=metrics,
            comparison=comparison,
            slices=slices,
            findings=findings,
        )

    # --------------------------------------------------------- internals
    def _rate_row(self, metric: str, k: int, n_eff: int, n_total: int, target: float) -> dict:
        lo, hi = wilson_interval(k, n_eff, self.confidence)
        value = k / n_eff if n_eff else float("nan")
        half = (hi - lo) / 2 if n_eff else float("nan")
        if n_eff:
            need_eff = required_n_proportion(value, target, self.confidence)
            # scale effective denominator back to total rows at the observed mix
            required = int(math.ceil(need_eff * n_total / n_eff))
        else:
            required = None
        return {
            "metric": metric,
            "value": value,
            "n_effective": int(n_eff),
            "ci_low": lo,
            "ci_high": hi,
            "half_width": half,
            "target_half_width": target,
            "required_n": required,
            "adequate": bool(n_eff and half <= target),
        }

    def _classification_metrics(
        self,
        y: np.ndarray,
        yp: np.ndarray,
        pb: np.ndarray | None,
        positive_label: Any,
        target: float,
    ) -> pd.DataFrame:
        n = y.size
        rows = [self._rate_row("accuracy", int((y == yp).sum()), n, n, target)]
        labels = pd.unique(np.concatenate([y, yp]))
        binary_labels = pd.unique(y)
        if len(labels) <= 2 and len(binary_labels) == 2:
            pos = positive_label
            if pos is None:
                pos = sorted(binary_labels.tolist())[-1]
            if pos not in set(binary_labels.tolist()):
                raise ValueError(f"positive_label {pos!r} not found in y_true")
            is_pos = y == pos
            pred_pos = yp == pos
            tp = int((is_pos & pred_pos).sum())
            rows.append(self._rate_row("recall", tp, int(is_pos.sum()), n, target))
            rows.append(self._rate_row("precision", tp, int(pred_pos.sum()), n, target))
            tn = int((~is_pos & ~pred_pos).sum())
            rows.append(self._rate_row("specificity", tn, int((~is_pos).sum()), n, target))
            if pb is not None:
                yy = is_pos.astype(int)
                auc = _auc(yy, pb)
                n_pos, n_neg = int(yy.sum()), int(n - yy.sum())
                se = hanley_mcneil_se(auc, n_pos, n_neg)
                z = _z(self.confidence)
                half = z * se
                # SE ~ 1/sqrt(n) at fixed prevalence and AUC
                required = int(math.ceil(n * (z * se / target) ** 2)) if se > 0 else n
                rows.append(
                    {
                        "metric": "roc_auc",
                        "value": auc,
                        "n_effective": int(min(n_pos, n_neg)),
                        "ci_low": max(0.0, auc - half),
                        "ci_high": min(1.0, auc + half),
                        "half_width": half,
                        "target_half_width": target,
                        "required_n": required,
                        "adequate": bool(half <= target),
                    }
                )
        elif pb is not None:
            raise ValueError("proba (positive-class score) requires a binary target")
        return pd.DataFrame(rows)

    def _regression_metrics(self, y: np.ndarray, yp: np.ndarray, target: float) -> pd.DataFrame:
        n = y.size
        err = yp - y
        ae = np.abs(err)
        se2 = err * err
        tq = float(t.ppf(0.5 + self.confidence / 2, n - 1))
        rows = []
        mae = float(ae.mean())
        mae_se = float(ae.std(ddof=1) / math.sqrt(n))
        rows.append(self._cont_row("mae", mae, mae_se, n, tq, target))
        mse = float(se2.mean())
        mse_se = float(se2.std(ddof=1) / math.sqrt(n))
        rmse = math.sqrt(mse)
        rmse_se = mse_se / (2 * rmse) if rmse > 0 else 0.0
        rows.append(self._cont_row("rmse", rmse, rmse_se, n, tq, target))
        return pd.DataFrame(rows)

    def _cont_row(
        self, metric: str, value: float, se: float, n: int, tq: float, target: float
    ) -> dict:
        half = tq * se
        abs_target = target * value if value > 0 else float("nan")
        if value > 0 and se > 0:
            z = _z(self.confidence)
            required = int(math.ceil(n * (z * se / abs_target) ** 2))
        else:
            required = n
        return {
            "metric": metric,
            "value": value,
            "n_effective": int(n),
            "ci_low": max(0.0, value - half),
            "ci_high": value + half,
            "half_width": half,
            "target_half_width": abs_target,
            "required_n": max(required, 2),
            "adequate": bool(value == 0 or half <= abs_target),
        }

    def _comparison(
        self,
        task: str,
        y: np.ndarray,
        yp: np.ndarray,
        yb: np.ndarray | None,
        findings: list[PowerFinding],
    ) -> dict[str, Any]:
        n = y.size
        if task == "classification":
            metric = "accuracy"
            loss_a = (y == yp).astype(float)  # "gain" scale: B - A accuracy
        else:
            metric = "mae"
            loss_a = np.abs(yp - y)
        out: dict[str, Any] = {"metric": metric, "paired": yb is not None}
        if yb is not None:
            loss_b = (y == yb).astype(float) if task == "classification" else np.abs(yb - y)
            d = loss_b - loss_a
            sd = float(d.std(ddof=1))
            mean = float(d.mean())
            if sd > 0:
                stat = mean / (sd / math.sqrt(n))
                p = float(2 * t.sf(abs(stat), n - 1))
            else:
                p = 1.0 if mean == 0 else 0.0
            out.update(
                observed_difference=mean,
                se=sd / math.sqrt(n),
                p_value=p,
                sd_per_row=sd,
                error_correlation=_safe_corr(loss_a, loss_b),
            )
            if task == "classification":
                out["discordant_rows"] = int((d != 0).sum())
        else:
            if task == "classification":
                acc = float(loss_a.mean())
                sd = math.sqrt(2 * acc * (1 - acc))  # independent errors, same accuracy
            else:
                sd = float(math.sqrt(2) * loss_a.std(ddof=1))
        sd = max(sd, 1e-12)
        out["minimum_detectable_difference"] = minimum_detectable_difference(
            sd, n, self.alpha, self.power
        )
        out["target_difference"] = self.target_difference
        out["required_n_for_target"] = None
        if self.target_difference is not None:
            need = required_n_difference(self.target_difference, sd, self.alpha, self.power)
            out["required_n_for_target"] = need
            out["power_at_target"] = paired_power(self.target_difference, sd, n, self.alpha)
            if need > n:
                findings.append(
                    PowerFinding(
                        kind="underpowered_comparison",
                        severity="error" if self.fail_on_imprecise else "warning",
                        message=(
                            f"detecting a difference of {self.target_difference:g} in {metric} "
                            f"needs about {need} rows at {self.power:.0%} power (have {n}; "
                            f"power now {out['power_at_target']:.0%})"
                        ),
                        details={"required_n": need, "power": out["power_at_target"]},
                    )
                )
        if yb is not None and out["p_value"] >= self.alpha:
            mdd = out["minimum_detectable_difference"]
            if abs(out["observed_difference"]) < mdd:
                findings.append(
                    PowerFinding(
                        kind="inconclusive_comparison",
                        severity="warning",
                        message=(
                            f"observed {metric} difference {out['observed_difference']:+.4g} "
                            f"is below the minimum detectable difference {mdd:.4g}; "
                            "'no significant difference' is not evidence of equivalence"
                        ),
                        details={"observed": out["observed_difference"], "mdd": mdd},
                    )
                )
        return out

    def _slices(
        self,
        task: str,
        y: np.ndarray,
        yp: np.ndarray,
        g: np.ndarray | None,
        target: float,
    ) -> pd.DataFrame:
        cols = [
            "group",
            "n",
            "metric",
            "value",
            "ci_low",
            "ci_high",
            "half_width",
            "required_n",
            "adequate",
        ]
        if g is None:
            return pd.DataFrame(columns=cols)
        gs = pd.Series(g, dtype=object).where(pd.notna(pd.Series(g, dtype=object)), "<missing>")
        rows = []
        for level, idx in gs.groupby(gs, sort=False).indices.items():
            m = len(idx)
            if task == "classification":
                r = self._rate_row("accuracy", int((y[idx] == yp[idx]).sum()), m, m, target)
            elif m >= 2:
                tq = float(t.ppf(0.5 + self.confidence / 2, m - 1))
                ae = np.abs(yp[idx] - y[idx])
                r = self._cont_row(
                    "mae", float(ae.mean()), float(ae.std(ddof=1) / math.sqrt(m)), m, tq, target
                )
            else:
                r = {
                    "metric": "mae",
                    "value": float(abs(yp[idx][0] - y[idx][0])),
                    "ci_low": float("nan"),
                    "ci_high": float("nan"),
                    "half_width": float("nan"),
                    "required_n": None,
                    "adequate": False,
                }
            adequate = bool(r["adequate"]) and m >= self.min_slice_n
            rows.append(
                {
                    "group": level,
                    "n": m,
                    "metric": r["metric"],
                    "value": r["value"],
                    "ci_low": r["ci_low"],
                    "ci_high": r["ci_high"],
                    "half_width": r["half_width"],
                    "required_n": r["required_n"],
                    "adequate": adequate,
                }
            )
        df = pd.DataFrame(rows, columns=cols)
        return df.sort_values(["adequate", "n"], kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #


def _as_array(x: Any, name: str) -> np.ndarray:
    if x is None:
        raise ValueError(f"{name} is required")
    arr = np.asarray(x.to_numpy() if isinstance(x, pd.Series | pd.Index) else x)
    if arr.ndim != 1:
        arr = arr.ravel()
    return arr


def _infer_task(y: np.ndarray, yp: np.ndarray) -> str:
    if y.dtype.kind in "fc" or yp.dtype.kind in "fc":
        both = np.concatenate([y.astype(float), yp.astype(float)])
        if not np.all(np.isfinite(both)) or not np.all(both == np.round(both)):
            return "regression"
        if len(np.unique(both)) > 20:
            return "regression"
    return "classification"


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _fmt(x: Any, rate: bool, signed: bool = False) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    if rate:
        return f"{x:+.1%}" if signed else f"{x:.1%}"
    return f"{x:+.4g}" if signed else f"{x:.4g}"


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, bool | int | float | str) or obj is None:
        return obj
    return str(obj)
