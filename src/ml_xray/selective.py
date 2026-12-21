"""Selective prediction: does the model's confidence know when it is wrong?

Many deployed models act only on the predictions they are sure of and route the
rest to a human, a fallback model, or "no answer". That only works if the
confidence score actually *ranks* errors: the rows the model is least sure of
should be the ones it gets wrong. Calibration (are the probabilities right on
average?) does not answer this, and neither does a single decision threshold.

:class:`SelectivePrediction` takes ground truth, predictions and a per-row
confidence (or uncertainty, or predicted probabilities) and reports

- the **risk-coverage curve**: the error rate (or mean loss) of the accepted rows
  when only the most confident fraction ``c`` is accepted, with tied confidences
  handled exactly (a tie group is either accepted whole or its expected risk under
  a random tie-break is used, never an arbitrary order);
- **AURC** (area under the risk-coverage curve), the **oracle AURC** of a
  confidence that ordered rows perfectly by loss, **E-AURC** (the excess), and a
  scale-free **selective gain** ``(risk - AURC) / (risk - AURC_oracle)``: 0 means
  the confidence is no better than abstaining at random, 1 means it is an oracle;
  all with bootstrap intervals;
- a **significance test** that the confidence carries any information about the
  loss (one-sided Mann-Whitney / AUROC of confidence for correct-vs-wrong rows on
  0/1 losses, one-sided Spearman between confidence and loss otherwise);
- **risk at chosen coverages** (e.g. "accept the top 80%: error 3.1% [2.6, 3.7]
  vs 9.0% overall") with the confidence threshold that achieves each;
- a **guaranteed operating point** for a target risk: the largest coverage whose
  selective risk is below ``target_risk`` with probability ``1 - delta``, via the
  selection-with-guaranteed-risk binary search of Geifman & El-Yaniv (2017)
  (Clopper-Pearson bounds for 0/1 losses, Hoeffding for losses in ``[0, 1]``,
  union bound over the thresholds tested);
- **confidence inversions**: confidence-quantile bins whose loss is significantly
  *higher* than that of every less-confident row (Fisher / Mann-Whitney,
  Benjamini-Hochberg across bins) — confidently-wrong pockets that selective
  prediction cannot remove.

``bool(result)`` / :attr:`SelectiveResult.ok` is ``False`` when the confidence does
not significantly rank errors, ranks them too weakly (``gain < min_gain``), has a
significant inversion, or cannot reach ``target_risk`` at ``min_coverage``.

ml-xray never trains a model: bring the predictions and scores you already have.

Example
-------
>>> from ml_xray.selective import SelectivePrediction
>>> res = SelectivePrediction(target_risk=0.02).fit(y_true, y_proba=proba)  # doctest: +SKIP
>>> print(res.summary())  # doctest: +SKIP
>>> res.coverage_frame()  # doctest: +SKIP
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta, fisher_exact, mannwhitneyu, norm, spearmanr, t

__all__ = [
    "SelectivePrediction",
    "SelectiveResult",
    "CoveragePoint",
    "OperatingPoint",
    "ConfidenceBin",
    "risk_coverage_curve",
    "aurc",
]

_DEFAULT_COVERAGES = (0.5, 0.7, 0.8, 0.9, 0.95, 1.0)


# --------------------------------------------------------------------------
# Core curve maths
# --------------------------------------------------------------------------


def _order_and_groups(confidence: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort rows by descending confidence; return order, tie-group ids and group ends.

    ``group_id[i]`` is the tie group of the ``i``-th row in sorted order and
    ``ends`` the (exclusive) end position of each group.
    """
    order = np.argsort(-confidence, kind="stable")
    c = confidence[order]
    new = np.empty(c.size, dtype=bool)
    if c.size:
        new[0] = True
        new[1:] = c[1:] != c[:-1]
    group_id = np.cumsum(new) - 1
    ends = np.append(np.flatnonzero(new)[1:], c.size)
    return order, group_id, ends


def _expected_risks(sorted_loss: np.ndarray, group_id: np.ndarray, weights=None) -> np.ndarray:
    """Expected selective risk after accepting k = 1..N rows (ties broken at random).

    Within a tie group every row's loss is replaced by the group mean, which is
    the exact expectation of the cumulative loss under a uniformly random order
    of the tied rows. ``weights`` are integer multiplicities (bootstrap counts);
    the result then has ``weights.sum()`` entries.
    """
    n_groups = int(group_id[-1]) + 1 if group_id.size else 0
    if weights is None:
        gsum = np.bincount(group_id, weights=sorted_loss, minlength=n_groups)
        gcnt = np.bincount(group_id, minlength=n_groups).astype(float)
    else:
        gsum = np.bincount(group_id, weights=sorted_loss * weights, minlength=n_groups)
        gcnt = np.bincount(group_id, weights=weights, minlength=n_groups)
    keep = gcnt > 0
    gmean = gsum[keep] / gcnt[keep]
    per_pos = np.repeat(gmean, gcnt[keep].astype(np.int64))
    return np.cumsum(per_pos) / np.arange(1, per_pos.size + 1)


def risk_coverage_curve(loss, confidence) -> pd.DataFrame:
    """Risk-coverage curve evaluated at every distinct confidence threshold.

    Accepting the rows with ``confidence >= threshold`` gives the selective risk
    (mean loss of accepted rows) at that coverage. Rows with equal confidence are
    always accepted together, so the curve has one point per distinct value.

    Returns a DataFrame with columns ``threshold, n_accepted, coverage, risk``
    ordered from the most to the least confident threshold.
    """
    loss = np.asarray(loss, dtype=float)
    confidence = np.asarray(confidence, dtype=float)
    _check_pair(loss, confidence)
    order, _, ends = _order_and_groups(confidence)
    cum = np.cumsum(loss[order])
    k = ends
    return pd.DataFrame(
        {
            "threshold": confidence[order][ends - 1],
            "n_accepted": k,
            "coverage": k / loss.size,
            "risk": cum[k - 1] / k,
        }
    )


def aurc(loss, confidence) -> float:
    """Area under the risk-coverage curve, ``(1/N) * sum_k risk(k)``.

    Ties in ``confidence`` contribute their expected risk under a random
    tie-break, so a constant confidence gives exactly the overall mean loss.
    """
    loss = np.asarray(loss, dtype=float)
    confidence = np.asarray(confidence, dtype=float)
    _check_pair(loss, confidence)
    order, group_id, _ = _order_and_groups(confidence)
    return float(_expected_risks(loss[order], group_id).mean())


def _oracle_aurc(loss: np.ndarray) -> float:
    s = np.sort(loss)
    return float((np.cumsum(s) / np.arange(1, s.size + 1)).mean())


def _check_pair(loss: np.ndarray, confidence: np.ndarray) -> None:
    if loss.ndim != 1 or confidence.ndim != 1 or loss.size != confidence.size:
        raise ValueError("loss and confidence must be 1-D arrays of the same length")
    if loss.size == 0:
        raise ValueError("need at least one row")
    if not np.all(np.isfinite(loss)):
        raise ValueError("loss contains NaN or infinite values")
    if not np.all(np.isfinite(confidence)):
        raise ValueError("confidence contains NaN or infinite values")


def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    m = p.size
    if m == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


def _wilson(k: float, n: int, z: float) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def _mean_ci(x: np.ndarray, level: float) -> tuple[float, float]:
    if x.size < 2:
        return (math.nan, math.nan)
    m = float(x.mean())
    se = float(x.std(ddof=1)) / math.sqrt(x.size)
    h = float(t.ppf(0.5 + level / 2, x.size - 1)) * se
    return (m - h, m + h)


def _upper_bound(loss_sum: float, k: int, delta: float, binary: bool) -> float:
    """One-sided (1 - delta) upper confidence bound on a mean loss in [0, 1]."""
    if k == 0:
        return 1.0
    if binary:
        e = int(round(loss_sum))
        if e >= k:
            return 1.0
        return float(beta.ppf(1 - delta, e + 1, k - e))
    return min(1.0, loss_sum / k + math.sqrt(math.log(1 / delta) / (2 * k)))


# --------------------------------------------------------------------------
# Result objects
# --------------------------------------------------------------------------


def _f(x: Any) -> Any:
    """JSON-safe float (NaN -> None)."""
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) or math.isinf(x) else x


@dataclass
class CoveragePoint:
    """Selective risk when accepting the most confident ``coverage`` share of rows.

    ``threshold`` is the confidence of the last accepted row; with ties at the
    threshold the risk is the expectation over which tied rows are accepted.
    """

    coverage: float
    n_accepted: int
    threshold: float
    risk: float
    risk_ci: tuple[float, float]
    risk_reduction: float  # 1 - risk / overall risk

    def to_dict(self) -> dict[str, Any]:
        return {
            "coverage": _f(self.coverage),
            "n_accepted": int(self.n_accepted),
            "threshold": _f(self.threshold),
            "risk": _f(self.risk),
            "risk_ci": [_f(v) for v in self.risk_ci],
            "risk_reduction": _f(self.risk_reduction),
        }


@dataclass
class OperatingPoint:
    """Largest coverage whose selective risk is ``<= target_risk`` w.p. ``1 - delta``.

    ``threshold`` is ``None`` (and ``coverage`` 0) when no threshold tested
    reached the target. Accept a new row when ``confidence >= threshold``.
    """

    target_risk: float
    delta: float
    threshold: float | None
    coverage: float
    n_accepted: int
    risk: float
    risk_bound: float
    bound: str
    n_tests: int

    @property
    def achieved(self) -> bool:
        return self.threshold is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_risk": _f(self.target_risk),
            "delta": _f(self.delta),
            "threshold": _f(self.threshold),
            "coverage": _f(self.coverage),
            "n_accepted": int(self.n_accepted),
            "risk": _f(self.risk),
            "risk_bound": _f(self.risk_bound),
            "bound": self.bound,
            "n_tests": int(self.n_tests),
            "achieved": self.achieved,
        }


@dataclass
class ConfidenceBin:
    """Loss of rows in one confidence-quantile bin (bins ordered low → high)."""

    index: int
    conf_low: float
    conf_high: float
    n: int
    risk: float
    risk_ci: tuple[float, float]
    risk_below: float  # mean loss of all less-confident rows
    p_value: float  # H1: this bin is worse than every less-confident row
    q_value: float
    inversion: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": int(self.index),
            "conf_low": _f(self.conf_low),
            "conf_high": _f(self.conf_high),
            "n": int(self.n),
            "risk": _f(self.risk),
            "risk_ci": [_f(v) for v in self.risk_ci],
            "risk_below": _f(self.risk_below),
            "p_value": _f(self.p_value),
            "q_value": _f(self.q_value),
            "inversion": bool(self.inversion),
        }


@dataclass
class SelectiveResult:
    """Output of :meth:`SelectivePrediction.fit`."""

    task: str
    loss_name: str
    n: int
    overall_risk: float
    aurc: float
    aurc_ci: tuple[float, float]
    oracle_aurc: float
    e_aurc: float
    gain: float
    gain_ci: tuple[float, float]
    test: str
    statistic: float  # AUROC (0/1 loss) or Spearman rho between confidence and loss
    p_value: float
    informative: bool
    coverages: list[CoveragePoint]
    bins: list[ConfidenceBin]
    operating_point: OperatingPoint | None
    min_gain: float
    min_coverage: float | None
    curve: pd.DataFrame = field(repr=False)
    _confidence: np.ndarray = field(repr=False, default_factory=lambda: np.empty(0))

    # ----------------------------------------------------------------- gate
    @property
    def inversions(self) -> list[ConfidenceBin]:
        return [b for b in self.bins if b.inversion]

    @property
    def issues(self) -> list[str]:
        """Human-readable reasons :attr:`ok` is ``False`` (empty when it passes)."""
        out: list[str] = []
        if self.overall_risk == 0:
            return out
        if not self.informative:
            out.append(
                f"confidence does not significantly rank errors ({self.test} "
                f"p={self.p_value:.3g})"
            )
        elif not (self.gain >= self.min_gain):
            out.append(f"selective gain {self.gain:.3f} is below min_gain={self.min_gain:g}")
        for b in self.inversions:
            out.append(
                f"confidence inversion: bin {b.index} (conf {b.conf_low:.4g}–{b.conf_high:.4g}, "
                f"n={b.n}) has risk {b.risk:.4g} vs {b.risk_below:.4g} for all "
                f"less-confident rows (q={b.q_value:.3g})"
            )
        op = self.operating_point
        if op is not None:
            need = self.min_coverage if self.min_coverage is not None else 0.0
            if not op.achieved or op.coverage < need:
                out.append(
                    f"target risk {op.target_risk:g} is guaranteed (delta={op.delta:g}) only at "
                    f"coverage {op.coverage:.1%}" + (f" < min_coverage={need:g}" if need else "")
                )
        return out

    @property
    def ok(self) -> bool:
        return not self.issues

    def __bool__(self) -> bool:
        return self.ok

    # --------------------------------------------------------------- helpers
    def threshold_for_coverage(self, coverage: float) -> float:
        """Confidence threshold accepting (at least) ``coverage`` of the rows."""
        if not 0 < coverage <= 1:
            raise ValueError("coverage must be in (0, 1]")
        hit = self.curve[self.curve["coverage"] >= coverage - 1e-12]
        return float(hit["threshold"].iloc[0])

    def accept_mask(self, threshold: float) -> np.ndarray:
        """Boolean mask of the fitted rows with ``confidence >= threshold``."""
        return self._confidence >= threshold

    # --------------------------------------------------------------- export
    def to_frame(self) -> pd.DataFrame:
        """The risk-coverage curve (one row per distinct confidence threshold)."""
        return self.curve.copy()

    def coverage_frame(self) -> pd.DataFrame:
        rows = []
        for p in self.coverages:
            rows.append(
                {
                    "coverage": p.coverage,
                    "n_accepted": p.n_accepted,
                    "threshold": p.threshold,
                    "risk": p.risk,
                    "risk_low": p.risk_ci[0],
                    "risk_high": p.risk_ci[1],
                    "risk_reduction": p.risk_reduction,
                }
            )
        return pd.DataFrame(rows)

    def bins_frame(self) -> pd.DataFrame:
        rows = []
        for b in self.bins:
            d = b.to_dict()
            d["risk_low"], d["risk_high"] = b.risk_ci
            del d["risk_ci"]
            rows.append(d)
        return pd.DataFrame(rows)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "loss": self.loss_name,
            "n": int(self.n),
            "overall_risk": _f(self.overall_risk),
            "aurc": _f(self.aurc),
            "aurc_ci": [_f(v) for v in self.aurc_ci],
            "oracle_aurc": _f(self.oracle_aurc),
            "e_aurc": _f(self.e_aurc),
            "gain": _f(self.gain),
            "gain_ci": [_f(v) for v in self.gain_ci],
            "test": self.test,
            "statistic": _f(self.statistic),
            "p_value": _f(self.p_value),
            "informative": bool(self.informative),
            "coverages": [p.to_dict() for p in self.coverages],
            "bins": [b.to_dict() for b in self.bins],
            "operating_point": (
                self.operating_point.to_dict() if self.operating_point is not None else None
            ),
            "ok": self.ok,
            "issues": self.issues,
        }

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def summary(self) -> str:
        stat = "AUROC" if self.test == "mann-whitney" else "Spearman rho"
        lines = [
            f"Selective prediction ({self.task}, loss={self.loss_name}, n={self.n})",
            f"  overall risk {self.overall_risk:.4g}; AURC {self.aurc:.4g} "
            f"[{self.aurc_ci[0]:.4g}, {self.aurc_ci[1]:.4g}], oracle {self.oracle_aurc:.4g}",
            f"  selective gain {self.gain:.3f} [{self.gain_ci[0]:.3f}, {self.gain_ci[1]:.3f}] "
            f"(0 = random abstention, 1 = oracle); {stat} {self.statistic:.3f}, "
            f"p={self.p_value:.3g}",
        ]
        if self.coverages:
            lines.append("  risk at coverage:")
            for p in self.coverages:
                lines.append(
                    f"    {p.coverage:>6.1%}: {p.risk:.4g} [{p.risk_ci[0]:.4g}, {p.risk_ci[1]:.4g}]"
                    f"  (conf >= {p.threshold:.4g}, {0.0 - p.risk_reduction + 0.0:+.0%} vs all)"
                )
        op = self.operating_point
        if op is not None:
            if op.achieved:
                lines.append(
                    f"  target risk {op.target_risk:g} (delta={op.delta:g}): accept conf >= "
                    f"{op.threshold:.4g} -> coverage {op.coverage:.1%}, risk {op.risk:.4g}, "
                    f"bound {op.risk_bound:.4g} ({op.bound})"
                )
            else:
                lines.append(
                    f"  target risk {op.target_risk:g} (delta={op.delta:g}): not attainable"
                )
        issues = self.issues
        lines.append("  OK" if not issues else "  ISSUES:")
        lines.extend(f"    - {s}" for s in issues)
        return "\n".join(lines)

    def to_html(self, path: str | None = None) -> str:
        """Render a self-contained HTML report; also write it to ``path`` if given."""
        from .report import _document

        html = _document("ml-xray — selective prediction", selective_section(self))
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(html)
        return html

    def plot(self):
        """Matplotlib risk-coverage curve (needs the ``[viz]`` extra)."""
        from .report import _require_matplotlib

        plt = _require_matplotlib()
        fig, ax = plt.subplots(figsize=(6, 4))
        cov = np.r_[0.0, self.curve["coverage"].to_numpy()]
        risk = np.r_[self.curve["risk"].iloc[0], self.curve["risk"].to_numpy()]
        ax.step(cov, risk, where="post", label=f"model (AURC {self.aurc:.3g})")
        ax.axhline(self.overall_risk, ls="--", color="grey", label="random abstention")
        for p in self.coverages:
            ax.errorbar(
                p.coverage,
                p.risk,
                yerr=[[p.risk - p.risk_ci[0]], [p.risk_ci[1] - p.risk]],
                fmt="o",
                color="black",
                ms=3,
            )
        ax.set_xlabel("coverage (share of rows accepted)")
        ax.set_ylabel(f"selective risk ({self.loss_name})")
        ax.set_xlim(0, 1)
        ax.legend()
        fig.tight_layout()
        return fig


# --------------------------------------------------------------------------
# Analyzer
# --------------------------------------------------------------------------


class SelectivePrediction:
    """Evaluate a confidence score for selective prediction / abstention.

    Parameters
    ----------
    task : {"auto", "classification", "regression"}
        ``auto`` picks classification when ``y_proba`` is given or the labels are
        non-numeric / boolean, regression otherwise.
    loss : {"auto", "zero_one", "absolute", "squared"}
        Per-row loss. ``auto`` is ``zero_one`` for classification and
        ``absolute`` for regression. Pass ``losses=`` to :meth:`fit` for any
        other per-row loss (log loss, cost, ...).
    coverages : sequence of float
        Coverages at which to report the selective risk with bootstrap CIs.
    target_risk : float, optional
        If given, find the largest coverage whose selective risk is at most this
        with probability ``1 - delta``. Needs losses in ``[0, 1]``.
    delta : float
        Failure probability of the guaranteed operating point.
    min_coverage : float, optional
        The gate fails when ``target_risk`` is only guaranteed below this coverage.
    alpha : float
        Significance level for the informativeness test and inversion bins (BH).
    min_gain : float
        The gate fails when the selective gain is below this.
    n_bins : int
        Number of confidence-quantile bins for the inversion check.
    n_bootstrap : int
        Bootstrap replicates for AURC / gain / risk CIs (0 disables them).
    ci_level : float
        Confidence level of the reported intervals.
    random_state : int
        Seed for the bootstrap.
    """

    def __init__(
        self,
        *,
        task: str = "auto",
        loss: str = "auto",
        coverages: Sequence[float] = _DEFAULT_COVERAGES,
        target_risk: float | None = None,
        delta: float = 0.05,
        min_coverage: float | None = None,
        alpha: float = 0.05,
        min_gain: float = 0.1,
        n_bins: int = 10,
        n_bootstrap: int = 500,
        ci_level: float = 0.95,
        random_state: int = 0,
    ) -> None:
        if task not in ("auto", "classification", "regression"):
            raise ValueError("task must be 'auto', 'classification' or 'regression'")
        if loss not in ("auto", "zero_one", "absolute", "squared"):
            raise ValueError("loss must be 'auto', 'zero_one', 'absolute' or 'squared'")
        cov = [float(c) for c in coverages]
        if any(not 0 < c <= 1 for c in cov):
            raise ValueError("coverages must lie in (0, 1]")
        if target_risk is not None and not 0 <= target_risk < 1:
            raise ValueError("target_risk must be in [0, 1)")
        if not 0 < delta < 1:
            raise ValueError("delta must be in (0, 1)")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if not 0 < ci_level < 1:
            raise ValueError("ci_level must be in (0, 1)")
        if n_bins < 2:
            raise ValueError("n_bins must be >= 2")
        if n_bootstrap < 0:
            raise ValueError("n_bootstrap must be >= 0")
        if min_coverage is not None and not 0 <= min_coverage <= 1:
            raise ValueError("min_coverage must be in [0, 1]")
        self.task = task
        self.loss = loss
        self.coverages = sorted(set(cov))
        self.target_risk = target_risk
        self.delta = delta
        self.min_coverage = min_coverage
        self.alpha = alpha
        self.min_gain = min_gain
        self.n_bins = n_bins
        self.n_bootstrap = n_bootstrap
        self.ci_level = ci_level
        self.random_state = random_state

    # ------------------------------------------------------------- inputs
    def _resolve(
        self, y_true, y_pred, y_proba, confidence, uncertainty, losses, classes
    ) -> tuple[str, str, np.ndarray, np.ndarray]:
        if confidence is not None and uncertainty is not None:
            raise ValueError("pass confidence or uncertainty, not both")
        proba = None if y_proba is None else np.asarray(y_proba, dtype=float)

        # confidence
        if confidence is not None:
            conf = np.asarray(confidence, dtype=float).ravel()
        elif uncertainty is not None:
            conf = -np.asarray(uncertainty, dtype=float).ravel()
        elif proba is not None:
            if proba.ndim == 1:
                conf = np.maximum(proba, 1 - proba)
            elif proba.ndim == 2:
                conf = proba.max(axis=1)
            else:
                raise ValueError("y_proba must be 1-D (binary) or 2-D (n_rows, n_classes)")
        else:
            raise ValueError("need one of confidence=, uncertainty= or y_proba=")
        if not np.all(np.isfinite(conf)):
            raise ValueError("confidence contains NaN or infinite values")

        if losses is not None:
            loss = np.asarray(losses, dtype=float).ravel()
            if loss.size != conf.size:
                raise ValueError("losses and confidence have different lengths")
            if not np.all(np.isfinite(loss)):
                raise ValueError("losses contain NaN or infinite values")
            task = self.task if self.task != "auto" else "custom"
            return task, "custom", loss, conf

        if y_true is None:
            raise ValueError("y_true is required unless losses= is given")
        yt = np.asarray(y_true).ravel()
        if yt.size != conf.size:
            raise ValueError(f"y_true has {yt.size} rows but confidence has {conf.size}")

        task = self.task
        if task == "auto":
            task = _infer_task(yt, None if y_pred is None else np.asarray(y_pred).ravel(), proba)

        if y_pred is None:
            if task != "classification" or proba is None:
                raise ValueError("y_pred is required (or y_proba for classification)")
            if proba.ndim == 1:
                lab = np.unique(yt) if classes is None else np.asarray(classes)
                if lab.size > 2:
                    raise ValueError("1-D y_proba needs a binary target")
                if lab.size == 1:
                    lab = np.array([0, 1]) if lab[0] in (0, 1) else np.r_[lab, lab]
                yp = np.where(proba >= 0.5, lab[-1], lab[0])
            else:
                lab = np.unique(yt) if classes is None else np.asarray(classes)
                if lab.size != proba.shape[1]:
                    raise ValueError(
                        f"y_proba has {proba.shape[1]} columns but {lab.size} classes; "
                        "pass classes= or y_pred="
                    )
                yp = lab[proba.argmax(axis=1)]
        else:
            yp = np.asarray(y_pred).ravel()
        if yp.size != yt.size:
            raise ValueError(f"y_pred has {yp.size} rows but y_true has {yt.size}")

        name = self.loss
        if name == "auto":
            name = "zero_one" if task == "classification" else "absolute"
        if name == "zero_one":
            loss = (yt != yp).astype(float)
        else:
            try:
                err = yt.astype(float) - yp.astype(float)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"loss={name!r} needs numeric y_true / y_pred") from exc
            if not np.all(np.isfinite(err)):
                raise ValueError("y_true / y_pred contain NaN or infinite values")
            loss = np.abs(err) if name == "absolute" else err**2
        return task, name, loss, conf

    # --------------------------------------------------------------- fit
    def fit(
        self,
        y_true=None,
        y_pred=None,
        *,
        y_proba=None,
        confidence=None,
        uncertainty=None,
        losses=None,
        classes=None,
    ) -> SelectiveResult:
        """Evaluate selective prediction.

        Parameters
        ----------
        y_true, y_pred : array-like
            Ground truth and predictions. ``y_pred`` may be omitted for
            classification when ``y_proba`` is given (argmax / 0.5 cut).
        y_proba : array-like, optional
            Predicted probabilities, 1-D (positive class) or 2-D. Used for the
            confidence (max class probability) when ``confidence`` is not given.
        confidence : array-like, optional
            Higher = more confident. Overrides ``y_proba`` for ranking.
        uncertainty : array-like, optional
            Higher = less confident (e.g. predicted std, interval width, entropy).
        losses : array-like, optional
            Custom per-row loss (lower is better); replaces ``y_true``/``y_pred``.
        classes : array-like, optional
            Labels of the ``y_proba`` columns when they are not ``sorted(unique(y_true))``.
        """
        task, loss_name, loss, conf = self._resolve(
            y_true, y_pred, y_proba, confidence, uncertainty, losses, classes
        )
        n = loss.size
        if n < 2:
            raise ValueError("need at least two rows")
        if np.any(loss < 0):
            raise ValueError("losses must be non-negative")
        binary = bool(np.all((loss == 0) | (loss == 1)))
        z = float(norm.ppf(0.5 + self.ci_level / 2))

        order, group_id, ends = _order_and_groups(conf)
        sorted_loss = loss[order]
        risks = _expected_risks(sorted_loss, group_id)
        overall = float(loss.mean())
        a = float(risks.mean())
        oracle = _oracle_aurc(loss)
        gain = _gain(overall, a, oracle)

        cum = np.cumsum(sorted_loss)
        curve = pd.DataFrame(
            {
                "threshold": conf[order][ends - 1],
                "n_accepted": ends,
                "coverage": ends / n,
                "risk": cum[ends - 1] / ends,
            }
        )

        # informativeness: does higher confidence mean lower loss?
        test, stat, p = _rank_test(loss, conf, binary)
        informative = bool(p < self.alpha) if overall > 0 else False

        # bootstrap
        ks = [max(1, math.ceil(c * n - 1e-9)) for c in self.coverages]
        aurc_ci = gain_ci = (math.nan, math.nan)
        risk_ci = [(math.nan, math.nan)] * len(ks)
        if self.n_bootstrap > 0:
            rng = np.random.default_rng(self.random_state)
            boot_a = np.empty(self.n_bootstrap)
            boot_g = np.empty(self.n_bootstrap)
            boot_r = np.empty((self.n_bootstrap, len(ks)))
            for b in range(self.n_bootstrap):
                w = np.bincount(rng.integers(0, n, n), minlength=n)[order]
                r = _expected_risks(sorted_loss, group_id, weights=w)
                boot_a[b] = r.mean()
                tot = float((sorted_loss * w).sum()) / n
                s = np.sort(np.repeat(sorted_loss, w))
                orc = float((np.cumsum(s) / np.arange(1, n + 1)).mean())
                boot_g[b] = _gain(tot, boot_a[b], orc)
                boot_r[b] = r[np.asarray(ks) - 1]
            lo, hi = 50 * (1 - self.ci_level), 50 * (1 + self.ci_level)
            aurc_ci = _pct(boot_a, lo, hi)
            gain_ci = _pct(boot_g, lo, hi)
            risk_ci = [_pct(boot_r[:, j], lo, hi) for j in range(len(ks))]

        coverages = []
        for c, k, ci in zip(self.coverages, ks, risk_ci):
            r = float(risks[k - 1])
            coverages.append(
                CoveragePoint(
                    coverage=c,
                    n_accepted=k,
                    threshold=float(conf[order][k - 1]),
                    risk=r,
                    risk_ci=ci,
                    risk_reduction=(1 - r / overall) if overall > 0 else 0.0,
                )
            )

        bins = self._bins(loss, conf, binary, z)
        op = None
        if self.target_risk is not None:
            op = self._operating_point(loss, conf, order, ends, binary)

        return SelectiveResult(
            task=task,
            loss_name=loss_name,
            n=n,
            overall_risk=overall,
            aurc=a,
            aurc_ci=aurc_ci,
            oracle_aurc=oracle,
            e_aurc=a - oracle,
            gain=gain,
            gain_ci=gain_ci,
            test=test,
            statistic=stat,
            p_value=p,
            informative=informative,
            coverages=coverages,
            bins=bins,
            operating_point=op,
            min_gain=self.min_gain,
            min_coverage=self.min_coverage,
            curve=curve,
            _confidence=conf,
        )

    # -------------------------------------------------------------- pieces
    def _bins(self, loss, conf, binary, z) -> list[ConfidenceBin]:
        # quantile bins with right-closed edges (like pd.qcut); tied values share a bin
        qs = np.quantile(conf, np.linspace(0, 1, self.n_bins + 1))
        edges = np.unique(qs[1:-1])
        codes = np.unique(np.searchsorted(edges, conf, side="left"), return_inverse=True)[1]
        levels = np.unique(codes)
        raw: list[dict[str, Any]] = []
        for i, lv in enumerate(levels):
            m = codes == lv
            below = codes < lv
            lb = loss[m]
            r = float(lb.mean())
            ci = _wilson(lb.sum(), lb.size, z) if binary else _mean_ci(lb, self.ci_level)
            p = math.nan
            rb = math.nan
            if below.any():
                lo_loss = loss[below]
                rb = float(lo_loss.mean())
                if r > rb:
                    if binary:
                        e1, e0 = int(lb.sum()), int(lo_loss.sum())
                        table = [[e1, lb.size - e1], [e0, lo_loss.size - e0]]
                        p = float(fisher_exact(table, alternative="greater")[1])
                    else:
                        p = float(mannwhitneyu(lb, lo_loss, alternative="greater").pvalue)
                else:
                    p = 1.0
            raw.append(
                dict(
                    index=i,
                    conf_low=float(conf[m].min()),
                    conf_high=float(conf[m].max()),
                    n=int(m.sum()),
                    risk=r,
                    risk_ci=ci,
                    risk_below=rb,
                    p_value=p,
                )
            )
        tested = [j for j, d in enumerate(raw) if not math.isnan(d["p_value"])]
        q = _bh(np.array([raw[j]["p_value"] for j in tested]))
        out = []
        for j, d in enumerate(raw):
            qv = math.nan
            if j in tested:
                qv = float(q[tested.index(j)])
            out.append(
                ConfidenceBin(
                    **d, q_value=qv, inversion=bool(not math.isnan(qv) and qv < self.alpha)
                )
            )
        return out

    def _operating_point(self, loss, conf, order, ends, binary) -> OperatingPoint:
        target = float(self.target_risk)
        if binary:
            bound = "clopper-pearson"
        elif loss.max() <= 1:
            bound = "hoeffding"
        else:
            raise ValueError(
                "target_risk needs per-row losses in [0, 1] (0/1 loss, or rescale losses=)"
            )
        cum = np.cumsum(loss[order])
        m = ends.size
        n_tests = max(1, math.ceil(math.log2(m)) + 1) if m > 1 else 1
        d = self.delta / n_tests

        def ub(j: int) -> float:
            k = int(ends[j])
            return _upper_bound(float(cum[k - 1]), k, d, binary)

        # binary search for the largest tie-group cut whose bound <= target
        lo, hi, best, tests = 0, m - 1, -1, 0
        while lo <= hi and tests < n_tests:
            mid = (lo + hi + 1) // 2
            tests += 1
            if ub(mid) <= target:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        if best < 0:
            return OperatingPoint(
                target, self.delta, None, 0.0, 0, math.nan, math.nan, bound, tests
            )
        k = int(ends[best])
        return OperatingPoint(
            target_risk=target,
            delta=self.delta,
            threshold=float(conf[order][k - 1]),
            coverage=k / loss.size,
            n_accepted=k,
            risk=float(cum[k - 1] / k),
            risk_bound=ub(best),
            bound=bound,
            n_tests=tests,
        )


def _infer_task(yt: np.ndarray, yp: np.ndarray | None, proba: np.ndarray | None) -> str:
    """Classification for probabilities, non-numeric labels, or integer labels with
    few levels where every prediction is one of the observed labels."""
    if proba is not None or yt.dtype.kind not in "iuf":
        return "classification"
    if yp is None or yp.dtype.kind not in "iufb":
        return "regression" if yp is not None else "classification"
    yt_f, yp_f = yt.astype(float), yp.astype(float)
    if not (np.all(np.isfinite(yt_f)) and np.all(np.isfinite(yp_f))):
        return "regression"
    integral = np.all(yt_f == np.round(yt_f)) and np.all(yp_f == np.round(yp_f))
    levels = np.unique(yt_f)
    if integral and levels.size <= 20 and np.isin(yp_f, levels).all():
        return "classification"
    return "regression"


def _gain(overall: float, a: float, oracle: float) -> float:
    den = overall - oracle
    if den <= 0:
        return math.nan
    return (overall - a) / den


def _pct(x: np.ndarray, lo: float, hi: float) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return (math.nan, math.nan)
    return (float(np.percentile(x, lo)), float(np.percentile(x, hi)))


def _rank_test(loss: np.ndarray, conf: np.ndarray, binary: bool) -> tuple[str, float, float]:
    if binary:
        ok, bad = conf[loss == 0], conf[loss == 1]
        if ok.size == 0 or bad.size == 0:
            return "mann-whitney", math.nan, 1.0
        res = mannwhitneyu(ok, bad, alternative="greater")
        return "mann-whitney", float(res.statistic) / (ok.size * bad.size), float(res.pvalue)
    if np.ptp(loss) == 0 or np.ptp(conf) == 0:
        return "spearman", math.nan, 1.0
    res = spearmanr(conf, loss, alternative="less")
    return "spearman", float(res.statistic), float(res.pvalue)


# --------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------


def selective_section(result: SelectiveResult) -> str:
    """Render a :class:`SelectiveResult` as an HTML body fragment."""
    from .report import _ENV

    tmpl = _ENV.from_string(_SECTION)
    return tmpl.render(r=result, issues=result.issues)


_SECTION = """<p class="subtitle">{{ r.task }} &bull; loss {{ r.loss_name }}
 &bull; {{ r.n }} rows</p>
<div class="summary">
  <span class="pill metric">overall risk {{ "%.4g"|format(r.overall_risk) }}</span>
  <span class="pill metric">AURC {{ "%.4g"|format(r.aurc) }}</span>
  <span class="pill metric">oracle {{ "%.4g"|format(r.oracle_aurc) }}</span>
  <span class="pill metric">gain {{ "%.3f"|format(r.gain) }}</span>
  <span class="pill metric">p = {{ "%.3g"|format(r.p_value) }}</span>
  {% if issues %}<span class="pill error">gate: fail</span>
  {% else %}<span class="pill ok">gate: pass</span>{% endif %}
</div>
{% if issues %}<ul>{% for s in issues %}<li>{{ s }}</li>{% endfor %}</ul>{% endif %}
<h2>Risk at coverage</h2>
<table>
  <thead><tr><th>Coverage</th><th>Accepted</th><th>Confidence &ge;</th><th>Risk</th>
  <th>CI</th><th>Reduction</th></tr></thead>
  <tbody>
  {% for p in r.coverages %}
    <tr><td>{{ "%.1f%%"|format(100 * p.coverage) }}</td><td>{{ p.n_accepted }}</td>
    <td>{{ "%.4g"|format(p.threshold) }}</td><td>{{ "%.4g"|format(p.risk) }}</td>
    <td class="detail">{{ "%.4g"|format(p.risk_ci[0]) }} – {{ "%.4g"|format(p.risk_ci[1]) }}</td>
    <td>{{ "%.0f%%"|format(100 * p.risk_reduction) }}</td></tr>
  {% endfor %}
  </tbody>
</table>
{% if r.operating_point %}{% set op = r.operating_point %}
<h2>Guaranteed operating point</h2>
<p>{% if op.achieved %}Accept rows with confidence &ge; {{ "%.4g"|format(op.threshold) }}:
coverage {{ "%.1f%%"|format(100 * op.coverage) }}, empirical risk {{ "%.4g"|format(op.risk) }},
{{ op.bound }} bound {{ "%.4g"|format(op.risk_bound) }} &le; target {{ op.target_risk }}
(&delta; = {{ op.delta }}).{% else %}Target risk {{ op.target_risk }} is not attainable at
&delta; = {{ op.delta }}.{% endif %}</p>
{% endif %}
<h2>Confidence bins</h2>
<table>
  <thead><tr><th>Bin</th><th>Confidence</th><th>n</th><th>Risk</th>
  <th>Less-confident risk</th><th>q</th></tr></thead>
  <tbody>
  {% for b in r.bins %}
    <tr><td>{{ b.index }}</td>
    <td class="detail">{{ "%.4g"|format(b.conf_low) }} – {{ "%.4g"|format(b.conf_high) }}</td>
    <td>{{ b.n }}</td>
    <td class="{{ 'neg' if b.inversion else '' }}">{{ "%.4g"|format(b.risk) }}</td>
    <td>{{ "%.4g"|format(b.risk_below) }}</td>
    <td class="detail">{{ "%.3g"|format(b.q_value) }}</td></tr>
  {% endfor %}
  </tbody>
</table>
"""
