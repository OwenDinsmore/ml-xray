"""``ml_xray.calibration`` -- post-training probability calibration diagnostics.

Answers "can I trust these predicted probabilities?" from ``y_true`` and
``y_proba`` alone (no model object):

- a **reliability table** (equal-width or equal-mass bins) with a Wilson
  interval on each bin's observed rate and a flag for bins whose interval
  excludes the mean predicted probability;
- **ECE / MCE** plus a *consistency-resampling* p-value for the ECE
  (Bröcker & Smith, 2007): labels are redrawn from the model's own
  probabilities, so a small sample's positive ECE bias is not mistaken for
  miscalibration;
- **binary** extras: calibration-in-the-large (mean predicted vs observed rate,
  z-test), Spiegelhalter's Z test, logistic recalibration slope/intercept
  (slope < 1 means overconfident) and the binned Murphy decomposition of the
  Brier score (reliability − resolution + uncertainty);
- **multiclass** extras: top-label (confidence) reliability and class-wise ECE;
- a fitted **temperature** (T > 1 means overconfident) with the log loss and ECE
  after scaling, i.e. how much a one-parameter fix would buy.

Entry point: :func:`calibration_report`, returning a :class:`CalibrationReport`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm

__all__ = [
    "CalibrationReport",
    "calibration_report",
    "expected_calibration_error",
    "reliability_bins",
    "fit_temperature",
    "spiegelhalter_z",
]

Strategy = Literal["uniform", "quantile"]
_EPS = 1e-12


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------


def _bin_edges(p: np.ndarray, n_bins: int, strategy: str) -> np.ndarray:
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    if strategy == "uniform":
        return np.linspace(0.0, 1.0, n_bins + 1)
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
        edges[0], edges[-1] = 0.0, 1.0
        if len(edges) < 2:  # all probabilities identical
            edges = np.array([0.0, 1.0])
        return edges
    raise ValueError(f"strategy must be 'uniform' or 'quantile', got {strategy!r}")


def _assign(p: np.ndarray, edges: np.ndarray) -> np.ndarray:
    # Right-closed bins except the first: (e_{i-1}, e_i]; p == 0 goes to bin 0.
    idx = np.searchsorted(edges, p, side="left") - 1
    return np.clip(idx, 0, len(edges) - 2)


def _wilson(k: np.ndarray, n: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    z = norm.ppf(1 - alpha / 2)
    n_safe = np.maximum(n, 1)
    phat = k / n_safe
    denom = 1 + z**2 / n_safe
    centre = (phat + z**2 / (2 * n_safe)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n_safe + z**2 / (4 * n_safe**2)) / denom
    lo = np.where(n > 0, centre - half, np.nan)
    hi = np.where(n > 0, centre + half, np.nan)
    return lo, hi


def reliability_bins(
    p,
    hit,
    *,
    n_bins: int = 15,
    strategy: Strategy = "uniform",
    alpha: float = 0.05,
    min_bin_count: int = 10,
    flag_alpha: float | None = None,
) -> pd.DataFrame:
    """Reliability table for predicted probabilities ``p`` of events ``hit``.

    Returns one row per non-empty bin with ``lower``/``upper`` edges, ``count``,
    ``mean_predicted``, ``observed`` (event rate), ``gap`` (observed − predicted;
    negative = overconfident), Wilson ``ci_low``/``ci_high`` and ``significant``
    (``count >= min_bin_count`` and the Bonferroni-adjusted Wilson interval --
    level ``flag_alpha / n_tested_bins``, ``flag_alpha`` defaulting to
    ``alpha`` -- excludes ``mean_predicted``; the reported
    ``ci_low``/``ci_high`` are the unadjusted ``1 - alpha`` interval).
    """
    p = np.asarray(p, dtype=float)
    hit = np.asarray(hit, dtype=float)
    edges = _bin_edges(p, n_bins, strategy)
    idx = _assign(p, edges)
    nb = len(edges) - 1
    count = np.bincount(idx, minlength=nb).astype(float)
    sum_p = np.bincount(idx, weights=p, minlength=nb)
    sum_y = np.bincount(idx, weights=hit, minlength=nb)
    keep = count > 0
    count, sum_p, sum_y = count[keep], sum_p[keep], sum_y[keep]
    mean_p = sum_p / count
    obs = sum_y / count
    lo, hi = _wilson(sum_y, count, alpha)
    lo, hi = np.minimum(lo, obs), np.maximum(hi, obs)  # guard float round-off
    tested = count >= min_bin_count
    # Bonferroni across the tested bins, so a calibrated model with 15 bins is not
    # flagged ~half the time by multiple testing.
    alpha_adj = (alpha if flag_alpha is None else flag_alpha) / max(int(tested.sum()), 1)
    lo_adj, hi_adj = _wilson(sum_y, count, alpha_adj)
    sig = ((mean_p < lo_adj) | (mean_p > hi_adj)) & tested
    return pd.DataFrame(
        {
            "lower": edges[:-1][keep],
            "upper": edges[1:][keep],
            "count": count.astype(int),
            "mean_predicted": mean_p,
            "observed": obs,
            "gap": obs - mean_p,
            "ci_low": lo,
            "ci_high": hi,
            "significant": sig,
        }
    )


def _ece_from_bins(bins: pd.DataFrame) -> float:
    n = bins["count"].sum()
    if n == 0:
        return float("nan")
    return float((bins["count"] * bins["gap"].abs()).sum() / n)


def expected_calibration_error(
    p, hit, *, n_bins: int = 15, strategy: Strategy = "uniform"
) -> float:
    """Binned ECE: count-weighted mean of ``|observed − mean predicted|``."""
    return _ece_from_bins(reliability_bins(p, hit, n_bins=n_bins, strategy=strategy))


def _fast_ece(p: np.ndarray, hit: np.ndarray, idx: np.ndarray, nb: int) -> float:
    count = np.bincount(idx, minlength=nb)
    gap = np.bincount(idx, weights=hit - p, minlength=nb)
    return float(np.abs(gap).sum() / max(count.sum(), 1))


def spiegelhalter_z(y, p) -> tuple[float, float]:
    """Spiegelhalter's calibration test for binary outcomes.

    ``Z = Σ (y − p)(1 − 2p) / sqrt(Σ (1 − 2p)² p (1 − p))`` is ~N(0, 1) when the
    probabilities are calibrated. Returns ``(z, two_sided_p_value)``; NaN when
    the variance is zero (every p in {0, 0.5, 1}).
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    num = np.sum((y - p) * (1 - 2 * p))
    var = np.sum((1 - 2 * p) ** 2 * p * (1 - p))
    if var <= 0:
        return float("nan"), float("nan")
    z = float(num / np.sqrt(var))
    return z, float(2 * norm.sf(abs(z)))


def _nll(proba: np.ndarray, y_idx: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(proba[np.arange(len(y_idx)), y_idx], _EPS, 1.0))))


def _temper(proba: np.ndarray, t: float) -> np.ndarray:
    logits = np.log(np.clip(proba, _EPS, 1.0)) / t
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(proba, y_idx) -> float:
    """Temperature ``T`` minimising log loss of ``softmax(log(proba) / T)``.

    ``proba`` is ``(n, k)``; ``y_idx`` the column index of each row's true
    class. ``T > 1`` softens (model overconfident), ``T < 1`` sharpens
    (underconfident). Searched over ``T`` in ``[0.05, 20]``.
    """
    proba = np.asarray(proba, dtype=float)
    y_idx = np.asarray(y_idx, dtype=int)
    res = minimize_scalar(
        lambda logt: _nll(_temper(proba, float(np.exp(logt))), y_idx),
        bounds=(np.log(0.05), np.log(20.0)),
        method="bounded",
        options={"xatol": 1e-5},
    )
    return float(np.exp(res.x))


def _logistic_recalibration(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Fit ``logit P(y=1) = a + b·logit(p)``; return ``(a, b)``.

    Newton-Raphson with step halving on the log-likelihood and a tiny ridge:
    plain Newton diverges on the near-separable data that saturated models
    (p ≈ 0/1) produce.
    """
    q = np.clip(p, 1e-9, 1 - 1e-9)
    x = np.log(q / (1 - q))
    X = np.column_stack([np.ones_like(x), x])
    ridge = 1e-6 * len(y)

    def loglik(beta: np.ndarray) -> float:
        eta = X @ beta
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)) - 0.5 * ridge * beta[1] ** 2)

    beta = np.array([0.0, 1.0])
    current = loglik(beta)
    for _ in range(100):
        mu = 1 / (1 + np.exp(-np.clip(X @ beta, -35, 35)))
        w = mu * (1 - mu)
        grad = X.T @ (y - mu) - np.array([0.0, ridge * beta[1]])
        H = X.T @ (X * w[:, None]) + np.diag([1e-12, ridge])
        step = np.linalg.solve(H, grad)
        t = 1.0
        while t > 1e-8:
            cand = beta + t * step
            new = loglik(cand)
            if new >= current - 1e-12:
                break
            t /= 2
        beta, improvement, current = cand, new - current, new
        if np.max(np.abs(t * step)) < 1e-10 or abs(improvement) < 1e-12:
            break
    return float(beta[0]), float(beta[1])


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


@dataclass
class CalibrationReport:
    """Calibration diagnostics for one set of predicted probabilities.

    Attributes
    ----------
    task : {"binary", "multiclass"}
    classes : list
        Class labels in probability-column order (binary: ``[neg, pos]``).
    n : int
        Number of rows evaluated.
    bins : DataFrame
        Reliability table (see :func:`reliability_bins`). Binary: positive-class
        probability vs. positive rate. Multiclass: top-label confidence vs.
        accuracy.
    metrics : dict
        ``ece``, ``mce``, ``ece_pvalue``, ``ece_null_mean``, ``brier``,
        ``log_loss``, ``temperature``, ``log_loss_tempered``,
        ``ece_tempered`` and, for binary, ``mean_predicted``, ``event_rate``,
        ``in_the_large_z``/``_pvalue``, ``spiegelhalter_z``/``_pvalue``,
        ``slope``, ``intercept``, ``brier_reliability``/``_resolution``/
        ``_uncertainty``; for multiclass, ``accuracy``, ``mean_confidence``,
        ``classwise_ece``.
    calibrated : bool
        ``False`` when the ECE is significant, any bin is significant, or
        (binary) the Spiegelhalter / in-the-large tests reject. The tests are
        Bonferroni-combined (each at ``alpha / 4`` binary, ``alpha / 2``
        multiclass) so a calibrated model is flagged at most ~``alpha`` of the time.
    direction : {"overconfident", "underconfident", "calibrated"}
        From the fitted temperature (``T > 1.05`` overconfident, ``< 0.95``
        underconfident) when not ``calibrated``.
    issues : list of str
        Human-readable reasons behind ``calibrated = False``.
    """

    task: str
    classes: list
    n: int
    bins: pd.DataFrame
    metrics: dict[str, Any]
    calibrated: bool
    direction: str
    issues: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.calibrated

    def to_frame(self) -> pd.DataFrame:
        """The reliability table (a copy)."""
        return self.bins.copy()

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict (numpy scalars converted, NaN → ``None``)."""

        def clean(v):
            if isinstance(v, (np.integer,)):
                return int(v)
            if isinstance(v, (float, np.floating)):
                return None if not np.isfinite(v) else float(v)
            if isinstance(v, np.bool_):
                return bool(v)
            if isinstance(v, dict):
                return {str(k): clean(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [clean(x) for x in v]
            return v

        return {
            "task": self.task,
            "classes": [clean(c) for c in self.classes],
            "n": int(self.n),
            "calibrated": bool(self.calibrated),
            "direction": self.direction,
            "issues": list(self.issues),
            "metrics": clean(self.metrics),
            "bins": [clean(r) for r in self.bins.to_dict(orient="records")],
            "params": clean(self.params),
        }

    def summary(self) -> str:
        """A few lines of plain text."""
        m = self.metrics
        head = "calibrated" if self.calibrated else f"miscalibrated ({self.direction})"
        lines = [
            f"{self.task} calibration, n={self.n}: {head}",
            f"  ECE {m['ece']:.4f} (p={m['ece_pvalue']:.3g}, null mean "
            f"{m['ece_null_mean']:.4f}), MCE {m['mce']:.4f}",
            f"  Brier {m['brier']:.4f}, log loss {m['log_loss']:.4f}",
            f"  temperature T={m['temperature']:.3f}: log loss -> "
            f"{m['log_loss_tempered']:.4f}, ECE -> {m['ece_tempered']:.4f}",
        ]
        if self.task == "binary":
            lines.append(
                f"  mean predicted {m['mean_predicted']:.4f} vs event rate "
                f"{m['event_rate']:.4f}; slope {m['slope']:.3f}, intercept "
                f"{m['intercept']:+.3f}; Spiegelhalter p={m['spiegelhalter_pvalue']:.3g}"
            )
        for issue in self.issues:
            lines.append(f"  - {issue}")
        return "\n".join(lines)

    # ----------------------------------------------------------- rendering

    def section_html(self) -> str:
        """HTML body fragment, stitchable with :func:`ml_xray.report.render_report`."""
        from .report import _ENV

        tpl = _ENV.from_string(_SECTION)
        return tpl.render(r=self, m=self.metrics, rows=self.bins.to_dict(orient="records"))

    def to_html(self, path: str | None = None) -> str:
        """Full self-contained HTML document; also written to ``path`` if given."""
        from .report import _document

        html = _document("ml-xray — calibration report", self.section_html())
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(html)
        return html

    def plot(self, ax=None):
        """Matplotlib reliability diagram (needs the ``[viz]`` extra)."""
        from .report import _require_matplotlib

        plt = _require_matplotlib()
        if ax is None:
            _, ax = plt.subplots(figsize=(5, 5))
        b = self.bins
        ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="perfect")
        yerr = np.vstack([b["observed"] - b["ci_low"], b["ci_high"] - b["observed"]])
        ax.errorbar(
            b["mean_predicted"], b["observed"], yerr=yerr, fmt="o-", capsize=3, label="model"
        )
        xlabel = "predicted probability" if self.task == "binary" else "confidence"
        ylabel = "observed rate" if self.task == "binary" else "accuracy"
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=xlabel, ylabel=ylabel)
        ax.set_title(f"Reliability (ECE {self.metrics['ece']:.3f})")
        ax.legend(loc="upper left")
        return ax


_SECTION = """<div class="summary">
  <span class="pill {{ 'ok' if r.calibrated else 'error' }}">
    {{ 'calibrated' if r.calibrated else 'miscalibrated: ' ~ r.direction }}</span>
  <span class="pill metric">ECE {{ "%.4f"|format(m.ece) }}
    (p={{ "%.3g"|format(m.ece_pvalue) }})</span>
  <span class="pill metric">MCE {{ "%.4f"|format(m.mce) }}</span>
  <span class="pill metric">Brier {{ "%.4f"|format(m.brier) }}</span>
  <span class="pill metric">T {{ "%.3f"|format(m.temperature) }}</span>
</div>
<h2>Calibration ({{ r.task }}, n={{ r.n }})</h2>
{% if r.issues %}<ul>{% for i in r.issues %}<li>{{ i }}</li>{% endfor %}</ul>{% endif %}
<table>
  <thead><tr><th>Bin</th><th>Count</th><th>Mean predicted</th><th>Observed</th>
  <th>Gap</th><th>95% CI</th></tr></thead>
  <tbody>
  {% for b in rows %}
    <tr>
      <td class="col">({{ "%.3f"|format(b.lower) }}, {{ "%.3f"|format(b.upper) }}]</td>
      <td>{{ b.count }}</td>
      <td>{{ "%.4f"|format(b.mean_predicted) }}</td>
      <td>{{ "%.4f"|format(b.observed) }}</td>
      <td class="{{ 'neg' if b.significant else '' }}">{{ "%+.4f"|format(b.gap) }}</td>
      <td class="detail">{{ "%.3f"|format(b.ci_low) }}–{{ "%.3f"|format(b.ci_high) }}</td>
    </tr>
  {% endfor %}
  </tbody>
</table>
"""


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def _prepare(y_true, y_proba, classes):
    y = np.asarray(y_true)
    P = np.asarray(y_proba, dtype=float)
    if y.ndim != 1:
        raise ValueError("y_true must be 1-D")
    if P.ndim == 2 and P.shape[1] == 1:
        P = P[:, 0]
    if P.shape[0] != y.shape[0]:
        raise ValueError(f"y_true has {y.shape[0]} rows but y_proba has {P.shape[0]}")

    y_missing = pd.isna(y)
    rows_ok = ~y_missing & (np.isfinite(P) if P.ndim == 1 else np.isfinite(P).all(axis=1))
    dropped = int((~rows_ok).sum())
    y, P = y[rows_ok], P[rows_ok]
    if len(y) == 0:
        raise ValueError("no rows left after dropping missing labels / non-finite probabilities")
    if np.any(P < -1e-9) or np.any(P > 1 + 1e-9):
        raise ValueError("y_proba must lie in [0, 1]")
    P = np.clip(P, 0.0, 1.0)

    if P.ndim == 1:
        if classes is None:
            classes = sorted(pd.unique(y).tolist())
            if len(classes) == 1:
                only = classes[0]
                if only in (0, 1, True, False):
                    classes = [0, 1]
                else:
                    raise ValueError("only one class in y_true; pass classes=[negative, positive]")
        classes = list(classes)
        if len(classes) != 2:
            raise ValueError(
                f"1-D y_proba needs a binary target; found classes {classes}. "
                "Pass an (n, k) probability matrix for multiclass."
            )
        unknown = set(pd.unique(y).tolist()) - set(classes)
        if unknown:
            raise ValueError(f"y_true has labels not in classes: {sorted(map(str, unknown))}")
        P = np.column_stack([1 - P, P])
    else:
        k = P.shape[1]
        if classes is None:
            classes = sorted(pd.unique(y).tolist())
            if len(classes) != k:
                if set(classes) <= set(range(k)):
                    classes = list(range(k))
                else:
                    raise ValueError(
                        f"y_proba has {k} columns but y_true has {len(classes)} classes; "
                        "pass classes= in column order"
                    )
        classes = list(classes)
        if len(classes) != k:
            raise ValueError(f"classes has {len(classes)} entries but y_proba has {k} columns")
        unknown = set(pd.unique(y).tolist()) - set(classes)
        if unknown:
            raise ValueError(f"y_true has labels not in classes: {sorted(map(str, unknown))}")
        sums = P.sum(axis=1)
        if np.any(np.abs(sums - 1) > 1e-3):
            raise ValueError(
                f"rows of y_proba must sum to 1 (max deviation {np.max(np.abs(sums - 1)):.3g})"
            )
        P = P / sums[:, None]

    lookup = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([lookup[v] for v in y.tolist()], dtype=int)
    return P, y_idx, classes, dropped


def calibration_report(
    y_true,
    y_proba,
    *,
    classes=None,
    n_bins: int = 15,
    strategy: Strategy = "uniform",
    alpha: float = 0.05,
    min_bin_count: int = 10,
    n_resamples: int = 500,
    seed: int = 0,
) -> CalibrationReport:
    """Diagnose how well predicted probabilities match observed frequencies.

    Parameters
    ----------
    y_true : array-like of shape (n,)
        True labels. Rows with a missing label are dropped (counted in
        ``params["dropped_rows"]``).
    y_proba : array-like of shape (n,) or (n, k)
        1-D: probability of the positive class (``classes[1]``) of a binary
        target. 2-D: one column per class, rows summing to 1. Rows with any
        non-finite probability are dropped.
    classes : sequence, optional
        Labels in probability-column order (binary: ``[negative, positive]``).
        Defaults to the sorted unique labels.
    n_bins, strategy : reliability binning; ``"quantile"`` gives equal-mass bins.
    alpha : significance level for bin intervals and the calibration tests.
    min_bin_count : bins smaller than this are never flagged and are excluded
        from the MCE.
    n_resamples : consistency-resampling draws for the ECE p-value (0 skips it).
    seed : RNG seed for the resampling.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    P, y_idx, classes, dropped = _prepare(y_true, y_proba, classes)
    n, k = P.shape
    binary = k == 2
    rng = np.random.default_rng(seed)
    # The verdict combines several tests (ECE, bins, and for binary also
    # in-the-large and Spiegelhalter); Bonferroni keeps its false-alarm rate <= alpha.
    alpha_test = alpha / (4 if binary else 2)

    if binary:
        p_main = P[:, 1]
        hit = (y_idx == 1).astype(float)
    else:
        p_main = P.max(axis=1)
        hit = (P.argmax(axis=1) == y_idx).astype(float)

    bins = reliability_bins(
        p_main,
        hit,
        n_bins=n_bins,
        strategy=strategy,
        alpha=alpha,
        min_bin_count=min_bin_count,
        flag_alpha=alpha_test,
    )
    ece = _ece_from_bins(bins)
    big = bins[bins["count"] >= min_bin_count]
    mce = float(big["gap"].abs().max()) if len(big) else float("nan")

    # Consistency resampling: redraw labels from the model's own probabilities.
    edges = _bin_edges(p_main, n_bins, strategy)
    idx = _assign(p_main, edges)
    nb = len(edges) - 1
    if n_resamples > 0:
        cum = np.cumsum(P, axis=1)
        cum[:, -1] = 1.0
        argmax = P.argmax(axis=1)
        null = np.empty(n_resamples)
        for r in range(n_resamples):
            u = rng.random(n)
            draw = (u[:, None] > cum).sum(axis=1)
            h = (draw == 1).astype(float) if binary else (draw == argmax).astype(float)
            null[r] = _fast_ece(p_main, h, idx, nb)
        ece_p = float((1 + np.sum(null >= ece - 1e-12)) / (n_resamples + 1))
        null_mean = float(null.mean())
    else:
        ece_p, null_mean = float("nan"), float("nan")

    onehot = np.zeros_like(P)
    onehot[np.arange(n), y_idx] = 1.0
    if binary:
        brier = float(np.mean((P[:, 1] - onehot[:, 1]) ** 2))
    else:
        brier = float(np.mean(np.sum((P - onehot) ** 2, axis=1)))
    log_loss = _nll(P, y_idx)

    T = fit_temperature(P, y_idx)
    P_t = _temper(P, T)
    p_t = P_t[:, 1] if binary else P_t.max(axis=1)
    hit_t = hit if binary else (P_t.argmax(axis=1) == y_idx).astype(float)
    ece_t = expected_calibration_error(p_t, hit_t, n_bins=n_bins, strategy=strategy)

    metrics: dict[str, Any] = {
        "ece": ece,
        "mce": mce,
        "ece_pvalue": ece_p,
        "ece_null_mean": null_mean,
        "brier": brier,
        "log_loss": log_loss,
        "temperature": T,
        "log_loss_tempered": _nll(P_t, y_idx),
        "ece_tempered": ece_t,
    }

    issues: list[str] = []
    if binary:
        y01 = hit
        mean_p, rate = float(p_main.mean()), float(y01.mean())
        se = np.sqrt(np.sum(p_main * (1 - p_main))) / n
        z_large = float((rate - mean_p) / se) if se > 0 else float("nan")
        p_large = float(2 * norm.sf(abs(z_large))) if np.isfinite(z_large) else float("nan")
        sz, sp = spiegelhalter_z(y01, p_main)
        if 0 < rate < 1:
            intercept, slope = _logistic_recalibration(y01, p_main)
        else:
            intercept, slope = float("nan"), float("nan")
        w = bins["count"] / n
        rel = float((w * (bins["mean_predicted"] - bins["observed"]) ** 2).sum())
        res = float((w * (bins["observed"] - rate) ** 2).sum())
        metrics.update(
            mean_predicted=mean_p,
            event_rate=rate,
            in_the_large_z=z_large,
            in_the_large_pvalue=p_large,
            spiegelhalter_z=sz,
            spiegelhalter_pvalue=sp,
            slope=slope,
            intercept=intercept,
            brier_reliability=rel,
            brier_resolution=res,
            brier_uncertainty=rate * (1 - rate),
        )
        if np.isfinite(p_large) and p_large < alpha_test:
            word = "over" if mean_p > rate else "under"
            issues.append(
                f"calibration-in-the-large: mean predicted {mean_p:.4f} vs event rate "
                f"{rate:.4f} ({word}-predicts, p={p_large:.3g})"
            )
        if np.isfinite(sp) and sp < alpha_test:
            issues.append(f"Spiegelhalter test rejects calibration (Z={sz:.2f}, p={sp:.3g})")
    else:
        cw = []
        for c in range(k):
            cw.append(
                expected_calibration_error(
                    P[:, c], (y_idx == c).astype(float), n_bins=n_bins, strategy=strategy
                )
            )
        metrics.update(
            accuracy=float(hit.mean()),
            mean_confidence=float(p_main.mean()),
            classwise_ece=float(np.mean(cw)),
            classwise_ece_per_class={str(c): float(v) for c, v in zip(classes, cw)},
        )

    if np.isfinite(ece_p) and ece_p < alpha_test:
        issues.append(
            f"ECE {ece:.4f} exceeds what sampling noise gives a calibrated model "
            f"(null mean {null_mean:.4f}, p={ece_p:.3g})"
        )
    n_sig = int(bins["significant"].sum())
    if n_sig:
        flagged = bins.loc[bins["significant"]]
        worst = flagged.iloc[int(flagged["gap"].abs().to_numpy().argmax())]
        issues.append(
            f"{n_sig} bin(s) miscalibrated (Bonferroni-adjusted Wilson test); worst "
            f"({worst['lower']:.3f}, {worst['upper']:.3f}]: predicted "
            f"{worst['mean_predicted']:.3f}, observed {worst['observed']:.3f} "
            f"(n={int(worst['count'])})"
        )

    calibrated = not issues
    if calibrated:
        direction = "calibrated"
    elif T > 1.05:
        direction = "overconfident"
    elif T < 0.95:
        direction = "underconfident"
    elif binary and metrics["mean_predicted"] > metrics["event_rate"]:
        direction = "over-predicts"
    elif binary:
        direction = "under-predicts"
    else:
        direction = "miscalibrated"

    return CalibrationReport(
        task="binary" if binary else "multiclass",
        classes=classes,
        n=n,
        bins=bins,
        metrics=metrics,
        calibrated=calibrated,
        direction=direction,
        issues=issues,
        params={
            "n_bins": n_bins,
            "strategy": strategy,
            "alpha": alpha,
            "min_bin_count": min_bin_count,
            "n_resamples": n_resamples,
            "seed": seed,
            "dropped_rows": dropped,
        },
    )
