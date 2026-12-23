"""Diagnostics for ordinal classification predictions.

Ordinal targets -- severity grades, star ratings, risk tiers, Likert answers,
disease stages -- have classes in a meaningful *order*. Plain accuracy treats
predicting "1 star" for a "5 star" review the same as predicting "4 stars";
nominal metrics also miss failures that only make sense with an order, such as
predictions squeezed toward the middle classes or probability vectors with two
separate peaks. This module checks hard ordinal predictions (and, optionally,
the class-probability matrix behind them) on held-out rows. It needs only
arrays: the true labels, predicted labels and/or an ``(n, K)`` probability
matrix whose columns follow the class order.

:class:`OrdinalDiagnostics` reports

- **ordinal agreement**: exact accuracy, adjacent accuracy (within one class),
  mean absolute error in class steps, quadratic and linear weighted kappa and
  Kendall's tau-b, with row-bootstrap 95% percentile intervals;
- **error distance**: how far wrong the errors are -- the histogram of signed
  class distances and the rate of *far* errors (two or more classes away)
  compared with the rate expected by chance from the two marginals (the same
  independence baseline weighted kappa uses);
- **direction and range**: over- vs under-prediction with an exact sign test,
  the slope of the predicted class index on the true index (``< 1`` means
  predictions are *compressed* toward the middle classes, ``> 1`` stretched
  toward the extremes) with a bootstrap CI, and a Stuart-Maxwell test of
  marginal homogeneity -- does the model predict each class as often as it
  occurs? -- with the per-class count shift;
- **per-class table**: support, recall with Wilson CI, precision, mean signed
  error and MAE for each true class;

and, when ``proba`` is given,

- **ranked probability score** (RPS, the ordinal Brier score on cumulative
  probabilities) and log loss, with skill vs a constant class-prior forecast
  (training frequencies when ``y_train`` or ``prior`` is given) and a paired
  t-test on the per-row RPS difference;
- **cumulative-cut calibration**: for every cut ``y > c_k`` (``K - 1`` binary
  problems that together make the ordinal model) the observed rate against the
  mean predicted probability (a calibration-in-the-large z-test), the Brier
  score and the AUC, Benjamini-Hochberg controlled across cuts;
- **unimodality**: the share of rows whose probability vector has more than
  one peak. Well-specified ordinal models (cumulative-link, ordinal boosting)
  give single-peaked rows; many two-peaked rows suggest a nominal classifier
  that ignores the order;
- **decision rule**: MAE of the argmax class vs the *median* class of each
  row's distribution (which minimises expected absolute error), with a paired
  test, so you know whether switching the decision rule alone would help.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .slices.metrics import benjamini_hochberg

__all__ = [
    "OrdinalDiagnostics",
    "OrdinalReport",
    "OrdinalClass",
    "OrdinalCut",
    "weighted_kappa",
    "ranked_probability_score",
    "stuart_maxwell",
    "is_unimodal",
]


# --------------------------------------------------------------------------
# Core helpers (array in, array out)
# --------------------------------------------------------------------------


def _confusion(t: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(t * k + p, minlength=k * k).reshape(k, k).astype(float)


def _kappa_from_confusion(cm: np.ndarray, power: float) -> float:
    k = cm.shape[0]
    n = cm.sum()
    if n == 0 or k < 2:
        return math.nan
    idx = np.arange(k)
    w = (np.abs(idx[:, None] - idx[None, :]) / (k - 1)) ** power
    expected = np.outer(cm.sum(axis=1), cm.sum(axis=0)) / n
    den = float((w * expected).sum())
    if den == 0:
        return math.nan
    return 1.0 - float((w * cm).sum()) / den


def weighted_kappa(y_true: Any, y_pred: Any, n_classes: int, *, power: float = 2.0) -> float:
    """Cohen's weighted kappa on integer class indices ``0..n_classes-1``.

    ``power=2`` is quadratic weighted kappa (QWK), ``power=1`` linear.
    """
    t = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.asarray(y_pred, dtype=int).reshape(-1)
    if t.shape != p.shape:
        raise ValueError("y_true and y_pred must have the same length")
    return _kappa_from_confusion(_confusion(t, p, n_classes), power)


def ranked_probability_score(y_true: Any, proba: Any) -> np.ndarray:
    """Per-row ranked probability score, normalised to ``[0, 1]``.

    ``RPS = sum_k (F_k - 1[y <= k])^2 / (K - 1)`` over the first ``K - 1``
    cumulative probabilities ``F_k``. ``y_true`` holds class indices.
    """
    t = np.asarray(y_true, dtype=int).reshape(-1)
    P = np.asarray(proba, dtype=float)
    if P.ndim != 2 or P.shape[0] != t.size:
        raise ValueError("proba must be an (n, K) matrix with one row per label")
    k = P.shape[1]
    if k < 2:
        raise ValueError("need at least two classes")
    F = np.cumsum(P, axis=1)[:, :-1]
    obs = (t[:, None] <= np.arange(k - 1)[None, :]).astype(float)
    return ((F - obs) ** 2).sum(axis=1) / (k - 1)


def stuart_maxwell(cm: Any) -> tuple[float, float, int]:
    """Stuart-Maxwell test of marginal homogeneity for a ``K x K`` paired table.

    Returns ``(statistic, p_value, df)``. Rows are truth, columns predictions;
    under the null each class is predicted exactly as often as it occurs.
    Classes absent from both margins are dropped; a singular covariance is
    handled with the pseudo-inverse (degrees of freedom = its rank).
    """
    cm = np.asarray(cm, dtype=float)
    keep = (cm.sum(axis=0) + cm.sum(axis=1)) > 0
    cm = cm[np.ix_(keep, keep)]
    k = cm.shape[0]
    if k < 2:
        return (0.0, 1.0, 0)
    rows, cols = cm.sum(axis=1), cm.sum(axis=0)
    d = (rows - cols)[:-1]
    S = -(cm + cm.T)
    np.fill_diagonal(S, rows + cols - 2 * np.diag(cm))
    S = S[:-1, :-1]
    rank = int(np.linalg.matrix_rank(S))
    if rank == 0:
        return (0.0, 1.0, 0)
    stat = float(d @ np.linalg.pinv(S) @ d)
    return stat, float(stats.chi2.sf(stat, df=rank)), rank


def is_unimodal(proba: Any, *, tol: float = 1e-9) -> np.ndarray:
    """Boolean per row: is the probability vector single-peaked?

    Steps smaller than ``tol`` count as flat; a row is unimodal when its
    non-flat steps never go down and then up again.
    """
    P = np.asarray(proba, dtype=float)
    if P.ndim != 2:
        raise ValueError("proba must be an (n, K) matrix")
    if P.shape[1] < 3:
        return np.ones(P.shape[0], dtype=bool)
    s = np.sign(np.diff(P, axis=1))
    s[np.abs(np.diff(P, axis=1)) <= tol] = 0
    seen_down = np.zeros(P.shape[0], dtype=bool)
    ok = np.ones(P.shape[0], dtype=bool)
    for j in range(s.shape[1]):
        ok &= ~(seen_down & (s[:, j] > 0))
        seen_down |= s[:, j] < 0
    return ok


def _wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def _auc(score: np.ndarray, label: np.ndarray) -> float:
    pos = int(label.sum())
    neg = label.size - pos
    if pos == 0 or neg == 0:
        return math.nan
    r = stats.rankdata(score)
    return float((r[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def _paired(diff: np.ndarray) -> tuple[float, tuple[float, float], float]:
    n = diff.size
    m = float(diff.mean()) if n else math.nan
    if n < 2:
        return m, (math.nan, math.nan), math.nan
    se = float(diff.std(ddof=1)) / math.sqrt(n)
    if se == 0:
        return m, (m, m), (1.0 if m == 0 else 0.0)
    crit = float(stats.t.ppf(0.975, n - 1))
    p = float(2 * stats.t.sf(abs(m / se), n - 1))
    return m, (m - crit * se, m + crit * se), p


def _slope(t: np.ndarray, p: np.ndarray) -> float:
    vt = float(np.var(t))
    if vt == 0:
        return math.nan
    return float(np.mean((t - t.mean()) * (p - p.mean()))) / vt


def _num(x: Any) -> Any:
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# --------------------------------------------------------------------------
# Report objects
# --------------------------------------------------------------------------


@dataclass
class OrdinalClass:
    """Per-true-class row of the ordinal report."""

    label: Any
    index: int
    support: int
    n_predicted: int
    recall: float
    recall_ci_low: float
    recall_ci_high: float
    precision: float
    mean_signed_error: float
    mae: float

    @property
    def count_shift(self) -> int:
        """Predicted minus true count (``> 0``: class is over-predicted)."""
        return self.n_predicted - self.support

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["label"] = _label(self.label)
        d["count_shift"] = self.count_shift
        return d


@dataclass
class OrdinalCut:
    """Calibration of one cumulative cut ``y > classes[index]``."""

    above: Any
    index: int
    observed_rate: float
    mean_predicted: float
    z: float
    p_value: float
    brier: float
    auc: float
    significant: bool = False

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["above"] = _label(self.above)
        return d


def _label(x: Any) -> Any:
    if isinstance(x, (np.generic,)):
        return x.item()
    return x


@dataclass
class OrdinalReport:
    """Result of :class:`OrdinalDiagnostics`.

    Headline numbers are attributes with ``*_ci`` bootstrap intervals;
    :attr:`classes` is the per-class table, :attr:`cuts` the cumulative-cut
    calibration table (empty without ``proba``) and :attr:`findings` short
    human-readable problems.
    """

    n: int
    n_dropped: int
    labels: list
    fdr: float
    prediction_source: str
    accuracy: float
    accuracy_ci: tuple[float, float]
    adjacent_accuracy: float
    mae: float
    mae_ci: tuple[float, float]
    qwk: float
    qwk_ci: tuple[float, float]
    linear_kappa: float
    linear_kappa_ci: tuple[float, float]
    kendall_tau: float
    kendall_p_value: float
    # error distance
    distance_counts: dict
    far_error_rate: float
    far_error_rate_ci: tuple[float, float]
    chance_far_error_rate: float
    far_share_of_errors: float
    # direction / range
    n_over: int
    n_under: int
    sign_p_value: float
    mean_signed_error: float
    slope: float
    slope_ci: tuple[float, float]
    marginal_stat: float
    marginal_df: int
    marginal_p_value: float
    classes: list[OrdinalClass]
    # probabilistic (NaN / empty without proba)
    has_proba: bool
    rps: float
    log_loss: float
    baseline_source: str
    baseline_rps: float
    rps_skill: float
    rps_diff: float
    rps_diff_ci: tuple[float, float]
    rps_diff_p_value: float
    multimodal_rate: float
    argmax_mae: float
    median_mae: float
    median_gain: float
    median_gain_ci: tuple[float, float]
    median_gain_p_value: float
    cuts: list[OrdinalCut]
    findings: list[str]

    @property
    def ok(self) -> bool:
        """``True`` when no finding was raised."""
        return not self.findings

    def __bool__(self) -> bool:
        return self.ok

    @property
    def range_shape(self) -> str:
        lo, hi = self.slope_ci
        if hi < 1:
            return "compressed toward the middle"
        if lo > 1:
            return "stretched toward the extremes"
        return "range ok"

    def miscalibrated_cuts(self) -> list[OrdinalCut]:
        """Significant cumulative cuts, largest gap first."""
        out = [c for c in self.cuts if c.significant]
        return sorted(out, key=lambda c: -abs(c.observed_rate - c.mean_predicted))

    def classes_frame(self) -> pd.DataFrame:
        return pd.DataFrame([c.to_dict() for c in self.classes])

    def cuts_frame(self) -> pd.DataFrame:
        cols = list(OrdinalCut.__dataclass_fields__)
        return pd.DataFrame([c.to_dict() for c in self.cuts], columns=cols)

    def to_frame(self) -> pd.DataFrame:
        """Per-class table."""
        return self.classes_frame()

    def to_dict(self) -> dict:
        out: dict[str, Any] = {}
        for key, value in self.__dict__.items():
            if key in ("classes", "cuts"):
                continue
            if isinstance(value, (tuple, list)):
                value = [_num(_label(v)) for v in value]
            elif isinstance(value, dict):
                value = {str(k): _num(v) for k, v in value.items()}
            else:
                value = _num(value)
            out[key] = value
        out["range_shape"] = self.range_shape
        out["classes"] = [{k: _num(v) for k, v in c.to_dict().items()} for c in self.classes]
        out["cuts"] = [{k: _num(v) for k, v in c.to_dict().items()} for c in self.cuts]
        return out

    def to_json(self, path: str | None = None, **kwargs) -> str:
        text = json.dumps(self.to_dict(), indent=2, **kwargs)
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text

    def summary(self) -> str:
        def ci(c: tuple[float, float], fmt: str = ".3f") -> str:
            return f"{c[0]:{fmt}}..{c[1]:{fmt}}"

        lines = [
            f"Ordinal predictions: n={self.n}, {len(self.labels)} classes "
            f"({self.labels[0]!s} < ... < {self.labels[-1]!s}), from {self.prediction_source}"
            + (f", {self.n_dropped} rows dropped" if self.n_dropped else ""),
            f"  accuracy   {self.accuracy:.3f} ({ci(self.accuracy_ci)}), "
            f"adjacent {self.adjacent_accuracy:.3f}",
            f"  MAE        {self.mae:.3f} classes ({ci(self.mae_ci)})",
            f"  QWK        {self.qwk:.3f} ({ci(self.qwk_ci)}), linear kappa "
            f"{self.linear_kappa:.3f}, Kendall tau-b {self.kendall_tau:.3f}",
            f"  far errors {self.far_error_rate:.3f} of rows ({ci(self.far_error_rate_ci)}) vs "
            f"{self.chance_far_error_rate:.3f} by chance; {self.far_share_of_errors:.1%} of errors",
            f"  direction  {self.n_over} over / {self.n_under} under (sign p="
            f"{self.sign_p_value:.3g}); slope {self.slope:.3f} ({ci(self.slope_ci)}) -> "
            f"{self.range_shape}",
            f"  marginals  Stuart-Maxwell chi2={self.marginal_stat:.2f} df={self.marginal_df} "
            f"(p={self.marginal_p_value:.3g})",
        ]
        if self.has_proba:
            lo, hi = self.rps_diff_ci
            lines += [
                f"  RPS        {self.rps:.4g} vs {self.baseline_source} baseline "
                f"{self.baseline_rps:.4g}: skill {self.rps_skill:+.3f} "
                f"(diff 95% CI {lo:.4g}..{hi:.4g}, p={self.rps_diff_p_value:.3g}); "
                f"log loss {self.log_loss:.4g}",
                f"  shape      {self.multimodal_rate:.1%} of rows multi-peaked; MAE argmax "
                f"{self.argmax_mae:.3f} vs median class {self.median_mae:.3f} "
                f"(p={self.median_gain_p_value:.3g})",
                "  cut            observed  predicted  p        Brier    AUC",
            ]
            for c in self.cuts:
                flag = " *" if c.significant else ""
                lines.append(
                    f"  > {str(c.above):<12} {c.observed_rate:8.3f}  {c.mean_predicted:9.3f}  "
                    f"{c.p_value:7.3g}  {c.brier:7.4f}  {c.auc:.3f}{flag}"
                )
        lines.append("  class          n      recall  95% CI         precision  mean err  shift")
        for c in self.classes:
            lines.append(
                f"  {str(c.label):<12} {c.support:6d}  {c.recall:6.3f}  "
                f"{c.recall_ci_low:.3f}-{c.recall_ci_high:.3f}  {c.precision:9.3f}  "
                f"{c.mean_signed_error:+8.3f}  {c.count_shift:+d}"
            )
        if self.findings:
            lines.append("Findings:")
            lines.extend(f"  - {f}" for f in self.findings)
        else:
            lines.append("No problems found.")
        return "\n".join(lines)

    def to_html(self, path: str | None = None) -> str:
        from .report import _document

        html = _document("ml-xray ordinal predictions", ordinal_section(self))
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(html)
        return html


def ordinal_section(report: OrdinalReport) -> str:
    """Render an :class:`OrdinalReport` as an HTML section."""
    from .report import _ENV

    template = _ENV.from_string("""<h2>Ordinal predictions</h2>
<p class="subtitle">{{ r.n }} rows &bull; {{ r.labels|length }} ordered classes</p>
<div class="summary">
  <span class="pill {{ 'ok' if r.ok else 'warn' }}">QWK {{ "%.3f"|format(r.qwk) }}</span>
  <span class="pill metric">MAE {{ "%.3f"|format(r.mae) }}</span>
  <span class="pill metric">accuracy {{ "%.1f"|format(r.accuracy * 100) }}%</span>
  <span class="pill metric">far errors {{ "%.1f"|format(r.far_error_rate * 100) }}%</span>
  {% if r.has_proba %}<span class="pill metric">RPS skill {{ "%+.3f"|format(r.rps_skill) }}</span>
  {% endif %}
</div>
{% if r.findings %}<ul>{% for f in r.findings %}<li>{{ f }}</li>{% endfor %}</ul>
{% else %}<p class="empty">Ordinal predictions look healthy. &#10003;</p>{% endif %}
<table>
  <thead><tr><th>Class</th><th>n</th><th>Recall</th><th>95% CI</th><th>Precision</th>
  <th>Mean error</th><th>Count shift</th></tr></thead>
  <tbody>{% for c in r.classes %}<tr>
    <td>{{ c.label }}</td><td>{{ c.support }}</td><td>{{ "%.3f"|format(c.recall) }}</td>
    <td>{{ "%.3f"|format(c.recall_ci_low) }}&ndash;{{ "%.3f"|format(c.recall_ci_high) }}</td>
    <td>{{ "%.3f"|format(c.precision) }}</td><td>{{ "%+.3f"|format(c.mean_signed_error) }}</td>
    <td>{{ "%+d"|format(c.count_shift) }}</td></tr>{% endfor %}</tbody>
</table>
{% if r.cuts %}<table>
  <thead><tr><th>Cut</th><th>Observed</th><th>Predicted</th><th>p</th><th>Brier</th>
  <th>AUC</th></tr></thead>
  <tbody>{% for c in r.cuts %}<tr><td>&gt; {{ c.above }}</td>
    <td>{{ "%.3f"|format(c.observed_rate) }}</td><td>{{ "%.3f"|format(c.mean_predicted) }}</td>
    <td>{{ "%.3g"|format(c.p_value) }}</td><td>{{ "%.4f"|format(c.brier) }}</td>
    <td>{{ "%.3f"|format(c.auc) }}</td></tr>{% endfor %}</tbody>
</table>{% endif %}""")
    return template.render(r=report)


# --------------------------------------------------------------------------
# Analyzer
# --------------------------------------------------------------------------

_NAN2 = (math.nan, math.nan)


class OrdinalDiagnostics:
    """Check ordinal class predictions against held-out labels.

    Parameters
    ----------
    classes : sequence, optional
        The class labels **in order** (lowest first). Defaults to the sorted
        unique labels seen (or ``0..K-1`` for integer-coded labels with a
        ``K``-column ``proba``). Pass it for string labels whose order is not
        alphabetical.
    fdr : float
        Significance level for every test; the cumulative-cut tests are
        Benjamini-Hochberg controlled at this rate.
    n_boot : int
        Row-bootstrap resamples for the agreement / far-error / slope CIs.
    unimodal_tol : float
        Probability steps smaller than this count as flat in the unimodality
        check.
    max_multimodal_rate : float
        Share of multi-peaked probability rows above which a finding is raised.
    random_state : int or None
        Seed for the bootstrap.
    """

    def __init__(
        self,
        classes: Any = None,
        *,
        fdr: float = 0.05,
        n_boot: int = 1000,
        unimodal_tol: float = 1e-6,
        max_multimodal_rate: float = 0.05,
        random_state: int | None = 0,
    ) -> None:
        if not 0 < fdr < 1:
            raise ValueError("fdr must be in (0, 1)")
        if n_boot < 0:
            raise ValueError("n_boot must be >= 0")
        self.classes = None if classes is None else list(classes)
        if self.classes is not None and len(set(self.classes)) != len(self.classes):
            raise ValueError("classes must be unique")
        self.fdr = fdr
        self.n_boot = int(n_boot)
        self.unimodal_tol = unimodal_tol
        self.max_multimodal_rate = max_multimodal_rate
        self.random_state = random_state

    # ------------------------------------------------------------------
    def _resolve_classes(self, y, y_pred, y_train, k_proba) -> list:
        if self.classes is not None:
            labels = list(self.classes)
        else:
            seen = [
                pd.unique(np.asarray(v, dtype=object).reshape(-1))
                for v in (y, y_pred, y_train)
                if v is not None
            ]
            found = {
                v
                for s in seen
                for v in s
                if v is not None and not (isinstance(v, float) and math.isnan(v))
            }
            labels = sorted(found)
            ints = all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in found)
            if k_proba is not None and ints and found and min(found) >= 0 and max(found) < k_proba:
                # integer-coded classes 0..K-1 matching the proba columns
                labels = list(range(k_proba))
        if k_proba is not None and len(labels) != k_proba:
            raise ValueError(
                f"proba has {k_proba} columns but {len(labels)} classes were found; "
                "pass classes= in order"
            )
        if len(labels) < 2:
            raise ValueError("need at least two ordered classes")
        return labels

    @staticmethod
    def _encode(values: Any, mapping: dict, name: str) -> np.ndarray:
        arr = np.asarray(values, dtype=object).reshape(-1)
        out = np.empty(arr.size, dtype=int)
        for i, v in enumerate(arr):
            if v is None or (isinstance(v, float) and math.isnan(v)):
                out[i] = -1
                continue
            try:
                out[i] = mapping[v]
            except KeyError:
                raise ValueError(f"{name} contains label {v!r} not in classes") from None
        return out

    # ------------------------------------------------------------------
    def fit(
        self,
        y_true: Any,
        y_pred: Any = None,
        *,
        proba: Any = None,
        y_train: Any = None,
        prior: Any = None,
    ) -> OrdinalReport:
        """Diagnose ordinal predictions.

        Parameters
        ----------
        y_true : array-like of labels
        y_pred : array-like of labels, optional
            Hard predictions. Defaults to the argmax of ``proba``.
        proba : array-like (n, K), optional
            Class probabilities, columns in class order.
        y_train : array-like of labels, optional
            Training labels; their frequencies are the RPS baseline.
        prior : array-like (K,), optional
            Explicit baseline class probabilities (overrides ``y_train``).
        """
        if y_pred is None and proba is None:
            raise ValueError("pass y_pred, proba, or both")
        y_arr = np.asarray(y_true, dtype=object).reshape(-1)
        n_all = y_arr.size
        P = None
        if proba is not None:
            P = np.asarray(proba, dtype=float)
            if P.ndim != 2 or P.shape[0] != n_all:
                raise ValueError("proba must be (n, K) with one row per label")
        if y_pred is not None and np.asarray(y_pred, dtype=object).reshape(-1).size != n_all:
            raise ValueError("y_true and y_pred must have the same length")

        labels = self._resolve_classes(y_true, y_pred, y_train, None if P is None else P.shape[1])
        k = len(labels)
        mapping = {lab: i for i, lab in enumerate(labels)}
        t = self._encode(y_arr, mapping, "y_true")
        keep = t >= 0
        if P is not None:
            if np.any(P[np.isfinite(P)] < 0):
                raise ValueError("proba must be non-negative")
            sums = P.sum(axis=1)
            keep &= np.isfinite(sums) & (sums > 0)
        if y_pred is not None:
            p_hard = self._encode(y_pred, mapping, "y_pred")
            keep &= p_hard >= 0
        t = t[keep]
        n = int(t.size)
        if n == 0:
            raise ValueError("no usable rows")
        if P is not None:
            P = P[keep]
            sums = P.sum(axis=1)
            if np.any(np.abs(sums - 1) > 1e-3):
                raise ValueError("proba rows must sum to 1")
            P = P / sums[:, None]
        if y_pred is not None:
            p = p_hard[keep]
            source = "y_pred"
        else:
            p = np.argmax(P, axis=1)
            source = "argmax of proba"

        rng = np.random.default_rng(self.random_state)
        cm = _confusion(t, p, k)
        d = p - t
        err = np.abs(d)
        idx = np.arange(k)
        far_w = (np.abs(idx[:, None] - idx[None, :]) >= 2).astype(float)
        row_m, col_m = cm.sum(axis=1) / n, cm.sum(axis=0) / n
        chance_far = float((np.outer(row_m, col_m) * far_w).sum())

        # bootstrap
        boots = {"acc": [], "mae": [], "qwk": [], "lwk": [], "far": [], "slope": []}
        for _ in range(self.n_boot):
            b = rng.integers(0, n, n)
            tb, pb = t[b], p[b]
            cmb = _confusion(tb, pb, k)
            eb = np.abs(pb - tb)
            boots["acc"].append(float((eb == 0).mean()))
            boots["mae"].append(float(eb.mean()))
            boots["qwk"].append(_kappa_from_confusion(cmb, 2.0))
            boots["lwk"].append(_kappa_from_confusion(cmb, 1.0))
            boots["far"].append(float((eb >= 2).mean()))
            boots["slope"].append(_slope(tb.astype(float), pb.astype(float)))

        def pct(key: str) -> tuple[float, float]:
            vals = np.asarray(boots[key], dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                return _NAN2
            lo, hi = np.percentile(vals, [2.5, 97.5])
            return (float(lo), float(hi))

        if np.unique(t).size > 1 and np.unique(p).size > 1:
            kt = stats.kendalltau(t, p)
            tau, tau_p = float(kt[0]), float(kt[1])
        else:
            tau, tau_p = math.nan, math.nan
        n_over, n_under = int((d > 0).sum()), int((d < 0).sum())
        sign_p = (
            float(stats.binomtest(n_over, n_over + n_under, 0.5).pvalue)
            if n_over + n_under
            else 1.0
        )
        sm_stat, sm_p, sm_df = stuart_maxwell(cm)
        n_err = int((err > 0).sum())

        classes = []
        for j, lab in enumerate(labels):
            mask = t == j
            sup = int(mask.sum())
            hit = int((mask & (p == j)).sum())
            npred = int((p == j).sum())
            lo, hi = _wilson(hit, sup)
            classes.append(
                OrdinalClass(
                    label=lab,
                    index=j,
                    support=sup,
                    n_predicted=npred,
                    recall=hit / sup if sup else math.nan,
                    recall_ci_low=lo,
                    recall_ci_high=hi,
                    precision=hit / npred if npred else math.nan,
                    mean_signed_error=float(d[mask].mean()) if sup else math.nan,
                    mae=float(err[mask].mean()) if sup else math.nan,
                )
            )

        prob = self._probabilistic(t, P, k, labels, y_train, prior, mapping)

        report = OrdinalReport(
            n=n,
            n_dropped=int(n_all - n),
            labels=list(labels),
            fdr=self.fdr,
            prediction_source=source,
            accuracy=float((err == 0).mean()),
            accuracy_ci=pct("acc"),
            adjacent_accuracy=float((err <= 1).mean()),
            mae=float(err.mean()),
            mae_ci=pct("mae"),
            qwk=_kappa_from_confusion(cm, 2.0),
            qwk_ci=pct("qwk"),
            linear_kappa=_kappa_from_confusion(cm, 1.0),
            linear_kappa_ci=pct("lwk"),
            kendall_tau=tau,
            kendall_p_value=tau_p,
            distance_counts={int(v): int((d == v).sum()) for v in range(-(k - 1), k)},
            far_error_rate=float((err >= 2).mean()),
            far_error_rate_ci=pct("far"),
            chance_far_error_rate=chance_far,
            far_share_of_errors=float((err >= 2).sum() / n_err) if n_err else 0.0,
            n_over=n_over,
            n_under=n_under,
            sign_p_value=sign_p,
            mean_signed_error=float(d.mean()),
            slope=_slope(t.astype(float), p.astype(float)),
            slope_ci=pct("slope"),
            marginal_stat=sm_stat,
            marginal_df=sm_df,
            marginal_p_value=sm_p,
            classes=classes,
            findings=[],
            **prob,
        )
        report.findings = self._findings(report)
        return report

    # ------------------------------------------------------------------
    def _probabilistic(self, t, P, k, labels, y_train, prior, mapping) -> dict:
        if P is None:
            return dict(
                has_proba=False,
                rps=math.nan,
                log_loss=math.nan,
                baseline_source="none",
                baseline_rps=math.nan,
                rps_skill=math.nan,
                rps_diff=math.nan,
                rps_diff_ci=_NAN2,
                rps_diff_p_value=math.nan,
                multimodal_rate=math.nan,
                argmax_mae=math.nan,
                median_mae=math.nan,
                median_gain=math.nan,
                median_gain_ci=_NAN2,
                median_gain_p_value=math.nan,
                cuts=[],
            )
        n = t.size
        if prior is not None:
            base = np.asarray(prior, dtype=float).reshape(-1)
            if base.size != k or np.any(base < 0) or base.sum() <= 0:
                raise ValueError("prior must be k non-negative weights")
            base = base / base.sum()
            source = "prior"
        elif y_train is not None:
            tr = self._encode(y_train, mapping, "y_train")
            tr = tr[tr >= 0]
            base = (np.bincount(tr, minlength=k) + 0.5) / (tr.size + 0.5 * k)
            source = "training"
        else:
            base = (np.bincount(t, minlength=k) + 0.5) / (n + 0.5 * k)
            source = "eval-marginal"
        rps_rows = ranked_probability_score(t, P)
        base_rows = ranked_probability_score(t, np.broadcast_to(base, (n, k)))
        rps, brps = float(rps_rows.mean()), float(base_rows.mean())
        diff, diff_ci, diff_p = _paired(rps_rows - base_rows)
        ll = float(-np.log(np.clip(P[np.arange(n), t], 1e-15, 1)).mean())

        F = np.cumsum(P, axis=1)
        argmax = np.argmax(P, axis=1)
        median = np.minimum((F < 0.5 - 1e-12).sum(axis=1), k - 1)
        e_arg, e_med = np.abs(argmax - t), np.abs(median - t)
        gain, gain_ci, gain_p = _paired((e_arg - e_med).astype(float))

        cuts = []
        for j in range(k - 1):
            q = 1.0 - F[:, j]
            obs = t > j
            var = float((q * (1 - q)).sum())
            o, e = float(obs.sum()), float(q.sum())
            if var > 0:
                z = (o - e) / math.sqrt(var)
                pv = float(2 * stats.norm.sf(abs(z)))
            else:
                z, pv = (0.0, 1.0) if o == e else (math.inf, 0.0)
            cuts.append(
                OrdinalCut(
                    above=labels[j],
                    index=j,
                    observed_rate=o / n,
                    mean_predicted=e / n,
                    z=z,
                    p_value=pv,
                    brier=float(((q - obs) ** 2).mean()),
                    auc=_auc(q, obs),
                )
            )
        sig = benjamini_hochberg(np.array([c.p_value for c in cuts]), alpha=self.fdr)
        for c, s in zip(cuts, sig):
            c.significant = bool(s)

        return dict(
            has_proba=True,
            rps=rps,
            log_loss=ll,
            baseline_source=source,
            baseline_rps=brps,
            rps_skill=1 - rps / brps if brps > 0 else math.nan,
            rps_diff=diff,
            rps_diff_ci=diff_ci,
            rps_diff_p_value=diff_p,
            multimodal_rate=float((~is_unimodal(P, tol=self.unimodal_tol)).mean()),
            argmax_mae=float(e_arg.mean()),
            median_mae=float(e_med.mean()),
            median_gain=gain,
            median_gain_ci=gain_ci,
            median_gain_p_value=gain_p,
            cuts=cuts,
        )

    # ------------------------------------------------------------------
    def _findings(self, r: OrdinalReport) -> list[str]:
        out: list[str] = []
        k = len(r.labels)
        lo, hi = r.qwk_ci
        if not (lo > 0):
            out.append(
                f"agreement is not better than chance: QWK {r.qwk:.3f} (95% CI {lo:.3f}..{hi:.3f})"
            )
        if k >= 3 and r.far_error_rate > 0:
            flo, fhi = r.far_error_rate_ci
            if not (fhi < r.chance_far_error_rate):
                out.append(
                    f"far errors (2+ classes off) on {r.far_error_rate:.1%} of rows are not rarer "
                    f"than chance ({r.chance_far_error_rate:.1%}): the model ignores class order"
                )
        if r.sign_p_value < self.fdr and r.n_over + r.n_under:
            word = "over-predicts" if r.n_over > r.n_under else "under-predicts"
            out.append(
                f"the model {word}: {r.n_over} errors too high vs {r.n_under} too low "
                f"(sign test p={r.sign_p_value:.3g})"
            )
        if r.range_shape != "range ok":
            out.append(
                f"predictions are {r.range_shape}: slope of predicted on true class "
                f"{r.slope:.3f} (95% CI {r.slope_ci[0]:.3f}..{r.slope_ci[1]:.3f})"
            )
        if r.marginal_p_value < self.fdr:
            shifts = sorted(r.classes, key=lambda c: -abs(c.count_shift))[:3]
            desc = ", ".join(f"{c.label} {c.count_shift:+d}" for c in shifts if c.count_shift)
            out.append(
                f"predicted class counts differ from the truth (Stuart-Maxwell "
                f"p={r.marginal_p_value:.3g}): {desc}"
            )
        if r.has_proba:
            bad = r.miscalibrated_cuts()
            if bad:
                desc = ", ".join(
                    f"P(y > {c.above}) observed {c.observed_rate:.3f} vs predicted "
                    f"{c.mean_predicted:.3f}"
                    for c in bad[:4]
                )
                out.append(f"{len(bad)} cumulative cut(s) miscalibrated: {desc}")
            if r.multimodal_rate > self.max_multimodal_rate:
                out.append(
                    f"{r.multimodal_rate:.1%} of probability rows have two or more peaks: the "
                    "probabilities look nominal, not ordinal"
                )
            if r.median_gain > 0 and r.median_gain_p_value < self.fdr:
                out.append(
                    f"predicting each row's median class instead of the argmax cuts MAE from "
                    f"{r.argmax_mae:.3f} to {r.median_mae:.3f} (p={r.median_gain_p_value:.3g})"
                )
            dlo, dhi = r.rps_diff_ci
            if not (dhi < 0):
                out.append(
                    f"no significant RPS gain over the {r.baseline_source} class-prior baseline "
                    f"(skill {r.rps_skill:+.3f}, diff 95% CI {dlo:.4g}..{dhi:.4g})"
                )
        return out
