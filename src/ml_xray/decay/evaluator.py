"""Model performance decay over time.

:class:`DecayEval` takes predictions that were scored after the fact (labels
arrived later) together with a timestamp per row and answers four questions:

1. **How does the metric move window by window?** Calendar windows
   (``windows="W"``, ``"M"``, ...) or equal-count windows (``windows=12``),
   each with a row-bootstrap confidence interval. Windows with fewer than
   ``min_rows`` rows are kept but marked ``sparse`` and left out of the tests.
2. **Is there a trend?** An inverse-variance meta-regression of the window
   metric on time, with DerSimonian-Laird between-window variance so that
   ordinary window-to-window wobble isn't read as a trend, cross-checked by a
   tie-corrected Mann-Kendall test and Sen's slope.
3. **When did it change?** Binary segmentation of the per-row loss at window
   boundaries. Each split is tested by permuting whole windows (rows stay with
   their window), so within-window clustering can't produce a false break.
4. **Why?** Recent vs reference windows: the metric gap with a bootstrap CI;
   per-slice gaps (Welch test on per-row loss, Benjamini-Hochberg q); an
   exact shift-share split of the loss change into *within-slice* degradation,
   *mix* (slice composition) and *new/vanished levels*; and, per feature, the
   loss the reference rows would have had under the recent feature
   distribution (1-D importance reweighting), i.e. how much of the decay that
   feature's drift alone can explain. The label and the prediction are
   included as ``<label>`` and ``<prediction>`` rows.

ml-xray never trains models: everything here works from ``y_true``,
``y_pred`` / ``y_score`` and timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..lint.base import Finding, Severity

__all__ = [
    "DecayEval",
    "DecayReport",
    "mann_kendall",
    "window_changepoints",
    "METRICS",
    "HIGHER_IS_BETTER",
]

METRICS = ("accuracy", "error", "log_loss", "brier", "auc", "mae", "mse", "rmse", "r2")
HIGHER_IS_BETTER = frozenset({"accuracy", "auc", "r2"})
_CLASSIFICATION = frozenset({"accuracy", "error", "log_loss", "brier", "auc"})
_REGRESSION = frozenset({"mae", "mse", "rmse", "r2"})
# metrics that are a function of the mean per-row loss
_DECOMPOSABLE = frozenset({"accuracy", "error", "log_loss", "brier", "mae", "mse", "rmse"})
_EPS = 1e-15
_BOOT_CELLS = 4_000_000  # max bootstrap index cells materialised at once


# --------------------------------------------------------------------------- #
# statistics helpers
# --------------------------------------------------------------------------- #
def mann_kendall(values: Any, t: Any = None) -> dict[str, float]:
    """Tie-corrected Mann-Kendall trend test and Sen's slope.

    Parameters
    ----------
    values : array-like
        Series in time order (NaNs are dropped).
    t : array-like, optional
        Time positions for Sen's slope (default ``0..n-1``).

    Returns
    -------
    dict
        ``s``, ``z``, ``p_value`` (two-sided), ``tau`` and ``sen_slope``
        (median pairwise slope per unit of ``t``).
    """
    y = np.asarray(values, dtype=float)
    tt = np.arange(len(y), dtype=float) if t is None else np.asarray(t, dtype=float)
    ok = np.isfinite(y) & np.isfinite(tt)
    y, tt = y[ok], tt[ok]
    n = len(y)
    out = {"n": n, "s": np.nan, "z": np.nan, "p_value": np.nan, "tau": np.nan}
    out["sen_slope"] = np.nan
    if n < 3:
        return out
    i, j = np.triu_indices(n, k=1)
    dy = y[j] - y[i]
    s = float(np.sign(dy).sum())
    _, counts = np.unique(y, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - np.sum(counts * (counts - 1) * (2 * counts + 5))) / 18.0
    if var <= 0:
        z = 0.0
    else:
        z = (s - np.sign(s)) / np.sqrt(var)
    dt = tt[j] - tt[i]
    good = dt != 0
    sen = float(np.median(dy[good] / dt[good])) if good.any() else np.nan
    out.update(
        s=s,
        z=float(z),
        p_value=float(2 * stats.norm.sf(abs(z))),
        tau=s / (n * (n - 1) / 2),
        sen_slope=sen,
    )
    return out


def _bh(p: np.ndarray) -> np.ndarray:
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


def _interval_pairs(w: int, min_windows: int) -> tuple[np.ndarray, np.ndarray]:
    """All intervals [a, b) with >= min_windows inside and outside."""
    a, b = np.triu_indices(w + 1, k=1)
    keep = (b - a >= min_windows) & (w - (b - a) >= min_windows)
    return a[keep], b[keep]


def _interval_stat(sums, counts, sigma, a, b):
    """Max over intervals of the standardized interval-vs-rest mean difference.

    ``sums``/``counts`` are 2-D (one window ordering per row). Covers single
    splits (``a == 0`` or ``b == w``) and epidemic changes (a bump in the
    middle) alike. Returns (max statistic, argmax interval index) per row.
    """
    zero = np.zeros((sums.shape[0], 1))
    cs = np.concatenate([zero, np.cumsum(sums, axis=1)], axis=1)
    cn = np.concatenate([zero, np.cumsum(counts, axis=1)], axis=1)
    tot_s, tot_n = cs[:, -1:], cn[:, -1:]
    s_in = cs[:, b] - cs[:, a]
    n_in = cn[:, b] - cn[:, a]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.abs(s_in - n_in / tot_n * tot_s) / (sigma * np.sqrt(n_in * (tot_n - n_in) / tot_n))
    t = np.where(np.isfinite(t), t, 0.0)
    k = np.argmax(t, axis=1)
    return t[np.arange(len(k)), k], k


def window_changepoints(
    window_sums: Any,
    window_counts: Any,
    sigma: float,
    *,
    alpha: float = 0.05,
    max_changepoints: int = 3,
    min_windows: int = 2,
    n_perm: int = 999,
    seed: int = 0,
) -> list[dict[str, float]]:
    """Binary segmentation of a per-row loss at window boundaries.

    Each step finds, inside the current segment, the interval of windows whose
    mean loss differs most (standardized) from the rest of the segment -- a
    single split when the interval touches an end, two change points for a
    temporary bump. Its p-value comes from permuting the order of the windows
    inside the segment, so rows never leave their window and within-window
    clustering can't create a break. The price is resolution: with ``W``
    windows the smallest attainable p-value is roughly the number of ways to
    place the changed windows contiguously over ``C(W, k)``, so a change in
    the last 3 of 10 windows can't reach p < 0.05 -- use more windows.

    Parameters
    ----------
    window_sums, window_counts : array-like
        Per-window sum of the loss and number of rows, in time order.
    sigma : float
        Per-row standard deviation of the loss (scales the statistic only).
    alpha : float
        Split only when the permutation p-value is below ``alpha``.
    max_changepoints : int
        Stop once this many change points have been found.
    min_windows : int
        Minimum windows in any resulting piece.
    n_perm : int
        Permutations per test.
    seed : int
        Random seed.

    Returns
    -------
    list of dict
        ``boundary`` (index of the first window after the change), ``stat``,
        ``p_value``, ``segment_start``, ``segment_end``; sorted by boundary.
    """
    sums = np.asarray(window_sums, dtype=float)
    counts = np.asarray(window_counts, dtype=float)
    rng = np.random.default_rng(seed)
    found: list[dict[str, float]] = []
    queue = [(0, len(sums))]
    if not np.isfinite(sigma) or sigma <= 0:
        return found
    while queue and len(found) < max_changepoints:
        best = None
        for lo, hi in queue:
            w = hi - lo
            if w < 2 * min_windows:
                continue
            a, b = _interval_pairs(w, min_windows)
            s, c = sums[lo:hi], counts[lo:hi]
            t_obs, k = _interval_stat(s[None, :], c[None, :], sigma, a, b)
            exceed = 0
            step = max(1, 2_000_000 // len(a))
            for p0 in range(0, n_perm, step):
                m = min(step, n_perm - p0)
                perms = np.argsort(rng.random((m, w)), axis=1)
                t_null, _ = _interval_stat(s[perms], c[perms], sigma, a, b)
                exceed += int(np.sum(t_null >= t_obs[0] - 1e-12))
            p = (1 + exceed) / (n_perm + 1)
            cuts = [lo + int(x) for x in (a[k[0]], b[k[0]]) if 0 < x < w]
            cand = {"cuts": cuts, "stat": float(t_obs[0]), "p_value": float(p), "seg": (lo, hi)}
            if p < alpha and (best is None or cand["stat"] > best["stat"]):
                best = cand
        if best is None:
            break
        lo, hi = best["seg"]
        for cut in best["cuts"]:
            found.append(
                {
                    "boundary": cut,
                    "stat": best["stat"],
                    "p_value": best["p_value"],
                    "segment_start": lo,
                    "segment_end": hi,
                }
            )
        queue.remove((lo, hi))
        edges = [lo, *best["cuts"], hi]
        queue += list(zip(edges[:-1], edges[1:]))
    return sorted(found, key=lambda d: d["boundary"])


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    pos = y == 1
    n1 = int(pos.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(s)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
@dataclass
class DecayReport:
    """Result of :meth:`DecayEval.fit`.

    Attributes
    ----------
    task, metric : str
        Task type and evaluated metric (``higher_is_better`` says which way
        is good).
    windows : pandas.DataFrame
        One row per window: ``window``, ``start``, ``n``, ``metric``,
        ``ci_low``, ``ci_high``, ``se``, ``mean_loss``, ``sparse``,
        ``segment``.
    trend : dict
        Meta-regression slope per window step (``slope``, ``se``, ``p_value``,
        ``tau2``) and the Mann-Kendall result (``mk_*``, ``sen_slope``).
    changepoints : pandas.DataFrame
        One row per detected change: first window after it, before/after
        metric, ``delta`` (after - before), ``worse``, ``stat``, ``p_value``.
    comparison : dict
        Reference vs recent: windows used, rows, metrics, ``delta``
        (recent - reference) with bootstrap CI and p-value, ``worse``,
        ``decayed`` (worse and CI excludes 0).
    slices : pandas.DataFrame
        Per (column, level) reference vs recent metric and loss gap with
        Welch z, p and BH ``q_value``.
    mix : pandas.DataFrame
        Per slice column: total loss change and its exact split into
        ``within``, ``mix`` and ``new_levels``.
    drift : pandas.DataFrame
        Per feature (plus ``<label>``/``<prediction>``): total variation
        distance between reference and recent, the reweighted reference loss
        and the share of the loss change it explains.
    findings : list of Finding
    """

    task: str
    metric: str
    higher_is_better: bool
    n_rows: int
    windows: pd.DataFrame
    trend: dict[str, float]
    changepoints: pd.DataFrame
    comparison: dict[str, Any]
    slices: pd.DataFrame
    mix: pd.DataFrame
    drift: pd.DataFrame
    findings: list[Finding] = field(default_factory=list)

    def summary(self) -> str:
        c = self.comparison
        return (
            f"{self.metric}: reference {c['metric_reference']:.4g} -> recent "
            f"{c['metric_recent']:.4g} (delta {c['delta']:+.4g}, 95% CI "
            f"[{c['ci_low']:+.4g}, {c['ci_high']:+.4g}]); "
            f"{len(self.changepoints)} change point(s); trend p={self.trend['p_value']:.3g}"
        )

    def to_dict(self) -> dict[str, Any]:
        def _df(df: pd.DataFrame) -> list[dict[str, Any]]:
            return [
                {k: (v.item() if isinstance(v, np.generic) else v) for k, v in r.items()}
                for r in df.astype(object).where(df.notna(), None).to_dict("records")
            ]

        def _clean(d: dict[str, Any]) -> dict[str, Any]:
            out = {}
            for k, v in d.items():
                if isinstance(v, np.generic):
                    v = v.item()
                if isinstance(v, float) and not np.isfinite(v):
                    v = None
                out[k] = v
            return out

        windows = self.windows.copy()
        windows["start"] = windows["start"].astype(str)
        return {
            "task": self.task,
            "metric": self.metric,
            "higher_is_better": self.higher_is_better,
            "n_rows": self.n_rows,
            "windows": _df(windows),
            "trend": _clean(self.trend),
            "changepoints": _df(self.changepoints.astype({"start": str})),
            "comparison": _clean(self.comparison),
            "slices": _df(self.slices),
            "mix": _df(self.mix),
            "drift": _df(self.drift),
            "findings": [
                {"check": f.check, "severity": str(f.severity.name), "message": f.message}
                for f in self.findings
            ],
        }

    def to_markdown(self, max_rows: int = 10) -> str:
        c = self.comparison
        lines = [
            f"## Performance decay: {self.metric}",
            "",
            self.summary(),
            "",
            "| window | n | metric | 95% CI | segment |",
            "|---|---:|---:|---|---:|",
        ]
        for r in self.windows.itertuples():
            flag = " (sparse)" if r.sparse else ""
            lines.append(
                f"| {r.window}{flag} | {r.n} | {r.metric:.4g} | "
                f"[{r.ci_low:.4g}, {r.ci_high:.4g}] | {r.segment} |"
            )
        lines += [
            "",
            f"Reference windows {c['reference_windows']} vs recent {c['recent_windows']}.",
        ]
        if len(self.changepoints):
            lines += ["", "**Change points**", ""]
            for r in self.changepoints.itertuples():
                lines.append(
                    f"- from {r.window}: {r.metric_before:.4g} -> {r.metric_after:.4g} "
                    f"(p={r.p_value:.3g})"
                )
        if len(self.slices):
            top = self.slices.sort_values("p_value").head(max_rows)
            lines += ["", "| slice | ref | recent | delta | q |", "|---|---:|---:|---:|---:|"]
            for r in top.itertuples():
                lines.append(
                    f"| {r.column}={r.level} | {r.metric_reference:.4g} | "
                    f"{r.metric_recent:.4g} | {r.delta:+.4g} | {r.q_value:.3g} |"
                )
        if len(self.drift):
            top = self.drift.head(max_rows)
            lines += ["", "| feature | TV distance | loss explained |", "|---|---:|---:|"]
            for r in top.itertuples():
                lines.append(f"| {r.feature} | {r.tv_distance:.3f} | {r.explained_share:.0%} |")
        if self.findings:
            lines += ["", "**Findings**", ""]
            lines += [f"- [{f.severity.name}] {f.message}" for f in self.findings]
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# evaluator
# --------------------------------------------------------------------------- #
class DecayEval:
    """Track a model metric over time and explain where it went.

    Parameters
    ----------
    metric : str, optional
        One of :data:`METRICS`. Default ``"accuracy"`` for classification
        (``"log_loss"`` is not default because labels may be predicted
        without scores) and ``"mae"`` for regression.
    task : {"auto", "classification", "regression"}
        ``"auto"`` infers from ``metric``, ``y_score`` and the labels.
    windows : str or int
        Pandas period alias (``"D"``, ``"W"``, ``"M"``, ``"Q"``) for calendar
        windows, or an int for that many equal-count windows (rows sharing a
        timestamp stay together).
    n_reference, n_recent : int, optional
        Windows in the reference (first) and recent (last) sets. Defaults:
        a quarter of the windows and an eighth (both at least 1).
    min_rows : int
        Windows with fewer rows are ``sparse`` (shown, not tested).
    min_slice_rows : int
        Rows needed in both reference and recent for a slice to be tested.
    n_boot, n_perm : int
        Bootstrap replicates and change-point permutations.
    alpha : float
        Significance level for CIs, tests and findings.
    max_changepoints : int
        Maximum change points.
    seed : int
        Random seed (results are deterministic for a given seed).
    """

    def __init__(
        self,
        metric: str | None = None,
        *,
        task: str = "auto",
        windows: str | int = "M",
        n_reference: int | None = None,
        n_recent: int | None = None,
        min_rows: int = 30,
        min_slice_rows: int = 30,
        n_boot: int = 500,
        n_perm: int = 999,
        alpha: float = 0.05,
        max_changepoints: int = 3,
        seed: int = 0,
    ) -> None:
        if metric is not None and metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}; choose from {METRICS}")
        if task not in ("auto", "classification", "regression"):
            raise ValueError("task must be 'auto', 'classification' or 'regression'")
        if isinstance(windows, (int, np.integer)) and int(windows) < 2:
            raise ValueError("need at least 2 windows")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.metric = metric
        self.task = task
        self.windows = windows
        self.n_reference = n_reference
        self.n_recent = n_recent
        self.min_rows = int(min_rows)
        self.min_slice_rows = int(min_slice_rows)
        self.n_boot = int(n_boot)
        self.n_perm = int(n_perm)
        self.alpha = float(alpha)
        self.max_changepoints = int(max_changepoints)
        self.seed = int(seed)
        self.report_: DecayReport | None = None

    # ------------------------------------------------------------------ setup
    def _resolve_task(self, y_true, y_pred, y_score) -> tuple[str, str]:
        metric, task = self.metric, self.task
        if task == "auto":
            if metric in _CLASSIFICATION or y_score is not None:
                task = "classification"
            elif metric in _REGRESSION:
                task = "regression"
            else:
                yt = np.asarray(y_true)
                if yt.dtype.kind in "biuOUSb":
                    task = "classification"
                else:
                    vals = yt[np.isfinite(yt.astype(float))]
                    integral = np.all(vals == np.round(vals))
                    task = (
                        "classification"
                        if integral and len(np.unique(vals)) <= 20
                        else "regression"
                    )
        if metric is None:
            metric = "accuracy" if task == "classification" else "mae"
        if task == "classification" and metric in _REGRESSION:
            raise ValueError(f"metric {metric!r} needs task='regression'")
        if task == "regression" and metric in _CLASSIFICATION:
            raise ValueError(f"metric {metric!r} needs task='classification'")
        return task, metric

    def _losses(self, task, metric, y_true, y_pred, y_score):
        """Per-row loss (lower is better) plus arrays for non-decomposable metrics."""
        n = len(y_true)
        if task == "regression":
            if y_pred is None:
                raise ValueError("regression needs y_pred")
            yt = np.asarray(y_true, dtype=float)
            yp = np.asarray(y_pred, dtype=float)
            if not (np.isfinite(yt).all() and np.isfinite(yp).all()):
                raise ValueError("y_true / y_pred contain non-finite values")
            err = yp - yt
            loss = np.abs(err) if metric == "mae" else err**2
            return loss, yt, yp, None
        yt = np.asarray(y_true)
        score = None if y_score is None else np.asarray(y_score, dtype=float)
        classes = None
        if score is not None:
            if score.ndim == 2 and score.shape[1] == 1:
                score = score[:, 0]
            if score.shape[0] != n:
                raise ValueError("y_score has a different length from y_true")
            classes = np.unique(yt)
        if metric in ("log_loss", "brier", "auc") and score is None:
            raise ValueError(f"metric {metric!r} needs y_score")
        if score is not None and score.ndim == 1:
            if len(classes) > 2:
                raise ValueError("1-D y_score needs a binary target")
            pos = classes[-1]
            ybin = (yt == pos).astype(float)
            if metric == "auc":
                if y_pred is None and not ((score >= 0) & (score <= 1)).all():
                    raise ValueError("auc with non-probability scores needs y_pred")
                in01 = ((score >= 0) & (score <= 1)).all()
                loss = (score - ybin) ** 2 if in01 else (np.asarray(y_pred) != yt) * 1.0
                return loss, ybin, None, score
            if metric in ("log_loss", "brier"):
                p = np.clip(score, _EPS, 1 - _EPS)
                if metric == "log_loss":
                    loss = -(ybin * np.log(p) + (1 - ybin) * np.log(1 - p))
                else:
                    loss = (score - ybin) ** 2
                return loss, ybin, None, score
            if y_pred is None:
                y_pred = np.where(score >= 0.5, pos, classes[0])
        elif score is not None:  # 2-D probabilities, columns = sorted classes
            if score.shape[1] < len(classes):
                raise ValueError("y_score has fewer columns than classes in y_true")
            if score.shape[1] == len(classes):
                col = np.searchsorted(classes, yt)
            else:  # some classes absent from y_true: assume integer labels 0..k-1
                col = yt.astype(int)
            if metric == "auc":
                raise ValueError("auc is supported for binary targets only")
            if metric == "log_loss":
                return -np.log(np.clip(score[np.arange(n), col], _EPS, 1)), yt, None, None
            if metric == "brier":
                onehot = np.zeros_like(score)
                onehot[np.arange(n), col] = 1.0
                return ((score - onehot) ** 2).sum(axis=1), yt, None, None
            if y_pred is None:
                labels = classes if score.shape[1] == len(classes) else np.arange(score.shape[1])
                y_pred = labels[np.argmax(score, axis=1)]
        if y_pred is None:
            raise ValueError("classification needs y_pred or y_score")
        yp = np.asarray(y_pred)
        if len(yp) != n:
            raise ValueError("y_pred has a different length from y_true")
        return (yp != yt).astype(float), yt, yp, None

    def _window_codes(self, ts: pd.Series) -> tuple[np.ndarray, list, np.ndarray, np.ndarray]:
        """Return (codes per row, labels, start per window, numeric position)."""
        if isinstance(self.windows, str):
            dt = pd.to_datetime(ts)
            if dt.dt.tz is not None:
                dt = dt.dt.tz_convert(None)
            per = dt.dt.to_period(self.windows)
            uniq = per.drop_duplicates().sort_values()
            codes = pd.Index(uniq).get_indexer(per)
            labels = [str(p) for p in uniq]
            starts = np.array([p.start_time for p in uniq], dtype=object)
            pos = np.array([p.ordinal for p in uniq], dtype=float)
            return codes, labels, starts, pos - pos[0]
        k = int(self.windows)
        is_dt = pd.api.types.is_datetime64_any_dtype(ts) or ts.dtype == object
        t = pd.to_datetime(ts) if is_dt else ts.astype(float)
        tv = np.asarray(t.rank(method="first").to_numpy(), dtype=float)
        tnum = np.asarray(t.rank(method="min").to_numpy(), dtype=float)
        edges = np.quantile(tv, np.linspace(0, 1, k + 1)[1:-1])
        raw = np.searchsorted(edges, tnum, side="left")
        uniq = np.unique(raw)
        codes = np.searchsorted(uniq, raw)
        starts = np.array([t[codes == c].min() for c in range(len(uniq))], dtype=object)
        labels = [f"w{c:02d}" for c in range(len(uniq))]
        return codes, labels, starts, np.arange(len(uniq), dtype=float)

    # -------------------------------------------------------------- metrics
    def _metric(self, metric, rows, loss, yt, yp, score) -> float:
        if len(rows) == 0:
            return np.nan
        if metric in _DECOMPOSABLE:
            m = float(loss[rows].mean())
            return 1 - m if metric == "accuracy" else (np.sqrt(m) if metric == "rmse" else m)
        if metric == "auc":
            return _auc(yt[rows], score[rows])
        y, p = yt[rows], yp[rows]
        ss_tot = float(((y - y.mean()) ** 2).sum())
        return 1 - float(((y - p) ** 2).sum()) / ss_tot if ss_tot > 0 else np.nan

    def _boot(self, metric, rows, loss, yt, yp, score, rng) -> np.ndarray:
        m = len(rows)
        if m < 2 or self.n_boot < 2:
            return np.full(max(self.n_boot, 1), np.nan)
        out = np.empty(self.n_boot)
        if metric == "auc":
            return self._boot_auc(rows, yt, score, rng)
        step = max(1, _BOOT_CELLS // m)
        for b0 in range(0, self.n_boot, step):
            b1 = min(self.n_boot, b0 + step)
            idx = rows[rng.integers(0, m, size=(b1 - b0, m))]
            if metric in _DECOMPOSABLE:
                v = loss[idx].mean(axis=1)
                out[b0:b1] = (
                    1 - v if metric == "accuracy" else (np.sqrt(v) if metric == "rmse" else v)
                )
            elif metric == "r2":
                y, p = yt[idx], yp[idx]
                ss_tot = ((y - y.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    out[b0:b1] = np.where(
                        ss_tot > 0, 1 - ((y - p) ** 2).sum(axis=1) / ss_tot, np.nan
                    )
        return out

    def _boot_auc(self, rows, yt, score, rng) -> np.ndarray:
        """Bootstrap AUC from resampling counts over tie groups (no re-sorting)."""
        m = len(rows)
        s = score[rows]
        y = yt[rows]
        _, grp = np.unique(s, return_inverse=True)
        n_grp = int(grp.max()) + 1
        out = np.empty(self.n_boot)
        for i in range(self.n_boot):
            c = np.bincount(rng.integers(0, m, size=m), minlength=m).astype(float)
            pos = np.bincount(grp, weights=c * y, minlength=n_grp)
            neg = np.bincount(grp, weights=c * (1 - y), minlength=n_grp)
            n1, n0 = pos.sum(), neg.sum()
            if n1 == 0 or n0 == 0:
                out[i] = np.nan
                continue
            below = np.cumsum(neg) - neg
            out[i] = float(np.sum(pos * (below + 0.5 * neg)) / (n1 * n0))
        return out

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        y_true: Any,
        y_pred: Any = None,
        timestamps: Any = None,
        *,
        y_score: Any = None,
        groups: Any = None,
        X: Any = None,
    ) -> DecayEval:
        """Evaluate decay.

        Parameters
        ----------
        y_true : array-like of shape (n,)
        y_pred : array-like of shape (n,), optional
            Hard predictions (required for regression and for accuracy/error
            unless ``y_score`` is given).
        timestamps : array-like of shape (n,)
            Scoring time per row (datetimes for calendar windows; numbers or
            datetimes for equal-count windows).
        y_score : array-like, optional
            Positive-class probability (binary) or ``(n, k)`` probabilities.
        groups : Series, DataFrame or dict of arrays, optional
            Slice columns for per-slice decay and the mix decomposition.
        X : DataFrame, optional
            Features for drift attribution (row-aligned with ``y_true``).

        Returns
        -------
        DecayEval
            ``self``; the result is in :attr:`report_` and :meth:`report`.
        """
        if timestamps is None:
            raise ValueError("timestamps are required")
        y_true = np.asarray(y_true)
        n = len(y_true)
        ts = pd.Series(
            np.asarray(timestamps)
            if not isinstance(timestamps, pd.Series)
            else timestamps.to_numpy()
        )
        if len(ts) != n:
            raise ValueError("timestamps have a different length from y_true")
        if ts.isna().any():
            raise ValueError("timestamps contain missing values")
        task, metric = self._resolve_task(y_true, y_pred, y_score)
        loss, yt, yp, score = self._losses(task, metric, y_true, y_pred, y_score)
        codes, labels, starts, pos = self._window_codes(ts)
        n_win = len(labels)
        if n_win < 2:
            raise ValueError("all rows fall in one window; use a finer `windows`")
        rng = np.random.default_rng(self.seed)
        z = stats.norm.ppf(1 - self.alpha / 2)
        hib = metric in HIGHER_IS_BETTER
        sign = -1.0 if hib else 1.0  # harm = sign * delta

        order = np.argsort(codes, kind="stable")
        bounds = np.searchsorted(codes[order], np.arange(n_win + 1))
        win_rows = [order[bounds[w] : bounds[w + 1]] for w in range(n_win)]

        recs = []
        for w, rows in enumerate(win_rows):
            val = self._metric(metric, rows, loss, yt, yp, score)
            bt = self._boot(metric, rows, loss, yt, yp, score, rng)
            fin = bt[np.isfinite(bt)]
            lo, hi = (
                np.quantile(fin, [self.alpha / 2, 1 - self.alpha / 2])
                if len(fin) > 1
                else (np.nan, np.nan)
            )
            recs.append(
                {
                    "window": labels[w],
                    "start": starts[w],
                    "n": len(rows),
                    "metric": val,
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "se": float(fin.std(ddof=1)) if len(fin) > 1 else np.nan,
                    "mean_loss": float(loss[rows].mean()),
                    "sparse": len(rows) < self.min_rows,
                }
            )
        wdf = pd.DataFrame(recs)

        # ---- trend
        trend = self._trend(wdf, pos)

        # ---- change points (dense windows only)
        dense = np.flatnonzero(~wdf["sparse"].to_numpy())
        sums = np.array([loss[win_rows[w]].sum() for w in dense])
        cnts = np.array([len(win_rows[w]) for w in dense], dtype=float)
        dense_rows = np.concatenate([win_rows[w] for w in dense]) if len(dense) else []
        sigma = float(np.std(loss[dense_rows], ddof=1)) if len(dense_rows) > 1 else np.nan
        cps = window_changepoints(
            sums,
            cnts,
            sigma,
            alpha=self.alpha,
            max_changepoints=self.max_changepoints,
            n_perm=self.n_perm,
            seed=self.seed + 1,
        )
        segment = np.zeros(n_win, dtype=int)
        cp_recs = []
        dense_bounds = [0] + [c["boundary"] for c in cps] + [len(dense)]
        for s_i in range(len(dense_bounds) - 1):
            first = dense[dense_bounds[s_i]] if dense_bounds[s_i] < len(dense) else n_win
            segment[first:] = s_i
        for i, c in enumerate(cps):
            before = np.concatenate(
                [win_rows[w] for w in dense[dense_bounds[i] : dense_bounds[i + 1]]]
            )
            after = np.concatenate(
                [win_rows[w] for w in dense[dense_bounds[i + 1] : dense_bounds[i + 2]]]
            )
            mb = self._metric(metric, before, loss, yt, yp, score)
            ma = self._metric(metric, after, loss, yt, yp, score)
            w_first = dense[c["boundary"]]
            cp_recs.append(
                {
                    "window": labels[w_first],
                    "start": starts[w_first],
                    "metric_before": mb,
                    "metric_after": ma,
                    "delta": ma - mb,
                    "worse": bool(sign * (ma - mb) > 0),
                    "stat": c["stat"],
                    "p_value": c["p_value"],
                }
            )
        wdf["segment"] = segment
        cp_cols = ["window", "start", "metric_before", "metric_after", "delta", "worse"]
        cpdf = pd.DataFrame(cp_recs, columns=cp_cols + ["stat", "p_value"])

        # ---- reference vs recent
        n_ref = self.n_reference or max(1, n_win // 4)
        n_rec = self.n_recent or max(1, n_win // 8)
        if n_ref + n_rec > n_win:
            raise ValueError("n_reference + n_recent exceeds the number of windows")
        ref_rows = np.concatenate(win_rows[:n_ref])
        rec_rows = np.concatenate(win_rows[n_win - n_rec :])
        m_ref = self._metric(metric, ref_rows, loss, yt, yp, score)
        m_rec = self._metric(metric, rec_rows, loss, yt, yp, score)
        d_boot = self._boot(metric, rec_rows, loss, yt, yp, score, rng) - self._boot(
            metric, ref_rows, loss, yt, yp, score, rng
        )
        d_fin = d_boot[np.isfinite(d_boot)]
        if len(d_fin) > 1:
            d_lo, d_hi = np.quantile(d_fin, [self.alpha / 2, 1 - self.alpha / 2])
            p_d = min(1.0, 2 * min((d_fin <= 0).mean(), (d_fin >= 0).mean()) + 1 / len(d_fin))
        else:
            d_lo = d_hi = p_d = np.nan
        delta = m_rec - m_ref
        worse = bool(sign * delta > 0)
        comparison = {
            "reference_windows": f"{labels[0]}..{labels[n_ref - 1]}",
            "recent_windows": f"{labels[n_win - n_rec]}..{labels[-1]}",
            "n_reference": len(ref_rows),
            "n_recent": len(rec_rows),
            "metric_reference": m_ref,
            "metric_recent": m_rec,
            "delta": delta,
            "relative": delta / abs(m_ref) if m_ref else np.nan,
            "ci_low": float(d_lo),
            "ci_high": float(d_hi),
            "p_value": float(p_d),
            "worse": worse,
            "decayed": bool(worse and np.isfinite(d_lo) and (d_lo > 0 or d_hi < 0)),
            "loss_reference": float(loss[ref_rows].mean()),
            "loss_recent": float(loss[rec_rows].mean()),
        }

        # ---- slices + mix
        sl, mix = self._slices(groups, n, metric, loss, yt, yp, score, ref_rows, rec_rows, sign, z)

        # ---- drift attribution
        drift = self._drift(X, n, task, y_true, yp, score, loss, ref_rows, rec_rows)

        rep = DecayReport(
            task=task,
            metric=metric,
            higher_is_better=hib,
            n_rows=n,
            windows=wdf,
            trend=trend,
            changepoints=cpdf,
            comparison=comparison,
            slices=sl,
            mix=mix,
            drift=drift,
        )
        rep.findings = self._findings(rep, sign)
        self.report_ = rep
        return self

    def report(self) -> DecayReport:
        """Return the :class:`DecayReport` from the last :meth:`fit`."""
        if self.report_ is None:
            raise RuntimeError("call fit() first")
        return self.report_

    # ------------------------------------------------------------- pieces
    def _trend(self, wdf: pd.DataFrame, pos: np.ndarray) -> dict[str, float]:
        ok = (~wdf["sparse"]) & np.isfinite(wdf["metric"]) & (wdf["se"] > 0)
        y = wdf.loc[ok, "metric"].to_numpy(float)
        v = wdf.loc[ok, "se"].to_numpy(float) ** 2
        x = pos[ok.to_numpy()]
        out: dict[str, float] = {"n_windows": int(ok.sum()), "slope": np.nan, "se": np.nan}
        out.update(p_value=np.nan, tau2=np.nan)
        mk = mann_kendall(y, x)
        out.update(
            mk_tau=mk["tau"], mk_z=mk["z"], mk_p_value=mk["p_value"], sen_slope=mk["sen_slope"]
        )
        k = len(y)
        if k < 3 or np.ptp(x) == 0:
            return out
        xm = np.column_stack([np.ones(k), x])

        def wls(w):
            a = xm.T @ (w[:, None] * xm)
            cov = np.linalg.inv(a)
            beta = cov @ (xm.T @ (w * y))
            return beta, cov

        w = 1 / v
        beta, cov = wls(w)
        q = float(np.sum(w * (y - xm @ beta) ** 2))
        denom = float(w.sum() - np.trace(cov @ (xm.T @ ((w**2)[:, None] * xm))))
        tau2 = max(0.0, (q - (k - 2)) / denom) if denom > 0 else 0.0
        beta, cov = wls(1 / (v + tau2))
        se = float(np.sqrt(cov[1, 1]))
        t = beta[1] / se
        out.update(
            slope=float(beta[1]),
            se=se,
            p_value=float(2 * stats.t.sf(abs(t), df=k - 2)),
            tau2=tau2,
        )
        return out

    @staticmethod
    def _group_frame(groups: Any, n: int) -> pd.DataFrame | None:
        if groups is None:
            return None
        if isinstance(groups, pd.DataFrame):
            g = groups.reset_index(drop=True)
        elif isinstance(groups, dict):
            g = pd.DataFrame({k: np.asarray(v, dtype=object) for k, v in groups.items()})
        elif isinstance(groups, pd.Series):
            g = groups.reset_index(drop=True).to_frame(groups.name or "group")
        else:
            g = pd.DataFrame({"group": np.asarray(groups, dtype=object)})
        if len(g) != n:
            raise ValueError("groups have a different length from y_true")
        return g

    def _slices(self, groups, n, metric, loss, yt, yp, score, ref_rows, rec_rows, sign, z):
        g = self._group_frame(groups, n)
        sl_cols = [
            "column", "level", "n_reference", "n_recent", "metric_reference", "metric_recent",
            "delta", "worse", "loss_delta", "z", "p_value", "q_value",
        ]  # fmt: skip
        mix_cols = ["column", "loss_change", "within", "mix", "new_levels", "mix_share"]
        if g is None:
            return pd.DataFrame(columns=sl_cols), pd.DataFrame(columns=mix_cols)
        recs, mrecs = [], []
        for col in g.columns:
            vals = g[col].astype(object).where(g[col].notna(), "<missing>").astype(str).to_numpy()
            r_lv, r_inv = np.unique(vals[ref_rows], return_inverse=True)
            c_lv, c_inv = np.unique(vals[rec_rows], return_inverse=True)
            r_n = np.bincount(r_inv, minlength=len(r_lv)).astype(float)
            c_n = np.bincount(c_inv, minlength=len(c_lv)).astype(float)
            r_l = np.bincount(r_inv, weights=loss[ref_rows], minlength=len(r_lv)) / r_n
            c_l = np.bincount(c_inv, weights=loss[rec_rows], minlength=len(c_lv)) / c_n
            ref = dict(zip(r_lv, zip(r_n / r_n.sum(), r_l)))
            rec = dict(zip(c_lv, zip(c_n / c_n.sum(), c_l)))
            within = mix_t = new = 0.0
            for lv in set(ref) | set(rec):
                if lv in ref and lv in rec:
                    (w0, l0), (w1, l1) = ref[lv], rec[lv]
                    within += (w0 + w1) / 2 * (l1 - l0)
                    mix_t += (l0 + l1) / 2 * (w1 - w0)
                elif lv in rec:
                    new += rec[lv][0] * rec[lv][1]
                else:
                    new -= ref[lv][0] * ref[lv][1]
            total = float(loss[rec_rows].mean() - loss[ref_rows].mean())
            mrecs.append(
                {
                    "column": col,
                    "loss_change": total,
                    "within": within,
                    "mix": mix_t,
                    "new_levels": new,
                    "mix_share": mix_t / total if abs(total) > 1e-12 else np.nan,
                }
            )
            for lv in sorted(set(r_lv) & set(c_lv)):
                rr = ref_rows[vals[ref_rows] == lv]
                cr = rec_rows[vals[rec_rows] == lv]
                if len(rr) < self.min_slice_rows or len(cr) < self.min_slice_rows:
                    continue
                m0 = self._metric(metric, rr, loss, yt, yp, score)
                m1 = self._metric(metric, cr, loss, yt, yp, score)
                d = float(loss[cr].mean() - loss[rr].mean())
                se = np.sqrt(loss[cr].var(ddof=1) / len(cr) + loss[rr].var(ddof=1) / len(rr))
                zz = d / se if se > 0 else (0.0 if d == 0 else np.sign(d) * np.inf)
                recs.append(
                    {
                        "column": col,
                        "level": lv,
                        "n_reference": len(rr),
                        "n_recent": len(cr),
                        "metric_reference": m0,
                        "metric_recent": m1,
                        "delta": m1 - m0,
                        "worse": bool(sign * (m1 - m0) > 0),
                        "loss_delta": d,
                        "z": float(zz),
                        "p_value": float(2 * stats.norm.sf(abs(zz))),
                    }
                )
        sl = pd.DataFrame(recs, columns=sl_cols[:-1])
        sl["q_value"] = _bh(sl["p_value"].to_numpy(float)) if len(sl) else []
        if len(sl):
            sl = sl.sort_values(["q_value", "loss_delta"], ascending=[True, False])
        return sl.reset_index(drop=True), pd.DataFrame(mrecs, columns=mix_cols)

    @staticmethod
    def _bins(v: pd.Series, ref_rows: np.ndarray, n_bins: int = 10) -> np.ndarray:
        """Integer bin per row from reference-set quantiles (missing = -1)."""
        if pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v):
            x = v.to_numpy(float)
            ref = x[ref_rows]
            ref = ref[np.isfinite(ref)]
            if len(np.unique(ref)) > n_bins:
                edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)[1:-1]))
                b = np.searchsorted(edges, x, side="right")
                return np.where(np.isfinite(x), b, -1)
        s = v.astype(object).where(v.notna(), None)
        top = pd.Series(s.iloc[ref_rows]).value_counts().index[:50]
        lut = {k: i for i, k in enumerate(top)}
        return np.array(
            [-1 if x is None else lut.get(x, len(lut)) for x in s.to_numpy()], dtype=int
        )

    def _drift(self, X, n, task, y_true, yp, score, loss, ref_rows, rec_rows) -> pd.DataFrame:
        cols = ["feature", "kind", "tv_distance", "expected_loss", "explained_share", "unsupported"]
        frame: dict[str, tuple[str, pd.Series]] = {}
        if X is not None:
            xf = X.reset_index(drop=True) if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
            if len(xf) != n:
                raise ValueError("X has a different length from y_true")
            for c in xf.columns:
                frame[str(c)] = ("feature", xf[c])
        frame["<label>"] = ("label", pd.Series(y_true))
        if yp is not None:
            frame["<prediction>"] = ("prediction", pd.Series(yp))
        elif score is not None and score.ndim == 1:
            frame["<prediction>"] = ("prediction", pd.Series(score))
        l_ref = float(loss[ref_rows].mean())
        l_rec = float(loss[rec_rows].mean())
        gap = l_rec - l_ref
        recs = []
        for name, (kind, v) in frame.items():
            b = self._bins(v, ref_rows) + 1  # shift missing to 0
            k = int(b.max()) + 1
            r_cnt = np.bincount(b[ref_rows], minlength=k).astype(float)
            c_cnt = np.bincount(b[rec_rows], minlength=k).astype(float)
            pr, pc = r_cnt / r_cnt.sum(), c_cnt / c_cnt.sum()
            r_loss = np.bincount(b[ref_rows], weights=loss[ref_rows], minlength=k)
            with np.errstate(divide="ignore", invalid="ignore"):
                bin_loss = np.where(r_cnt > 0, r_loss / r_cnt, l_ref)
            expected = float(np.sum(pc * bin_loss))
            recs.append(
                {
                    "feature": name,
                    "kind": kind,
                    "tv_distance": float(0.5 * np.abs(pr - pc).sum()),
                    "expected_loss": expected,
                    "explained_share": (expected - l_ref) / gap if abs(gap) > 1e-12 else np.nan,
                    "unsupported": float(pc[r_cnt == 0].sum()),
                }
            )
        df = pd.DataFrame(recs, columns=cols)
        key = df["explained_share"].fillna(-np.inf)
        return df.iloc[np.argsort(-key.to_numpy(), kind="stable")].reset_index(drop=True)

    def _findings(self, rep: DecayReport, sign: float) -> list[Finding]:
        out: list[Finding] = []
        c, a, m = rep.comparison, self.alpha, rep.metric
        if c["decayed"]:
            out.append(
                Finding(
                    "decay",
                    Severity.WARN,
                    f"{m} {'fell' if rep.higher_is_better else 'rose'} from "
                    f"{c['metric_reference']:.4g} ({c['reference_windows']}) to "
                    f"{c['metric_recent']:.4g} ({c['recent_windows']}); 95% CI of the "
                    f"change [{c['ci_low']:+.4g}, {c['ci_high']:+.4g}]",
                    detail=dict(c),
                )
            )
        t = rep.trend
        harm_slope = sign * t["slope"] > 0 if np.isfinite(t["slope"]) else False
        sig_reg = np.isfinite(t["p_value"]) and t["p_value"] < a
        sig_mk = np.isfinite(t["mk_p_value"]) and t["mk_p_value"] < a
        if harm_slope and (sig_reg or sig_mk):
            both = sig_reg and sig_mk and sign * t["sen_slope"] > 0
            out.append(
                Finding(
                    "trend",
                    Severity.WARN if both else Severity.INFO,
                    f"{m} trends worse by {abs(t['slope']):.3g} per window "
                    f"(meta-regression p={t['p_value']:.3g}, Mann-Kendall p={t['mk_p_value']:.3g})",
                    detail=dict(t),
                )
            )
        for r in rep.changepoints.itertuples():
            out.append(
                Finding(
                    "changepoint",
                    Severity.WARN if r.worse else Severity.INFO,
                    f"{m} {'dropped' if r.worse == rep.higher_is_better else 'jumped'} from "
                    f"{r.metric_before:.4g} to {r.metric_after:.4g} starting {r.window} "
                    f"(window-permutation p={r.p_value:.3g})",
                    detail={"window": r.window, "p_value": r.p_value, "delta": r.delta},
                )
            )
        if len(rep.slices):
            bad = rep.slices[(rep.slices["q_value"] < a) & rep.slices["worse"]]
            for r in bad.head(5).itertuples():
                out.append(
                    Finding(
                        "slice_decay",
                        Severity.WARN,
                        f"{r.column}={r.level}: {m} {r.metric_reference:.4g} -> "
                        f"{r.metric_recent:.4g} (q={r.q_value:.3g})",
                        column=str(r.column),
                        detail={"level": r.level, "q_value": r.q_value},
                    )
                )
        for r in rep.mix.itertuples():
            if r.loss_change > 0 and np.isfinite(r.mix_share) and r.mix_share >= 0.5:
                out.append(
                    Finding(
                        "mix_shift",
                        Severity.INFO,
                        f"{r.mix_share:.0%} of the loss increase comes from a shift in the "
                        f"{r.column} mix, not from worse performance within {r.column} levels",
                        column=str(r.column),
                    )
                )
        if c["loss_recent"] > c["loss_reference"]:
            for r in rep.drift.itertuples():
                if r.explained_share >= 0.25 and r.tv_distance >= 0.1:
                    out.append(
                        Finding(
                            "label_shift" if r.kind == "label" else "drift",
                            Severity.WARN if r.kind == "label" else Severity.INFO,
                            f"{r.feature} shifted (TV {r.tv_distance:.2f}); reweighting the "
                            f"reference rows to its recent distribution explains "
                            f"{r.explained_share:.0%} of the loss increase",
                            column=None if r.kind != "feature" else r.feature,
                        )
                    )
        n_sparse = int(rep.windows["sparse"].sum())
        if n_sparse:
            out.append(
                Finding(
                    "sparse_windows",
                    Severity.INFO,
                    f"{n_sparse} window(s) have fewer than {self.min_rows} rows and are not tested",
                )
            )
        return out
