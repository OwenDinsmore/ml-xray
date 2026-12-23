"""Diagnostics for quantile / distributional regression predictions.

A quantile model (quantile gradient boosting, quantile regression forests, a
distributional net, an ensemble summarised by its percentiles) predicts a whole
grid of quantiles per row -- e.g. the 5th, 10th, ..., 95th percentile -- rather
than one ``[lower, upper]`` band. Each level is a separate promise: the truth
should fall below the predicted ``q_tau`` a share ``tau`` of the time. This
module checks all of them at once on held-out rows. It needs only arrays: the
outcome ``y``, the ``(n, K)`` matrix of predicted quantiles and the ``K``
levels.

:class:`QuantileDiagnostics` reports

- **quantile crossing**: rows whose predicted quantiles are not monotone in the
  level (``q_0.9 < q_0.5``), how often and by how much. By default the grid is
  then *rearranged* (sorted per row; Chernozhukov, Fernandez-Val & Galichon
  2010), which never increases the pinball loss -- the reported gain says what
  sorting bought;
- **per-level calibration**: empirical ``P(y <= q_tau)`` against ``tau`` with
  Wilson 95% intervals and two-sided exact binomial tests, Benjamini-Hochberg
  controlled across levels, plus the **pinball (quantile) loss** at each level;
- **PIT uniformity**: the grid's bin index of each ``y`` (below the first
  quantile, between consecutive quantiles, above the last) is multinomial with
  probabilities ``diff([0, levels, 1])`` when the model is calibrated, so a
  chi-square test on the bin counts is an exact-in-spirit check of the whole
  grid. A randomised PIT (uniform within the bin) gives a KS test, a mean
  (bias: ``> 0.5`` means ``y`` tends to land above the predicted median, i.e.
  the model under-predicts) and the tail share (``y`` outside the outermost
  quantiles more often than ``levels[0] + 1 - levels[-1]`` means the
  distribution is too narrow -- overconfident -- and less often means too wide);
- **CRPS (approximate)**: ``CRPS = 2 * integral_0^1 pinball_tau d tau``, here
  approximated by a midpoint rule over the given levels (each level stands for
  the share of ``[0, 1]`` closest to it). Coarse grids under-resolve the tails,
  so compare models on the *same* levels;
- **skill vs an unconditional baseline**: the same levels' quantiles of the
  training outcome (or a user-supplied baseline), a constant forecast that
  ignores every feature. Skill is ``1 - CRPS_model / CRPS_baseline`` with a
  paired t-test on the per-row CRPS difference, plus per-level pinball skill;
- **conditional calibration**: PIT chi-square tests within each level of any
  supplied grouping features (numeric columns are quantile-binned), BH across
  all slices tested, so you see *where* the distribution is wrong.

This complements :mod:`ml_xray.intervals` (one central band per row) and
:mod:`ml_xray.forecast` (point-forecast skill vs naive baselines).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .slices.binning import discretize
from .slices.metrics import benjamini_hochberg

__all__ = [
    "QuantileDiagnostics",
    "QuantileReport",
    "QuantileLevel",
    "QuantileSlice",
    "pinball_loss",
    "crps_from_quantiles",
    "pit_bins",
    "randomized_pit",
]


# --------------------------------------------------------------------------
# Core helpers (array in, array out)
# --------------------------------------------------------------------------


def _levels(levels: Any) -> np.ndarray:
    tau = np.asarray(levels, dtype=float).reshape(-1)
    if tau.size == 0:
        raise ValueError("`levels` must contain at least one quantile level")
    if not np.all(np.isfinite(tau)) or np.any(tau <= 0) or np.any(tau >= 1):
        raise ValueError("every quantile level must lie strictly between 0 and 1")
    if np.unique(tau).size != tau.size:
        raise ValueError("`levels` contains duplicate quantile levels")
    return tau


def _matrix(q: Any, n: int, k: int) -> np.ndarray:
    arr = np.asarray(q, dtype=float)
    if arr.ndim == 1 and k == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or arr.shape != (n, k):
        raise ValueError(
            f"quantile predictions must have shape (n_rows, n_levels) = ({n}, {k}), "
            f"got {arr.shape}"
        )
    return arr


def pinball_loss(y: Any, q: Any, levels: Any) -> np.ndarray:
    """Per-row, per-level pinball (quantile) loss, shape ``(n, K)``.

    ``rho_tau(u) = u * (tau - 1{u < 0})`` with ``u = y - q``: a proper scoring
    rule for the ``tau`` quantile, lower is better.
    """
    tau = _levels(levels)
    y = np.asarray(y, dtype=float).reshape(-1)
    q = _matrix(q, y.size, tau.size)
    u = y[:, None] - q
    return u * (tau[None, :] - (u < 0))


def _crps_weights(tau: np.ndarray) -> np.ndarray:
    """Midpoint-rule weights: each level owns the part of [0, 1] closest to it."""
    edges = np.concatenate([[0.0], (tau[1:] + tau[:-1]) / 2.0, [1.0]])
    return np.diff(edges)


def crps_from_quantiles(y: Any, q: Any, levels: Any) -> np.ndarray:
    """Approximate per-row CRPS from a grid of predicted quantiles.

    Uses ``CRPS = 2 * integral_0^1 pinball_tau d tau`` with midpoint weights over
    the (sorted) levels. Exact in the limit of a dense grid; on a coarse grid it
    is a consistent *quantile score* suitable for comparing models on the same
    levels.
    """
    tau = _levels(levels)
    order = np.argsort(tau)
    y = np.asarray(y, dtype=float).reshape(-1)
    q = _matrix(q, y.size, tau.size)[:, order]
    tau = tau[order]
    return 2.0 * pinball_loss(y, q, tau) @ _crps_weights(tau)


def pit_bins(y: Any, q: Any) -> np.ndarray:
    """Index of the predicted-quantile bin each outcome falls in.

    ``0`` = below the first quantile, ``K`` = above the last; bin ``j`` covers
    ``[q_{j-1}, q_j)``. ``q`` must be sorted along each row.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    q = np.asarray(q, dtype=float)
    return (q <= y[:, None]).sum(axis=1)


def randomized_pit(y: Any, q: Any, levels: Any, *, random_state: int | None = 0) -> np.ndarray:
    """Randomised PIT values from a quantile grid: uniform within the bin of ``y``.

    Exactly ``Uniform(0, 1)`` when the predicted quantiles are the true ones.
    """
    tau = np.sort(_levels(levels))
    y = np.asarray(y, dtype=float).reshape(-1)
    q = np.sort(_matrix(q, y.size, tau.size), axis=1)
    b = pit_bins(y, q)
    ext = np.concatenate([[0.0], tau, [1.0]])
    rng = np.random.default_rng(random_state)
    lo, hi = ext[b], ext[b + 1]
    return lo + (hi - lo) * rng.random(y.size)


def _wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def _chisq_pit(bins: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    counts = np.bincount(bins, minlength=probs.size).astype(float)
    n = counts.sum()
    if n == 0:
        return (math.nan, math.nan)
    expected = n * probs
    stat = float(((counts - expected) ** 2 / expected).sum())
    return stat, float(stats.chi2.sf(stat, df=probs.size - 1))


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
class QuantileLevel:
    """Calibration and loss at one quantile level."""

    level: float
    coverage: float
    ci_low: float
    ci_high: float
    p_value: float
    significant: bool
    pinball: float
    baseline_pinball: float
    skill: float

    @property
    def direction(self) -> str:
        """``'low'`` when the quantile sits too low (covers too rarely), else ``'high'``."""
        return "low" if self.coverage < self.level else "high"

    def to_dict(self) -> dict:
        return {
            "level": self.level,
            "coverage": self.coverage,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "p_value": self.p_value,
            "significant": self.significant,
            "direction": self.direction,
            "pinball": self.pinball,
            "baseline_pinball": self.baseline_pinball,
            "skill": self.skill,
        }


@dataclass
class QuantileSlice:
    """PIT calibration within one level of one grouping feature."""

    group: str
    level: str
    n: int
    chi2: float
    p_value: float
    significant: bool
    tail_share: float
    expected_tail_share: float
    mean_pit: float
    worst_level: float
    worst_gap: float
    crps: float

    @property
    def shape(self) -> str:
        """Plain-language reading of the slice's PIT histogram."""
        return _shape(self.tail_share, self.expected_tail_share, self.mean_pit)

    def to_dict(self) -> dict:
        return {
            "group": self.group,
            "level": self.level,
            "n": self.n,
            "chi2": self.chi2,
            "p_value": self.p_value,
            "significant": self.significant,
            "tail_share": self.tail_share,
            "expected_tail_share": self.expected_tail_share,
            "mean_pit": self.mean_pit,
            "worst_level": self.worst_level,
            "worst_gap": self.worst_gap,
            "crps": self.crps,
            "shape": self.shape,
        }


def _shape(tail: float, expected: float, mean_pit: float) -> str:
    parts = []
    if tail > expected * 1.25 + 0.01:
        parts.append("too narrow")
    elif tail < expected * 0.75 - 0.01:
        parts.append("too wide")
    if mean_pit > 0.55:
        parts.append("under-predicts")
    elif mean_pit < 0.45:
        parts.append("over-predicts")
    return ", ".join(parts) or "no clear pattern"


_SLICE_COLUMNS = [
    "group",
    "level",
    "n",
    "chi2",
    "p_value",
    "significant",
    "tail_share",
    "expected_tail_share",
    "mean_pit",
    "worst_level",
    "worst_gap",
    "crps",
    "shape",
]


@dataclass
class QuantileReport:
    """Result of :class:`QuantileDiagnostics`.

    Headline numbers are attributes; :attr:`levels` holds the per-level table,
    :attr:`slices` the conditional-calibration table and :attr:`findings` short
    human-readable problems (empty when the quantiles look calibrated and beat
    the baseline).
    """

    n: int
    n_dropped: int
    fdr: float
    rearranged: bool
    # crossing
    n_crossed_rows: int
    crossing_rate: float
    crossing_pair_rate: float
    mean_crossing_severity: float
    max_crossing_severity: float
    rearrangement_gain: float
    # PIT
    pit_chi2: float
    pit_chi2_p_value: float
    pit_ks: float
    pit_ks_p_value: float
    pit_counts: list[int]
    pit_expected: list[float]
    mean_pit: float
    mean_pit_p_value: float
    tail_share: float
    expected_tail_share: float
    tail_p_value: float
    pit_significant: bool
    tail_significant: bool
    bias_significant: bool
    # scores
    mean_pinball: float
    crps: float
    baseline_source: str
    baseline_crps: float
    crps_skill: float
    crps_diff: float
    crps_diff_ci: tuple[float, float]
    crps_diff_p_value: float
    levels: list[QuantileLevel]
    slices: list[QuantileSlice]
    findings: list[str]

    @property
    def ok(self) -> bool:
        """``True`` when no finding was raised."""
        return not self.findings

    def __bool__(self) -> bool:
        return self.ok

    @property
    def shape(self) -> str:
        return _shape(self.tail_share, self.expected_tail_share, self.mean_pit)

    def miscalibrated_levels(self) -> list[QuantileLevel]:
        """Levels whose coverage differs significantly from nominal, worst first."""
        out = [lv for lv in self.levels if lv.significant]
        return sorted(out, key=lambda lv: -abs(lv.coverage - lv.level))

    def miscalibrated_slices(self) -> list[QuantileSlice]:
        """Significant slices, smallest p-value first."""
        return sorted([s for s in self.slices if s.significant], key=lambda s: s.p_value)

    def levels_frame(self) -> pd.DataFrame:
        return pd.DataFrame([lv.to_dict() for lv in self.levels])

    def to_frame(self) -> pd.DataFrame:
        """Conditional-calibration table, one row per slice."""
        return pd.DataFrame([s.to_dict() for s in self.slices], columns=_SLICE_COLUMNS)

    def to_dict(self) -> dict:
        out: dict[str, Any] = {}
        for key, value in self.__dict__.items():
            if key in ("levels", "slices"):
                continue
            if isinstance(value, tuple):
                value = [_num(v) for v in value]
            elif isinstance(value, list):
                value = [_num(v) for v in value]
            else:
                value = _num(value)
            out[key] = value
        out["shape"] = self.shape
        out["levels"] = [{k: _num(v) for k, v in lv.to_dict().items()} for lv in self.levels]
        out["slices"] = [{k: _num(v) for k, v in s.to_dict().items()} for s in self.slices]
        return out

    def to_json(self, path: str | None = None, **kwargs) -> str:
        text = json.dumps(self.to_dict(), indent=2, **kwargs)
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text

    def summary(self) -> str:
        lo, hi = self.crps_diff_ci
        lines = [
            f"Quantile predictions: n={self.n}, {len(self.levels)} levels "
            f"({self.levels[0].level:g}..{self.levels[-1].level:g})"
            + (f", {self.n_dropped} non-finite rows dropped" if self.n_dropped else ""),
            f"  crossing      {self.n_crossed_rows} rows ({self.crossing_rate:.1%}); "
            f"mean severity {self.mean_crossing_severity:.4g}"
            + (
                f"; rearranged (pinball gain {self.rearrangement_gain:.4g})"
                if self.rearranged
                else ""
            ),
            f"  PIT           chi2={self.pit_chi2:.2f} (p={self.pit_chi2_p_value:.3g}), "
            f"KS p={self.pit_ks_p_value:.3g}, mean {self.mean_pit:.3f}, "
            f"tails {self.tail_share:.3f} vs {self.expected_tail_share:.3f} -> {self.shape}",
            f"  CRPS (approx) {self.crps:.4g} vs {self.baseline_source} baseline "
            f"{self.baseline_crps:.4g}: skill {self.crps_skill:+.3f} "
            f"(diff 95% CI {lo:.4g}..{hi:.4g}, p={self.crps_diff_p_value:.3g})",
            "  level  coverage  95% CI          p        pinball   skill",
        ]
        for lv in self.levels:
            flag = " *" if lv.significant else ""
            lines.append(
                f"  {lv.level:5.3f}  {lv.coverage:8.3f}  {lv.ci_low:.3f}-{lv.ci_high:.3f}  "
                f"{lv.p_value:8.3g}  {lv.pinball:8.4g}  {lv.skill:+.3f}{flag}"
            )
        bad = self.miscalibrated_slices()
        if bad:
            lines.append(f"  miscalibrated slices ({len(bad)}):")
            for s in bad[:10]:
                lines.append(
                    f"    {s.group}={s.level}: n={s.n}, p={s.p_value:.3g}, {s.shape}, "
                    f"worst tau={s.worst_level:g} gap {s.worst_gap:+.3f}"
                )
        if self.findings:
            lines.append("Findings:")
            lines.extend(f"  - {f}" for f in self.findings)
        else:
            lines.append("No problems found.")
        return "\n".join(lines)

    def to_html(self, path: str | None = None) -> str:
        from .report import _document

        html = _document("ml-xray quantile predictions", quantile_section(self))
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(html)
        return html


def quantile_section(report: QuantileReport) -> str:
    """Render a :class:`QuantileReport` as an HTML section."""
    from .report import _ENV

    template = _ENV.from_string("""<h2>Quantile predictions</h2>
<p class="subtitle">{{ r.n }} rows &bull; {{ r.levels|length }} levels</p>
<div class="summary">
  <span class="pill {{ 'ok' if r.ok else 'warn' }}">
    PIT p {{ "%.3g"|format(r.pit_chi2_p_value) }}</span>
  <span class="pill metric">CRPS {{ "%.4g"|format(r.crps) }}</span>
  <span class="pill metric">skill {{ "%+.3f"|format(r.crps_skill) }}</span>
  <span class="pill metric">crossing {{ "%.1f"|format(r.crossing_rate * 100) }}%</span>
</div>
{% if r.findings %}<ul>{% for f in r.findings %}<li>{{ f }}</li>{% endfor %}</ul>
{% else %}<p class="empty">Quantiles look calibrated. &#10003;</p>{% endif %}
<table>
  <thead><tr><th>Level</th><th>Coverage</th><th>95% CI</th><th>p</th><th>Pinball</th>
  <th>Skill</th></tr></thead>
  <tbody>{% for lv in r.levels %}<tr>
    <td>{{ "%.3f"|format(lv.level) }}</td><td>{{ "%.3f"|format(lv.coverage) }}</td>
    <td>{{ "%.3f"|format(lv.ci_low) }}&ndash;{{ "%.3f"|format(lv.ci_high) }}</td>
    <td>{{ "%.3g"|format(lv.p_value) }}</td><td>{{ "%.4g"|format(lv.pinball) }}</td>
    <td>{{ "%+.3f"|format(lv.skill) }}</td></tr>{% endfor %}</tbody>
</table>
{% if r.slices %}<table>
  <thead><tr><th>Group</th><th>Level</th><th>n</th><th>PIT p</th><th>Shape</th></tr></thead>
  <tbody>{% for s in r.slices %}<tr><td>{{ s.group }}</td><td>{{ s.level }}</td>
    <td>{{ s.n }}</td><td>{{ "%.3g"|format(s.p_value) }}</td><td>{{ s.shape }}</td>
  </tr>{% endfor %}</tbody>
</table>{% endif %}""")
    return template.render(r=report)


# --------------------------------------------------------------------------
# Analyzer
# --------------------------------------------------------------------------


class QuantileDiagnostics:
    """Check a grid of predicted quantiles against held-out outcomes.

    Parameters
    ----------
    levels : array-like
        The ``K`` quantile levels in ``(0, 1)``, one per prediction column. They
        need not be sorted; columns are reordered to match.
    fdr : float
        Significance level / false-discovery rate for every test (BH-controlled
        over one family holding every level's coverage test plus the PIT
        chi-square, tail-share and mean-PIT tests, and separately over slices).
    rearrange : bool
        Sort each row's quantiles before scoring (fixes crossing; never hurts
        pinball loss). Crossing statistics are always measured on the raw grid.
    n_bins : int
        Bins per numeric grouping feature.
    min_support : int
        Minimum rows for a slice to be tested (and for rare categorical levels
        not to be pooled).
    random_state : int or None
        Seed for the randomised PIT.
    """

    def __init__(
        self,
        levels: Any,
        *,
        fdr: float = 0.05,
        rearrange: bool = True,
        n_bins: int = 4,
        min_support: int = 50,
        random_state: int | None = 0,
    ) -> None:
        self.levels = _levels(levels)
        if not 0 < fdr < 1:
            raise ValueError("`fdr` must lie in (0, 1)")
        self.fdr = fdr
        self.rearrange = rearrange
        self.n_bins = n_bins
        self.min_support = min_support
        self.random_state = random_state

    def fit(
        self,
        y: Any,
        quantiles: Any,
        *,
        y_train: Any = None,
        baseline: Any = None,
        groups: Any = None,
    ) -> QuantileReport:
        """Diagnose ``quantiles`` (``(n, K)``) against outcomes ``y`` (``n``).

        Parameters
        ----------
        y_train : array-like, optional
            Training outcomes; their quantiles at ``levels`` form the
            unconditional baseline.
        baseline : array-like, optional
            Baseline quantiles instead: shape ``(K,)`` (one constant forecast) or
            ``(n, K)``. Takes precedence over ``y_train``. With neither, the
            evaluation rows' own quantiles are used (an in-sample, optimistic
            baseline -- it is the best constant forecast for these rows).
        groups : DataFrame, Series or array-like, optional
            Features to test conditional calibration within (numeric columns
            are quantile-binned; categoricals keep their levels).
        """
        order = np.argsort(self.levels)
        tau = self.levels[order]
        k = tau.size
        y_all = np.asarray(y, dtype=float).reshape(-1)
        n_all = y_all.size
        q_all = _matrix(quantiles, n_all, k)[:, order]
        keep = np.isfinite(y_all) & np.isfinite(q_all).all(axis=1)
        if not keep.any():
            raise ValueError("no rows with finite `y` and quantile predictions")

        base_all = self._baseline(baseline, y_train, y_all[keep], tau, n_all, order)
        if base_all.shape[0] == n_all:
            keep &= np.isfinite(base_all).all(axis=1)
        n = int(keep.sum())
        if n == 0:
            raise ValueError("no rows with finite `y` and quantile predictions")
        y_ = y_all[keep]
        q_raw = q_all[keep]
        base = base_all[keep] if base_all.shape[0] == n_all else np.tile(base_all, (n, 1))
        base_source = self._baseline_source

        # ---- crossing (raw grid) ----------------------------------------
        if k > 1:
            diffs = np.diff(q_raw, axis=1)
            crossed = diffs < 0
            row_crossed = crossed.any(axis=1)
            severity = np.where(row_crossed, np.max(-diffs, axis=1), 0.0)
            n_crossed = int(row_crossed.sum())
            pair_rate = float(crossed.mean())
            mean_sev = float(severity[row_crossed].mean()) if n_crossed else 0.0
            max_sev = float(severity.max()) if n_crossed else 0.0
        else:
            n_crossed, pair_rate, mean_sev, max_sev = 0, 0.0, 0.0, 0.0
        q_sorted = np.sort(q_raw, axis=1)
        q = q_sorted if self.rearrange else q_raw
        gain = float(pinball_loss(y_, q_raw, tau).mean() - pinball_loss(y_, q_sorted, tau).mean())

        # ---- per-level calibration and loss ------------------------------
        pl = pinball_loss(y_, q, tau)
        pl_base = pinball_loss(y_, np.sort(base, axis=1), tau)
        below = y_[:, None] <= q
        levels_out: list[QuantileLevel] = []
        p_levels = []
        for j in range(k):
            hits = int(below[:, j].sum())
            p_levels.append(float(stats.binomtest(hits, n, tau[j]).pvalue))
        for j in range(k):
            hits = int(below[:, j].sum())
            lo, hi = _wilson(hits, n)
            mp, mb = float(pl[:, j].mean()), float(pl_base[:, j].mean())
            levels_out.append(
                QuantileLevel(
                    level=float(tau[j]),
                    coverage=hits / n,
                    ci_low=lo,
                    ci_high=hi,
                    p_value=p_levels[j],
                    significant=False,
                    pinball=mp,
                    baseline_pinball=mb,
                    skill=1.0 - mp / mb if mb > 0 else math.nan,
                )
            )

        # ---- PIT -----------------------------------------------------------
        probs = np.diff(np.concatenate([[0.0], tau, [1.0]]))
        bins = pit_bins(y_, np.sort(q, axis=1))
        chi2, chi2_p = _chisq_pit(bins, probs)
        pit = randomized_pit(y_, q, tau, random_state=self.random_state)
        ks = stats.kstest(pit, "uniform")
        mean_pit = float(pit.mean())
        z = (mean_pit - 0.5) / math.sqrt(1.0 / (12.0 * n))
        mean_pit_p = float(2 * stats.norm.sf(abs(z)))
        n_tail = int(((bins == 0) | (bins == k)).sum())
        exp_tail = float(tau[0] + 1.0 - tau[-1])
        tail_p = float(stats.binomtest(n_tail, n, exp_tail).pvalue)
        # one BH family for every global calibration test, so a calibrated model
        # is not flagged by whichever of the ~K+3 tests happens to fire
        fam = benjamini_hochberg(np.array(p_levels + [chi2_p, tail_p, mean_pit_p]), alpha=self.fdr)
        for j, lv in enumerate(levels_out):
            lv.significant = bool(fam[j])
        pit_sig, tail_sig, bias_sig = (bool(v) for v in fam[k:])

        # ---- CRPS and skill ------------------------------------------------
        w = _crps_weights(tau)
        crps_rows = 2.0 * pl @ w
        crps_base_rows = 2.0 * pl_base @ w
        d = crps_rows - crps_base_rows
        d_mean = float(d.mean())
        if n > 1 and d.std(ddof=1) > 0:
            se = float(d.std(ddof=1) / math.sqrt(n))
            tcrit = float(stats.t.ppf(0.975, n - 1))
            d_ci = (d_mean - tcrit * se, d_mean + tcrit * se)
            d_p = float(2 * stats.t.sf(abs(d_mean / se), n - 1))
        else:
            d_ci = (d_mean, d_mean)
            d_p = 1.0 if d_mean == 0 else 0.0
        crps, crps_base = float(crps_rows.mean()), float(crps_base_rows.mean())

        slices = self._slices(groups, keep, n_all, y_, q, tau, probs, crps_rows)

        report = QuantileReport(
            n=n,
            n_dropped=n_all - n,
            fdr=self.fdr,
            rearranged=self.rearrange,
            n_crossed_rows=n_crossed,
            crossing_rate=n_crossed / n,
            crossing_pair_rate=pair_rate,
            mean_crossing_severity=mean_sev,
            max_crossing_severity=max_sev,
            rearrangement_gain=gain,
            pit_chi2=chi2,
            pit_chi2_p_value=chi2_p,
            pit_ks=float(ks.statistic),
            pit_ks_p_value=float(ks.pvalue),
            pit_counts=[int(c) for c in np.bincount(bins, minlength=k + 1)],
            pit_expected=[float(n * p) for p in probs],
            mean_pit=mean_pit,
            mean_pit_p_value=mean_pit_p,
            tail_share=n_tail / n,
            expected_tail_share=exp_tail,
            tail_p_value=tail_p,
            pit_significant=pit_sig,
            tail_significant=tail_sig,
            bias_significant=bias_sig,
            mean_pinball=float(pl.mean()),
            crps=crps,
            baseline_source=base_source,
            baseline_crps=crps_base,
            crps_skill=1.0 - crps / crps_base if crps_base > 0 else math.nan,
            crps_diff=d_mean,
            crps_diff_ci=d_ci,
            crps_diff_p_value=d_p,
            levels=levels_out,
            slices=slices,
            findings=[],
        )
        report.findings = self._findings(report)
        return report

    # ---- internals --------------------------------------------------------

    def _baseline(self, baseline, y_train, y_eval, tau, n_all, order) -> np.ndarray:
        k = tau.size
        if baseline is not None:
            b = np.asarray(baseline, dtype=float)
            if b.ndim == 1 and b.size == k:
                self._baseline_source = "supplied"
                return b[order].reshape(1, k)
            self._baseline_source = "supplied"
            return _matrix(b, n_all, k)[:, order]
        if y_train is not None:
            yt = np.asarray(y_train, dtype=float).reshape(-1)
            yt = yt[np.isfinite(yt)]
            if yt.size == 0:
                raise ValueError("`y_train` has no finite values")
            self._baseline_source = "training-quantile"
            return np.quantile(yt, tau).reshape(1, k)
        self._baseline_source = "in-sample"
        return np.quantile(y_eval, tau).reshape(1, k)

    def _slices(self, groups, keep, n_all, y, q, tau, probs, crps_rows) -> list[QuantileSlice]:
        if groups is None:
            return []
        if isinstance(groups, pd.DataFrame):
            frame = groups.reset_index(drop=True)
        elif isinstance(groups, pd.Series):
            frame = groups.reset_index(drop=True).to_frame(name=groups.name or "group")
        else:
            arr = np.asarray(groups)
            if arr.ndim == 1:
                frame = pd.DataFrame({"group": arr})
            else:
                frame = pd.DataFrame(arr, columns=[f"x{i}" for i in range(arr.shape[1])])
        if len(frame) != n_all:
            raise ValueError(f"`groups` has {len(frame)} rows, expected {n_all}")
        frame = frame.loc[keep].reset_index(drop=True)
        binned = discretize(frame, n_bins=self.n_bins, rare_min_count=self.min_support)
        qs = np.sort(q, axis=1)
        bins = pit_bins(y, qs)
        pit = randomized_pit(y, qs, tau, random_state=self.random_state)
        k = tau.size
        exp_tail = float(tau[0] + 1.0 - tau[-1])
        rows: list[QuantileSlice] = []
        for col in binned.columns:
            labels = binned[col].astype(str).to_numpy()
            levels = pd.unique(labels)
            if len(levels) < 2:
                continue
            for lev in levels:
                m = labels == lev
                ns = int(m.sum())
                if ns < self.min_support:
                    continue
                chi2, p = _chisq_pit(bins[m], probs)
                cov = (y[m, None] <= qs[m]).mean(axis=0)
                gaps = cov - tau
                jw = int(np.argmax(np.abs(gaps)))
                rows.append(
                    QuantileSlice(
                        group=str(col),
                        level=str(lev),
                        n=ns,
                        chi2=chi2,
                        p_value=p,
                        significant=False,
                        tail_share=float(((bins[m] == 0) | (bins[m] == k)).mean()),
                        expected_tail_share=exp_tail,
                        mean_pit=float(pit[m].mean()),
                        worst_level=float(tau[jw]),
                        worst_gap=float(gaps[jw]),
                        crps=float(crps_rows[m].mean()),
                    )
                )
        if rows:
            sig = benjamini_hochberg(np.array([r.p_value for r in rows]), alpha=self.fdr)
            for r, s in zip(rows, sig):
                r.significant = bool(s)
        return rows

    def _findings(self, r: QuantileReport) -> list[str]:
        out: list[str] = []
        if r.n_crossed_rows:
            out.append(
                f"{r.n_crossed_rows} row(s) ({r.crossing_rate:.1%}) have crossing quantiles "
                f"(mean severity {r.mean_crossing_severity:.4g}, max {r.max_crossing_severity:.4g})"
                + ("; scored after per-row sorting" if r.rearranged else "")
            )
        bad = r.miscalibrated_levels()
        if bad:
            desc = ", ".join(f"tau={lv.level:g} covers {lv.coverage:.3f}" for lv in bad[:5])
            out.append(f"{len(bad)} quantile level(s) miscalibrated: {desc}")
        if r.pit_significant:
            out.append(f"PIT histogram is not uniform (chi2 p={r.pit_chi2_p_value:.3g}): {r.shape}")
        if r.tail_significant:
            word = (
                "too narrow (overconfident)"
                if r.tail_share > r.expected_tail_share
                else "too wide (underconfident)"
            )
            out.append(
                f"outcomes fall outside the outermost quantiles {r.tail_share:.3f} of the time "
                f"vs {r.expected_tail_share:.3f} expected: distribution {word}"
            )
        if r.bias_significant:
            word = "under-predicts" if r.mean_pit > 0.5 else "over-predicts"
            out.append(f"mean PIT {r.mean_pit:.3f} (p={r.mean_pit_p_value:.3g}): the model {word}")
        lo, hi = r.crps_diff_ci
        if not (hi < 0):
            out.append(
                f"no significant CRPS gain over the {r.baseline_source} unconditional baseline "
                f"(skill {r.crps_skill:+.3f}, diff 95% CI {lo:.4g}..{hi:.4g})"
            )
        sl = r.miscalibrated_slices()
        if sl:
            desc = ", ".join(f"{s.group}={s.level} ({s.shape})" for s in sl[:5])
            out.append(f"{len(sl)} slice(s) miscalibrated: {desc}")
        return out
