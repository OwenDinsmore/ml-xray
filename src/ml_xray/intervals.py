"""Prediction-interval diagnostics and split-conformal recalibration.

A regression model that reports ``[lower, upper]`` intervals (quantile
regression, an ensemble's spread, a Bayesian posterior, a forecaster's 90% band)
makes a promise: the truth lands inside the band at the nominal rate. This
module checks the promise on held-out rows and repairs it when it is broken.

:class:`IntervalAnalysis` reports

- **marginal coverage** with a Wilson 95% interval and an exact binomial test
  against the nominal rate (under- *and* over-coverage — a band that is far too
  wide is also miscalibrated);
- **which side misses**: the share of misses below ``lower`` vs above
  ``upper``. A central interval should miss evenly; lopsided misses mean the
  band is shifted (biased centre), not just too narrow;
- **sharpness**: mean / median width, width relative to the spread of ``y``,
  and the mean *interval score* (Gneiting & Raftery 2007, a proper scoring
  rule: ``width + 2/alpha * distance outside``), which is what you compare
  across models;
- **adaptivity**: Spearman correlation between width and the actual error
  ``|y - midpoint|``. Bands whose width does not track error are just a
  constant ± margin;
- **conditional coverage**: coverage within width quantiles (size-stratified
  coverage, Angelopoulos & Bates 2021), within prediction quantiles, and within
  each level of any supplied features, each tested against the nominal rate
  with Benjamini–Hochberg FDR control, so you see *where* the promise breaks;
- **split-conformal repair** (CQR, Romano et al. 2019): the margin ``q`` that
  widens (or, for over-wide bands, narrows) every interval to ``[lower - q,
  upper + q]`` with finite-sample coverage ``>= 1 - alpha``, plus the coverage
  the repair achieves *out of fold* — estimated by cross-fitting so it is not
  graded on the rows it was tuned on.

:class:`ConformalAdjuster` applies the repair: fit it on a calibration split,
transform the intervals you ship.

Inputs are arrays only; no model object is needed.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

from .slices.binning import bin_feature, discretize
from .slices.metrics import benjamini_hochberg

__all__ = [
    "IntervalAnalysis",
    "IntervalReport",
    "IntervalSlice",
    "ConformalAdjuster",
    "conformal_margin",
    "interval_score",
]


# --------------------------------------------------------------------------
# Core helpers
# --------------------------------------------------------------------------


def _as_1d(name: str, values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1) if np.ndim(values) else None
    if arr is None:
        raise ValueError(f"`{name}` must be array-like, got a scalar")
    return arr


def _check_inputs(y_true, lower, upper, on_crossing: str) -> tuple[np.ndarray, ...]:
    y = _as_1d("y_true", y_true)
    lo = _as_1d("lower", lower)
    hi = _as_1d("upper", upper)
    if not (y.size == lo.size == hi.size):
        raise ValueError(
            f"y_true, lower and upper must have the same length "
            f"(got {y.size}, {lo.size}, {hi.size})"
        )
    if y.size == 0:
        raise ValueError("no rows to analyse")
    for name, arr in (("y_true", y), ("lower", lo), ("upper", hi)):
        bad = ~np.isfinite(arr)
        if bad.any():
            raise ValueError(
                f"`{name}` has {int(bad.sum())} non-finite value(s) (NaN/inf); "
                "drop or impute those rows first"
            )
    crossed = lo > hi
    n_crossed = int(crossed.sum())
    if n_crossed:
        if on_crossing == "raise":
            raise ValueError(
                f"{n_crossed} interval(s) have lower > upper (quantile crossing); "
                "pass on_crossing='sort' to swap them"
            )
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    return y, lo, hi, n_crossed


def interval_score(y_true, lower, upper, alpha: float) -> np.ndarray:
    """Per-row interval score (Gneiting & Raftery 2007); lower is better.

    ``(upper - lower) + 2/alpha * (lower - y) * [y < lower]
    + 2/alpha * (y - upper) * [y > upper]``. It is a proper scoring rule for the
    central ``1 - alpha`` interval: it rewards narrow bands and penalises misses
    in proportion to how far outside the truth fell.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    below = np.clip(lo - y, 0, None)
    above = np.clip(y - hi, 0, None)
    return (hi - lo) + (2.0 / alpha) * (below + above)


def _conformity_scores(y, lo, hi) -> np.ndarray:
    # CQR score: signed distance outside the band (negative = inside, by how much).
    return np.maximum(lo - y, y - hi)


def conformal_margin(y_true, lower, upper, coverage: float = 0.9) -> float:
    """Split-conformal (CQR) margin for target ``coverage``.

    Returns ``q`` such that ``[lower - q, upper + q]`` on new exchangeable rows
    covers with probability ``>= coverage``. ``q`` is negative when the bands
    are wider than needed (the repair narrows them) and ``inf`` when there are
    too few calibration rows for the requested coverage
    (``ceil((n + 1) * coverage) > n``).
    """
    if not 0 < coverage < 1:
        raise ValueError(f"coverage must be in (0, 1), got {coverage}")
    y, lo, hi, _ = _check_inputs(y_true, lower, upper, "sort")
    scores = np.sort(_conformity_scores(y, lo, hi))
    n = scores.size
    k = math.ceil((n + 1) * coverage)
    if k > n:
        return math.inf
    return float(scores[k - 1])


class ConformalAdjuster:
    """Fit a split-conformal margin on calibration rows; apply it to new intervals.

    Examples
    --------
    >>> adj = ConformalAdjuster(coverage=0.9).fit(y_cal, lo_cal, hi_cal)
    >>> lo_new, hi_new = adj.transform(lo_test, hi_test)
    """

    def __init__(self, coverage: float = 0.9):
        if not 0 < coverage < 1:
            raise ValueError(f"coverage must be in (0, 1), got {coverage}")
        self.coverage = coverage
        self.margin_: float | None = None
        self.n_calibration_: int | None = None

    def fit(self, y_true, lower, upper) -> ConformalAdjuster:
        self.margin_ = conformal_margin(y_true, lower, upper, self.coverage)
        self.n_calibration_ = int(np.asarray(y_true).size)
        return self

    def transform(self, lower, upper) -> tuple[np.ndarray, np.ndarray]:
        if self.margin_ is None:
            raise RuntimeError("call fit() before transform()")
        lo = np.asarray(lower, dtype=float)
        hi = np.asarray(upper, dtype=float)
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        new_lo, new_hi = lo - self.margin_, hi + self.margin_
        # A negative margin can't shrink a band past its midpoint.
        mid = (lo + hi) / 2.0
        return np.minimum(new_lo, mid), np.maximum(new_hi, mid)


def _wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _binom_p(k: int, n: int, p: float) -> float:
    if n == 0:
        return 1.0
    return float(binomtest(k, n, p, alternative="two-sided").pvalue)


# --------------------------------------------------------------------------
# Result objects
# --------------------------------------------------------------------------


@dataclass
class IntervalSlice:
    """Coverage within one group of rows.

    Attributes
    ----------
    group : str
        What the rows were grouped by: ``"width"``, ``"prediction"`` or a
        feature name.
    level : str
        The group level (a bin label such as ``[0.3, 1.2)`` or a category).
    n : int
        Rows in the slice.
    coverage : float
        Share of rows with ``lower <= y <= upper``.
    ci_low, ci_high : float
        Wilson 95% interval for ``coverage``.
    mean_width : float
        Mean interval width in the slice.
    p_value : float
        Exact two-sided binomial test of ``coverage`` against the nominal rate.
    significant : bool
        Survives Benjamini–Hochberg at the analysis' ``fdr`` across all slices.
    """

    group: str
    level: str
    n: int
    coverage: float
    ci_low: float
    ci_high: float
    mean_width: float
    p_value: float
    significant: bool = False

    @property
    def direction(self) -> str:
        return "under" if self.coverage < self._nominal else "over"

    _nominal: float = field(default=0.9, repr=False)

    def to_dict(self) -> dict:
        return {
            "group": self.group,
            "level": self.level,
            "n": self.n,
            "coverage": self.coverage,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "mean_width": self.mean_width,
            "p_value": self.p_value,
            "significant": self.significant,
            "direction": self.direction,
        }


@dataclass
class IntervalReport:
    """Result of :class:`IntervalAnalysis`.

    The headline numbers are attributes; :attr:`slices` holds the conditional
    coverage table and :attr:`findings` short human-readable problems (empty
    when the intervals look calibrated).
    """

    n: int
    nominal: float
    coverage: float
    coverage_ci: tuple[float, float]
    coverage_p_value: float
    n_below: int
    n_above: int
    miss_balance_p_value: float
    mean_width: float
    median_width: float
    relative_width: float
    mean_interval_score: float
    adaptivity: float
    conformal_margin: float
    adjusted_coverage_oof: float
    adjusted_mean_width: float
    n_crossed: int
    slices: list[IntervalSlice]
    fdr: float
    findings: list[str]

    # ---- views -----------------------------------------------------------

    @property
    def alpha(self) -> float:
        return 1.0 - self.nominal

    @property
    def calibrated(self) -> bool:
        """``True`` when no finding was raised."""
        return not self.findings

    def __bool__(self) -> bool:
        return self.calibrated

    def under_covering(self) -> list[IntervalSlice]:
        """Significant slices whose coverage is below nominal, worst first."""
        out = [s for s in self.slices if s.significant and s.coverage < self.nominal]
        return sorted(out, key=lambda s: s.coverage)

    def to_frame(self) -> pd.DataFrame:
        """Conditional-coverage table, one row per slice."""
        cols = [
            "group",
            "level",
            "n",
            "coverage",
            "ci_low",
            "ci_high",
            "mean_width",
            "p_value",
            "significant",
            "direction",
        ]
        return pd.DataFrame([s.to_dict() for s in self.slices], columns=cols)

    def to_dict(self) -> dict:
        def num(x: float) -> float | None:
            return None if x is None or not math.isfinite(x) else float(x)

        return {
            "n": self.n,
            "nominal": self.nominal,
            "coverage": self.coverage,
            "coverage_ci": [num(self.coverage_ci[0]), num(self.coverage_ci[1])],
            "coverage_p_value": self.coverage_p_value,
            "n_below": self.n_below,
            "n_above": self.n_above,
            "miss_balance_p_value": self.miss_balance_p_value,
            "mean_width": self.mean_width,
            "median_width": self.median_width,
            "relative_width": num(self.relative_width),
            "mean_interval_score": self.mean_interval_score,
            "adaptivity": num(self.adaptivity),
            "conformal_margin": num(self.conformal_margin),
            "adjusted_coverage_oof": num(self.adjusted_coverage_oof),
            "adjusted_mean_width": num(self.adjusted_mean_width),
            "n_crossed": self.n_crossed,
            "fdr": self.fdr,
            "findings": list(self.findings),
            "slices": [
                {k: (num(v) if isinstance(v, float) else v) for k, v in s.to_dict().items()}
                for s in self.slices
            ],
        }

    def to_json(self, path: str | None = None, **kwargs) -> str:
        text = json.dumps(self.to_dict(), indent=2, **kwargs)
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text

    def summary(self) -> str:
        lo, hi = self.coverage_ci
        misses = self.n_below + self.n_above
        lines = [
            f"Prediction intervals: n={self.n}, nominal coverage {self.nominal:.0%}",
            f"  coverage      {self.coverage:.3f}  (95% CI {lo:.3f}-{hi:.3f}, "
            f"p={self.coverage_p_value:.3g} vs nominal)",
            f"  misses        {misses}: {self.n_below} below lower, {self.n_above} above upper"
            + (f" (balance p={self.miss_balance_p_value:.3g})" if misses else ""),
            f"  width         mean {self.mean_width:.4g}, median {self.median_width:.4g}, "
            f"{self.relative_width:.2f}x std(y)",
            f"  interval score {self.mean_interval_score:.4g} (lower is better)",
            f"  adaptivity    spearman(width, |error|) = {self.adaptivity:.3f}",
            f"  conformal fix margin q = {self.conformal_margin:+.4g} -> "
            f"out-of-fold coverage {self.adjusted_coverage_oof:.3f}, "
            f"mean width {self.adjusted_mean_width:.4g}",
        ]
        bad = self.under_covering()
        if bad:
            lines.append(f"  under-covering slices ({len(bad)}):")
            for s in bad[:10]:
                lines.append(
                    f"    {s.group}={s.level}: {s.coverage:.3f} (n={s.n}, p={s.p_value:.3g})"
                )
        if self.findings:
            lines.append("Findings:")
            lines.extend(f"  - {f}" for f in self.findings)
        else:
            lines.append("No calibration problems found.")
        return "\n".join(lines)

    def to_html(self, path: str | None = None) -> str:
        from .report import _document

        html = _document("ml-xray prediction intervals", interval_section(self))
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(html)
        return html


def interval_section(report: IntervalReport) -> str:
    """Render an :class:`IntervalReport` as an HTML section (for ``render_report``)."""
    from .report import _ENV

    template = _ENV.from_string("""<h2>Prediction intervals</h2>
<p class="subtitle">{{ r.n }} rows &bull;
  nominal coverage {{ "%.0f"|format(r.nominal * 100) }}%</p>
<div class="summary">
  <span class="pill {{ 'ok' if r.calibrated else 'warn' }}">
    coverage {{ "%.3f"|format(r.coverage) }}</span>
  <span class="pill metric">mean width {{ "%.4g"|format(r.mean_width) }}</span>
  <span class="pill metric">interval score {{ "%.4g"|format(r.mean_interval_score) }}</span>
  <span class="pill metric">conformal q {{ "%+.4g"|format(r.conformal_margin) }}</span>
</div>
{% if r.findings %}<ul>{% for f in r.findings %}<li>{{ f }}</li>{% endfor %}</ul>
{% else %}<p class="empty">Intervals look calibrated. &#10003;</p>{% endif %}
<table>
  <thead><tr><th>Group</th><th>Level</th><th>n</th><th>Coverage</th><th>95% CI</th>
  <th>Mean width</th><th>p</th></tr></thead>
  <tbody>
  {% for s in r.slices %}
    <tr>
      <td class="col">{{ s.group }}</td><td class="col">{{ s.level }}</td><td>{{ s.n }}</td>
      <td class="{{ 'neg' if s.significant and s.coverage < r.nominal else '' }}">
        {{ "%.3f"|format(s.coverage) }}</td>
      <td class="detail">{{ "%.3f"|format(s.ci_low) }}&ndash;{{ "%.3f"|format(s.ci_high) }}</td>
      <td>{{ "%.4g"|format(s.mean_width) }}</td>
      <td class="detail">{{ "%.3g"|format(s.p_value) }}</td>
    </tr>
  {% endfor %}
  </tbody>
</table>
""")
    return template.render(r=report)


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------


class IntervalAnalysis:
    """Check whether prediction intervals cover at their nominal rate, and where not.

    Parameters
    ----------
    coverage : float
        Nominal coverage of the intervals (``0.9`` for a 5%-95% band).
    n_bins : int
        Quantile bins used for width, prediction and numeric features.
    min_support : int
        Slices with fewer rows are not tested.
    fdr : float
        Benjamini–Hochberg false-discovery rate across all slice tests, and the
        significance level of the marginal tests.
    n_folds : int
        Folds for the cross-fitted coverage of the conformal repair.
    on_crossing : {"sort", "raise"}
        What to do with rows where ``lower > upper``: swap them (and report the
        count) or raise.
    seed : int
        Seed for the fold assignment.
    """

    def __init__(
        self,
        coverage: float = 0.9,
        *,
        n_bins: int = 5,
        min_support: int = 30,
        fdr: float = 0.05,
        n_folds: int = 5,
        on_crossing: Literal["sort", "raise"] = "sort",
        seed: int = 0,
    ):
        if not 0 < coverage < 1:
            raise ValueError(f"coverage must be in (0, 1), got {coverage}")
        if n_bins < 2:
            raise ValueError("n_bins must be >= 2")
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        if on_crossing not in ("sort", "raise"):
            raise ValueError("on_crossing must be 'sort' or 'raise'")
        self.coverage = coverage
        self.n_bins = n_bins
        self.min_support = min_support
        self.fdr = fdr
        self.n_folds = n_folds
        self.on_crossing = on_crossing
        self.seed = seed
        self._report: IntervalReport | None = None

    def fit(
        self,
        y_true,
        lower,
        upper,
        *,
        y_pred=None,
        features: pd.DataFrame | None = None,
    ) -> IntervalAnalysis:
        """Analyse intervals ``[lower, upper]`` against outcomes ``y_true``.

        Parameters
        ----------
        y_true, lower, upper : array-like
            Outcomes and interval bounds, one per row.
        y_pred : array-like, optional
            Point predictions; enables coverage by prediction quantile. When
            omitted the interval midpoint is used for the adaptivity measure.
        features : pandas.DataFrame, optional
            Columns to check conditional coverage over (numeric columns are
            quantile-binned, categoricals keep their levels).
        """
        y, lo, hi, n_crossed = _check_inputs(y_true, lower, upper, self.on_crossing)
        n = y.size
        nominal = self.coverage
        alpha = 1.0 - nominal

        covered = (y >= lo) & (y <= hi)
        below = y < lo
        above = y > hi
        k = int(covered.sum())
        n_below, n_above = int(below.sum()), int(above.sum())
        width = hi - lo

        centre = np.asarray(y_pred, dtype=float).reshape(-1) if y_pred is not None else None
        if centre is not None and centre.size != n:
            raise ValueError(f"y_pred has {centre.size} rows, expected {n}")
        if features is not None and len(features) != n:
            raise ValueError(f"features has {len(features)} rows, expected {n}")
        mid = (lo + hi) / 2.0
        abs_err = np.abs(y - (centre if centre is not None else mid))

        if np.ptp(width) > 0 and np.ptp(abs_err) > 0:
            adaptivity = float(spearmanr(width, abs_err).statistic)
        else:
            adaptivity = math.nan
        std_y = float(np.std(y))
        relative_width = float(width.mean() / std_y) if std_y > 0 else math.nan

        margin = conformal_margin(y, lo, hi, nominal)
        adj_cov, adj_width = self._cross_fit(y, lo, hi, nominal)

        slices = self._slices(y, lo, hi, covered, width, centre, features, nominal)

        report = IntervalReport(
            n=n,
            nominal=nominal,
            coverage=k / n,
            coverage_ci=_wilson(k, n),
            coverage_p_value=_binom_p(k, n, nominal),
            n_below=n_below,
            n_above=n_above,
            miss_balance_p_value=_binom_p(n_below, n_below + n_above, 0.5),
            mean_width=float(width.mean()),
            median_width=float(np.median(width)),
            relative_width=relative_width,
            mean_interval_score=float(interval_score(y, lo, hi, alpha).mean()),
            adaptivity=adaptivity,
            conformal_margin=margin,
            adjusted_coverage_oof=adj_cov,
            adjusted_mean_width=adj_width,
            n_crossed=n_crossed,
            slices=slices,
            fdr=self.fdr,
            findings=[],
        )
        report.findings = self._findings(report)
        self._report = report
        return self

    def report(self) -> IntervalReport:
        if self._report is None:
            raise RuntimeError("call fit() before report()")
        return self._report

    # ---- internals -------------------------------------------------------

    def _cross_fit(self, y, lo, hi, nominal) -> tuple[float, float]:
        """Coverage/width of the conformal repair, each fold repaired by the others."""
        n = y.size
        n_folds = min(self.n_folds, n)
        if n_folds < 2:
            return (math.nan, math.nan)
        rng = np.random.default_rng(self.seed)
        folds = rng.permutation(n) % n_folds
        covered = np.zeros(n, dtype=bool)
        widths = np.zeros(n)
        for f in range(n_folds):
            test = folds == f
            q = conformal_margin(y[~test], lo[~test], hi[~test], nominal)
            if not math.isfinite(q):
                return (math.nan, math.nan)
            adj = ConformalAdjuster(nominal)
            adj.margin_ = q
            a_lo, a_hi = adj.transform(lo[test], hi[test])
            covered[test] = (y[test] >= a_lo) & (y[test] <= a_hi)
            widths[test] = a_hi - a_lo
        return (float(covered.mean()), float(widths.mean()))

    def _slices(self, y, lo, hi, covered, width, centre, features, nominal) -> list[IntervalSlice]:
        groups: dict[str, np.ndarray] = {}
        if np.ptp(width) > 0:
            groups["width"] = bin_feature(pd.Series(width), n_bins=self.n_bins).to_numpy()
        if centre is not None and np.ptp(centre) > 0:
            groups["prediction"] = bin_feature(pd.Series(centre), n_bins=self.n_bins).to_numpy()
        if features is not None and len(features.columns):
            binned = discretize(
                features.reset_index(drop=True),
                n_bins=self.n_bins,
                rare_min_count=self.min_support,
            )
            for col in binned.columns:
                name = str(col)
                if name in groups:
                    name = f"feature:{name}"
                groups[name] = binned[col].to_numpy()

        slices: list[IntervalSlice] = []
        for group, labels in groups.items():
            labels = labels.astype(str)
            levels = pd.unique(labels)
            if len(levels) < 2:
                continue
            for level in sorted(levels):
                mask = labels == level
                m = int(mask.sum())
                if m < self.min_support:
                    continue
                kk = int(covered[mask].sum())
                ci = _wilson(kk, m)
                slices.append(
                    IntervalSlice(
                        group=group,
                        level=str(level),
                        n=m,
                        coverage=kk / m,
                        ci_low=ci[0],
                        ci_high=ci[1],
                        mean_width=float(width[mask].mean()),
                        p_value=_binom_p(kk, m, nominal),
                        _nominal=nominal,
                    )
                )
        if slices:
            sig = benjamini_hochberg(np.array([s.p_value for s in slices]), alpha=self.fdr)
            for s, flag in zip(slices, sig):
                s.significant = bool(flag)
        return slices

    def _findings(self, r: IntervalReport) -> list[str]:
        out: list[str] = []
        if r.n_crossed:
            out.append(
                f"{r.n_crossed} interval(s) had lower > upper (quantile crossing); "
                "they were swapped for the analysis"
            )
        if r.coverage_p_value < self.fdr:
            if r.coverage < r.nominal:
                out.append(
                    f"intervals under-cover: {r.coverage:.3f} vs nominal {r.nominal:.3f} "
                    f"(p={r.coverage_p_value:.3g}); conformal margin q={r.conformal_margin:+.4g} "
                    "widens them to nominal"
                )
            else:
                out.append(
                    f"intervals over-cover (wider than needed): {r.coverage:.3f} vs nominal "
                    f"{r.nominal:.3f} (p={r.coverage_p_value:.3g}); conformal margin "
                    f"q={r.conformal_margin:+.4g} narrows them"
                )
        misses = r.n_below + r.n_above
        if misses >= 10 and r.miss_balance_p_value < self.fdr:
            side = "above upper" if r.n_above > r.n_below else "below lower"
            share = max(r.n_above, r.n_below) / misses
            out.append(
                f"misses are lopsided: {share:.0%} fall {side} "
                f"(p={r.miss_balance_p_value:.3g}); the band's centre is biased"
            )
        bad = r.under_covering()
        if bad:
            worst = bad[0]
            out.append(
                f"{len(bad)} slice(s) under-cover after FDR control; worst "
                f"{worst.group}={worst.level}: {worst.coverage:.3f} (n={worst.n})"
            )
        return out
