"""Conformal prediction sets for classifiers: do the sets cover, for whom, and how big?

A split-conformal prediction set turns a classifier's probabilities into a *set*
of labels that contains the true label with probability at least ``1 - alpha``,
whatever the model. The guarantee is only **marginal** (averaged over all rows),
and how useful the sets are depends on the score function: one method can give
small sets that systematically miss a rare class, another can cover every class
but return half the label space. This module calibrates several standard score
functions on the predictions you already have and shows those trade-offs.

:class:`ConformalSets` takes ground truth and predicted probabilities, splits the
rows into a calibration and an evaluation part (randomly, or by your own mask),
and for each method

- calibrates the conformal threshold ``q`` (the ``ceil((n+1)(1-alpha))``-th smallest
  calibration score; ``inf`` -- every label -- when the calibration set is too
  small for the requested ``alpha``);
- reports **marginal coverage** on the evaluation rows with a Wilson interval, next
  to the band the coverage of a valid conformal procedure falls in over
  calibration draws (Beta(n + 1 - l, l), ``l = floor((n + 1) alpha)``, Vovk 2012),
  and a one-sided test of undercoverage against the exact null of a valid
  procedure: the number of covered evaluation rows is then
  Beta-binomial(n_eval, n + 1 - l, l), which -- unlike a plain binomial test
  against ``1 - alpha`` -- accounts for the randomness of the calibration set;
- **class-conditional coverage**: coverage per true class with Wilson intervals and
  one-sided binomial tests, Benjamini-Hochberg across classes -- the classes the
  marginal guarantee quietly sacrifices;
- **size-stratified coverage** (Angelopoulos et al. 2021): coverage by set size and
  the size-stratified coverage violation (SSCV, the largest gap from ``1 - alpha``
  over size bins with enough rows) -- small sets that are overconfident;
- the **set-size distribution**: mean / median size, empty-set and singleton rates,
  and the accuracy of singleton sets;
- **slice coverage** for any grouping you pass (BH-gated undercoverage flags).

Methods:

``lac``
    Least ambiguous set-valued classifier (Sadinle et al. 2019), score ``1 - p_y``.
    Smallest average sets; may return empty sets; tends to undercover hard classes.
``aps``
    Adaptive prediction sets (Romano et al. 2020): score = probability mass of the
    labels ranked at or above ``y`` (optionally randomised). Adapts to difficulty.
``raps``
    Regularised APS (Angelopoulos et al. 2021): APS plus
    ``lambda * max(0, rank_y - k_reg)``, which trims long tails of tiny-probability
    labels. ``k_reg`` defaults to the smallest ``k`` whose top-``k`` calibration
    accuracy reaches ``1 - alpha``.
``mondrian``
    Class-conditional (Mondrian) LAC (Vovk 2005): a separate threshold per class,
    calibrated on that class's rows, so the ``1 - alpha`` guarantee holds *within
    each class*. Usually larger sets; needs enough calibration rows per class.

The **recommended method** is the one with the fewest significantly undercovered
classes, then no significant marginal undercoverage, then the smallest mean set.
``bool(result)`` / :attr:`ConformalResult.ok` is ``False`` when the recommended
method still undercovers marginally or for some class.

Thresholds are stored on the result, so :meth:`ConformalResult.predict_sets`
applies a calibrated method to new probabilities. ml-xray never trains a model:
bring the probabilities you already have.

Example
-------
>>> from ml_xray.conformal import ConformalSets
>>> res = ConformalSets(alpha=0.1).fit(y_true, proba)  # doctest: +SKIP
>>> print(res.summary())  # doctest: +SKIP
>>> res.class_frame("aps")  # doctest: +SKIP
>>> sets = res.predict_sets(new_proba)  # boolean (n, K), recommended method  # doctest: +SKIP
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta, betabinom, binomtest, norm

__all__ = [
    "ConformalSets",
    "ConformalResult",
    "MethodResult",
    "GroupCoverage",
    "conformal_quantile",
    "nonconformity_scores",
    "wilson_interval",
]

METHODS = ("lac", "aps", "raps", "mondrian")


# --------------------------------------------------------------------------
# Small statistics helpers
# --------------------------------------------------------------------------


def wilson_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion ``k / n``."""
    if n <= 0:
        return (float("nan"), float("nan"))
    z = float(norm.ppf(0.5 + level / 2.0))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _bh(pvalues: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg q-values (NaN p-values stay NaN)."""
    p = np.asarray(pvalues, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv, kind="stable")
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal threshold: the ``ceil((n+1)(1-alpha))``-th smallest score.

    Returns ``inf`` when ``ceil((n+1)(1-alpha)) > n`` (too few calibration rows to
    certify ``1 - alpha``; the only valid set is the full label space).
    """
    s = np.sort(np.asarray(scores, dtype=float))
    n = s.size
    k = math.ceil((n + 1) * (1.0 - alpha) - 1e-12)
    if n == 0 or k > n:
        return float("inf")
    return float(s[max(k, 1) - 1])


# --------------------------------------------------------------------------
# Score functions
# --------------------------------------------------------------------------


def _ranks_and_cum(proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row 1-based rank of every label (desc. probability) and mass at or above it."""
    order = np.argsort(-proba, axis=1, kind="stable")
    n, k = proba.shape
    ranks = np.empty_like(order)
    rows = np.arange(n)[:, None]
    ranks[rows, order] = np.arange(1, k + 1)[None, :]
    cum_sorted = np.cumsum(np.take_along_axis(proba, order, axis=1), axis=1)
    cum = np.empty_like(proba)
    cum[rows, order] = cum_sorted
    return ranks, cum


def nonconformity_scores(
    proba: np.ndarray,
    method: str,
    *,
    u: np.ndarray | None = None,
    raps_lambda: float = 0.01,
    k_reg: int = 1,
) -> np.ndarray:
    """Score of every (row, label) pair, shape ``(n, K)``; larger = less conforming.

    ``u`` (shape ``(n,)`` uniforms) randomises APS/RAPS: the label's own mass enters
    as ``u * p_y`` instead of ``p_y``. ``mondrian`` uses the LAC score.
    """
    proba = np.asarray(proba, dtype=float)
    if method in ("lac", "mondrian"):
        return 1.0 - proba
    if method not in ("aps", "raps"):
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    ranks, cum = _ranks_and_cum(proba)
    if u is not None:
        scores = cum - (1.0 - np.asarray(u, dtype=float)[:, None]) * proba
    else:
        scores = cum
    if method == "raps":
        scores = scores + raps_lambda * np.maximum(0, ranks - k_reg)
    return scores


# --------------------------------------------------------------------------
# Result objects
# --------------------------------------------------------------------------


@dataclass
class GroupCoverage:
    """Coverage of one group of evaluation rows (a class, a set size or a slice)."""

    group: Any
    n: int
    covered: int
    coverage: float
    ci_low: float
    ci_high: float
    mean_size: float
    p_value: float
    q_value: float = float("nan")
    undercovered: bool = False

    def to_dict(self) -> dict[str, Any]:
        g = self.group
        if isinstance(g, np.generic):
            g = g.item()
        return {
            "group": g,
            "n": self.n,
            "covered": self.covered,
            "coverage": self.coverage,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "mean_size": self.mean_size,
            "p_value": self.p_value,
            "q_value": self.q_value,
            "undercovered": self.undercovered,
        }


@dataclass
class MethodResult:
    """Evaluation of one conformal method on the evaluation rows."""

    method: str
    threshold: float | np.ndarray
    n_eval: int
    coverage: float
    ci_low: float
    ci_high: float
    p_value: float
    undercovered: bool
    mean_size: float
    median_size: float
    empty_rate: float
    singleton_rate: float
    full_rate: float
    singleton_accuracy: float
    sscv: float
    classes: list[GroupCoverage] = field(default_factory=list)
    sizes: list[GroupCoverage] = field(default_factory=list)
    slices: list[GroupCoverage] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def n_undercovered_classes(self) -> int:
        return sum(c.undercovered for c in self.classes)

    def to_dict(self) -> dict[str, Any]:
        thr = self.threshold
        thr = [float(t) for t in thr] if isinstance(thr, np.ndarray) else float(thr)
        return {
            "method": self.method,
            "threshold": thr,
            "n_eval": self.n_eval,
            "coverage": self.coverage,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "p_value": self.p_value,
            "undercovered": self.undercovered,
            "mean_size": self.mean_size,
            "median_size": self.median_size,
            "empty_rate": self.empty_rate,
            "singleton_rate": self.singleton_rate,
            "full_rate": self.full_rate,
            "singleton_accuracy": self.singleton_accuracy,
            "sscv": self.sscv,
            "n_undercovered_classes": self.n_undercovered_classes,
            "classes": [c.to_dict() for c in self.classes],
            "sizes": [s.to_dict() for s in self.sizes],
            "slices": [s.to_dict() for s in self.slices],
            "notes": list(self.notes),
        }


@dataclass
class ConformalResult:
    """Output of :meth:`ConformalSets.fit`."""

    alpha: float
    classes: list[Any]
    n_calib: int
    n_eval: int
    methods: dict[str, MethodResult]
    recommended: str
    expected_band: tuple[float, float]
    raps_lambda: float
    k_reg: int
    notes: list[str] = field(default_factory=list)

    @property
    def target(self) -> float:
        return 1.0 - self.alpha

    @property
    def ok(self) -> bool:
        best = self.methods[self.recommended]
        return not best.undercovered and best.n_undercovered_classes == 0

    def __bool__(self) -> bool:
        return self.ok

    def __getitem__(self, method: str) -> MethodResult:
        return self.methods[method]

    # ---- applying calibrated thresholds ------------------------------------

    def predict_sets(self, proba, method: str | None = None) -> np.ndarray:
        """Boolean ``(n, K)`` membership matrix for new probabilities (deterministic)."""
        method = method or self.recommended
        if method not in self.methods:
            raise KeyError(f"method {method!r} was not calibrated; have {list(self.methods)}")
        proba = _check_proba(proba, len(self.classes))
        scores = nonconformity_scores(proba, method, raps_lambda=self.raps_lambda, k_reg=self.k_reg)
        thr = self.methods[method].threshold
        if isinstance(thr, np.ndarray):
            return scores <= thr[None, :]
        return scores <= thr

    def predict_labels(self, proba, method: str | None = None) -> list[list[Any]]:
        """Prediction sets as lists of class labels."""
        member = self.predict_sets(proba, method)
        labels = np.asarray(self.classes, dtype=object)
        return [list(labels[row]) for row in member]

    # ---- frames / export ---------------------------------------------------

    def methods_frame(self) -> pd.DataFrame:
        rows = []
        for m in self.methods.values():
            d = m.to_dict()
            for key in ("classes", "sizes", "slices", "notes", "threshold"):
                d.pop(key)
            d["recommended"] = m.method == self.recommended
            rows.append(d)
        return pd.DataFrame(rows).set_index("method")

    def _frame(self, method: str | None, attr: str, name: str) -> pd.DataFrame:
        m = self.methods[method or self.recommended]
        rows = [g.to_dict() for g in getattr(m, attr)]
        cols = list(GroupCoverage.__dataclass_fields__)
        df = pd.DataFrame(rows, columns=cols)
        return df.rename(columns={"group": name})

    def class_frame(self, method: str | None = None) -> pd.DataFrame:
        return self._frame(method, "classes", "class")

    def size_frame(self, method: str | None = None) -> pd.DataFrame:
        return self._frame(method, "sizes", "set_size")

    def slice_frame(self, method: str | None = None) -> pd.DataFrame:
        return self._frame(method, "slices", "slice")

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "target": self.target,
            "classes": [c.item() if isinstance(c, np.generic) else c for c in self.classes],
            "n_calib": self.n_calib,
            "n_eval": self.n_eval,
            "expected_band": list(self.expected_band),
            "recommended": self.recommended,
            "ok": self.ok,
            "raps_lambda": self.raps_lambda,
            "k_reg": self.k_reg,
            "methods": {k: v.to_dict() for k, v in self.methods.items()},
            "notes": list(self.notes),
        }

    def to_json(self, **kwargs) -> str:
        def default(o):
            if isinstance(o, np.generic):
                return o.item()
            return str(o)

        text = json.dumps(self.to_dict(), default=default, **kwargs)
        # JSON has no infinity; thresholds of an under-sized calibration set are inf.
        return text.replace("Infinity", "null").replace("NaN", "null")

    def summary(self) -> str:
        t = self.target
        lo, hi = self.expected_band
        lines = [
            f"Conformal prediction sets: target coverage {t:.1%} (alpha={self.alpha:g}), "
            f"{self.n_calib} calibration / {self.n_eval} evaluation rows, "
            f"{len(self.classes)} classes",
            f"  a valid method's coverage falls in [{lo:.1%}, {hi:.1%}] over calibration "
            "draws (plus evaluation-sample noise)",
            "",
            f"  {'method':<9} {'coverage':>9} {'95% CI':>17} {'mean size':>9} "
            f"{'empty':>6} {'single':>6} {'SSCV':>6} {'under-cov. classes':>18}",
        ]
        for m in self.methods.values():
            flag = " <- recommended" if m.method == self.recommended else ""
            mark = "!" if m.undercovered else " "
            lines.append(
                f"  {m.method:<9} {m.coverage:>8.1%}{mark} [{m.ci_low:6.1%}, {m.ci_high:6.1%}] "
                f"{m.mean_size:>9.2f} {m.empty_rate:>6.1%} {m.singleton_rate:>6.1%} "
                f"{_fmt(m.sscv):>6} {m.n_undercovered_classes:>18}{flag}"
            )
        best = self.methods[self.recommended]
        under = [c for c in best.classes if c.undercovered]
        lines.append("")
        lines.append(
            f"verdict: {'OK' if self.ok else 'NOT OK'} -- recommended {best.method!r} "
            f"(mean set size {best.mean_size:.2f})"
        )
        if best.undercovered:
            lines.append(
                f"  marginal coverage {best.coverage:.1%} is significantly below {t:.1%} "
                f"(p={best.p_value:.2g}); check exchangeability of calibration and evaluation rows"
            )
        for c in under:
            lines.append(
                f"  class {c.group!r}: coverage {c.coverage:.1%} [{c.ci_low:.1%}, {c.ci_high:.1%}]"
                f" on {c.n} rows (q={c.q_value:.2g})"
            )
        slices = [s for s in best.slices if s.undercovered]
        for s in slices:
            lines.append(
                f"  slice {s.group!r}: coverage {s.coverage:.1%} [{s.ci_low:.1%}, "
                f"{s.ci_high:.1%}] on {s.n} rows (q={s.q_value:.2g})"
            )
        if under and "mondrian" in self.methods and best.method != "mondrian":
            mon = self.methods["mondrian"]
            lines.append(
                f"  class-conditional fix: 'mondrian' undercovers {mon.n_undercovered_classes} "
                f"classes at mean size {mon.mean_size:.2f}"
            )
        for note in self.notes + best.notes:
            lines.append(f"  note: {note}")
        return "\n".join(lines)


def _fmt(x: float) -> str:
    return "  n/a" if not np.isfinite(x) else f"{x:.3f}"


# --------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------


def _check_proba(proba, n_classes: int | None = None) -> np.ndarray:
    if isinstance(proba, pd.DataFrame):
        proba = proba.to_numpy()
    p = np.asarray(proba, dtype=float)
    if p.ndim != 2 or p.shape[1] < 2:
        raise ValueError("y_proba must be a 2-D array of shape (n_rows, n_classes>=2)")
    if n_classes is not None and p.shape[1] != n_classes:
        raise ValueError(f"y_proba has {p.shape[1]} columns, expected {n_classes}")
    if not np.all(np.isfinite(p)):
        raise ValueError("y_proba contains NaN or infinite values")
    if (p < -1e-9).any():
        raise ValueError("y_proba contains negative values")
    return np.clip(p, 0.0, None)


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------


class ConformalSets:
    """Calibrate and evaluate split-conformal prediction sets from probabilities.

    Parameters
    ----------
    alpha:
        Miscoverage level; sets target ``1 - alpha`` coverage.
    methods:
        Subset of ``("lac", "aps", "raps", "mondrian")``.
    calib_fraction:
        Share of rows used for calibration when no ``calib_mask`` is given.
    randomized:
        Randomise APS/RAPS scores on the calibration and evaluation rows (exact
        coverage, smaller sets). :meth:`ConformalResult.predict_sets` is always
        deterministic.
    raps_lambda, k_reg:
        RAPS penalty and rank allowance; ``k_reg=None`` picks the smallest ``k``
        with top-``k`` calibration accuracy at least ``1 - alpha``.
    min_group:
        Minimum evaluation rows for a class / size / slice to be tested or to enter
        the SSCV.
    fdr:
        Benjamini-Hochberg level for undercoverage flags; ``level`` is the
        two-sided level of the Wilson intervals and the marginal test is one-sided
        at ``1 - level``.
    seed:
        Seeds the calibration split and the randomisation.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        *,
        methods: Sequence[str] = METHODS,
        calib_fraction: float = 0.5,
        randomized: bool = False,
        raps_lambda: float = 0.01,
        k_reg: int | None = None,
        min_group: int = 20,
        fdr: float = 0.05,
        level: float = 0.95,
        seed: int | None = 0,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if not 0.0 < calib_fraction < 1.0:
            raise ValueError("calib_fraction must be in (0, 1)")
        methods = tuple(methods)
        if not methods:
            raise ValueError("need at least one method")
        bad = [m for m in methods if m not in METHODS]
        if bad:
            raise ValueError(f"unknown method(s) {bad}; choose from {METHODS}")
        if raps_lambda < 0:
            raise ValueError("raps_lambda must be >= 0")
        if k_reg is not None and k_reg < 0:
            raise ValueError("k_reg must be >= 0")
        self.alpha = float(alpha)
        self.methods = tuple(dict.fromkeys(methods))
        self.calib_fraction = float(calib_fraction)
        self.randomized = bool(randomized)
        self.raps_lambda = float(raps_lambda)
        self.k_reg = k_reg
        self.min_group = int(min_group)
        self.fdr = float(fdr)
        self.level = float(level)
        self.seed = seed

    # ------------------------------------------------------------------

    def fit(
        self,
        y_true,
        y_proba,
        *,
        classes: Sequence[Any] | None = None,
        calib_mask=None,
        groups=None,
    ) -> ConformalResult:
        """Calibrate on one part of the rows and evaluate on the rest.

        Parameters
        ----------
        y_true:
            True labels, length ``n``.
        y_proba:
            Predicted probabilities ``(n, K)``; column ``j`` belongs to
            ``classes[j]`` (default: ``DataFrame`` columns, else ``0..K-1``).
        classes:
            Class label of each probability column.
        calib_mask:
            Boolean mask of calibration rows (the rest are evaluated). Use it when
            you hold out a dedicated calibration split.
        groups:
            Optional slice label per row; coverage is reported per slice.
        """
        if classes is None and isinstance(y_proba, pd.DataFrame):
            classes = list(y_proba.columns)
        proba = _check_proba(y_proba)
        n, k = proba.shape
        if classes is None:
            classes = list(range(k))
        classes = list(classes)
        if len(classes) != k:
            raise ValueError(f"{len(classes)} class labels for {k} probability columns")
        if len(set(classes)) != k:
            raise ValueError("class labels must be unique")
        y = np.asarray(y_true, dtype=object).ravel()
        if y.size != n:
            raise ValueError(f"y_true has {y.size} rows, y_proba has {n}")
        index = {c: i for i, c in enumerate(classes)}
        try:
            yi = np.array([index[v] for v in y], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"label {exc.args[0]!r} is not one of the classes") from None
        notes: list[str] = []
        row_sums = proba.sum(axis=1)
        if np.abs(row_sums - 1.0).max() > 1e-3:
            notes.append(
                "probability rows do not sum to 1 (max deviation "
                f"{np.abs(row_sums - 1.0).max():.3g}); APS/RAPS assume normalised scores"
            )

        rng = np.random.default_rng(self.seed)
        if calib_mask is not None:
            cal = np.asarray(calib_mask, dtype=bool).ravel()
            if cal.size != n:
                raise ValueError("calib_mask must have one entry per row")
        else:
            perm = rng.permutation(n)
            cal = np.zeros(n, dtype=bool)
            cal[perm[: int(round(self.calib_fraction * n))]] = True
        ev = ~cal
        n_cal, n_ev = int(cal.sum()), int(ev.sum())
        if n_cal < 1 or n_ev < 1:
            raise ValueError("need at least one calibration and one evaluation row")

        g = None
        if groups is not None:
            g = np.asarray(groups, dtype=object).ravel()
            if g.size != n:
                raise ValueError("groups must have one entry per row")
            g = g[ev]

        u = rng.uniform(size=n) if self.randomized else None

        # k_reg: smallest k whose top-k calibration accuracy reaches 1 - alpha.
        ranks, _ = _ranks_and_cum(proba[cal])
        true_rank = ranks[np.arange(n_cal), yi[cal]]
        if self.k_reg is not None:
            k_reg = int(self.k_reg)
        else:
            k_reg = k
            for kk in range(1, k + 1):
                if np.mean(true_rank <= kk) >= 1.0 - self.alpha:
                    k_reg = kk
                    break

        ell = math.floor((n_cal + 1) * self.alpha)
        if ell >= 1:
            a, b = n_cal + 1 - ell, ell
            band = (float(beta.ppf(0.025, a, b)), float(beta.ppf(0.975, a, b)))
        else:
            band = (1.0, 1.0)
            notes.append(
                f"{n_cal} calibration rows cannot certify alpha={self.alpha:g} "
                f"(need >= {math.ceil(1 / self.alpha) - 1}); every set is the full label space"
            )

        results: dict[str, MethodResult] = {}
        for method in self.methods:
            results[method] = self._evaluate(method, proba, yi, cal, ev, u, k_reg, classes, g)

        recommended = min(
            results.values(),
            key=lambda m: (m.n_undercovered_classes, m.undercovered, m.mean_size),
        ).method
        return ConformalResult(
            alpha=self.alpha,
            classes=classes,
            n_calib=n_cal,
            n_eval=n_ev,
            methods=results,
            recommended=recommended,
            expected_band=band,
            raps_lambda=self.raps_lambda,
            k_reg=k_reg,
            notes=notes,
        )

    # ------------------------------------------------------------------

    def _evaluate(self, method, proba, yi, cal, ev, u, k_reg, classes, g) -> MethodResult:
        k = proba.shape[1]
        scores = nonconformity_scores(proba, method, u=u, raps_lambda=self.raps_lambda, k_reg=k_reg)
        true_scores = scores[np.arange(yi.size), yi]
        notes: list[str] = []
        if method == "mondrian":
            thr = np.empty(k)
            thin = []
            for c in range(k):
                sc = true_scores[cal & (yi == c)]
                thr[c] = conformal_quantile(sc, self.alpha)
                if not np.isfinite(thr[c]):
                    thin.append(classes[c])
            if thin:
                notes.append(
                    f"mondrian: too few calibration rows to certify classes {thin!r}; "
                    "those labels are always included"
                )
            member = scores[ev] <= thr[None, :]
            threshold: float | np.ndarray = thr
        else:
            q = conformal_quantile(true_scores[cal], self.alpha)
            member = scores[ev] <= q
            threshold = q

        y_ev = yi[ev]
        covered = member[np.arange(y_ev.size), y_ev]
        size = member.sum(axis=1)
        n_ev = int(y_ev.size)
        target = 1.0 - self.alpha
        kc = int(covered.sum())
        lo, hi = wilson_interval(kc, n_ev, self.level)
        ell = math.floor((int(cal.sum()) + 1) * self.alpha)
        if ell >= 1:
            # Exact null of a valid split-conformal method (continuous scores).
            p = float(betabinom.cdf(kc, n_ev, int(cal.sum()) + 1 - ell, ell))
        else:
            p = 1.0
        single = size == 1

        def groups_cov(labels, values) -> list[GroupCoverage]:
            out = []
            for lab in values:
                mask = labels == lab
                nn = int(mask.sum())
                if nn == 0:
                    continue
                cc = int(covered[mask].sum())
                cl, ch = wilson_interval(cc, nn, self.level)
                pv = (
                    float(binomtest(cc, nn, target, alternative="less").pvalue)
                    if nn >= self.min_group
                    else float("nan")
                )
                out.append(
                    GroupCoverage(
                        group=lab,
                        n=nn,
                        covered=cc,
                        coverage=cc / nn,
                        ci_low=cl,
                        ci_high=ch,
                        mean_size=float(size[mask].mean()),
                        p_value=pv,
                    )
                )
            qv = _bh([o.p_value for o in out])
            for o, qq in zip(out, qv):
                o.q_value = float(qq)
                o.undercovered = bool(np.isfinite(qq) and qq <= self.fdr)
            return out

        class_cov = groups_cov(y_ev, range(k))
        for c in class_cov:
            c.group = classes[c.group]
        size_cov = groups_cov(size, sorted(set(size.tolist())))
        gaps = [abs(s.coverage - target) for s in size_cov if s.n >= self.min_group]
        sscv = float(max(gaps)) if gaps else float("nan")
        slice_cov: list[GroupCoverage] = []
        if g is not None:
            labels = list(dict.fromkeys(g.tolist()))
            slice_cov = groups_cov(g, labels)

        return MethodResult(
            method=method,
            threshold=threshold,
            n_eval=n_ev,
            coverage=kc / n_ev,
            ci_low=lo,
            ci_high=hi,
            p_value=p,
            undercovered=bool(p < 1.0 - self.level),
            mean_size=float(size.mean()),
            median_size=float(np.median(size)),
            empty_rate=float(np.mean(size == 0)),
            singleton_rate=float(np.mean(single)),
            full_rate=float(np.mean(size == k)),
            singleton_accuracy=float(covered[single].mean()) if single.any() else float("nan"),
            sscv=sscv,
            classes=class_cov,
            sizes=size_cov,
            slices=slice_cov,
            notes=notes,
        )
