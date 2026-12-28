"""``ml_xray.propensity`` -- overlap and covariate-balance audit for propensity scores.

You already have propensity scores ``e(x) = P(T=1 | x)`` from some model and
want to know whether an inverse-probability-weighted (or ATT / ATC / overlap
weighted) comparison built on them can be trusted. :class:`PropensityAudit`
never fits a propensity model; it takes the covariates, the treatment
indicator and the scores you hand it and answers:

* **Positivity / overlap** -- common support of the two score distributions,
  the share of each arm outside it, units with scores near 0 or 1, the
  distributional overlap coefficient, and the Crump et al. (2009) optimal
  trimming bound ``alpha`` with the rows it would drop per arm.
* **Weights** -- the implied weights for the chosen estimand, Kish effective
  sample size per arm, the largest single-row weight share and the share of
  weight carried by the top 1% of rows.
* **Balance** -- per covariate (categoricals one-hot expanded) the
  standardized mean difference (SMD) before and after weighting with
  stratified-bootstrap confidence intervals, and the variance ratio. A
  covariate is ``imbalanced`` if the weighted |SMD| exceeds the threshold,
  ``uncertain`` if the point estimate is fine but the CI reaches past it, and
  ``worsened`` if weighting moved it further from balance.
* **Calibration of the scores** -- a quantile-binned reliability table by arm,
  an ECE whose p-value comes from simulating treatments from the scores
  themselves (an exact calibration null, no normal approximation), and the
  Horvitz-Thompson normalisation check ``mean(T/e) = mean((1-T)/(1-e)) = 1``
  that a correctly specified score must pass.

The bootstrap resamples rows within each arm with the scores held fixed, so
the intervals reflect sampling noise in the balance statistics, not
uncertainty from re-estimating the propensity model (which ml-xray never
trains).

Example
-------
>>> from ml_xray.propensity import PropensityAudit
>>> report = PropensityAudit(estimand="ATE").fit(X, treatment, propensity)
>>> print(report.summary())
>>> report.balance.query("status != 'balanced'")
>>> report.plot()  # love plot
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

__all__ = [
    "PropensityAudit",
    "PropensityReport",
    "PropensityFinding",
    "ipw_weights",
    "standardized_mean_difference",
    "effective_sample_size",
    "crump_alpha",
]

ESTIMANDS = ("ATE", "ATT", "ATC", "ATO")
_SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}


# --------------------------------------------------------------------------- #
# Primitives
# --------------------------------------------------------------------------- #


def ipw_weights(treatment: Any, propensity: Any, estimand: str = "ATE") -> np.ndarray:
    """Balancing weights implied by ``propensity`` for ``estimand``.

    ``ATE``: ``T/e + (1-T)/(1-e)``; ``ATT``: treated 1, controls ``e/(1-e)``;
    ``ATC``: treated ``(1-e)/e``, controls 1; ``ATO`` (overlap weights):
    treated ``1-e``, controls ``e``.
    """
    t = np.asarray(treatment, dtype=float)
    e = np.asarray(propensity, dtype=float)
    est = estimand.upper()
    if est == "ATE":
        return t / e + (1 - t) / (1 - e)
    if est == "ATT":
        return t + (1 - t) * e / (1 - e)
    if est == "ATC":
        return t * (1 - e) / e + (1 - t)
    if est == "ATO":
        return t * (1 - e) + (1 - t) * e
    raise ValueError(f"estimand must be one of {ESTIMANDS}, got {estimand!r}")


def effective_sample_size(weights: Any) -> float:
    """Kish effective sample size ``(sum w)^2 / sum w^2``."""
    w = np.asarray(weights, dtype=float)
    s2 = float(np.sum(w**2))
    return float(np.sum(w) ** 2 / s2) if s2 > 0 else 0.0


def _wmean_var(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column-wise weighted mean and (population) variance; ``x`` is n x p."""
    sw = w.sum()
    m = (w @ x) / sw
    v = (w @ (x**2)) / sw - m**2
    return m, np.maximum(v, 0.0)


def standardized_mean_difference(
    x: Any, treatment: Any, weights: Any | None = None
) -> np.ndarray | float:
    """SMD of ``x`` between arms, optionally weighted.

    The denominator is the *unweighted* pooled standard deviation
    ``sqrt((s1^2 + s0^2) / 2)`` (Austin 2009), so weighted and unweighted SMDs
    are on the same scale. ``x`` may be 1-D or n x p.
    """
    xa = np.asarray(x, dtype=float)
    one_d = xa.ndim == 1
    if one_d:
        xa = xa[:, None]
    t = np.asarray(treatment).astype(bool)
    w = np.ones(len(t)) if weights is None else np.asarray(weights, dtype=float)
    ones = np.ones(len(t))
    _, v1 = _wmean_var(xa[t], ones[t])
    _, v0 = _wmean_var(xa[~t], ones[~t])
    m1, _ = _wmean_var(xa[t], w[t])
    m0, _ = _wmean_var(xa[~t], w[~t])
    sd = np.sqrt((v1 + v0) / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        smd = np.where(sd > 0, (m1 - m0) / sd, 0.0)
    return float(smd[0]) if one_d else smd


def crump_alpha(propensity: Any) -> float:
    """Crump, Hotz, Imbens & Mitnik (2009) optimal trimming bound.

    Keep units with ``alpha <= e <= 1 - alpha``. Returns 0 when the full
    sample already satisfies ``max 1/(e(1-e)) <= 2 E[1/(e(1-e))]``.
    """
    e = np.asarray(propensity, dtype=float)
    g = np.sort(1.0 / (e * (1 - e)))
    if g[-1] <= 2 * g.mean():
        return 0.0
    cm = np.cumsum(g) / np.arange(1, len(g) + 1)
    gamma = None
    for k in range(len(g)):
        cand = 2 * cm[k]
        upper = g[k + 1] if k + 1 < len(g) else np.inf
        if g[k] <= cand < upper:
            gamma = cand
            break
    if gamma is None or gamma <= 4:
        return 0.0
    return float(0.5 - math.sqrt(0.25 - 1.0 / gamma))


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        f = float(x)
        return None if not math.isfinite(f) else f
    return x


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #


@dataclass
class PropensityFinding:
    """One actionable observation from the propensity audit."""

    severity: str  # "info" | "warning" | "error"
    kind: str
    message: str
    covariate: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            {
                "severity": self.severity,
                "kind": self.kind,
                "covariate": self.covariate,
                "message": self.message,
                "detail": self.detail,
            }
        )


@dataclass
class PropensityReport:
    """Result of :meth:`PropensityAudit.fit`.

    Attributes
    ----------
    balance : DataFrame
        One row per (expanded) covariate: means by arm, ``smd_raw``,
        ``smd_weighted`` with ``smd_lo`` / ``smd_hi`` bootstrap CI,
        ``vr_raw`` / ``vr_weighted`` (continuous covariates only),
        ``status`` (balanced / uncertain / imbalanced) and ``worsened``.
    overlap : dict
        Common-support bounds, share of each arm outside, extreme-score
        counts, overlap coefficient, Crump ``alpha`` and rows it trims.
    weights : dict
        ESS per arm (absolute and as a fraction), max single-row weight
        share and top-1% weight share per arm.
    calibration : DataFrame
        Quantile bins of the score: mean score vs observed treated share.
    calibration_stats : dict
        ``ece`` with its simulation p-value and the Horvitz-Thompson
        normalisation means with z-test p-values.
    findings : list of PropensityFinding
    """

    balance: pd.DataFrame
    overlap: dict[str, Any]
    weights: dict[str, Any]
    calibration: pd.DataFrame
    calibration_stats: dict[str, Any]
    findings: list[PropensityFinding]
    estimand: str
    n: int
    n_treated: int
    smd_threshold: float
    confidence: float
    n_bootstrap: int
    _scores: np.ndarray = field(default=None, repr=False)  # type: ignore[assignment]
    _treatment: np.ndarray = field(default=None, repr=False)  # type: ignore[assignment]

    @property
    def ok(self) -> bool:
        """True when no finding has severity ``error``."""
        return not any(f.severity == "error" for f in self.findings)

    def __bool__(self) -> bool:
        return self.ok

    @property
    def max_abs_smd(self) -> float:
        return float(self.balance["smd_weighted"].abs().max()) if len(self.balance) else 0.0

    def imbalanced(self) -> list[str]:
        return self.balance.index[self.balance["status"] == "imbalanced"].tolist()

    def worst(self, k: int = 5) -> list[PropensityFinding]:
        return sorted(self.findings, key=lambda f: _SEVERITY_ORDER.get(f.severity, 3))[:k]

    def summary(self) -> str:
        ov, wt, cs = self.overlap, self.weights, self.calibration_stats
        lines = [
            f"Propensity audit ({self.estimand}): n={self.n}, treated={self.n_treated}",
            f"  common support [{ov['support_low']:.3f}, {ov['support_high']:.3f}]; outside: "
            f"treated {ov['treated_outside_share']:.1%}, "
            f"control {ov['control_outside_share']:.1%}; "
            f"overlap coefficient {ov['overlap_coefficient']:.2f}; "
            f"Crump alpha {ov['crump_alpha']:.3f}",
            f"  ESS treated {wt['ess_treated']:.0f} ({wt['ess_treated_frac']:.0%}), "
            f"control {wt['ess_control']:.0f} ({wt['ess_control_frac']:.0%})",
            f"  max |SMD| raw {self.balance['smd_raw'].abs().max():.3f} -> weighted "
            f"{self.max_abs_smd:.3f} (threshold {self.smd_threshold}); "
            f"imbalanced: {len(self.imbalanced())}/{len(self.balance)}",
            f"  score ECE {cs['ece']:.3f} (p={cs['ece_p']:.3f})",
        ]
        for f in self.worst(len(self.findings)):
            lines.append(f"  [{f.severity}] {f.message}")
        return "\n".join(lines)

    def to_markdown(self, max_rows: int = 15) -> str:
        out = ["### Propensity overlap & balance", "", "```", self.summary(), "```", ""]
        b = self.balance.reindex(
            self.balance["smd_weighted"].abs().sort_values(ascending=False).index
        ).head(max_rows)
        out.append("| covariate | SMD raw | SMD weighted | CI | VR weighted | status |")
        out.append("| --- | ---: | ---: | --- | ---: | --- |")
        for name, r in b.iterrows():
            vr = "" if pd.isna(r["vr_weighted"]) else f"{r['vr_weighted']:.2f}"
            out.append(
                f"| {name} | {r['smd_raw']:.3f} | {r['smd_weighted']:.3f} | "
                f"[{r['smd_lo']:.3f}, {r['smd_hi']:.3f}] | {vr} | {r['status']} |"
            )
        return "\n".join(out)

    def to_dict(self) -> dict[str, Any]:
        bal = self.balance.reset_index().rename(columns={"index": "covariate"})
        return _jsonable(
            {
                "estimand": self.estimand,
                "n": self.n,
                "n_treated": self.n_treated,
                "smd_threshold": self.smd_threshold,
                "confidence": self.confidence,
                "n_bootstrap": self.n_bootstrap,
                "ok": self.ok,
                "overlap": self.overlap,
                "weights": self.weights,
                "calibration_stats": self.calibration_stats,
                "balance": bal.to_dict(orient="records"),
                "calibration": self.calibration.to_dict(orient="records"),
                "findings": [f.to_dict() for f in self.findings],
            }
        )

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def plot(self, kind: str = "love", ax: Any = None) -> Any:
        """``kind="love"``: SMD before/after weighting; ``"overlap"``: score histograms."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(7, max(3.0, 0.3 * len(self.balance) + 1.5)))
        if kind == "love":
            b = self.balance.reindex(self.balance["smd_raw"].abs().sort_values().index)
            y = np.arange(len(b))
            ax.scatter(b["smd_raw"].abs(), y, marker="o", facecolors="none", label="raw")
            ax.scatter(b["smd_weighted"].abs(), y, marker="o", label="weighted")
            ax.axvline(self.smd_threshold, ls="--", lw=1, color="grey")
            ax.set_yticks(y)
            ax.set_yticklabels(b.index)
            ax.set_xlabel("|standardized mean difference|")
            ax.set_title(f"Covariate balance ({self.estimand} weights)")
            ax.legend(loc="lower right")
        elif kind == "overlap":
            t = self._treatment.astype(bool)
            bins = np.linspace(0, 1, 41)
            ax.hist(self._scores[t], bins=bins, alpha=0.5, density=True, label="treated")
            ax.hist(self._scores[~t], bins=bins, alpha=0.5, density=True, label="control")
            for v in (self.overlap["support_low"], self.overlap["support_high"]):
                ax.axvline(v, ls="--", lw=1, color="grey")
            ax.set_xlabel("propensity score")
            ax.set_title("Propensity overlap")
            ax.legend()
        else:
            raise ValueError("kind must be 'love' or 'overlap'")
        return ax


# --------------------------------------------------------------------------- #
# Audit
# --------------------------------------------------------------------------- #


class PropensityAudit:
    """Audit overlap, weights, balance and calibration of given propensity scores.

    Parameters
    ----------
    estimand : {"ATE", "ATT", "ATC", "ATO"}
        Which balancing weights to build from the scores.
    smd_threshold : float
        |SMD| above which a covariate is imbalanced (0.1 is the common rule).
    variance_ratio_bounds : (float, float)
        Weighted variance ratios outside this range are flagged.
    extreme : float
        Scores below ``extreme`` or above ``1 - extreme`` count as near
        positivity violations.
    n_bins : int
        Quantile bins for the calibration table.
    n_bootstrap, n_null : int
        Bootstrap replicates for SMD intervals; simulated treatment vectors
        for the ECE null.
    confidence : float
        Interval level.
    min_ess_frac : float
        Warn when an arm's ESS falls below this fraction of its size.
    alpha : float
        Significance level for the calibration tests.
    """

    def __init__(
        self,
        estimand: str = "ATE",
        *,
        smd_threshold: float = 0.1,
        variance_ratio_bounds: tuple[float, float] = (0.5, 2.0),
        extreme: float = 0.01,
        n_bins: int = 10,
        n_bootstrap: int = 500,
        n_null: int = 1000,
        confidence: float = 0.95,
        min_ess_frac: float = 0.3,
        alpha: float = 0.01,
        random_state: int | None = 0,
    ) -> None:
        if estimand.upper() not in ESTIMANDS:
            raise ValueError(f"estimand must be one of {ESTIMANDS}, got {estimand!r}")
        if not 0 < confidence < 1:
            raise ValueError("confidence must be in (0, 1)")
        if smd_threshold <= 0:
            raise ValueError("smd_threshold must be positive")
        lo, hi = variance_ratio_bounds
        if not 0 < lo < 1 < hi:
            raise ValueError("variance_ratio_bounds must satisfy 0 < low < 1 < high")
        self.estimand = estimand.upper()
        self.smd_threshold = float(smd_threshold)
        self.variance_ratio_bounds = (float(lo), float(hi))
        self.extreme = float(extreme)
        self.n_bins = int(n_bins)
        self.n_bootstrap = int(n_bootstrap)
        self.n_null = int(n_null)
        self.confidence = float(confidence)
        self.min_ess_frac = float(min_ess_frac)
        self.alpha = float(alpha)
        self.random_state = random_state

    # ----------------------------------------------------------------- inputs
    @staticmethod
    def _design(X: Any, columns: Sequence[str] | None) -> tuple[np.ndarray, list[str], list[bool]]:
        if isinstance(X, pd.DataFrame):
            df = X if columns is None else X[list(columns)]
        else:
            arr = np.asarray(X)
            if arr.ndim == 1:
                arr = arr[:, None]
            if arr.ndim != 2:
                raise ValueError("X must be 2-D")
            names = list(columns) if columns is not None else [f"x{i}" for i in range(arr.shape[1])]
            df = pd.DataFrame(arr, columns=names)
        parts: list[pd.DataFrame] = []
        for c in df.columns:
            s = df[c]
            if pd.api.types.is_bool_dtype(s):
                parts.append(s.astype(float).to_frame(str(c)))
            elif pd.api.types.is_numeric_dtype(s):
                parts.append(s.astype(float).to_frame(str(c)))
            else:
                d = pd.get_dummies(s.astype("string").fillna("<NA>"), prefix=str(c), prefix_sep="=")
                parts.append(d.astype(float))
        if not parts:
            raise ValueError("X has no columns")
        design = pd.concat(parts, axis=1)
        if design.isna().any().any():
            bad = design.columns[design.isna().any()].tolist()
            raise ValueError(f"numeric covariates contain missing values: {bad}")
        mat = design.to_numpy(dtype=float)
        continuous = [len(np.unique(mat[:, j])) > 2 for j in range(mat.shape[1])]
        return mat, [str(c) for c in design.columns], continuous

    @staticmethod
    def _treatment(treatment: Any) -> np.ndarray:
        t = np.asarray(treatment)
        if t.dtype == bool:
            return t.astype(float)
        vals = np.unique(t[~pd.isna(t)]) if t.dtype == object else np.unique(t)
        if len(vals) != 2 or not set(np.asarray(vals, dtype=float).tolist()) <= {0.0, 1.0}:
            raise ValueError("treatment must be binary 0/1 (or bool) with both arms present")
        return t.astype(float)

    # -------------------------------------------------------------------- fit
    def fit(
        self,
        X: Any,
        treatment: Any,
        propensity: Any,
        *,
        columns: Sequence[str] | None = None,
    ) -> PropensityReport:
        """Audit ``propensity`` (P(T=1|x)) against covariates ``X`` and ``treatment``."""
        mat, names, continuous = self._design(X, columns)
        t = self._treatment(treatment)
        e = np.asarray(propensity, dtype=float).ravel()
        n = len(t)
        if mat.shape[0] != n or len(e) != n:
            raise ValueError("X, treatment and propensity must have the same length")
        if not np.all(np.isfinite(e)):
            raise ValueError("propensity contains non-finite values")
        if np.any((e <= 0) | (e >= 1)):
            raise ValueError(
                "propensity must lie strictly in (0, 1); scores of exactly 0 or 1 are "
                "positivity violations that make the weights undefined -- clip or trim first"
            )
        tb = t.astype(bool)
        if tb.sum() < 2 or (~tb).sum() < 2:
            raise ValueError("each arm needs at least 2 rows")
        rng = np.random.default_rng(self.random_state)
        w = ipw_weights(t, e, self.estimand)

        findings: list[PropensityFinding] = []
        overlap = self._overlap(e, tb, findings)
        weights = self._weights(w, tb, findings)
        balance = self._balance(mat, names, continuous, tb, w, rng, findings)
        calibration, cal_stats = self._calibration(e, t, rng, findings)

        return PropensityReport(
            balance=balance,
            overlap=overlap,
            weights=weights,
            calibration=calibration,
            calibration_stats=cal_stats,
            findings=findings,
            estimand=self.estimand,
            n=n,
            n_treated=int(tb.sum()),
            smd_threshold=self.smd_threshold,
            confidence=self.confidence,
            n_bootstrap=self.n_bootstrap,
            _scores=e,
            _treatment=t,
        )

    # ---------------------------------------------------------------- overlap
    def _overlap(
        self, e: np.ndarray, tb: np.ndarray, findings: list[PropensityFinding]
    ) -> dict[str, Any]:
        e1, e0 = e[tb], e[~tb]
        lo, hi = max(e1.min(), e0.min()), min(e1.max(), e0.max())
        out1 = float(np.mean((e1 < lo) | (e1 > hi)))
        out0 = float(np.mean((e0 < lo) | (e0 > hi)))
        bins = np.linspace(0, 1, 21)
        h1 = np.histogram(e1, bins=bins)[0] / len(e1)
        h0 = np.histogram(e0, bins=bins)[0] / len(e0)
        ovl = float(np.minimum(h1, h0).sum())
        n_extreme = int(np.sum((e < self.extreme) | (e > 1 - self.extreme)))
        a = crump_alpha(e)
        keep = (e >= a) & (e <= 1 - a)
        trim1, trim0 = int(np.sum(tb & ~keep)), int(np.sum(~tb & ~keep))
        res = {
            "support_low": float(lo),
            "support_high": float(hi),
            "treated_outside_share": out1,
            "control_outside_share": out0,
            "overlap_coefficient": ovl,
            "n_extreme": n_extreme,
            "extreme_share": n_extreme / len(e),
            "crump_alpha": a,
            "crump_trim_treated": trim1,
            "crump_trim_control": trim0,
            "score_min_treated": float(e1.min()),
            "score_max_control": float(e0.max()),
        }
        if lo > hi:
            findings.append(
                PropensityFinding(
                    "error",
                    "no_overlap",
                    "treated and control propensity ranges do not overlap at all",
                    detail=res,
                )
            )
        elif max(out1, out0) > 0.05 or res["extreme_share"] > 0.05:
            findings.append(
                PropensityFinding(
                    "error" if max(out1, out0) > 0.2 else "warning",
                    "positivity",
                    f"limited overlap: {out1:.1%} of treated and {out0:.1%} of controls lie "
                    f"outside common support [{lo:.3f}, {hi:.3f}]; {n_extreme} scores beyond "
                    f"{self.extreme}/{1 - self.extreme}",
                    detail={"outside_treated": out1, "outside_control": out0},
                )
            )
        if a > 0:
            findings.append(
                PropensityFinding(
                    "info",
                    "crump_trim",
                    f"Crump optimal trimming keeps {a:.3f} <= e <= {1 - a:.3f}, dropping "
                    f"{trim1} treated and {trim0} control rows (changes the estimand to the "
                    "trimmed population)",
                    detail={"alpha": a, "trim_treated": trim1, "trim_control": trim0},
                )
            )
        return res

    # ---------------------------------------------------------------- weights
    def _weights(
        self, w: np.ndarray, tb: np.ndarray, findings: list[PropensityFinding]
    ) -> dict[str, Any]:
        res: dict[str, Any] = {}
        for arm, m in (("treated", tb), ("control", ~tb)):
            wa = w[m]
            ess = effective_sample_size(wa)
            top_k = max(1, int(math.ceil(0.01 * len(wa))))
            share_max = float(wa.max() / wa.sum())
            share_top = float(np.sort(wa)[-top_k:].sum() / wa.sum())
            res[f"ess_{arm}"] = ess
            res[f"ess_{arm}_frac"] = ess / len(wa)
            res[f"max_weight_share_{arm}"] = share_max
            res[f"top1pct_weight_share_{arm}"] = share_top
            res[f"max_weight_{arm}"] = float(wa.max())
            constant = np.allclose(wa, wa[0])
            if not constant and ess / len(wa) < self.min_ess_frac:
                findings.append(
                    PropensityFinding(
                        "warning",
                        "low_ess",
                        f"{arm} ESS is {ess:.0f} of {len(wa)} rows ({ess / len(wa):.0%}); "
                        "weighted estimates will be noisy",
                        detail={"arm": arm, "ess": ess, "n": int(len(wa))},
                    )
                )
            if not constant and (share_max > 0.1 or share_top > 0.5):
                findings.append(
                    PropensityFinding(
                        "warning",
                        "extreme_weights",
                        f"{arm}: one row carries {share_max:.1%} of the weight and the top 1% "
                        f"carry {share_top:.1%}; consider trimming, stabilising or overlap "
                        "weights",
                        detail={"arm": arm, "max_share": share_max, "top1pct_share": share_top},
                    )
                )
        return res

    # ---------------------------------------------------------------- balance
    def _balance(
        self,
        mat: np.ndarray,
        names: list[str],
        continuous: list[bool],
        tb: np.ndarray,
        w: np.ndarray,
        rng: np.random.Generator,
        findings: list[PropensityFinding],
    ) -> pd.DataFrame:
        def stats(c: np.ndarray) -> tuple[np.ndarray, ...]:
            """Raw and weighted arm means/variances under bootstrap counts ``c``."""
            c1, c0 = c[tb], c[~tb]
            x1, x0 = mat[tb], mat[~tb]
            m1, v1 = _wmean_var(x1, c1)
            m0, v0 = _wmean_var(x0, c0)
            wm1, wv1 = _wmean_var(x1, c1 * w[tb])
            wm0, wv0 = _wmean_var(x0, c0 * w[~tb])
            sd = np.sqrt((v1 + v0) / 2)
            with np.errstate(divide="ignore", invalid="ignore"):
                smd_r = np.where(sd > 0, (m1 - m0) / sd, 0.0)
                smd_w = np.where(sd > 0, (wm1 - wm0) / sd, 0.0)
            return m1, m0, wm1, wm0, v1, v0, wv1, wv0, smd_r, smd_w

        n = len(tb)
        m1, m0, wm1, wm0, v1, v0, wv1, wv0, smd_r, smd_w = stats(np.ones(n))
        idx1, idx0 = np.flatnonzero(tb), np.flatnonzero(~tb)
        boots = np.empty((self.n_bootstrap, mat.shape[1]))
        for b in range(self.n_bootstrap):
            c = np.zeros(n)
            c[idx1] = rng.multinomial(len(idx1), np.full(len(idx1), 1 / len(idx1)))
            c[idx0] = rng.multinomial(len(idx0), np.full(len(idx0), 1 / len(idx0)))
            boots[b] = stats(c)[-1]
        q = (1 - self.confidence) / 2
        if self.n_bootstrap > 1:
            lo_ci, hi_ci = np.quantile(boots, [q, 1 - q], axis=0)
        else:
            lo_ci = hi_ci = smd_w
        cont = np.asarray(continuous)
        with np.errstate(divide="ignore", invalid="ignore"):
            vr_r = np.where(cont & (v0 > 0), v1 / v0, np.nan)
            vr_w = np.where(cont & (wv0 > 0), wv1 / wv0, np.nan)
        thr = self.smd_threshold
        status = np.where(
            np.abs(smd_w) > thr,
            "imbalanced",
            np.where(np.maximum(np.abs(lo_ci), np.abs(hi_ci)) > thr, "uncertain", "balanced"),
        )
        worsened = (np.abs(smd_w) > np.abs(smd_r) + 1e-12) & (np.abs(smd_w) > thr)
        bal = pd.DataFrame(
            {
                "mean_treated": m1,
                "mean_control": m0,
                "wmean_treated": wm1,
                "wmean_control": wm0,
                "smd_raw": smd_r,
                "smd_weighted": smd_w,
                "smd_lo": lo_ci,
                "smd_hi": hi_ci,
                "vr_raw": vr_r,
                "vr_weighted": vr_w,
                "continuous": cont,
                "status": status,
                "worsened": worsened,
            },
            index=pd.Index(names, name="covariate"),
        )
        vlo, vhi = self.variance_ratio_bounds
        for name, r in bal.iterrows():
            if r["worsened"]:
                findings.append(
                    PropensityFinding(
                        "error",
                        "weighting_worsened",
                        f"{name}: weighting moved |SMD| from {abs(r['smd_raw']):.3f} to "
                        f"{abs(r['smd_weighted']):.3f}; the propensity model is likely "
                        "misspecified for this covariate",
                        covariate=str(name),
                        detail={"smd_raw": r["smd_raw"], "smd_weighted": r["smd_weighted"]},
                    )
                )
            elif r["status"] == "imbalanced":
                findings.append(
                    PropensityFinding(
                        "error",
                        "imbalanced",
                        f"{name}: weighted SMD {r['smd_weighted']:.3f} exceeds {thr} "
                        f"(CI [{r['smd_lo']:.3f}, {r['smd_hi']:.3f}])",
                        covariate=str(name),
                        detail={"smd_weighted": r["smd_weighted"]},
                    )
                )
            elif r["status"] == "uncertain":
                findings.append(
                    PropensityFinding(
                        "info",
                        "balance_uncertain",
                        f"{name}: weighted SMD {r['smd_weighted']:.3f} is under {thr} but its "
                        f"CI reaches {max(abs(r['smd_lo']), abs(r['smd_hi'])):.3f}",
                        covariate=str(name),
                    )
                )
            vr = r["vr_weighted"]
            if r["continuous"] and np.isfinite(vr) and not vlo <= vr <= vhi:
                findings.append(
                    PropensityFinding(
                        "warning",
                        "variance_ratio",
                        f"{name}: weighted variance ratio {vr:.2f} outside [{vlo}, {vhi}] "
                        "(means match but spreads don't)",
                        covariate=str(name),
                        detail={"vr_weighted": vr},
                    )
                )
        return bal

    # ------------------------------------------------------------ calibration
    def _calibration(
        self,
        e: np.ndarray,
        t: np.ndarray,
        rng: np.random.Generator,
        findings: list[PropensityFinding],
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        n = len(e)
        k = max(1, min(self.n_bins, n // 5))
        edges = np.unique(np.quantile(e, np.linspace(0, 1, k + 1)))
        if len(edges) < 2:  # constant scores -> one bin
            edges = np.array([edges[0], edges[0]])
        bins = np.clip(np.searchsorted(edges, e, side="right") - 1, 0, len(edges) - 2)
        nb = len(edges) - 1
        cnt = np.bincount(bins, minlength=nb).astype(float)
        se = np.bincount(bins, weights=e, minlength=nb)
        st = np.bincount(bins, weights=t, minlength=nb)
        keep = cnt > 0
        mean_e = np.divide(se, cnt, out=np.zeros(nb), where=keep)
        obs = np.divide(st, cnt, out=np.zeros(nb), where=keep)

        def ece_of(tt: np.ndarray) -> np.ndarray:
            s = np.zeros((tt.shape[0], nb))
            for j in range(nb):
                s[:, j] = tt[:, bins == j].sum(axis=1)
            o = np.divide(s, cnt, out=np.zeros_like(s), where=keep)
            return (np.abs(o - mean_e) * cnt).sum(axis=1) / n

        ece = float(ece_of(t[None, :])[0])
        sims = np.empty(self.n_null)
        chunk = max(1, int(2e7 // max(n, 1)))
        for start in range(0, self.n_null, chunk):
            m = min(chunk, self.n_null - start)
            tt = (rng.random((m, n)) < e).astype(float)
            sims[start : start + m] = ece_of(tt)
        ece_p = float((1 + np.sum(sims >= ece - 1e-12)) / (1 + self.n_null))

        # Horvitz-Thompson normalisation: E[T/e] = E[(1-T)/(1-e)] = 1 under calibration.
        ht1 = float(np.mean(t / e))
        ht0 = float(np.mean((1 - t) / (1 - e)))
        se1 = math.sqrt(float(np.mean((1 - e) / e)) / n)
        se0 = math.sqrt(float(np.mean(e / (1 - e))) / n)
        p1 = float(2 * norm.sf(abs(ht1 - 1) / se1)) if se1 > 0 else 1.0
        p0 = float(2 * norm.sf(abs(ht0 - 1) / se0)) if se0 > 0 else 1.0

        table = pd.DataFrame(
            {
                "bin_low": edges[:-1],
                "bin_high": edges[1:],
                "n": cnt.astype(int),
                "mean_score": mean_e,
                "treated_share": obs,
                "gap": obs - mean_e,
            }
        )[keep].reset_index(drop=True)
        stats = {
            "ece": ece,
            "ece_p": ece_p,
            "ht_treated_mean": ht1,
            "ht_treated_p": p1,
            "ht_control_mean": ht0,
            "ht_control_p": p0,
            "mean_score": float(e.mean()),
            "treated_share": float(t.mean()),
        }
        if ece_p < self.alpha:
            worst = table.iloc[int(np.argmax(np.abs(table["gap"].to_numpy())))]
            findings.append(
                PropensityFinding(
                    "warning",
                    "miscalibrated",
                    f"propensity scores are miscalibrated (ECE {ece:.3f}, p={ece_p:.4f}); "
                    f"worst bin mean score {worst['mean_score']:.3f} vs treated share "
                    f"{worst['treated_share']:.3f}",
                    detail={"ece": ece, "p": ece_p},
                )
            )
        if min(1.0, 2 * min(p1, p0)) < self.alpha:  # Bonferroni over the two arms
            findings.append(
                PropensityFinding(
                    "warning",
                    "weights_dont_normalize",
                    f"mean(T/e) = {ht1:.3f} and mean((1-T)/(1-e)) = {ht0:.3f} (both should "
                    "be 1 for correct scores); unnormalised (Horvitz-Thompson) IPW estimates "
                    "will be biased -- use Hajek (normalised) weights",
                    detail={"ht_treated": ht1, "ht_control": ht0, "p_treated": p1, "p_control": p0},
                )
            )
        return table, stats
