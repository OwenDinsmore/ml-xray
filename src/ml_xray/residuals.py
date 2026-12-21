"""Residual diagnostics for regression models.

A single RMSE says how wrong a regression model is on average; it does not say
*how* it is wrong. Residuals ``r = y_true - y_pred`` carry that structure, and
the common failure modes each leave a distinct, testable fingerprint.
:class:`ResidualAnalysis` reports

- **bias**: the mean residual with a t-interval. A model that systematically
  under- or over-predicts has a fixable constant error;
- **prediction scale** (Mincer & Zarnowitz 1969): the OLS fit
  ``y = a + b * y_pred``. An unbiased, efficient forecast has ``a = 0, b = 1``;
  ``b < 1`` means predictions are spread too wide (shrink them toward the
  mean), ``b > 1`` too timid. Tested jointly with an F-test, and the linear
  recalibration's *out-of-fold* MSE gain is estimated by cross-fitting so the
  fix is not graded on the rows it was fitted on;
- **nonlinearity by prediction range**: mean residual within quantile bins of
  ``y_pred``, each t-tested with Benjamini–Hochberg q-values — curvature the
  straight-line check above misses (e.g. the model saturates at the top);
- **heteroscedasticity**: the Koenker (studentized) Breusch–Pagan test of
  squared residuals on ``y_pred`` and ``y_pred**2``, the Spearman correlation
  of ``|r|`` with ``y_pred`` and the residual-spread ratio between the widest
  and narrowest prediction bins. A constant ``± RMSE`` error bar is wrong when
  this fires;
- **error distribution**: skewness, excess kurtosis, Jarque–Bera, the count of
  rows beyond ``3`` robust sigmas (MAD) against the Gaussian expectation and the
  share of the squared error coming from the worst 1% of rows — when a handful
  of rows dominate the MSE, the headline metric is mostly about them;
- **autocorrelation** (when an ``order`` such as a timestamp is given): lag-1
  autocorrelation, Durbin–Watson and Ljung–Box. Correlated residuals mean
  unused signal (a lag feature) and over-optimistic standard errors;
- **feature dependence**: for every column of ``X``, whether residuals (mean
  error) and ``|r|`` (error size) vary with it — Spearman for numeric columns,
  Kruskal–Wallis across levels for categoricals, plus the worst bin/level —
  with BH q-values across all tests. A feature the residuals still depend on is
  one the model has not fully used (or uses wrongly).

Findings are flagged only when they are both statistically significant and
large enough to matter (``min_effect`` in units of the residual standard
deviation), so big samples do not drown you in trivial "significant" effects.

Inputs are arrays only; no model object is needed.
"""

from __future__ import annotations

import html
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "ResidualAnalysis",
    "ResidualReport",
    "ResidualFinding",
    "FeatureDependence",
    "bh_qvalues",
    "durbin_watson",
    "ljung_box",
    "breusch_pagan",
    "mincer_zarnowitz",
]

_MISSING = "MISSING"
_OTHER = "OTHER"


# --------------------------------------------------------------------------
# Statistical helpers (public: usable on their own)
# --------------------------------------------------------------------------


def bh_qvalues(p_values: Any) -> np.ndarray:
    """Benjamini–Hochberg adjusted p-values (q-values); NaN p-values stay NaN."""
    p = np.asarray(p_values, dtype=float).reshape(-1)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.clip(ranked, 0.0, 1.0)
    q[ok] = adj
    return q


def durbin_watson(residuals: Any) -> float:
    """Durbin–Watson statistic: ~2 for no lag-1 autocorrelation, <2 positive, >2 negative."""
    r = np.asarray(residuals, dtype=float)
    denom = float(np.sum(r**2))
    if r.size < 2 or denom == 0:
        return float("nan")
    return float(np.sum(np.diff(r) ** 2) / denom)


def _autocorr(r: np.ndarray, lag: int) -> float:
    c = r - r.mean()
    denom = float(np.sum(c**2))
    if denom == 0 or lag >= r.size:
        return float("nan")
    return float(np.sum(c[lag:] * c[:-lag]) / denom)


def ljung_box(residuals: Any, lags: int = 10) -> tuple[float, float, int]:
    """Ljung–Box portmanteau test for autocorrelation up to ``lags``.

    Returns ``(Q, p_value, lags_used)``; ``lags`` is capped at ``n // 4``.
    """
    r = np.asarray(residuals, dtype=float)
    n = r.size
    h = int(min(lags, n // 4))
    if h < 1:
        return float("nan"), float("nan"), 0
    rho = np.array([_autocorr(r, k) for k in range(1, h + 1)])
    if not np.all(np.isfinite(rho)):
        return float("nan"), float("nan"), h
    q = float(n * (n + 2) * np.sum(rho**2 / (n - np.arange(1, h + 1))))
    return q, float(stats.chi2.sf(q, h)), h


def _ols(design: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    fitted = design @ coef
    resid = target - fitted
    tss = float(np.sum((target - target.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / tss if tss > 0 else 0.0
    return coef, resid, r2


def breusch_pagan(residuals: Any, regressors: Any) -> tuple[float, float, int]:
    """Koenker's studentized Breusch–Pagan test.

    Regresses squared residuals on ``regressors`` (plus an intercept);
    ``LM = n * R^2 ~ chi2(k)``. Returns ``(LM, p_value, k)``.
    """
    r = np.asarray(residuals, dtype=float)
    z = np.asarray(regressors, dtype=float)
    if z.ndim == 1:
        z = z[:, None]
    # Drop constant regressors (they duplicate the intercept).
    keep = np.nanstd(z, axis=0) > 0
    z = z[:, keep]
    k = z.shape[1]
    u = r**2
    if k == 0 or r.size <= k + 1 or np.ptp(u) == 0:
        return float("nan"), float("nan"), k
    # Standardise for numerical stability (R^2 is invariant to this).
    z = (z - z.mean(axis=0)) / z.std(axis=0)
    design = np.column_stack([np.ones(r.size), z])
    _, _, r2 = _ols(design, u)
    lm = float(r.size * r2)
    return lm, float(stats.chi2.sf(lm, k)), k


def mincer_zarnowitz(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Mincer–Zarnowitz regression ``y = a + b * y_pred`` with a joint test of a=0, b=1.

    Returns intercept, slope, slope standard error and the F-test p-value.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    n = y.size
    out = {
        "intercept": float("nan"),
        "slope": float("nan"),
        "slope_se": float("nan"),
        "f_stat": float("nan"),
        "p_value": float("nan"),
    }
    if n < 4 or np.ptp(p) == 0:
        return out
    design = np.column_stack([np.ones(n), p])
    coef, resid, _ = _ols(design, y)
    sse_u = float(np.sum(resid**2))
    sse_r = float(np.sum((y - p) ** 2))  # restricted: a=0, b=1
    df = n - 2
    sigma2 = sse_u / df
    xtx_inv = np.linalg.inv(design.T @ design)
    out["intercept"] = float(coef[0])
    out["slope"] = float(coef[1])
    out["slope_se"] = float(math.sqrt(max(sigma2 * xtx_inv[1, 1], 0.0)))
    if sse_u <= 1e-12 * max(sse_r, 1e-300):
        # Perfect linear fit: any deviation from (0, 1) is certain.
        exact = np.isclose(coef[0], 0.0) and np.isclose(coef[1], 1.0)
        out["f_stat"] = 0.0 if exact else float("inf")
        out["p_value"] = 1.0 if exact else 0.0
        return out
    f = ((sse_r - sse_u) / 2) / sigma2
    out["f_stat"] = float(max(f, 0.0))
    out["p_value"] = float(stats.f.sf(max(f, 0.0), 2, df))
    return out


def _crossfit_recalibration(y: np.ndarray, p: np.ndarray, n_folds: int, seed: int) -> float:
    """Out-of-fold relative MSE reduction from linear recalibration ``a + b * y_pred``."""
    n = y.size
    if n < 2 * n_folds or np.ptp(p) == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    folds = rng.permutation(n) % n_folds
    recal = np.empty(n)
    for k in range(n_folds):
        test = folds == k
        train = ~test
        if np.ptp(p[train]) == 0:
            recal[test] = p[test]
            continue
        design = np.column_stack([np.ones(int(train.sum())), p[train]])
        coef, *_ = np.linalg.lstsq(design, y[train], rcond=None)
        recal[test] = coef[0] + coef[1] * p[test]
    mse0 = float(np.mean((y - p) ** 2))
    if mse0 == 0:
        return 0.0
    return float((mse0 - np.mean((y - recal) ** 2)) / mse0)


def _quantile_bins(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Integer bin ids by quantile; ties never split across bins."""
    edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)))
    if edges.size < 2:
        return np.zeros(values.size, dtype=int)
    ids = np.searchsorted(edges[1:-1], values, side="right")
    return ids.astype(int)


def _mean_ttest(x: np.ndarray) -> tuple[float, float]:
    """(mean, two-sided one-sample t-test p-value vs 0)."""
    if x.size < 2:
        return float(np.mean(x)) if x.size else float("nan"), float("nan")
    if np.std(x) == 0:
        m = float(np.mean(x))
        return m, (1.0 if m == 0 else 0.0)
    res = stats.ttest_1samp(x, 0.0)
    return float(np.mean(x)), float(res.pvalue)


# --------------------------------------------------------------------------
# Result containers
# --------------------------------------------------------------------------


@dataclass
class ResidualFinding:
    """One flagged issue: what it is, how big, and what to do about it."""

    check: str
    severity: str  # "warning" | "info"
    message: str
    suggestion: str
    effect: float = float("nan")
    p_value: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(asdict(self))


@dataclass
class FeatureDependence:
    """Residual dependence on one feature."""

    feature: str
    kind: str  # "numeric" | "categorical"
    n: int
    # Mean-error dependence (residuals vary with the feature): Kruskal-Wallis H
    # across quantile bins (numeric) or levels (categorical).
    stat: float
    p_value: float
    q_value: float
    worst_group: str
    worst_mean: float
    worst_n: int
    effect: float  # |worst_mean| / residual std
    # Error-size dependence (|r| varies with the feature).
    abs_stat: float
    abs_p_value: float
    abs_q_value: float
    spread_ratio: float  # max/min residual std across bins/levels
    spearman: float = float("nan")  # monotone trend of residual vs a numeric feature
    flagged_bias: bool = False
    flagged_spread: bool = False

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(asdict(self))


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


@dataclass
class ResidualReport:
    """Result of :meth:`ResidualAnalysis.run`."""

    n: int
    rmse: float
    mae: float
    residual_std: float
    bias: dict[str, float]
    scale: dict[str, float]
    by_prediction: pd.DataFrame
    heteroscedasticity: dict[str, float]
    distribution: dict[str, float]
    autocorrelation: dict[str, float] | None
    features: list[FeatureDependence]
    findings: list[ResidualFinding] = field(default_factory=list)
    alpha: float = 0.05

    # -- views -------------------------------------------------------------

    @property
    def ok(self) -> bool:
        """True when no warning-level finding was raised."""
        return not any(f.severity == "warning" for f in self.findings)

    def __bool__(self) -> bool:  # pragma: no cover - convenience
        return self.ok

    def feature_frame(self) -> pd.DataFrame:
        """One row per feature, strongest mean-error dependence first."""
        cols = list(FeatureDependence.__dataclass_fields__)
        if not self.features:
            return pd.DataFrame(columns=cols)
        df = pd.DataFrame([asdict(f) for f in self.features], columns=cols)
        return df.sort_values(["q_value", "effect"], ascending=[True, False]).reset_index(drop=True)

    def findings_frame(self) -> pd.DataFrame:
        cols = list(ResidualFinding.__dataclass_fields__)
        return pd.DataFrame([asdict(f) for f in self.findings], columns=cols)

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "n": self.n,
                "ok": self.ok,
                "rmse": self.rmse,
                "mae": self.mae,
                "residual_std": self.residual_std,
                "bias": self.bias,
                "scale": self.scale,
                "by_prediction": self.by_prediction.to_dict(orient="records"),
                "heteroscedasticity": self.heteroscedasticity,
                "distribution": self.distribution,
                "autocorrelation": self.autocorrelation,
                "features": [f.to_dict() for f in self.features],
                "findings": [f.to_dict() for f in self.findings],
            }
        )

    def to_json(self, **kwargs: Any) -> str:
        kwargs.setdefault("indent", 2)
        return json.dumps(self.to_dict(), **kwargs)

    def summary(self) -> str:
        lines = [
            f"Residual diagnostics: n={self.n}, RMSE={self.rmse:.4g}, MAE={self.mae:.4g}",
            f"  bias: mean residual {self.bias['mean']:+.4g} "
            f"(95% CI {self.bias['ci_low']:+.4g} .. {self.bias['ci_high']:+.4g})",
            f"  scale: y ~ {self.scale['intercept']:.4g} + {self.scale['slope']:.4g}*y_pred "
            f"(joint p={self.scale['p_value']:.3g}), out-of-fold MSE gain from recalibration "
            f"{100 * self.scale['oof_mse_gain']:.1f}%",
            f"  heteroscedasticity: Breusch-Pagan p={self.heteroscedasticity['bp_p_value']:.3g}, "
            f"spread ratio {self.heteroscedasticity['spread_ratio']:.2f}",
            f"  tails: excess kurtosis {self.distribution['excess_kurtosis']:.2f}, "
            f"top 1% rows = {100 * self.distribution['top1pct_sse_share']:.1f}% of squared error",
        ]
        if self.autocorrelation:
            ac = self.autocorrelation
            lines.append(
                f"  autocorrelation: lag-1 {ac['lag1']:+.3f}, DW {ac['durbin_watson']:.2f}, "
                f"Ljung-Box p={ac['ljung_box_p_value']:.3g}"
            )
        if self.findings:
            lines.append("Findings:")
            for f in self.findings:
                lines.append(f"  [{f.severity}] {f.check}: {f.message}")
                lines.append(f"      -> {f.suggestion}")
        else:
            lines.append("No residual structure found.")
        return "\n".join(lines)

    def to_html(self) -> str:
        """Self-contained HTML section (no external assets)."""
        esc = html.escape
        rows = "".join(
            f"<tr><td>{esc(f.severity)}</td><td>{esc(f.check)}</td>"
            f"<td>{esc(f.message)}</td><td>{esc(f.suggestion)}</td></tr>"
            for f in self.findings
        )
        if not rows:
            rows = '<tr><td colspan="4">No residual structure found.</td></tr>'
        feat = self.feature_frame()
        feat_rows = "".join(
            f"<tr><td>{esc(str(r.feature))}</td><td>{esc(r.kind)}</td>"
            f"<td>{r.q_value:.3g}</td><td>{esc(str(r.worst_group))}</td>"
            f"<td>{r.worst_mean:+.4g}</td><td>{r.abs_q_value:.3g}</td>"
            f"<td>{r.spread_ratio:.2f}</td></tr>"
            for r in feat.itertuples()
        )
        return (
            '<section class="ml-xray-residuals"><h2>Residual diagnostics</h2>'
            f"<p>n={self.n}, RMSE={self.rmse:.4g}, MAE={self.mae:.4g}, "
            f"mean residual {self.bias['mean']:+.4g}</p>"
            "<table><thead><tr><th>Severity</th><th>Check</th><th>Finding</th>"
            f"<th>Suggestion</th></tr></thead><tbody>{rows}</tbody></table>"
            + (
                "<h3>Feature dependence</h3><table><thead><tr><th>Feature</th><th>Kind</th>"
                "<th>q (mean)</th><th>Worst bin/level</th><th>Mean residual</th>"
                "<th>q (|r|)</th><th>Spread ratio</th></tr></thead>"
                f"<tbody>{feat_rows}</tbody></table>"
                if feat_rows
                else ""
            )
            + "</section>"
        )


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------


class ResidualAnalysis:
    """Diagnose the structure of a regression model's errors.

    Parameters
    ----------
    y_true, y_pred : array-like
        Held-out targets and predictions. Rows with a non-finite value in
        either are an error (drop or impute them first).
    X : pandas.DataFrame, optional
        Features to test residuals against (aligned row-for-row).
    order : array-like, optional
        Sort key (timestamp, sequence number) enabling the autocorrelation
        checks. Without it, row order is assumed meaningless.
    alpha : float
        Significance level (and BH FDR level for the multi-test checks).
    min_effect : float
        Minimum effect, in residual standard deviations, for a significant
        mean-error pattern to be flagged (bias, bin means, feature levels).
    n_bins : int
        Quantile bins for ``y_pred`` and numeric features.
    min_support : int
        Categorical levels with fewer rows are pooled into ``OTHER``.
    n_folds, seed : int
        Cross-fitting for the out-of-fold recalibration estimate.
    lags : int
        Maximum lag for the Ljung-Box test (capped at ``n // 4``).
    min_gain : float
        Minimum out-of-fold relative MSE reduction for the linear
        recalibration before a scale finding is raised (default 1%).
    """

    def __init__(
        self,
        y_true: Any,
        y_pred: Any,
        X: pd.DataFrame | None = None,
        *,
        order: Any = None,
        alpha: float = 0.05,
        min_effect: float = 0.1,
        n_bins: int = 5,
        min_support: int = 20,
        n_folds: int = 5,
        seed: int = 0,
        lags: int = 10,
        min_gain: float = 0.01,
    ) -> None:
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if min_effect < 0:
            raise ValueError("min_effect must be >= 0")
        if n_bins < 2:
            raise ValueError("n_bins must be >= 2")
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        y = np.asarray(y_true, dtype=float).reshape(-1)
        p = np.asarray(y_pred, dtype=float).reshape(-1)
        if y.size != p.size:
            raise ValueError(
                f"y_true and y_pred must have the same length (got {y.size}, {p.size})"
            )
        if y.size < 10:
            raise ValueError(f"need at least 10 rows for residual diagnostics, got {y.size}")
        for name, arr in (("y_true", y), ("y_pred", p)):
            bad = ~np.isfinite(arr)
            if bad.any():
                raise ValueError(
                    f"`{name}` has {int(bad.sum())} non-finite value(s) (NaN/inf); "
                    "drop or impute those rows first"
                )
        if X is not None:
            if not isinstance(X, pd.DataFrame):
                X = pd.DataFrame(X)
            if len(X) != y.size:
                raise ValueError(f"X has {len(X)} rows but y_true has {y.size}")
            if X.columns.duplicated().any():
                dups = sorted({str(c) for c in X.columns[X.columns.duplicated()]})
                raise ValueError(f"X has duplicate column names: {dups}")
            X = X.reset_index(drop=True)
        o = None
        if order is not None:
            o = np.asarray(order).reshape(-1)
            if o.size != y.size:
                raise ValueError(f"order has {o.size} values but y_true has {y.size}")
        self.y, self.p, self.X, self.order = y, p, X, o
        self.alpha = alpha
        self.min_effect = min_effect
        self.n_bins = n_bins
        self.min_support = min_support
        self.n_folds = n_folds
        self.seed = seed
        self.lags = lags
        self.min_gain = min_gain

    # -- individual checks --------------------------------------------------

    def _bias(self, r: np.ndarray) -> dict[str, float]:
        n = r.size
        mean, p = _mean_ttest(r)
        se = float(np.std(r, ddof=1) / math.sqrt(n))
        tcrit = float(stats.t.ppf(0.975, n - 1))
        return {
            "mean": mean,
            "median": float(np.median(r)),
            "ci_low": mean - tcrit * se,
            "ci_high": mean + tcrit * se,
            "p_value": p,
            "share_overpredicted": float(np.mean(r < 0)),
        }

    def _scale(self) -> dict[str, float]:
        mz = mincer_zarnowitz(self.y, self.p)
        mz["oof_mse_gain"] = _crossfit_recalibration(self.y, self.p, self.n_folds, self.seed)
        return mz

    def _by_prediction(self, r: np.ndarray, sd: float, scale: dict[str, float]) -> pd.DataFrame:
        ids = _quantile_bins(self.p, self.n_bins)
        # Residuals after the best straight-line fit: what is left is curvature.
        if math.isfinite(scale["slope"]):
            r_lin = self.y - (scale["intercept"] + scale["slope"] * self.p)
        else:
            r_lin = r - r.mean()
        rows = []
        for b in np.unique(ids):
            m = ids == b
            mean, pv = _mean_ttest(r[m])
            lin_mean, lin_p = _mean_ttest(r_lin[m])
            rows.append(
                {
                    "bin": int(b),
                    "pred_low": float(self.p[m].min()),
                    "pred_high": float(self.p[m].max()),
                    "n": int(m.sum()),
                    "mean_residual": mean,
                    "residual_std": float(np.std(r[m], ddof=1)) if m.sum() > 1 else float("nan"),
                    "effect": abs(mean) / sd if sd > 0 else float("nan"),
                    "p_value": pv,
                    "curvature_residual": lin_mean,
                    "curvature_effect": abs(lin_mean) / sd if sd > 0 else float("nan"),
                    "curvature_p_value": lin_p,
                }
            )
        df = pd.DataFrame(rows)
        df["q_value"] = bh_qvalues(df["p_value"].to_numpy())
        df["curvature_q_value"] = bh_qvalues(df["curvature_p_value"].to_numpy())
        return df

    def _heteroscedasticity(self, r: np.ndarray, bins: pd.DataFrame) -> dict[str, float]:
        z = np.column_stack([self.p, self.p**2])
        lm, pv, k = breusch_pagan(r, z)
        rho, rho_p = (float("nan"), float("nan"))
        if np.ptp(self.p) > 0 and np.ptp(np.abs(r)) > 0:
            res = stats.spearmanr(np.abs(r), self.p)
            rho, rho_p = float(res[0]), float(res[1])
        stds = bins["residual_std"].to_numpy(dtype=float)
        stds = stds[np.isfinite(stds)]
        ratio = float(stds.max() / stds.min()) if stds.size and stds.min() > 0 else float("nan")
        return {
            "bp_stat": lm,
            "bp_p_value": pv,
            "bp_df": float(k),
            "abs_resid_spearman": rho,
            "abs_resid_spearman_p": rho_p,
            "spread_ratio": ratio,
        }

    def _distribution(self, r: np.ndarray) -> dict[str, float]:
        n = r.size
        med = float(np.median(r))
        mad = float(stats.median_abs_deviation(r, scale="normal"))
        if mad > 0:
            beyond = int(np.sum(np.abs(r - med) > 3 * mad))
        else:
            beyond = int(np.sum(r != med))
        expected = float(2 * stats.norm.sf(3) * n)
        sq = np.sort(r**2)[::-1]
        k = max(1, int(math.ceil(0.01 * n)))
        sse = float(sq.sum())
        if np.ptp(r) > 0:
            skew = float(stats.skew(r))
            kurt = float(stats.kurtosis(r))
            jb = stats.jarque_bera(r)
            jb_stat, jb_p = float(jb[0]), float(jb[1])
        else:
            skew = kurt = jb_stat = 0.0
            jb_p = 1.0
        return {
            "skew": skew,
            "excess_kurtosis": kurt,
            "jarque_bera": jb_stat,
            "jarque_bera_p": jb_p,
            "robust_sigma": mad,
            "n_beyond_3sigma": float(beyond),
            "expected_beyond_3sigma": expected,
            "top1pct_rows": float(k),
            "top1pct_sse_share": float(sq[:k].sum() / sse) if sse > 0 else 0.0,
        }

    def _autocorrelation(self, r: np.ndarray) -> dict[str, float] | None:
        if self.order is None:
            return None
        idx = np.argsort(self.order, kind="stable")
        rs = r[idx]
        q, qp, h = ljung_box(rs, self.lags)
        return {
            "lag1": _autocorr(rs, 1),
            "durbin_watson": durbin_watson(rs - rs.mean()),
            "ljung_box": q,
            "ljung_box_p_value": qp,
            "ljung_box_lags": float(h),
        }

    def _feature(self, name: str, col: pd.Series, r: np.ndarray, sd: float) -> FeatureDependence:
        if pd.api.types.is_datetime64_any_dtype(col):
            # Bin datetimes on their epoch value (NaT stays missing).
            col = pd.Series(
                np.where(col.isna(), np.nan, col.astype("int64").astype(float)), name=col.name
            )
        numeric = pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)
        if numeric and col.nunique(dropna=True) <= max(2, self.n_bins // 2):
            numeric = False  # low-cardinality codes behave like categories
        absr = np.abs(r)
        if numeric:
            x = col.to_numpy(dtype=float)
            ok = np.isfinite(x)
            if ok.sum() >= 3 and np.ptp(x[ok]) > 0:
                rho = float(stats.spearmanr(x[ok], r[ok])[0])
            else:
                rho = float("nan")
            labels = np.full(x.size, _MISSING, dtype=object)
            if ok.any():
                ids = _quantile_bins(x[ok], self.n_bins)
                xs = x[ok]
                names = {}
                for b in np.unique(ids):
                    sel = xs[ids == b]
                    names[b] = f"[{sel.min():.4g}, {sel.max():.4g}]"
                labels[ok] = [names[b] for b in ids]
            groups = pd.Series(labels)
            if (groups == _MISSING).sum() < 2:
                # A lone missing row can't form a testable bin.
                groups = groups.where(groups != _MISSING, None)
            # Kruskal-Wallis across quantile bins catches any shape (U-shapes
            # included), not just the monotone trend Spearman sees.
            present = groups.dropna().unique()
            stat, pv = _kruskal([r[(groups == g).to_numpy()] for g in present])
            astat, apv = _kruskal([absr[(groups == g).to_numpy()] for g in present])
        else:
            groups = col.astype("object").where(col.notna(), _MISSING).astype(str)
            counts = groups.value_counts()
            rare = counts.index[counts < self.min_support]
            if len(rare) and len(rare) < len(counts):
                groups = groups.where(~groups.isin(rare), _OTHER)
            rho = float("nan")
            levels = [r[(groups == g).to_numpy()] for g in groups.unique()]
            levels_abs = [absr[(groups == g).to_numpy()] for g in groups.unique()]
            stat, pv = _kruskal(levels)
            astat, apv = _kruskal(levels_abs)
        # Worst bin/level by |mean residual| (support-weighted by t-test to avoid tiny noisy bins).
        worst = ("", float("nan"), 0)
        best_t = -1.0
        stds = []
        g = pd.Series(groups).reset_index(drop=True)
        for level in g.dropna().unique():
            m = (g == level).to_numpy()
            vals = r[m]
            if vals.size >= 2:
                stds.append(float(np.std(vals, ddof=1)))
            mean = float(vals.mean())
            se = float(np.std(vals, ddof=1) / math.sqrt(vals.size)) if vals.size > 1 else np.inf
            t = abs(mean) / se if se > 0 else (np.inf if mean != 0 else 0.0)
            if t > best_t:
                best_t = t
                worst = (str(level), mean, int(vals.size))
        stds_arr = np.asarray([s for s in stds if np.isfinite(s)])
        spread = (
            float(stds_arr.max() / stds_arr.min())
            if stds_arr.size >= 2 and stds_arr.min() > 0
            else float("nan")
        )
        return FeatureDependence(
            feature=str(name),
            kind="numeric" if numeric else "categorical",
            n=int(len(col)),
            stat=stat,
            p_value=pv,
            q_value=float("nan"),
            worst_group=worst[0],
            worst_mean=worst[1],
            worst_n=worst[2],
            effect=abs(worst[1]) / sd if sd > 0 and math.isfinite(worst[1]) else float("nan"),
            abs_stat=astat,
            abs_p_value=apv,
            abs_q_value=float("nan"),
            spread_ratio=spread,
            spearman=rho,
        )

    # -- driver ---------------------------------------------------------------

    def run(self) -> ResidualReport:
        y, p = self.y, self.p
        r = y - p
        n = r.size
        sd = float(np.std(r, ddof=1))
        bias = self._bias(r)
        scale = self._scale()
        bins = self._by_prediction(r, sd, scale)
        het = self._heteroscedasticity(r, bins)
        dist = self._distribution(r)
        ac = self._autocorrelation(r)
        features: list[FeatureDependence] = []
        if self.X is not None:
            for name in self.X.columns:
                features.append(self._feature(name, self.X[name], r, sd))
            # One BH family across mean and |r| tests of all features.
            pvals = np.array([f.p_value for f in features] + [f.abs_p_value for f in features])
            q = bh_qvalues(pvals)
            k = len(features)
            for i, f in enumerate(features):
                f.q_value = float(q[i])
                f.abs_q_value = float(q[k + i])
                f.flagged_bias = bool(
                    f.q_value < self.alpha
                    and math.isfinite(f.effect)
                    and f.effect >= self.min_effect
                )
                f.flagged_spread = bool(
                    f.abs_q_value < self.alpha
                    and math.isfinite(f.spread_ratio)
                    and f.spread_ratio >= 1.5
                )
        report = ResidualReport(
            n=n,
            rmse=float(math.sqrt(np.mean(r**2))),
            mae=float(np.mean(np.abs(r))),
            residual_std=sd,
            bias=bias,
            scale=scale,
            by_prediction=bins,
            heteroscedasticity=het,
            distribution=dist,
            autocorrelation=ac,
            features=features,
            alpha=self.alpha,
        )
        report.findings = self._findings(report)
        return report

    def _findings(self, rep: ResidualReport) -> list[ResidualFinding]:
        a, eff = self.alpha, self.min_effect
        sd = rep.residual_std
        out: list[ResidualFinding] = []
        b = rep.bias
        bias_eff = abs(b["mean"]) / sd if sd > 0 else 0.0
        if b["p_value"] < a and bias_eff >= eff:
            direction = "under-predicts" if b["mean"] > 0 else "over-predicts"
            out.append(
                ResidualFinding(
                    "bias",
                    "warning",
                    f"model {direction} on average by {abs(b['mean']):.4g} "
                    f"({bias_eff:.2f} residual SD; 95% CI {b['ci_low']:+.4g}..{b['ci_high']:+.4g})",
                    f"add {b['mean']:+.4g} to predictions, or check for a train/serve shift "
                    "in the target level",
                    bias_eff,
                    b["p_value"],
                )
            )
        s = rep.scale
        if (
            math.isfinite(s["p_value"])
            and s["p_value"] < a
            and abs(s["slope"] - 1) >= eff
            and s["oof_mse_gain"] >= self.min_gain
        ):
            kind = (
                "too spread out (shrink toward the mean)"
                if s["slope"] < 1
                else "too compressed (stretch away from the mean)"
            )
            gain = s["oof_mse_gain"]
            out.append(
                ResidualFinding(
                    "scale",
                    "warning",
                    f"slope of y on y_pred is {s['slope']:.3f} (SE {s['slope_se']:.3f}): "
                    f"predictions are {kind}",
                    f"linear recalibration y ≈ {s['intercept']:.4g} + {s['slope']:.4g}·y_pred "
                    f"cuts out-of-fold MSE by {100 * gain:.1f}%",
                    abs(s["slope"] - 1),
                    s["p_value"],
                )
            )
        bins = rep.by_prediction
        bad = bins[(bins["curvature_q_value"] < a) & (bins["curvature_effect"] >= eff)]
        if len(bad):
            worst = bad.loc[bad["curvature_effect"].idxmax()]
            out.append(
                ResidualFinding(
                    "nonlinearity",
                    "warning",
                    f"{len(bad)} of {len(bins)} prediction bins stay biased even after the best "
                    f"linear recalibration; worst y_pred in [{worst['pred_low']:.4g}, "
                    f"{worst['pred_high']:.4g}] off by {worst['curvature_residual']:+.4g}",
                    "errors bend with the prediction level — try isotonic recalibration or a "
                    "transformed target",
                    float(worst["curvature_effect"]),
                    float(worst["curvature_q_value"]),
                )
            )
        h = rep.heteroscedasticity
        if (
            math.isfinite(h["bp_p_value"])
            and h["bp_p_value"] < a
            and math.isfinite(h["spread_ratio"])
            and h["spread_ratio"] >= 1.5
        ):
            trend = (
                ("grows" if h["abs_resid_spearman"] > 0 else "shrinks")
                if math.isfinite(h["abs_resid_spearman_p"]) and h["abs_resid_spearman_p"] < a
                else "varies (non-monotonically)"
            )
            out.append(
                ResidualFinding(
                    "heteroscedasticity",
                    "warning",
                    f"error size {trend} with the prediction "
                    f"(residual SD varies {h['spread_ratio']:.1f}x across prediction bins, "
                    f"Breusch-Pagan p={h['bp_p_value']:.2g})",
                    "a single ±RMSE error bar is wrong here: model the variance, use "
                    "quantile/conformal intervals, or fit on a log target",
                    h["spread_ratio"],
                    h["bp_p_value"],
                )
            )
        d = rep.distribution
        if d["top1pct_sse_share"] >= 0.2 and rep.n >= 100:
            out.append(
                ResidualFinding(
                    "heavy_tails",
                    "warning",
                    f"the worst {int(d['top1pct_rows'])} rows (1%) carry "
                    f"{100 * d['top1pct_sse_share']:.0f}% of the squared error; "
                    f"{int(d['n_beyond_3sigma'])} rows beyond 3 robust SD "
                    f"(~{d['expected_beyond_3sigma']:.1f} expected if Gaussian)",
                    "RMSE is dominated by a few rows — inspect them (label errors? a "
                    "missing regime?) and report MAE / a robust loss alongside RMSE",
                    d["top1pct_sse_share"],
                    d["jarque_bera_p"],
                )
            )
        elif d["jarque_bera_p"] < a and abs(d["skew"]) >= 1:
            out.append(
                ResidualFinding(
                    "skew",
                    "info",
                    f"residuals are skewed (skew {d['skew']:+.2f})",
                    "mean and median error disagree; a log or Box-Cox target may fit better",
                    abs(d["skew"]),
                    d["jarque_bera_p"],
                )
            )
        ac = rep.autocorrelation
        if ac is not None and math.isfinite(ac["ljung_box_p_value"]):
            if ac["ljung_box_p_value"] < a and abs(ac["lag1"]) >= eff:
                out.append(
                    ResidualFinding(
                        "autocorrelation",
                        "warning",
                        f"residuals are autocorrelated in `order` (lag-1 {ac['lag1']:+.2f}, "
                        f"Durbin-Watson {ac['durbin_watson']:.2f}, Ljung-Box "
                        f"p={ac['ljung_box_p_value']:.2g})",
                        "recent errors predict the next ones — add lag/rolling features, and "
                        "don't trust i.i.d. confidence intervals on the metric",
                        abs(ac["lag1"]),
                        ac["ljung_box_p_value"],
                    )
                )
        for f in sorted(rep.features, key=lambda f: -(f.effect if f.flagged_bias else 0)):
            if f.flagged_bias:
                out.append(
                    ResidualFinding(
                        "feature_bias",
                        "warning",
                        f"residuals depend on `{f.feature}`: {f.worst_group} has mean "
                        f"residual {f.worst_mean:+.4g} over {f.worst_n} rows "
                        f"({f.effect:.2f} SD, q={f.q_value:.2g})",
                        f"the model under-uses `{f.feature}` — check its encoding/"
                        "transformation or add an interaction",
                        f.effect,
                        f.q_value,
                    )
                )
        for f in rep.features:
            if f.flagged_spread:
                out.append(
                    ResidualFinding(
                        "feature_spread",
                        "info",
                        f"error size varies {f.spread_ratio:.1f}x across `{f.feature}` "
                        f"(q={f.abs_q_value:.2g})",
                        f"uncertainty is not uniform in `{f.feature}`; consider "
                        "per-segment intervals",
                        f.spread_ratio,
                        f.abs_q_value,
                    )
                )
        return out


def _kruskal(groups: list[np.ndarray]) -> tuple[float, float]:
    groups = [g for g in groups if g.size > 0]
    if len(groups) < 2:
        return float("nan"), float("nan")
    allv = np.concatenate(groups)
    if np.all(allv == allv[0]):
        return 0.0, 1.0
    res = stats.kruskal(*groups)
    return float(res[0]), float(res[1])
