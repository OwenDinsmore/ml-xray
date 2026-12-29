"""``ml_xray.sites`` -- does the model transport across sites?

A model validated on pooled rows can look fine while working well in some
hospitals, stores, regions or customers and badly in others. :class:`SiteEval`
takes labels, predictions and a site id per row (it never fits or trains the
model being audited) and treats the per-site performance as a random-effects
meta-analysis, the standard design for external / multi-centre validation:

* **Per-site performance** -- AUC (DeLong variance, logit scale), accuracy
  (logit), observed/expected ratio (log), calibration slope (per-site logistic
  recalibration), Brier score or MAE, each with a standard error and CI.
* **Pooled performance** -- random-effects estimate (REML or DerSimonian-Laird)
  with a Hartung-Knapp-Sidik-Jonkman CI by default.
* **How much does it vary?** -- Cochran's Q test, ``tau^2`` with a Q-profile CI,
  ``I^2`` with its CI, and the 95% *prediction interval* for a new site
  (Higgins et al., ``t_{k-2}``). With ``acceptable=(lo, hi)`` the probability
  that a new site falls outside the acceptable range is reported.
* **Which sites are different?** -- leave-one-site-out pooled estimates and
  studentized deleted residuals (BH-corrected) -> ``outlier_site``.
* **Are small sites different?** -- Egger-type regression of the site estimate on
  its standard error (small-site effect).
* **Why?** -- with ``site_covariates`` (one row per site), a mixed-effects
  meta-regression of the site estimate on each covariate.

Example
-------
>>> from ml_xray.sites import SiteEval
>>> report = SiteEval(metric="auc", acceptable=(0.7, None)).fit(y, score, sites=hospital)
>>> print(report.summary())
>>> report.sites.query("outlier")  # sites that differ from the rest
>>> report.pooled["pi"]            # where a new site's AUC is expected to land
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import chi2, norm, rankdata
from scipy.stats import t as student_t

__all__ = [
    "SiteEval",
    "SiteReport",
    "SiteFinding",
    "random_effects",
    "meta_regression",
    "delong_auc",
    "site_metric",
]

_SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}
METRICS = ("auc", "accuracy", "oe", "cal_slope", "brier", "mae")
# transform applied before pooling
_SCALE = {
    "auc": "logit",
    "accuracy": "logit",
    "oe": "log",
    "cal_slope": "identity",
    "brier": "identity",
    "mae": "identity",
}
_BINARY = ("auc", "oe", "cal_slope", "brier")


def _fwd(x: Any, scale: str) -> Any:
    if scale == "logit":
        return np.log(x) - np.log1p(-x)
    if scale == "log":
        return np.log(x)
    return x


def _inv(x: Any, scale: str) -> Any:
    x = np.asarray(x, dtype=float)
    if scale == "logit":
        out = 1.0 / (1.0 + np.exp(-x))
    elif scale == "log":
        out = np.exp(x)
    else:
        out = x
    return float(out) if out.ndim == 0 else out


def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


# --------------------------------------------------------------------------- #
# Per-site metric primitives
# --------------------------------------------------------------------------- #


def delong_auc(y: Any, score: Any) -> tuple[float, float]:
    """AUC and its DeLong variance (ties count one half).

    Returns ``(auc, variance)``; raises ``ValueError`` when ``y`` has one class.
    """
    y = np.asarray(y).astype(bool)
    s = np.asarray(score, dtype=float)
    pos, neg = s[y], s[~y]
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        raise ValueError("AUC needs both classes")
    r_all = rankdata(np.concatenate([pos, neg]))
    r_pos = rankdata(pos)
    r_neg = rankdata(neg)
    v10 = (r_all[:m] - r_pos) / n  # per positive: share of negatives below
    v01 = 1.0 - (r_all[m:] - r_neg) / m  # per negative: share of positives above
    auc = float(v10.mean())
    s10 = float(np.var(v10, ddof=1)) if m > 1 else 0.0
    s01 = float(np.var(v01, ddof=1)) if n > 1 else 0.0
    return auc, s10 / m + s01 / n


def _logistic_slope(y: np.ndarray, lp: np.ndarray, max_iter: int = 50) -> tuple[float, float]:
    """Slope and SE of ``logit P(y) = a + b * lp`` by Newton-Raphson."""
    X = np.column_stack([np.ones_like(lp), lp])
    beta = np.array([0.0, 1.0])
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = p * (1 - p)
        H = X.T @ (X * w[:, None])
        g = X.T @ (y - p)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError as exc:
            raise ValueError("calibration slope is not identifiable") from exc
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    else:
        raise ValueError("calibration slope did not converge (separation?)")
    if abs(beta[1]) > 50:
        raise ValueError("calibration slope diverged (separation?)")
    eta = np.clip(X @ beta, -30, 30)
    p = 1.0 / (1.0 + np.exp(-eta))
    H = X.T @ (X * (p * (1 - p))[:, None])
    cov = np.linalg.inv(H)
    return float(beta[1]), float(math.sqrt(cov[1, 1]))


def site_metric(y: Any, pred: Any, metric: str) -> dict[str, float]:
    """Estimate of ``metric`` on one site with its standard error on the pooling
    scale (logit for AUC / accuracy, log for O/E, identity otherwise).

    Returns a dict with ``estimate`` (natural scale), ``theta`` and ``var``
    (pooling scale). Raises ``ValueError`` when the metric is undefined.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float) if metric != "accuracy" else np.asarray(pred)
    n = len(y)
    if n < 2:
        raise ValueError("need at least 2 rows")
    scale = _SCALE[metric]
    if metric == "auc":
        auc, var = delong_auc(y, pred)
        npos, nneg = int(y.sum()), int(n - y.sum())
        # keep perfect separation finite: clip half a pair away from 0/1
        eps = 0.5 / (npos * nneg)
        a = min(max(auc, eps), 1 - eps)
        # variance floor: Hanley-McNeil-style binomial floor for degenerate sites
        var = max(var, a * (1 - a) / (npos * nneg))
        theta = float(_fwd(a, scale))
        return {"estimate": auc, "theta": theta, "var": var / (a * (1 - a)) ** 2}
    if metric == "accuracy":
        correct = np.asarray(y == np.asarray(pred, dtype=y.dtype), dtype=float)
        c = float(correct.sum())
        acc = c / n
        if c in (0.0, float(n)):
            c, nn = c + 0.5, n + 1.0  # continuity correction
        else:
            nn = float(n)
        p = c / nn
        return {"estimate": acc, "theta": float(_fwd(p, scale)), "var": 1.0 / (nn * p * (1 - p))}
    if metric == "oe":
        o, e = float(y.sum()), float(pred.sum())
        if o <= 0 or e <= 0:
            raise ValueError("O/E needs at least one observed event")
        # Debray et al. (2017): var(ln O/E) ~ (1 - O/n) / O
        var = max((1.0 - o / n) / o, 1.0 / (4.0 * n))
        return {"estimate": o / e, "theta": math.log(o / e), "var": var}
    if metric == "cal_slope":
        if y.min() == y.max():
            raise ValueError("calibration slope needs both classes")
        p = np.clip(pred, 1e-12, 1 - 1e-12)
        b, se = _logistic_slope(y, np.log(p) - np.log1p(-p))
        return {"estimate": b, "theta": b, "var": se * se}
    loss = (y - pred) ** 2 if metric == "brier" else np.abs(y - pred)
    est = float(loss.mean())
    var = float(np.var(loss, ddof=1)) / n
    return {"estimate": est, "theta": est, "var": max(var, 1e-300)}


# --------------------------------------------------------------------------- #
# Meta-analysis primitives
# --------------------------------------------------------------------------- #


def _q_stat(theta: np.ndarray, var: np.ndarray, tau2: float) -> float:
    w = 1.0 / (var + tau2)
    mu = float(np.sum(w * theta) / np.sum(w))
    return float(np.sum(w * (theta - mu) ** 2))


def _tau2_dl(theta: np.ndarray, var: np.ndarray) -> float:
    w = 1.0 / var
    q = _q_stat(theta, var, 0.0)
    c = w.sum() - (w**2).sum() / w.sum()
    return max(0.0, (q - (len(theta) - 1)) / c) if c > 0 else 0.0


def _tau2_reml(theta: np.ndarray, var: np.ndarray, tol: float = 1e-10) -> float:
    tau2 = _tau2_dl(theta, var)
    for _ in range(500):
        w = 1.0 / (var + tau2)
        mu = np.sum(w * theta) / np.sum(w)
        new = np.sum(w**2 * ((theta - mu) ** 2 - var)) / np.sum(w**2) + 1.0 / np.sum(w)
        new = max(0.0, float(new))
        if abs(new - tau2) < tol * max(1.0, tau2):
            return new
        tau2 = new
    return tau2


def _tau2_ci(theta: np.ndarray, var: np.ndarray, level: float) -> tuple[float, float]:
    """Q-profile CI for tau^2 (Viechtbauer 2007)."""
    k = len(theta)
    a = (1 - level) / 2
    q_hi, q_lo = chi2.ppf(1 - a, k - 1), chi2.ppf(a, k - 1)
    q0 = _q_stat(theta, var, 0.0)
    big = max(100.0 * float(np.var(theta, ddof=1)) + 100.0 * float(var.max()), 1.0)

    def root(target: float) -> float:
        if q0 <= target:
            return 0.0
        hi = big
        while _q_stat(theta, var, hi) > target:
            hi *= 10
            if hi > 1e12:
                return float("inf")
        return float(brentq(lambda t: _q_stat(theta, var, t) - target, 0.0, hi, xtol=1e-12))

    return root(q_hi), root(q_lo)


def random_effects(
    theta: Any,
    var: Any,
    method: str = "reml",
    hksj: bool = True,
    level: float = 0.95,
) -> dict[str, Any]:
    """Random-effects meta-analysis of estimates ``theta`` with within-study
    variances ``var``.

    ``method`` is ``"reml"``, ``"dl"`` (DerSimonian-Laird) or ``"fixed"``
    (``tau^2 = 0``). ``hksj`` uses the Hartung-Knapp-Sidik-Jonkman variance and
    a ``t_{k-1}`` CI. Returns ``mu``, ``se``, ``ci``, ``pi`` (prediction interval
    for a new study, ``t_{k-2}``, needs ``k >= 3``), ``tau2``, ``tau2_ci``,
    ``i2``, ``i2_ci``, ``h2``, ``q``, ``q_df``, ``q_p`` and ``k``, all on the
    scale of ``theta``.
    """
    theta = np.asarray(theta, dtype=float)
    var = np.asarray(var, dtype=float)
    if theta.shape != var.shape or theta.ndim != 1:
        raise ValueError("theta and var must be 1-d arrays of the same length")
    if not (np.all(np.isfinite(theta)) and np.all(np.isfinite(var)) and np.all(var > 0)):
        raise ValueError("theta must be finite and var finite and > 0")
    k = len(theta)
    if k < 2:
        raise ValueError("need at least 2 studies/sites")
    if method == "reml":
        tau2 = _tau2_reml(theta, var)
    elif method == "dl":
        tau2 = _tau2_dl(theta, var)
    elif method == "fixed":
        tau2 = 0.0
    else:
        raise ValueError("method must be 'reml', 'dl' or 'fixed'")
    w = 1.0 / (var + tau2)
    mu = float(np.sum(w * theta) / np.sum(w))
    se_z = float(math.sqrt(1.0 / np.sum(w)))
    z = norm.ppf(0.5 + level / 2)
    if hksj:
        q_hk = float(np.sum(w * (theta - mu) ** 2) / (k - 1))
        se = se_z * math.sqrt(q_hk)
        crit = student_t.ppf(0.5 + level / 2, k - 1)
        p_mu = float(2 * student_t.sf(abs(mu / se), k - 1)) if se > 0 else 0.0
    else:
        se, crit = se_z, z
        p_mu = float(2 * norm.sf(abs(mu / se)))
    q = _q_stat(theta, var, 0.0)
    q_p = float(chi2.sf(q, k - 1))
    w0 = 1.0 / var
    s2 = (k - 1) * w0.sum() / (w0.sum() ** 2 - (w0**2).sum())  # typical within variance
    i2 = tau2 / (tau2 + s2)
    t_lo, t_hi = _tau2_ci(theta, var, level)
    i2_ci = (t_lo / (t_lo + s2), t_hi / (t_hi + s2) if np.isfinite(t_hi) else 1.0)
    if k >= 3:
        half = student_t.ppf(0.5 + level / 2, k - 2) * math.sqrt(tau2 + se_z**2)
        pi = (mu - half, mu + half)
    else:
        pi = (float("nan"), float("nan"))
    return {
        "mu": mu,
        "se": se,
        "se_z": se_z,
        "ci": (mu - crit * se, mu + crit * se),
        "p": p_mu,
        "pi": pi,
        "tau2": float(tau2),
        "tau2_ci": (t_lo, t_hi),
        "tau": float(math.sqrt(tau2)),
        "i2": float(i2),
        "i2_ci": (float(i2_ci[0]), float(i2_ci[1])),
        "h2": float(q / (k - 1)),
        "q": q,
        "q_df": k - 1,
        "q_p": q_p,
        "k": k,
        "method": method,
        "hksj": hksj,
        "weights": w / w.sum(),
    }


def meta_regression(theta: Any, var: Any, x: Any) -> dict[str, Any]:
    """Mixed-effects meta-regression ``theta ~ 1 + x`` with method-of-moments
    residual ``tau^2`` (DerSimonian-Laird extension) and a Knapp-Hartung
    ``t_{k-2}`` test on the slope.

    Returns ``slope``, ``se``, ``p``, ``intercept``, ``tau2_resid``,
    ``r2`` (share of ``tau^2`` explained, clipped to [0, 1]) and ``k``.
    """
    theta = np.asarray(theta, dtype=float)
    var = np.asarray(var, dtype=float)
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(theta) & np.isfinite(var) & np.isfinite(x)
    theta, var, x = theta[ok], var[ok], x[ok]
    k = len(theta)
    if k < 3 or np.ptp(x) == 0:
        raise ValueError("meta-regression needs >= 3 sites and a varying covariate")
    X = np.column_stack([np.ones(k), x])

    def wls(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        XtW = X.T * w
        cov = np.linalg.inv(XtW @ X)
        b = cov @ (XtW @ theta)
        resid = theta - X @ b
        return b, cov, float(np.sum(w * resid**2))

    w0 = 1.0 / var
    _, cov0, q_e = wls(w0)
    P_trace = w0.sum() - np.trace(cov0 @ ((X.T * w0**2) @ X))
    tau2 = max(0.0, (q_e - (k - 2)) / P_trace) if P_trace > 0 else 0.0
    b, cov, q_res = wls(1.0 / (var + tau2))
    scale = max(q_res / (k - 2), 1e-12)  # Knapp-Hartung
    se = float(math.sqrt(cov[1, 1] * scale))
    tstat = b[1] / se if se > 0 else 0.0
    tau2_total = _tau2_dl(theta, var)
    r2 = 0.0 if tau2_total <= 0 else min(1.0, max(0.0, 1.0 - tau2 / tau2_total))
    return {
        "intercept": float(b[0]),
        "slope": float(b[1]),
        "se": se,
        "t": float(tstat),
        "p": float(2 * student_t.sf(abs(tstat), k - 2)),
        "tau2_resid": float(tau2),
        "r2": float(r2),
        "k": k,
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


@dataclass
class SiteFinding:
    """One issue found by :class:`SiteEval`."""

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


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


@dataclass
class SiteReport:
    """Result of :meth:`SiteEval.fit`.

    Attributes
    ----------
    metric : str
    scale : str
        Pooling scale (``logit``, ``log`` or ``identity``).
    sites : DataFrame
        One row per analysed site: ``rows``, ``events`` (binary metrics),
        ``estimate`` with ``ci_lo``/``ci_hi``, ``theta``/``se`` on the pooling
        scale, random-effects ``weight``, leave-one-out pooled estimate
        ``loo_pooled``, studentized deleted residual ``resid_z`` with ``p``/``q``
        and ``outlier``; ``outside_acceptable`` when a range is given.
    pooled : dict
        Pooled ``estimate``, ``ci``, prediction interval ``pi`` (natural
        scale), ``tau2`` (+ CI), ``i2`` (+ CI), ``q``/``q_df``/``q_p``, ``k``,
        ``method``, ``hksj`` and ``prob_outside`` (chance that a new site falls
        outside ``acceptable``) -- plus ``pooled_rows``, the metric on all rows
        pooled together, for contrast.
    small_sites : dict
        Egger-type regression of ``theta`` on its SE (``slope``, ``p``).
    covariates : DataFrame
        One row per site covariate: meta-regression slope, SE, p, BH q, ``r2``.
    excluded : DataFrame
        Sites dropped (too few rows, one class, metric undefined) with reason.
    findings : list of SiteFinding
    """

    metric: str
    scale: str
    sites: pd.DataFrame
    pooled: dict[str, Any]
    small_sites: dict[str, Any]
    covariates: pd.DataFrame
    excluded: pd.DataFrame
    findings: list[SiteFinding]
    acceptable: tuple[float | None, float | None] | None = None

    @property
    def ok(self) -> bool:
        """``True`` when no finding is a warning or error."""
        return not any(f.severity in ("error", "warning") for f in self.findings)

    def summary(self) -> str:
        p = self.pooled
        lines = [
            f"SiteEval[{self.metric}]: {p['k']} sites"
            + (f" ({len(self.excluded)} excluded)" if len(self.excluded) else ""),
            f"  pooled {p['estimate']:.4g} (CI {p['ci'][0]:.4g}..{p['ci'][1]:.4g}); "
            f"all rows together {p['pooled_rows']:.4g}",
            f"  new-site 95% PI {p['pi'][0]:.4g}..{p['pi'][1]:.4g}; "
            f"I2 {100 * p['i2']:.0f}% (CI {100 * p['i2_ci'][0]:.0f}..{100 * p['i2_ci'][1]:.0f}), "
            f"tau2 {p['tau2']:.3g}, Q p={p['q_p']:.3g}",
        ]
        if p.get("prob_outside") is not None:
            lines.append(f"  P(new site outside acceptable range) = {p['prob_outside']:.2f}")
        for f in sorted(self.findings, key=lambda f: _SEVERITY_ORDER[f.severity]):
            lines.append(f"  [{f.severity}] {f.kind}: {f.message}")
        if not self.findings:
            lines.append("  no findings")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        pooled = {k: v for k, v in self.pooled.items() if k != "weights"}
        return _jsonable(
            {
                "metric": self.metric,
                "scale": self.scale,
                "acceptable": self.acceptable,
                "pooled": pooled,
                "small_sites": self.small_sites,
                "sites": self.sites.to_dict(orient="records"),
                "covariates": self.covariates.to_dict(orient="records"),
                "excluded": self.excluded.to_dict(orient="records"),
                "findings": [f.to_dict() for f in self.findings],
                "ok": self.ok,
            }
        )

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def to_markdown(self) -> str:
        p = self.pooled
        out = [
            f"## Site heterogeneity: {self.metric}",
            "",
            "| | value |",
            "|---|---|",
            f"| sites | {p['k']} |",
            f"| pooled (random effects) | {p['estimate']:.4g} "
            f"[{p['ci'][0]:.4g}, {p['ci'][1]:.4g}] |",
            f"| all rows pooled | {p['pooled_rows']:.4g} |",
            f"| 95% prediction interval (new site) | [{p['pi'][0]:.4g}, {p['pi'][1]:.4g}] |",
            f"| I² | {100 * p['i2']:.0f}% [{100 * p['i2_ci'][0]:.0f}, "
            f"{100 * p['i2_ci'][1]:.0f}] |",
            f"| Q (df {p['q_df']}) | {p['q']:.3g}, p = {p['q_p']:.3g} |",
        ]
        if p.get("prob_outside") is not None:
            out.append(f"| P(new site outside acceptable) | {p['prob_outside']:.2f} |")
        out += ["", "| site | rows | estimate | 95% CI | weight | resid z | q | outlier |"]
        out.append("|---|---|---|---|---|---|---|---|")
        for _, r in self.sites.iterrows():
            out.append(
                f"| {r['site']} | {int(r['rows'])} | {r['estimate']:.4g} | "
                f"[{r['ci_lo']:.4g}, {r['ci_hi']:.4g}] | {100 * r['weight']:.1f}% | "
                f"{r['resid_z']:.2f} | {r['q']:.3g} | {'yes' if r['outlier'] else ''} |"
            )
        if self.findings:
            out += ["", "**Findings**", ""]
            for f in sorted(self.findings, key=lambda f: _SEVERITY_ORDER[f.severity]):
                out.append(f"- **{f.severity}** `{f.kind}`: {f.message}")
        return "\n".join(out)

    def plot(self, kind: str = "forest", ax: Any = None) -> Any:
        """``kind="forest"``: per-site estimates, pooled diamond and prediction
        interval; ``"funnel"``: estimate vs standard error."""
        import matplotlib.pyplot as plt

        s = self.sites
        p = self.pooled
        if ax is None:
            _, ax = plt.subplots(figsize=(6, max(3, 0.3 * len(s) + 1.5)))
        if kind == "forest":
            yy = np.arange(len(s))[::-1] + 2
            ax.errorbar(
                s["estimate"],
                yy,
                xerr=[s["estimate"] - s["ci_lo"], s["ci_hi"] - s["estimate"]],
                fmt="none",
                ecolor="#4C72B0",
            )
            ax.scatter(s["estimate"], yy, s=30 + 400 * s["weight"], color="#4C72B0", zorder=3)
            lo, hi = p["ci"]
            ax.fill([lo, p["estimate"], hi, p["estimate"]], [0.5, 0.8, 0.5, 0.2], color="#C44E52")
            if np.all(np.isfinite(p["pi"])):
                ax.plot(p["pi"], [0.5, 0.5], color="#C44E52", lw=1, ls="--")
            ax.axvline(p["estimate"], color="#C44E52", lw=0.8, ls=":")
            ax.set_yticks(list(yy) + [0.5], list(s["site"].astype(str)) + ["pooled"])
            ax.set_xlabel(self.metric)
        elif kind == "funnel":
            ax.scatter(s["theta"], s["se"], color="#4C72B0")
            mu = float(_fwd(p["estimate"], self.scale))
            se_max = float(s["se"].max()) * 1.1
            ax.plot([mu - 1.96 * se_max, mu, mu + 1.96 * se_max], [se_max, 0, se_max], "k--", lw=1)
            ax.invert_yaxis()
            ax.set_xlabel(f"{self.metric} ({self.scale} scale)")
            ax.set_ylabel("standard error")
        else:
            raise ValueError("kind must be 'forest' or 'funnel'")
        return ax


# --------------------------------------------------------------------------- #
# Evaluator
# --------------------------------------------------------------------------- #


class SiteEval:
    """Multi-site (external validation) heterogeneity audit.

    Parameters
    ----------
    metric : str
        ``"auc"`` (binary ``y``, scores), ``"accuracy"`` (labels vs predicted
        labels), ``"oe"`` (binary ``y``, probabilities; observed/expected
        events), ``"cal_slope"`` (binary ``y``, probabilities), ``"brier"``
        (binary ``y``, probabilities) or ``"mae"`` (numeric ``y``).
    method : str
        ``"reml"`` (default) or ``"dl"`` for ``tau^2``.
    hksj : bool
        Hartung-Knapp-Sidik-Jonkman CI for the pooled estimate (default True).
    acceptable : (lo, hi), optional
        Acceptable range for a site's metric (either end may be ``None``), e.g.
        ``(0.7, None)`` for AUC or ``(0.8, 1.25)`` for O/E. Enables
        ``prob_outside`` and the ``new_site_risk`` finding.
    min_rows : int
        Sites with fewer rows are excluded (default 20). Binary metrics also
        need ``min_events`` of each class (default 5).
    alpha : float
        Significance level for tests and flags (default 0.05).
    risk_threshold : float
        ``new_site_risk`` fires when ``prob_outside`` exceeds this (default 0.2).
    """

    def __init__(
        self,
        metric: str = "auc",
        method: str = "reml",
        hksj: bool = True,
        acceptable: tuple[float | None, float | None] | None = None,
        min_rows: int = 20,
        min_events: int = 5,
        alpha: float = 0.05,
        risk_threshold: float = 0.2,
    ) -> None:
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}")
        if method not in ("reml", "dl"):
            raise ValueError("method must be 'reml' or 'dl'")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if acceptable is not None:
            if len(acceptable) != 2 or all(v is None for v in acceptable):
                raise ValueError("acceptable must be (lo, hi) with at least one bound")
            lo, hi = acceptable
            if lo is not None and hi is not None and lo >= hi:
                raise ValueError("acceptable lo must be < hi")
        self.metric = metric
        self.method = method
        self.hksj = hksj
        self.acceptable = tuple(acceptable) if acceptable is not None else None
        self.min_rows = int(min_rows)
        self.min_events = int(min_events)
        self.alpha = float(alpha)
        self.risk_threshold = float(risk_threshold)

    # ------------------------------------------------------------------ #
    def _prob_outside(self, mu: float, se_z: float, tau2: float, k: int) -> float | None:
        if self.acceptable is None or k < 3:
            return None
        scale = _SCALE[self.metric]
        sd = math.sqrt(tau2 + se_z**2)
        lo, hi = self.acceptable
        prob = 0.0
        for bound, lower in ((lo, True), (hi, False)):
            if bound is None:
                continue
            if scale == "logit" and not 0 < bound < 1:
                prob += 0.0 if (bound <= 0) == lower else 1.0
                continue
            if scale == "log" and bound <= 0:
                prob += 0.0 if lower else 1.0
                continue
            b = float(_fwd(bound, scale))
            tz = (b - mu) / sd
            prob += float(student_t.cdf(tz, k - 2) if lower else student_t.sf(tz, k - 2))
        return min(1.0, prob)

    def fit(
        self,
        y: Any,
        pred: Any,
        sites: Any,
        site_covariates: pd.DataFrame | None = None,
    ) -> SiteReport:
        """Audit performance heterogeneity across ``sites``.

        Parameters
        ----------
        y, pred : array-like
            Outcomes and predictions (scores, probabilities, labels or values,
            depending on ``metric``).
        sites : array-like
            Site id per row.
        site_covariates : DataFrame, optional
            Indexed by site id; numeric columns are meta-regressed on.
        """
        metric = self.metric
        scale = _SCALE[metric]
        y_arr = np.asarray(y)
        pred_arr = np.asarray(pred)
        site_arr = np.asarray(sites)
        if not (len(y_arr) == len(pred_arr) == len(site_arr)):
            raise ValueError("y, pred and sites must have the same length")
        if len(y_arr) == 0:
            raise ValueError("no rows")
        if metric != "accuracy":
            y_f = y_arr.astype(float)
            p_f = pred_arr.astype(float)
            if not (np.all(np.isfinite(y_f)) and np.all(np.isfinite(p_f))):
                raise ValueError("y and pred must be finite")
            if metric in _BINARY and not np.all(np.isin(y_f, (0.0, 1.0))):
                raise ValueError(f"metric {metric!r} needs binary 0/1 y")
            if metric in ("oe", "cal_slope", "brier") and (p_f.min() < 0 or p_f.max() > 1):
                raise ValueError(f"metric {metric!r} needs probabilities in [0, 1]")
            y_arr, pred_arr = y_f, p_f
        if pd.isna(site_arr).any():
            raise ValueError("sites must not contain missing values")

        rows, excluded = [], []
        for s in pd.unique(site_arr):
            m = site_arr == s
            ys, ps = y_arr[m], pred_arr[m]
            n = int(m.sum())
            if n < self.min_rows:
                excluded.append(
                    {"site": s, "rows": n, "reason": f"fewer than {self.min_rows} rows"}
                )
                continue
            events = int(ys.sum()) if metric in _BINARY else None
            if metric in _BINARY and min(events, n - events) < self.min_events:
                excluded.append(
                    {"site": s, "rows": n, "reason": f"fewer than {self.min_events} of a class"}
                )
                continue
            try:
                r = site_metric(ys, ps, metric)
            except ValueError as exc:
                excluded.append({"site": s, "rows": n, "reason": str(exc)})
                continue
            rows.append({"site": s, "rows": n, "events": events, **r})
        excluded_df = pd.DataFrame(excluded, columns=["site", "rows", "reason"])
        if len(rows) < 2:
            raise ValueError(
                f"need at least 2 analysable sites, got {len(rows)} " f"({len(excluded)} excluded)"
            )
        sdf = pd.DataFrame(rows)
        theta = sdf["theta"].to_numpy(float)
        var = sdf["var"].to_numpy(float)
        k = len(sdf)
        re = random_effects(theta, var, method=self.method, hksj=self.hksj)
        z = norm.ppf(1 - self.alpha / 2)
        se = np.sqrt(var)
        sdf["se"] = se
        sdf["ci_lo"] = _inv(theta - z * se, scale)
        sdf["ci_hi"] = _inv(theta + z * se, scale)
        sdf["weight"] = re["weights"]

        # leave-one-site-out
        loo_mu, resid_z = np.full(k, np.nan), np.full(k, np.nan)
        if k >= 3:
            for i in range(k):
                keep = np.arange(k) != i
                r_i = random_effects(theta[keep], var[keep], method=self.method, hksj=False)
                loo_mu[i] = r_i["mu"]
                resid_z[i] = (theta[i] - r_i["mu"]) / math.sqrt(
                    var[i] + r_i["tau2"] + r_i["se_z"] ** 2
                )
        p_res = 2 * norm.sf(np.abs(resid_z))
        q_res = _bh(p_res)
        sdf["loo_pooled"] = _inv(loo_mu, scale)
        sdf["resid_z"] = resid_z
        sdf["p"] = p_res
        sdf["q"] = q_res
        sdf["outlier"] = np.nan_to_num(q_res, nan=1.0) < self.alpha
        if self.acceptable is not None:
            lo, hi = self.acceptable
            est = sdf["estimate"].to_numpy(float)
            out = np.zeros(k, dtype=bool)
            if lo is not None:
                out |= est < lo
            if hi is not None:
                out |= est > hi
            sdf["outside_acceptable"] = out
        cols = ["site", "rows", "events", "estimate", "ci_lo", "ci_hi", "theta", "se", "weight"]
        cols += ["loo_pooled", "resid_z", "p", "q", "outlier"]
        if self.acceptable is not None:
            cols.append("outside_acceptable")
        sdf = sdf[cols]
        if metric not in _BINARY:
            sdf = sdf.drop(columns="events")

        try:
            pooled_rows = site_metric(y_arr, pred_arr, metric)["estimate"]
        except ValueError:
            pooled_rows = float("nan")
        prob_out = self._prob_outside(re["mu"], re["se_z"], re["tau2"], k)
        pooled = {
            "estimate": _inv(re["mu"], scale),
            "ci": tuple(float(v) for v in _inv(np.array(re["ci"]), scale)),
            "pi": tuple(float(v) for v in _inv(np.array(re["pi"]), scale)),
            "theta": re["mu"],
            "se": re["se"],
            "tau2": re["tau2"],
            "tau2_ci": re["tau2_ci"],
            "tau": re["tau"],
            "i2": re["i2"],
            "i2_ci": re["i2_ci"],
            "q": re["q"],
            "q_df": re["q_df"],
            "q_p": re["q_p"],
            "k": k,
            "method": self.method,
            "hksj": self.hksj,
            "prob_outside": prob_out,
            "pooled_rows": float(pooled_rows),
            "weights": re["weights"],
        }

        small: dict[str, Any] = {}
        if k >= 3 and np.ptp(se) > 0:
            mr = meta_regression(theta, var, se)
            small = {"slope": mr["slope"], "se": mr["se"], "p": mr["p"], "k": k}

        cov_rows = []
        if site_covariates is not None:
            cov = site_covariates.reindex(sdf["site"].to_numpy())
            for col in cov.columns:
                xv = pd.to_numeric(cov[col], errors="coerce").to_numpy(float)
                try:
                    mr = meta_regression(theta, var, xv)
                except ValueError:
                    continue
                cov_rows.append(
                    {
                        "covariate": col,
                        "slope": mr["slope"],
                        "se": mr["se"],
                        "p": mr["p"],
                        "r2": mr["r2"],
                        "k": mr["k"],
                    }
                )
        cov_df = pd.DataFrame(cov_rows, columns=["covariate", "slope", "se", "p", "r2", "k"])
        cov_df["q"] = _bh(cov_df["p"].to_numpy(float)) if len(cov_df) else []

        findings = self._findings(sdf, pooled, small, cov_df, excluded_df)
        return SiteReport(
            metric=metric,
            scale=scale,
            sites=sdf.reset_index(drop=True),
            pooled=pooled,
            small_sites=small,
            covariates=cov_df,
            excluded=excluded_df,
            findings=findings,
            acceptable=self.acceptable,
        )

    # ------------------------------------------------------------------ #
    def _findings(
        self,
        sdf: pd.DataFrame,
        pooled: dict[str, Any],
        small: dict[str, Any],
        cov_df: pd.DataFrame,
        excluded: pd.DataFrame,
    ) -> list[SiteFinding]:
        a = self.alpha
        k = pooled["k"]
        out: list[SiteFinding] = []
        pi = pooled["pi"]
        if pooled["q_p"] < a:
            sev = "warning" if pooled["i2"] >= 0.5 else "info"
            out.append(
                SiteFinding(
                    "heterogeneous",
                    sev,
                    f"{self.metric} varies across sites beyond sampling noise "
                    f"(Q p={pooled['q_p']:.2g}, I2 {100 * pooled['i2']:.0f}%); a new site's "
                    f"{self.metric} is expected in {pi[0]:.3g}..{pi[1]:.3g}",
                    {"q_p": pooled["q_p"], "i2": pooled["i2"], "pi": pi},
                )
            )
        po = pooled["prob_outside"]
        if po is not None and po > self.risk_threshold:
            out.append(
                SiteFinding(
                    "new_site_risk",
                    "warning",
                    f"estimated {100 * po:.0f}% chance a new site's {self.metric} falls outside "
                    f"the acceptable range {self.acceptable}",
                    {"prob_outside": po, "acceptable": self.acceptable},
                )
            )
        for _, r in sdf[sdf["outlier"]].iterrows():
            direction = "above" if r["resid_z"] > 0 else "below"
            out.append(
                SiteFinding(
                    "outlier_site",
                    "warning",
                    f"site {r['site']!r}: {self.metric} {r['estimate']:.3g} is {direction} the "
                    f"other sites (pooled without it {r['loo_pooled']:.3g}, z {r['resid_z']:.2f}, "
                    f"q={r['q']:.2g})",
                    {"site": r["site"], "z": r["resid_z"], "q": r["q"]},
                )
            )
        if small and small["p"] < a:
            out.append(
                SiteFinding(
                    "small_site_effect",
                    "info",
                    f"site {self.metric} depends on site precision (Egger-type slope "
                    f"{small['slope']:.3g}, p={small['p']:.2g}); small sites differ from large ones"
                    + (" (few sites: interpret with care)" if k < 10 else ""),
                    dict(small),
                )
            )
        for _, r in cov_df.iterrows():
            if r["q"] < a:
                out.append(
                    SiteFinding(
                        "site_covariate",
                        "info",
                        f"site covariate {r['covariate']!r} is associated with {self.metric} "
                        f"(slope {r['slope']:.3g} per unit on the {_SCALE[self.metric]} scale, "
                        f"q={r['q']:.2g}, explains {100 * r['r2']:.0f}% of tau2)",
                        {"covariate": r["covariate"], "slope": r["slope"], "q": r["q"]},
                    )
                )
        if k < 5:
            out.append(
                SiteFinding(
                    "few_sites",
                    "info",
                    f"only {k} sites: tau2, I2 and the prediction interval are imprecise",
                    {"k": k},
                )
            )
        if len(excluded):
            out.append(
                SiteFinding(
                    "excluded_sites",
                    "info",
                    f"{len(excluded)} site(s) excluded ({int(excluded['rows'].sum())} rows): "
                    + "; ".join(f"{s}: {r}" for s, r in zip(excluded["site"], excluded["reason"]))[
                        :300
                    ],
                    {"sites": excluded["site"].tolist()},
                )
            )
        return out
