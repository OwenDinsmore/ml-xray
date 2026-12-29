"""``ml_xray.counts`` -- diagnostics for count predictions (Poisson / negative binomial).

Count models (claims, visits, defects, page views, goals, calls) are usually
judged by RMSE, which says nothing about whether the *distribution* they imply
is right. :class:`CountEval` takes observed counts and predicted means (it never
fits or trains a model) and answers:

* **Is it better than a constant?** -- mean deviance and log score against the
  intercept-only prediction (the mean count), the deviance-explained ``d2`` and
  log-score skill with row-bootstrap CIs, plus MAE / RMSE / bias.
* **Is the variance right?** -- the Pearson dispersion statistic against its
  Monte Carlo null under the stated family (``poisson`` or ``negbin`` with NB2
  ``alpha``): over- and under-dispersion, and the moment estimate of the NB2
  ``alpha`` that would fix it.
* **Too many zeros?** -- observed vs expected zeros with a simulated p-value.
  For a Poisson model that is also over-dispersed, zeros are re-tested under the
  moment-matched negative binomial, separating genuine zero inflation from
  plain over-dispersion.
* **Does the whole distribution fit?** -- a rootogram table (observed vs
  expected frequency of 0, 1, 2, ... K+) with a simulated chi-square test, and
  randomized PIT values (Dunn-Smyth) tested for uniformity.
* **Is it calibrated?** -- observed / expected overall (quasi-likelihood z
  test), per bin of predicted mean (BH-corrected) and the calibration slope from
  a Poisson regression of the outcome on ``log(mu)`` (slope < 1: predictions
  too spread out).
* **For whom?** -- observed / expected and deviance per declared group with
  quasi-likelihood z tests (BH) -> ``group_gap``.
* **Is the candidate better?** -- with ``candidate=`` means for the same rows, a
  paired bootstrap CI and sign-flip test on the per-row log-score difference.

Example
-------
>>> from ml_xray.counts import CountEval
>>> report = CountEval().fit(y, mu, family="poisson", groups=region)
>>> print(report.summary())
>>> report.rootogram          # observed vs expected frequency per count
>>> report.bins.query("flag") # miscalibrated ranges of the predicted mean
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import gammaln, xlogy
from scipy.stats import kstest, nbinom, norm, poisson

__all__ = [
    "CountEval",
    "CountReport",
    "CountFinding",
    "count_deviance",
    "count_log_score",
    "randomized_pit",
]

_SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}
_FAMILIES = ("poisson", "negbin")


# --------------------------------------------------------------------------- #
# Distribution primitives
# --------------------------------------------------------------------------- #


def _alpha_array(alpha: Any, n: int) -> np.ndarray:
    a = np.broadcast_to(np.asarray(0.0 if alpha is None else alpha, dtype=float), (n,)).copy()
    if not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError("alpha must be finite and >= 0")
    return a


def count_log_score(y: Any, mu: Any, family: str = "poisson", alpha: Any = None) -> np.ndarray:
    """Per-row log probability ``log P(Y = y)`` under Poisson or NB2(``alpha``)
    (variance ``mu + alpha * mu**2``; ``alpha = 0`` is Poisson)."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    a = _alpha_array(alpha if family == "negbin" else 0.0, y.size)
    out = xlogy(y, mu) - mu - gammaln(y + 1)
    nb = a > 0
    if np.any(nb):
        r = 1.0 / a[nb]
        yy, mm = y[nb], mu[nb]
        out[nb] = (
            gammaln(yy + r)
            - gammaln(r)
            - gammaln(yy + 1)
            + r * np.log(r / (r + mm))
            + xlogy(yy, mm / (r + mm))
        )
    return out


def count_deviance(y: Any, mu: Any, family: str = "poisson", alpha: Any = None) -> np.ndarray:
    """Per-row unit deviance (twice the log-likelihood gap to the saturated fit)."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    a = _alpha_array(alpha if family == "negbin" else 0.0, y.size)
    d = 2.0 * (xlogy(y, y / np.where(mu > 0, mu, 1.0)) * (y > 0) - (y - mu))
    nb = a > 0
    if np.any(nb):
        r = 1.0 / a[nb]
        yy, mm = y[nb], mu[nb]
        sat = xlogy(yy, np.where(yy > 0, yy / mm, 1.0))
        d[nb] = 2.0 * (sat - (yy + r) * np.log((yy + r) / (mm + r)))
    return np.maximum(d, 0.0)


def _cdf(k: np.ndarray, mu: np.ndarray, a: np.ndarray) -> np.ndarray:
    out = poisson.cdf(k, mu)
    nb = a > 0
    if np.any(nb):
        r = 1.0 / a[nb]
        out[nb] = nbinom.cdf(k[nb], r, r / (r + mu[nb]))
    return out


def _pmf(k: int, mu: np.ndarray, a: np.ndarray) -> np.ndarray:
    out = poisson.pmf(k, mu)
    nb = a > 0
    if np.any(nb):
        r = 1.0 / a[nb]
        out[nb] = nbinom.pmf(k, r, r / (r + mu[nb]))
    return out


def _sample(rng: np.random.Generator, mu: np.ndarray, a: np.ndarray, reps: int) -> np.ndarray:
    lam = np.broadcast_to(mu, (reps, mu.size))
    nb = a > 0
    if np.any(nb):
        # NB2 as a gamma-Poisson mixture: lambda ~ Gamma(1/a, a*mu).
        lam = lam.copy()
        lam[:, nb] = rng.gamma(1.0 / a[nb], a[nb] * mu[nb], size=(reps, int(nb.sum())))
    return rng.poisson(lam)


def randomized_pit(
    y: Any,
    mu: Any,
    family: str = "poisson",
    alpha: Any = None,
    random_state: int | None = 0,
) -> np.ndarray:
    """Randomized probability integral transform (Dunn & Smyth 1996):
    ``F(y-1) + V * P(Y=y)`` with ``V ~ U(0, 1)``; uniform if the model is right."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    a = _alpha_array(alpha if family == "negbin" else 0.0, y.size)
    lo = np.where(y > 0, _cdf(y - 1, mu, a), 0.0)
    hi = _cdf(y, mu, a)
    v = np.random.default_rng(random_state).random(y.size)
    return np.clip(lo + v * (hi - lo), 0.0, 1.0)


def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    m = pv.size
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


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
    if x is None or isinstance(x, (int, str)):
        return x
    return str(x)


def _poisson_slope(y: np.ndarray, mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Poisson GLM of ``y`` on ``[1, log mu]`` (IRLS); returns beta and the
    sandwich (heteroscedasticity-robust) covariance, valid for any variance."""
    x = np.column_stack([np.ones_like(mu), np.log(mu)])
    beta = np.array([0.0, 1.0])
    for _ in range(50):
        eta = np.clip(x @ beta, -30, 30)
        m = np.exp(eta)
        z = eta + (y - m) / m
        xtw = x.T * m
        new = np.linalg.solve(xtw @ x, xtw @ z)
        if np.max(np.abs(new - beta)) < 1e-10:
            beta = new
            break
        beta = new
    m = np.exp(np.clip(x @ beta, -30, 30))
    bread = np.linalg.inv((x.T * m) @ x)
    meat = (x.T * (y - m) ** 2) @ x
    cov = bread @ meat @ bread * y.size / max(y.size - 2, 1)
    return beta, cov


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


@dataclass
class CountFinding:
    severity: str
    code: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "details": _jsonable(self.details),
        }


@dataclass
class CountReport:
    """Result of :meth:`CountEval.fit`.

    Attributes
    ----------
    metrics : DataFrame
        ``mean_deviance``, ``null_mean_deviance``, ``d2``, ``log_score``,
        ``log_score_skill``, ``mae``, ``rmse``, ``bias`` (mean y - mu),
        ``oe_ratio`` and ``pearson_dispersion`` with row-bootstrap CIs.
    dispersion : dict
        Pearson statistic, its simulated null mean and over/under p-values, and
        the moment estimate ``alpha_hat`` of the NB2 over-dispersion.
    zeros : dict
        Observed vs expected zeros with simulated p-values (and, for an
        over-dispersed Poisson model, the same test under NB2(``alpha_hat``)).
    rootogram : DataFrame
        Per count ``0..K-1`` and ``K+``: observed and expected frequency,
        ``sqrt`` gap and Pearson contribution.
    rootogram_test : dict
        Chi-square statistic over the rootogram bins and its simulated p-value.
    pit : DataFrame
        Decile histogram of the randomized PIT (``observed`` vs 0.1).
    pit_test : dict
        Kolmogorov-Smirnov test of the PIT against U(0, 1) and the tail share.
    calibration : dict
        Calibration-in-the-large (O/E, quasi z, p) and calibration slope with CI.
    bins : DataFrame
        Per quantile bin of the predicted mean: rows, mean predicted / observed,
        O/E, quasi z, p, BH q, ``flag``.
    groups : DataFrame
        Per group (if ``groups`` given): rows, O/E, mean deviance, quasi z, p,
        q, ``gap_flag``.
    comparison : dict
        Candidate vs primary (empty when no candidate).
    findings : list of CountFinding
    """

    n: int
    family: str
    metrics: pd.DataFrame
    dispersion: dict[str, Any]
    zeros: dict[str, Any]
    rootogram: pd.DataFrame
    rootogram_test: dict[str, Any]
    pit: pd.DataFrame
    pit_test: dict[str, Any]
    calibration: dict[str, Any]
    bins: pd.DataFrame
    groups: pd.DataFrame
    comparison: dict[str, Any]
    findings: list[CountFinding]
    rows: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)

    @property
    def ok(self) -> bool:
        return not any(f.severity == "error" for f in self.findings)

    def __bool__(self) -> bool:
        return self.ok

    def metric(self, name: str) -> float:
        return float(self.metrics.set_index("metric").loc[name, "estimate"])

    def codes(self) -> list[str]:
        return [f.code for f in self.findings]

    def worst(self, k: int = 10) -> pd.DataFrame:
        """Rows with the largest unit deviance."""
        return self.rows.sort_values("deviance", ascending=False).head(k)

    def summary(self) -> str:
        d = self.dispersion
        lines = [f"CountEval ({self.family}): {self.n} rows"]
        for _, r in self.metrics.iterrows():
            lines.append(
                f"  {r['metric']:<18} {r['estimate']:.4f}  [{r['ci_low']:.4f}, {r['ci_high']:.4f}]"
            )
        lines.append(
            f"  dispersion {d['pearson_dispersion']:.3f} (p_over={d['p_over']:.3g}, "
            f"p_under={d['p_under']:.3g}, alpha_hat={d['alpha_hat']:.3g})"
        )
        z = self.zeros
        lines.append(
            f"  zeros observed {z['observed']} vs expected {z['expected']:.1f} "
            f"(ratio {z['ratio']:.3f}, p={z['p_value']:.3g})"
        )
        c = self.calibration
        lines.append(
            f"  calibration slope {c['slope']:.3f} [{c['slope_ci_low']:.3f}, "
            f"{c['slope_ci_high']:.3f}], O/E {c['oe_ratio']:.3f} (p={c['oe_p_value']:.3g})"
        )
        lines.append(
            f"  rootogram chi2 {self.rootogram_test['chi2']:.1f} "
            f"(p={self.rootogram_test['p_value']:.3g}); PIT KS p={self.pit_test['ks_p_value']:.3g}"
        )
        if len(self.groups):
            lines.append("  by group:")
            for _, r in self.groups.iterrows():
                flag = "  <- gap" if r["gap_flag"] else ""
                lines.append(
                    f"    {r['group']}: O/E {r['oe_ratio']:.3f} n={int(r['n'])} "
                    f"q={r['q_value']:.3g}{flag}"
                )
        cmp_ = self.comparison
        if cmp_:
            lines.append(
                f"  candidate log-score gain {cmp_['diff']:+.4f} "
                f"[{cmp_['ci_low']:+.4f}, {cmp_['ci_high']:+.4f}] p={cmp_['p_value']:.3g}"
            )
        if self.findings:
            lines.append("Findings:")
            for f in sorted(self.findings, key=lambda f: _SEVERITY_ORDER[f.severity]):
                lines.append(f"  [{f.severity}] {f.code}: {f.message}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            {
                "n": self.n,
                "family": self.family,
                "metrics": self.metrics.to_dict(orient="records"),
                "dispersion": self.dispersion,
                "zeros": self.zeros,
                "rootogram": self.rootogram.to_dict(orient="records"),
                "rootogram_test": self.rootogram_test,
                "pit": self.pit.to_dict(orient="records"),
                "pit_test": self.pit_test,
                "calibration": self.calibration,
                "bins": self.bins.to_dict(orient="records"),
                "groups": self.groups.to_dict(orient="records"),
                "comparison": self.comparison,
                "findings": [f.to_dict() for f in self.findings],
                "ok": self.ok,
            }
        )

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def to_markdown(self) -> str:
        out = [
            f"## Count predictions ({self.family})",
            "",
            "| metric | estimate | CI |",
            "| --- | --- | --- |",
        ]
        for _, r in self.metrics.iterrows():
            out.append(
                f"| {r['metric']} | {r['estimate']:.4f} | {r['ci_low']:.4f} – {r['ci_high']:.4f} |"
            )
        out += ["", "| count | observed | expected |", "| --- | --- | --- |"]
        for _, r in self.rootogram.iterrows():
            out.append(f"| {r['count']} | {int(r['observed'])} | {r['expected']:.1f} |")
        if len(self.groups):
            out += ["", "| group | rows | O/E | q | gap |", "| --- | --- | --- | --- | --- |"]
            for _, r in self.groups.iterrows():
                out.append(
                    f"| {r['group']} | {int(r['n'])} | {r['oe_ratio']:.3f} | "
                    f"{r['q_value']:.3g} | {'yes' if r['gap_flag'] else ''} |"
                )
        if self.findings:
            out += ["", "**Findings**", ""]
            for f in sorted(self.findings, key=lambda f: _SEVERITY_ORDER[f.severity]):
                out.append(f"- **{f.severity}** `{f.code}`: {f.message}")
        return "\n".join(out)

    def plot(self, kind: str = "rootogram", ax: Any = None) -> Any:
        """``kind="rootogram"``: hanging rootogram; ``"pit"``: PIT histogram;
        ``"bins"``: observed vs predicted mean per bin."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4))
        if kind == "rootogram":
            r = self.rootogram
            x = np.arange(len(r))
            se = np.sqrt(r["expected"].to_numpy())
            so = np.sqrt(r["observed"].to_numpy())
            ax.bar(x, so, bottom=se - so, color="#4C72B0", alpha=0.7, label="observed (hanging)")
            ax.plot(x, se, "o-", color="#C44E52", label="expected")
            ax.axhline(0, color="k", lw=1)
            ax.set_xticks(x, r["count"].astype(str))
            ax.set_xlabel("count")
            ax.set_ylabel("sqrt(frequency)")
            ax.legend()
        elif kind == "pit":
            p = self.pit
            ax.bar(p["bin"].astype(str), p["observed"], color="#4C72B0")
            ax.axhline(0.1, color="k", ls="--", lw=1)
            ax.set_ylabel("share of rows")
            ax.tick_params(axis="x", rotation=45)
        elif kind == "bins":
            b = self.bins
            ax.plot(b["mean_pred"], b["mean_obs"], "o-")
            lim = [0, float(max(b["mean_pred"].max(), b["mean_obs"].max())) * 1.05]
            ax.plot(lim, lim, "k--", lw=1)
            ax.set_xlabel("mean predicted count")
            ax.set_ylabel("mean observed count")
        else:
            raise ValueError("kind must be 'rootogram', 'pit' or 'bins'")
        return ax


# --------------------------------------------------------------------------- #
# Evaluator
# --------------------------------------------------------------------------- #


class CountEval:
    """Distributional diagnostics for predicted count means.

    Parameters
    ----------
    alpha : float
        Significance level for flags and ``1 - alpha`` CIs.
    n_bootstrap : int
        Row-bootstrap replicates for metric CIs and the candidate comparison.
    n_simulations : int
        Monte Carlo draws from the stated model for the dispersion, zero and
        rootogram tests.
    n_bins : int
        Quantile bins of the predicted mean for the calibration table.
    min_group_size : int
        Groups smaller than this are reported but not tested.
    random_state : int or None
    """

    def __init__(
        self,
        alpha: float = 0.05,
        n_bootstrap: int = 500,
        n_simulations: int = 500,
        n_bins: int = 10,
        min_group_size: int = 20,
        random_state: int | None = 0,
    ) -> None:
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if n_bootstrap < 1 or n_simulations < 1 or n_bins < 1:
            raise ValueError("n_bootstrap, n_simulations and n_bins must be >= 1")
        self.alpha = alpha
        self.n_bootstrap = n_bootstrap
        self.n_simulations = n_simulations
        self.n_bins = n_bins
        self.min_group_size = min_group_size
        self.random_state = random_state

    # ------------------------------------------------------------------ #

    @staticmethod
    def _validate(y: Any, mu: Any, name: str = "mu") -> tuple[np.ndarray, np.ndarray]:
        y = np.asarray(y, dtype=float).ravel()
        mu = np.asarray(mu, dtype=float).ravel()
        if y.size == 0:
            raise ValueError("y is empty")
        if y.shape != mu.shape:
            raise ValueError(f"y and {name} must have the same length")
        if not np.all(np.isfinite(y)) or np.any(y < 0) or np.any(y != np.round(y)):
            raise ValueError("y must be finite non-negative integer counts")
        if not np.all(np.isfinite(mu)) or np.any(mu <= 0):
            raise ValueError(f"{name} must be finite and > 0 (predicted mean counts)")
        return y, mu

    def fit(
        self,
        y: Any,
        mu: Any,
        family: str = "poisson",
        dispersion: Any = None,
        groups: Any = None,
        candidate: Any = None,
    ) -> CountReport:
        """Evaluate predicted means ``mu`` against observed counts ``y``.

        ``family="negbin"`` needs ``dispersion``: the NB2 ``alpha`` (scalar or per
        row, variance ``mu + alpha * mu**2``) or ``"fit"`` to use the moment
        estimate from the data (optimistic: the same rows are then tested).
        """
        if family not in _FAMILIES:
            raise ValueError(f"family must be one of {_FAMILIES}")
        y, mu = self._validate(y, mu)
        n = y.size
        rng = np.random.default_rng(self.random_state)
        alpha_hat = float(max(0.0, np.sum((y - mu) ** 2 - y) / np.sum(mu**2)))
        if family == "negbin":
            if dispersion is None:
                raise ValueError("family='negbin' needs dispersion= (NB2 alpha or 'fit')")
            a = _alpha_array(alpha_hat if isinstance(dispersion, str) else dispersion, n)
            if isinstance(dispersion, str) and dispersion != "fit":
                raise ValueError("dispersion must be a number, an array or 'fit'")
        else:
            if dispersion is not None:
                raise ValueError("dispersion= only applies to family='negbin'")
            a = np.zeros(n)
        var = mu + a * mu**2

        dev = count_deviance(y, mu, "negbin", a)
        ls = count_log_score(y, mu, "negbin", a)
        mu0 = np.full(n, max(float(y.mean()), 1e-12))
        dev0 = count_deviance(y, mu0, "negbin", a)
        ls0 = count_log_score(y, mu0, "negbin", a)
        pearson = (y - mu) ** 2 / var
        phi = float(pearson.mean())

        metrics = self._metrics(y, mu, dev, dev0, ls, ls0, pearson, rng)
        sims = self._simulate(y, mu, a, rng)
        dispersion_ = self._dispersion(pearson, sims, alpha_hat)
        zeros = self._zeros(y, mu, a, sims, family, dispersion_, rng)
        rootogram, root_test = self._rootogram(y, mu, a, sims)
        pit_u = randomized_pit(y, mu, "negbin", a, random_state=self.random_state)
        pit, pit_test = self._pit(pit_u)
        calibration = self._calibration(y, mu, var, phi)
        bins = self._bins(y, mu, var, phi)
        groups_df = self._groups(y, mu, var, dev, phi, groups)
        comparison = self._compare(y, ls, candidate, a, rng) if candidate is not None else {}
        rows = pd.DataFrame(
            {"y": y, "mu": mu, "deviance": dev, "log_score": ls, "pearson": pearson, "pit": pit_u}
        )
        rep = CountReport(
            n=n,
            family=family,
            metrics=metrics,
            dispersion=dispersion_,
            zeros=zeros,
            rootogram=rootogram,
            rootogram_test=root_test,
            pit=pit,
            pit_test=pit_test,
            calibration=calibration,
            bins=bins,
            groups=groups_df,
            comparison=comparison,
            findings=[],
            rows=rows,
        )
        rep.findings = self._findings(rep)
        return rep

    # ------------------------------------------------------------------ #

    def _ci(self, boot: np.ndarray) -> tuple[float, float]:
        lo, hi = np.nanquantile(boot, [self.alpha / 2, 1 - self.alpha / 2])
        return float(lo), float(hi)

    def _metrics(self, y, mu, dev, dev0, ls, ls0, pearson, rng) -> pd.DataFrame:
        n = y.size
        err = y - mu

        def stats(idx: np.ndarray | slice) -> np.ndarray:
            sd0 = dev0[idx].sum()
            return np.array(
                [
                    dev[idx].mean(),
                    dev0[idx].mean(),
                    1.0 - dev[idx].sum() / sd0 if sd0 > 0 else np.nan,
                    ls[idx].mean(),
                    (ls[idx] - ls0[idx]).mean(),
                    np.abs(err[idx]).mean(),
                    math.sqrt(float(np.mean(err[idx] ** 2))),
                    err[idx].mean(),
                    y[idx].sum() / mu[idx].sum(),
                    pearson[idx].mean(),
                ]
            )

        names = [
            "mean_deviance",
            "null_mean_deviance",
            "d2",
            "log_score",
            "log_score_skill",
            "mae",
            "rmse",
            "bias",
            "oe_ratio",
            "pearson_dispersion",
        ]
        est = stats(slice(None))
        boot = np.array([stats(rng.integers(0, n, n)) for _ in range(self.n_bootstrap)])
        rows = []
        for j, name in enumerate(names):
            lo, hi = self._ci(boot[:, j])
            rows.append({"metric": name, "estimate": float(est[j]), "ci_low": lo, "ci_high": hi})
        return pd.DataFrame(rows)

    def _simulate(self, y, mu, a, rng) -> dict[str, Any]:
        """Draw ``n_simulations`` datasets from the stated model; keep only the
        statistics the tests need (memory is bounded by chunking)."""
        var = mu + a * mu**2
        k_max = self._k_max(mu, a)
        stats_p, stats_z, hist = [], [], []
        chunk = max(1, min(self.n_simulations, 2_000_000 // max(y.size, 1)))
        done = 0
        while done < self.n_simulations:
            r = min(chunk, self.n_simulations - done)
            ys = _sample(rng, mu, a, r)
            stats_p.append((((ys - mu) ** 2) / var).mean(axis=1))
            stats_z.append((ys == 0).sum(axis=1))
            capped = np.minimum(ys, k_max)
            hist.append(
                np.stack([np.bincount(row, minlength=k_max + 1) for row in capped]).astype(float)
            )
            done += r
        return {
            "pearson": np.concatenate(stats_p),
            "zeros": np.concatenate(stats_z),
            "hist": np.vstack(hist),
            "k_max": k_max,
        }

    def _k_max(self, mu: np.ndarray, a: np.ndarray) -> int:
        """Smallest K with expected count of ``Y >= K`` below 5 (pooled tail)."""
        n_exp_tail = mu.size
        k = 0
        while k < 60:
            n_exp_tail -= float(_pmf(k, mu, a).sum())
            k += 1
            if n_exp_tail < 5:
                break
        return max(k, 1)

    def _dispersion(self, pearson, sims, alpha_hat) -> dict[str, Any]:
        stat = float(pearson.mean())
        null = sims["pearson"]
        r = null.size
        return {
            "pearson_dispersion": stat,
            "null_mean": float(null.mean()),
            "null_ci_low": self._ci(null)[0],
            "null_ci_high": self._ci(null)[1],
            "p_over": float((1 + np.sum(null >= stat)) / (r + 1)),
            "p_under": float((1 + np.sum(null <= stat)) / (r + 1)),
            "alpha_hat": alpha_hat,
        }

    def _zeros(self, y, mu, a, sims, family, disp, rng) -> dict[str, Any]:
        obs = int(np.sum(y == 0))
        exp_ = float(_pmf(0, mu, a).sum())
        null = sims["zeros"]
        r = null.size
        p_hi = (1 + np.sum(null >= obs)) / (r + 1)
        p_lo = (1 + np.sum(null <= obs)) / (r + 1)
        out: dict[str, Any] = {
            "observed": obs,
            "expected": exp_,
            "ratio": obs / exp_ if exp_ > 0 else float("nan"),
            "p_value": float(min(1.0, 2 * min(p_hi, p_lo))),
            "p_excess": float(p_hi),
            "p_deficit": float(p_lo),
        }
        if family == "poisson" and disp["p_over"] < self.alpha / 2 and disp["alpha_hat"] > 0:
            # Are the zeros explained by over-dispersion alone?
            a_nb = np.full(y.size, disp["alpha_hat"])
            exp_nb = float(_pmf(0, mu, a_nb).sum())
            null_nb = np.concatenate(
                [
                    (_sample(rng, mu, a_nb, 1) == 0).sum(axis=1)
                    for _ in range(min(self.n_simulations, 300))
                ]
            )
            out["expected_negbin"] = exp_nb
            out["ratio_negbin"] = obs / exp_nb if exp_nb > 0 else float("nan")
            out["p_excess_negbin"] = float((1 + np.sum(null_nb >= obs)) / (null_nb.size + 1))
        return out

    def _rootogram(self, y, mu, a, sims) -> tuple[pd.DataFrame, dict[str, Any]]:
        k_max = sims["k_max"]
        obs = np.bincount(np.minimum(y.astype(int), k_max), minlength=k_max + 1).astype(float)
        exp_ = np.array([_pmf(k, mu, a).sum() for k in range(k_max)])
        exp_ = np.append(exp_, max(y.size - exp_.sum(), 0.0))
        safe = np.maximum(exp_, 1e-12)
        contrib = (obs - exp_) ** 2 / safe
        labels = [str(k) for k in range(k_max)] + [f"{k_max}+"]
        table = pd.DataFrame(
            {
                "count": labels,
                "observed": obs.astype(int),
                "expected": exp_,
                "sqrt_gap": np.sqrt(obs) - np.sqrt(exp_),
                "pearson": contrib,
            }
        )
        stat = float(contrib.sum())
        null = ((sims["hist"] - exp_) ** 2 / safe).sum(axis=1)
        p = float((1 + np.sum(null >= stat)) / (null.size + 1))
        return table, {"chi2": stat, "bins": k_max + 1, "p_value": p}

    def _pit(self, u: np.ndarray) -> tuple[pd.DataFrame, dict[str, Any]]:
        edges = np.linspace(0, 1, 11)
        counts = np.histogram(u, bins=edges)[0]
        table = pd.DataFrame(
            {
                "bin": [f"{edges[i]:.1f}-{edges[i + 1]:.1f}" for i in range(10)],
                "observed": counts / u.size,
            }
        )
        ks = kstest(u, "uniform")
        tails = float(np.mean((u < 0.1) | (u > 0.9)))
        return table, {
            "ks_statistic": float(ks.statistic),
            "ks_p_value": float(ks.pvalue),
            "tail_share": tails,
            "tail_expected": 0.2,
        }

    def _calibration(self, y, mu, var, phi) -> dict[str, Any]:
        q = max(phi, 1.0)
        diff = float(y.sum() - mu.sum())
        z = diff / math.sqrt(q * float(var.sum()))
        out: dict[str, Any] = {
            "oe_ratio": float(y.sum() / mu.sum()),
            "oe_z": z,
            "oe_p_value": float(2 * norm.sf(abs(z))),
        }
        zc = norm.ppf(1 - self.alpha / 2)
        if np.ptp(np.log(mu)) > 1e-9:
            beta, cov = _poisson_slope(y, mu)
            se = math.sqrt(max(cov[1, 1], 0.0))
            out.update(
                {
                    "intercept": float(beta[0]),
                    "slope": float(beta[1]),
                    "slope_se": se,
                    "slope_ci_low": float(beta[1] - zc * se),
                    "slope_ci_high": float(beta[1] + zc * se),
                    "slope_p_value": float(2 * norm.sf(abs(beta[1] - 1) / se)) if se > 0 else 1.0,
                }
            )
        else:
            out.update(
                {
                    "intercept": float("nan"),
                    "slope": float("nan"),
                    "slope_se": float("nan"),
                    "slope_ci_low": float("nan"),
                    "slope_ci_high": float("nan"),
                    "slope_p_value": float("nan"),
                }
            )
        return out

    def _bins(self, y, mu, var, phi) -> pd.DataFrame:
        q = max(phi, 1.0)
        n_bins = min(self.n_bins, y.size)
        ranks = np.argsort(np.argsort(mu, kind="stable"), kind="stable")
        b = (ranks * n_bins) // y.size
        rows = []
        for k in range(n_bins):
            m = b == k
            if not m.any():
                continue
            sy, sm, sv = y[m].sum(), mu[m].sum(), var[m].sum()
            z = (sy - sm) / math.sqrt(q * sv)
            rows.append(
                {
                    "bin": k,
                    "n": int(m.sum()),
                    "mu_low": float(mu[m].min()),
                    "mu_high": float(mu[m].max()),
                    "mean_pred": float(sm / m.sum()),
                    "mean_obs": float(sy / m.sum()),
                    "oe_ratio": float(sy / sm),
                    "z": float(z),
                    "p_value": float(2 * norm.sf(abs(z))),
                }
            )
        df = pd.DataFrame(rows)
        df["q_value"] = _bh(df["p_value"].to_numpy())
        df["flag"] = df["q_value"] < self.alpha
        return df

    def _groups(self, y, mu, var, dev, phi, groups) -> pd.DataFrame:
        cols = ["group", "n", "observed", "expected", "oe_ratio", "mean_deviance", "z"]
        cols += ["p_value", "q_value", "gap_flag"]
        if groups is None:
            return pd.DataFrame(columns=cols)
        g = pd.Series(np.asarray(groups, dtype=object).ravel())
        if len(g) != y.size:
            raise ValueError("groups must have one entry per row")
        q = max(phi, 1.0)
        tot_y, tot_mu = y.sum(), mu.sum()
        rows = []
        for key, idx in g.groupby(g, sort=True, dropna=False).indices.items():
            idx = np.asarray(idx)
            sy, sm, sv = y[idx].sum(), mu[idx].sum(), var[idx].sum()
            tested = idx.size >= self.min_group_size and idx.size < y.size
            if tested:
                # Group O/E relative to the overall O/E (global miscalibration
                # is reported separately), quasi-likelihood variance.
                rate = tot_y / tot_mu
                z = (sy - rate * sm) / math.sqrt(q * sv * rate)
                p = float(2 * norm.sf(abs(z)))
            else:
                z, p = float("nan"), float("nan")
            rows.append(
                {
                    "group": key,
                    "n": int(idx.size),
                    "observed": float(sy),
                    "expected": float(sm),
                    "oe_ratio": float(sy / sm),
                    "mean_deviance": float(dev[idx].mean()),
                    "z": float(z),
                    "p_value": p,
                }
            )
        df = pd.DataFrame(rows)
        df["q_value"] = _bh(df["p_value"].to_numpy())
        df["gap_flag"] = df["q_value"] < self.alpha
        return df[cols]

    def _compare(self, y, ls, candidate, a, rng) -> dict[str, Any]:
        _, mu_c = self._validate(y, candidate, "candidate")
        ls_c = count_log_score(y, mu_c, "negbin", a)
        dev_c = count_deviance(y, mu_c, "negbin", a)
        d = ls_c - ls
        n = d.size
        boot = np.array([d[rng.integers(0, n, n)].mean() for _ in range(self.n_bootstrap)])
        lo, hi = self._ci(boot)
        obs = abs(d.mean())
        signs = rng.choice([-1.0, 1.0], size=(self.n_simulations, n))
        null = np.abs((signs * d).mean(axis=1))
        p = float((1 + np.sum(null >= obs - 1e-15)) / (self.n_simulations + 1))
        return {
            "log_score_primary": float(ls.mean()),
            "log_score_candidate": float(ls_c.mean()),
            "mean_deviance_candidate": float(dev_c.mean()),
            "diff": float(d.mean()),
            "ci_low": lo,
            "ci_high": hi,
            "p_value": p,
            "wins": int(np.sum(d > 1e-12)),
            "losses": int(np.sum(d < -1e-12)),
        }

    # ------------------------------------------------------------------ #

    def _findings(self, rep: CountReport) -> list[CountFinding]:
        f: list[CountFinding] = []
        al = self.alpha
        m = rep.metrics.set_index("metric")
        d2 = m.loc["d2"]
        if d2["ci_high"] <= 0:
            f.append(
                CountFinding(
                    "error",
                    "no_skill",
                    f"deviance explained {d2['estimate']:.3f} (CI upper {d2['ci_high']:.3f}): "
                    "no better than predicting the mean count for every row",
                    {"d2": d2.to_dict()},
                )
            )
        elif d2["ci_low"] <= 0:
            f.append(
                CountFinding(
                    "warning",
                    "weak_skill",
                    f"deviance explained {d2['estimate']:.3f}, CI includes 0",
                    {"d2": d2.to_dict()},
                )
            )
        d = rep.dispersion
        if d["p_over"] < al / 2:
            hint = (
                f"; NB2 alpha ~ {d['alpha_hat']:.3g} would match the variance"
                if rep.family == "poisson"
                else "; the stated alpha is too small"
            )
            f.append(
                CountFinding(
                    "warning",
                    "overdispersion",
                    f"Pearson dispersion {d['pearson_dispersion']:.2f} vs ~{d['null_mean']:.2f} "
                    f"under the model (p={d['p_over']:.3g}): intervals and tests are too "
                    f"narrow{hint}",
                    d,
                )
            )
        elif d["p_under"] < al / 2:
            f.append(
                CountFinding(
                    "warning",
                    "underdispersion",
                    f"Pearson dispersion {d['pearson_dispersion']:.2f} vs ~{d['null_mean']:.2f} "
                    f"(p={d['p_under']:.3g}): counts vary less than the model says",
                    d,
                )
            )
        z = rep.zeros
        if z["p_value"] < al:
            if z["ratio"] > 1:
                explained = "p_excess_negbin" in z and z["p_excess_negbin"] >= al
                if explained:
                    f.append(
                        CountFinding(
                            "info",
                            "zeros_from_overdispersion",
                            f"{z['observed']} zeros vs {z['expected']:.1f} expected under "
                            f"Poisson, but consistent with NB2 ({z['expected_negbin']:.1f}): "
                            "over-dispersion, not a separate zero process",
                            z,
                        )
                    )
                else:
                    f.append(
                        CountFinding(
                            "warning",
                            "zero_inflation",
                            f"{z['observed']} zeros vs {z['expected']:.1f} expected "
                            f"(ratio {z['ratio']:.2f}, p={z['p_value']:.3g}): consider a "
                            "zero-inflated or hurdle model",
                            z,
                        )
                    )
            else:
                f.append(
                    CountFinding(
                        "warning",
                        "zero_deflation",
                        f"{z['observed']} zeros vs {z['expected']:.1f} expected "
                        f"(ratio {z['ratio']:.2f}, p={z['p_value']:.3g})",
                        z,
                    )
                )
        c = rep.calibration
        if c["oe_p_value"] < al:
            f.append(
                CountFinding(
                    "warning",
                    "calibration_in_the_large",
                    f"observed/expected {c['oe_ratio']:.3f} (p={c['oe_p_value']:.3g}): "
                    "predictions are systematically "
                    + ("too low" if c["oe_ratio"] > 1 else "too high"),
                    c,
                )
            )
        if np.isfinite(c["slope_p_value"]) and c["slope_p_value"] < al:
            how = (
                "too spread out (shrink toward the mean)"
                if c["slope"] < 1
                else "not spread out enough"
            )
            f.append(
                CountFinding(
                    "warning",
                    "calibration_slope",
                    f"calibration slope {c['slope']:.3f} [{c['slope_ci_low']:.3f}, "
                    f"{c['slope_ci_high']:.3f}]: predictions are {how}",
                    c,
                )
            )
        if len(rep.bins) and rep.bins["flag"].any():
            bad = rep.bins[rep.bins["flag"]]
            f.append(
                CountFinding(
                    "warning",
                    "miscalibrated_bins",
                    f"{len(bad)} of {len(rep.bins)} predicted-mean bins miscalibrated "
                    f"(BH q<{al}): "
                    + ", ".join(
                        f"mu {r.mu_low:.3g}-{r.mu_high:.3g} O/E {r.oe_ratio:.2f}"
                        for r in bad.itertuples()
                    ),
                    {"bins": bad.to_dict(orient="records")},
                )
            )
        rt = rep.rootogram_test
        if rt["p_value"] < al:
            worst = rep.rootogram.sort_values("pearson", ascending=False).iloc[0]
            f.append(
                CountFinding(
                    "warning",
                    "distribution_misfit",
                    f"rootogram chi2 {rt['chi2']:.1f} over {rt['bins']} bins "
                    f"(p={rt['p_value']:.3g}); worst at count {worst['count']} "
                    f"({int(worst['observed'])} observed vs {worst['expected']:.1f})",
                    rt,
                )
            )
        pt = rep.pit_test
        if pt["ks_p_value"] < al:
            f.append(
                CountFinding(
                    "info",
                    "pit_nonuniform",
                    f"randomized PIT not uniform (KS p={pt['ks_p_value']:.3g}, tail share "
                    f"{pt['tail_share']:.3f} vs 0.2)",
                    pt,
                )
            )
        if len(rep.groups) and rep.groups["gap_flag"].any():
            bad = rep.groups[rep.groups["gap_flag"]]
            f.append(
                CountFinding(
                    "warning",
                    "group_gap",
                    "groups off the overall observed/expected: "
                    + ", ".join(f"{r.group} O/E {r.oe_ratio:.2f}" for r in bad.itertuples()),
                    {"groups": bad.to_dict(orient="records")},
                )
            )
        cmp_ = rep.comparison
        if cmp_ and cmp_["p_value"] < al:
            worse = cmp_["diff"] < 0
            f.append(
                CountFinding(
                    "warning" if worse else "info",
                    "candidate_worse" if worse else "candidate_better",
                    f"candidate log score {cmp_['diff']:+.4f} per row "
                    f"[{cmp_['ci_low']:+.4f}, {cmp_['ci_high']:+.4f}], p={cmp_['p_value']:.3g}",
                    cmp_,
                )
            )
        return f
