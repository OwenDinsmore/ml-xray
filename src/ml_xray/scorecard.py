"""Does the risk score still separate, rank-order and hold its population?

Credit, fraud and triage teams validate a risk score with a standard set of
questions that the usual ML metrics do not answer directly. :class:`ScorecardAudit`
answers them for scores already computed on an evaluation (or monitoring) set:

- **Does it separate events from non-events?** Kolmogorov-Smirnov statistic
  (with its exact two-sample p-value, the score where it peaks, and a
  class-stratified bootstrap CI) and Gini = 2 AUC - 1 (tie-aware, with a
  bootstrap CI).
- **What does each risk band look like?** A gains table over quantile bands
  of the score (tie-safe: equal scores always share a band): rows, events,
  event rate with a Wilson interval, cumulative capture of events and
  non-events, lift and the per-band KS.
- **Does the event rate rise band by band?** Rank-ordering: every adjacent
  *reversal* (a riskier band with a lower event rate) with a one-sided
  two-proportion test, Benjamini-Hochberg adjusted, and the Cochran-Armitage
  trend test over all bands. A score can have a fine Gini and still invert in
  the bands where the cut-off sits.
- **Has the scored population moved?** With ``reference_score`` (typically
  the development sample) the Population Stability Index over the reference's
  bands, its per-band contributions, and a chi-square goodness-of-fit test of
  the current band mix against the reference shares. PSI alone flags tiny
  harmless shifts on huge samples and misses real shifts on small ones, so a
  PSI flag is only raised when the chi-square test agrees.
- **Has discrimination decayed?** With ``reference_y`` as well, the Gini drop
  from reference to current with an independent-samples bootstrap CI and the
  relative drop (the common 10% / 25% monitoring thresholds).
- **Is it stable over time?** With ``periods``, per-period Gini/KS with CIs
  and PSI against the reference (or the first period).

Scores are assumed riskier when higher; pass ``higher_is_riskier=False`` for
classic points-based scorecards where a high score means low risk. Band 1 is
always the *least* risky band.

The tool never trains anything; it only inspects scores and outcomes.

Example
-------
>>> from ml_xray.scorecard import ScorecardAudit
>>> report = ScorecardAudit(n_bands=10).fit(
...     y_oot, score_oot, reference_score=score_dev, reference_y=y_dev,
...     periods=df_oot["month"],
... )
>>> print(report.summary())
>>> report.gains, report.reversals, report.stability, report.by_period
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2, ks_2samp, norm, rankdata

__all__ = [
    "ScorecardAudit",
    "ScorecardReport",
    "ScorecardFinding",
    "ks_statistic",
    "gini",
    "psi",
    "band_edges",
    "assign_bands",
    "cochran_armitage",
    "wilson_interval",
]

_PSI_EPS = 1e-4


# --------------------------------------------------------------------------- #
# Closed-form helpers
# --------------------------------------------------------------------------- #


def wilson_interval(k: np.ndarray, n: np.ndarray, alpha: float = 0.05):
    """Wilson score interval for ``k`` successes out of ``n`` (vectorised)."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    z = norm.ppf(1 - alpha / 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        den = 1 + z**2 / n
        centre = (p + z**2 / (2 * n)) / den
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return np.clip(centre - half, 0, 1), np.clip(centre + half, 0, 1)


def gini(y_true: Sequence[int] | np.ndarray, score: Sequence[float] | np.ndarray) -> float:
    """Tie-aware Gini (Somers' D) = ``2 AUC - 1``; higher score = riskier."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return float(2 * auc - 1)


def ks_statistic(
    y_true: Sequence[int] | np.ndarray, score: Sequence[float] | np.ndarray
) -> tuple[float, float]:
    """KS statistic between event and non-event score CDFs, and the score where it peaks.

    Evaluated only at distinct score values, so ties never split.
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan"), float("nan")
    u, inv = np.unique(s, return_inverse=True)
    ev = np.bincount(inv, weights=y, minlength=len(u))
    tot = np.bincount(inv, minlength=len(u))
    f1 = np.cumsum(ev) / n1
    f0 = np.cumsum(tot - ev) / n0
    d = np.abs(f0 - f1)
    i = int(np.argmax(d))
    return float(d[i]), float(u[i])


def band_edges(score: Sequence[float] | np.ndarray, n_bands: int) -> np.ndarray:
    """Interior cut points for up to ``n_bands`` quantile bands of ``score``.

    Cut points are placed between distinct score values, so equal scores share
    a band; heavy ties give fewer bands. Returns an increasing array of
    ``n - 1`` interior edges (band ``i`` is ``edges[i-1] < s <= edges[i]``).
    """
    s = np.sort(np.asarray(score, dtype=float))
    s = s[np.isfinite(s)]
    if len(s) == 0 or n_bands < 2:
        return np.array([], dtype=float)
    qs = np.quantile(s, np.arange(1, n_bands) / n_bands, method="higher")
    edges = np.unique(qs)
    # a cut at the maximum would leave an empty top band
    return edges[edges < s[-1]]


def assign_bands(score: Sequence[float] | np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Band index (0-based, increasing risk) of each score for the given interior edges."""
    return np.searchsorted(
        np.asarray(edges, dtype=float), np.asarray(score, dtype=float), side="left"
    )


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = _PSI_EPS) -> np.ndarray:
    """Per-band PSI contributions ``(a - e) ln(a / e)`` for share vectors (sum for PSI)."""
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    return (a - e) * np.log(a / e)


def cochran_armitage(events: np.ndarray, totals: np.ndarray) -> tuple[float, float]:
    """Cochran-Armitage trend test with band index scores; returns ``(z, one-sided p)``.

    ``p`` is for an *increasing* event rate over bands (the expected direction).
    """
    x = np.asarray(events, dtype=float)
    n = np.asarray(totals, dtype=float)
    N = n.sum()
    if N == 0:
        return float("nan"), float("nan")
    pbar = x.sum() / N
    s = np.arange(len(n), dtype=float)
    t = float(np.sum(s * (x - n * pbar)))
    var = pbar * (1 - pbar) * (np.sum(n * s**2) - np.sum(n * s) ** 2 / N)
    if var <= 0:
        return float("nan"), float("nan")
    z = t / math.sqrt(var)
    return float(z), float(norm.sf(z))


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values (NaNs passed through)."""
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


def _stratified_boot(y: np.ndarray, s: np.ndarray, n_boot: int, rng: np.random.Generator):
    """Bootstrap (Gini, KS) draws resampling events and non-events separately."""
    i1 = np.flatnonzero(y == 1)
    i0 = np.flatnonzero(y == 0)
    g = np.empty(n_boot)
    k = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        yb, sb = y[idx], s[idx]
        g[b] = gini(yb, sb)
        k[b] = ks_statistic(yb, sb)[0]
    return g, k


# --------------------------------------------------------------------------- #
# Report objects
# --------------------------------------------------------------------------- #


@dataclass
class ScorecardFinding:
    """One flagged problem with the score."""

    kind: str
    severity: str  # "info" | "warning" | "error"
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
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


@dataclass
class ScorecardReport:
    """Result of :meth:`ScorecardAudit.fit`."""

    n: int
    n_events: int
    event_rate: float
    gini: float
    gini_ci: tuple[float, float]
    ks: float
    ks_ci: tuple[float, float]
    ks_score: float
    ks_pvalue: float
    gains: pd.DataFrame
    reversals: pd.DataFrame
    trend_z: float
    trend_pvalue: float
    stability: pd.DataFrame | None = None
    psi: float | None = None
    psi_pvalue: float | None = None
    reference_gini: float | None = None
    gini_drop: float | None = None
    gini_drop_ci: tuple[float, float] | None = None
    relative_gini_drop: float | None = None
    by_period: pd.DataFrame | None = None
    findings: list[ScorecardFinding] = field(default_factory=list)
    verdict: str = ""

    def summary(self) -> str:
        n_sig = int(self.reversals["significant"].sum()) if len(self.reversals) else 0
        lines = [
            f"Scorecard audit: n={self.n}, events={self.n_events} "
            f"({self.event_rate:.2%}), {len(self.gains)} bands",
            f"  Gini {self.gini:.3f} [{self.gini_ci[0]:.3f}, {self.gini_ci[1]:.3f}]  "
            f"KS {self.ks:.3f} [{self.ks_ci[0]:.3f}, {self.ks_ci[1]:.3f}] at score "
            f"{self.ks_score:.4g} (p={self.ks_pvalue:.2g})",
            f"  rank-ordering: {n_sig}"
            f" significant reversal(s) of {len(self.reversals)}; trend z={self.trend_z:.2f}",
        ]
        if self.psi is not None:
            lines.append(f"  PSI vs reference {self.psi:.3f} (chi-square p={self.psi_pvalue:.2g})")
        if self.gini_drop is not None:
            lines.append(
                f"  Gini reference {self.reference_gini:.3f} -> current {self.gini:.3f}: drop "
                f"{self.gini_drop:.3f} [{self.gini_drop_ci[0]:.3f}, {self.gini_drop_ci[1]:.3f}] "
                f"({self.relative_gini_drop:.1%} relative)"
            )
        if self.by_period is not None:
            lines.append(f"  {len(self.by_period)} periods checked")
        for f in self.findings:
            lines.append(f"  [{f.severity}] {f.kind}: {f.message}")
        lines.append(f"Verdict: {self.verdict}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        def frame(df: pd.DataFrame | None):
            return None if df is None else _jsonable(df.to_dict(orient="records"))

        return _jsonable(
            {
                "n": self.n,
                "n_events": self.n_events,
                "event_rate": self.event_rate,
                "gini": self.gini,
                "gini_ci": list(self.gini_ci),
                "ks": self.ks,
                "ks_ci": list(self.ks_ci),
                "ks_score": self.ks_score,
                "ks_pvalue": self.ks_pvalue,
                "trend_z": self.trend_z,
                "trend_pvalue": self.trend_pvalue,
                "psi": self.psi,
                "psi_pvalue": self.psi_pvalue,
                "reference_gini": self.reference_gini,
                "gini_drop": self.gini_drop,
                "gini_drop_ci": None if self.gini_drop_ci is None else list(self.gini_drop_ci),
                "relative_gini_drop": self.relative_gini_drop,
                "gains": frame(self.gains),
                "reversals": frame(self.reversals),
                "stability": frame(self.stability),
                "by_period": frame(self.by_period),
                "findings": [f.to_dict() for f in self.findings],
                "verdict": self.verdict,
            }
        )

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)


# --------------------------------------------------------------------------- #
# Audit
# --------------------------------------------------------------------------- #


class ScorecardAudit:
    """Validate a risk score: separation, band rank-ordering, population stability.

    Parameters
    ----------
    n_bands:
        Number of quantile bands (fewer if the score has heavy ties).
    higher_is_riskier:
        ``True`` if a higher score means a higher event probability.
    n_boot:
        Bootstrap resamples for the Gini/KS intervals and the Gini drop.
    alpha:
        Significance level for intervals and tests (and the BH FDR level).
    psi_warn, psi_error:
        PSI thresholds (conventional 0.10 / 0.25). PSI findings need the
        chi-square test to agree at ``alpha``.
    gini_drop_warn, gini_drop_error:
        Relative Gini drop thresholds versus the reference (0.10 / 0.25); the
        drop must also be significant.
    min_gini:
        A Gini whose upper CI bound is below this is flagged as weak.
    min_period_rows:
        Periods with fewer rows (or without both classes) are reported but not
        tested.
    random_state:
        Seed for the bootstrap.
    """

    def __init__(
        self,
        n_bands: int = 10,
        *,
        higher_is_riskier: bool = True,
        n_boot: int = 500,
        alpha: float = 0.05,
        psi_warn: float = 0.10,
        psi_error: float = 0.25,
        gini_drop_warn: float = 0.10,
        gini_drop_error: float = 0.25,
        min_gini: float = 0.2,
        min_period_rows: int = 100,
        random_state: int | None = 0,
    ) -> None:
        if n_bands < 2:
            raise ValueError("n_bands must be at least 2")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if n_boot < 20:
            raise ValueError("n_boot must be at least 20")
        self.n_bands = int(n_bands)
        self.higher_is_riskier = bool(higher_is_riskier)
        self.n_boot = int(n_boot)
        self.alpha = float(alpha)
        self.psi_warn = float(psi_warn)
        self.psi_error = float(psi_error)
        self.gini_drop_warn = float(gini_drop_warn)
        self.gini_drop_error = float(gini_drop_error)
        self.min_gini = float(min_gini)
        self.min_period_rows = int(min_period_rows)
        self.random_state = random_state

    # -- input handling ---------------------------------------------------- #

    def _prep(self, y, score, name: str) -> tuple[np.ndarray, np.ndarray]:
        s = np.asarray(score, dtype=float).ravel()
        if not np.all(np.isfinite(s)):
            raise ValueError(f"{name} contains NaN or infinite values")
        if y is None:
            return None, (s if self.higher_is_riskier else -s)
        yy = np.asarray(y).ravel()
        if len(yy) != len(s):
            raise ValueError(f"{name} and its labels have different lengths")
        vals = set(np.unique(yy).tolist())
        if not vals <= {0, 1}:
            raise ValueError("labels must be binary 0/1 (1 = event)")
        yy = yy.astype(int)
        if yy.sum() == 0 or yy.sum() == len(yy):
            raise ValueError(f"{name} needs both events and non-events")
        return yy, (s if self.higher_is_riskier else -s)

    def _out_score(self, s: float) -> float:
        return s if self.higher_is_riskier else -s

    # -- pieces ------------------------------------------------------------ #

    def _gains(self, y: np.ndarray, s: np.ndarray, edges: np.ndarray) -> pd.DataFrame:
        band = assign_bands(s, edges)
        nb = len(edges) + 1
        tot = np.bincount(band, minlength=nb).astype(float)
        ev = np.bincount(band, weights=y, minlength=nb)
        lo_s = np.array([s[band == b].min() if tot[b] else np.nan for b in range(nb)])
        hi_s = np.array([s[band == b].max() if tot[b] else np.nan for b in range(nb)])
        if not self.higher_is_riskier:
            lo_s, hi_s = -hi_s, -lo_s
        n1, n0 = y.sum(), len(y) - y.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = ev / tot
        lo, hi = wilson_interval(ev, tot, self.alpha)
        # cumulative from the riskiest band down (how a cut-off is read)
        cum_ev = np.cumsum(ev[::-1])[::-1] / n1
        cum_ne = np.cumsum((tot - ev)[::-1])[::-1] / n0
        cum_pop = np.cumsum(tot[::-1])[::-1] / len(y)
        df = pd.DataFrame(
            {
                "band": np.arange(1, nb + 1),
                "score_min": lo_s,
                "score_max": hi_s,
                "n": tot.astype(int),
                "events": ev.astype(int),
                "event_rate": rate,
                "rate_lo": lo,
                "rate_hi": hi,
                "share": tot / len(y),
                "capture_events": cum_ev,
                "capture_non_events": cum_ne,
                "capture_population": cum_pop,
                "lift": rate / (n1 / len(y)),
                "ks": np.abs(cum_ev - cum_ne),
            }
        )
        return df[df["n"] > 0].reset_index(drop=True)

    def _reversals(self, gains: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for i in range(len(gains) - 1):
            a, b = gains.iloc[i], gains.iloc[i + 1]
            if not b["event_rate"] < a["event_rate"]:
                continue
            x1, n1, x2, n2 = a["events"], a["n"], b["events"], b["n"]
            pool = (x1 + x2) / (n1 + n2)
            se = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2)) if 0 < pool < 1 else 0.0
            z = (a["event_rate"] - b["event_rate"]) / se if se > 0 else float("nan")
            rows.append(
                {
                    "lower_band": int(a["band"]),
                    "higher_band": int(b["band"]),
                    "lower_rate": float(a["event_rate"]),
                    "higher_rate": float(b["event_rate"]),
                    "gap": float(a["event_rate"] - b["event_rate"]),
                    "z": z,
                    "p_value": float(norm.sf(z)) if math.isfinite(z) else float("nan"),
                }
            )
        cols = ["lower_band", "higher_band", "lower_rate", "higher_rate", "gap", "z", "p_value"]
        df = pd.DataFrame(rows, columns=cols)
        # BH over every adjacent pair tested (non-reversals have p >= 0.5)
        n_pairs = max(len(gains) - 1, 1)
        if len(df):
            p_all = np.concatenate([df["p_value"].to_numpy(), np.ones(n_pairs - len(df))])
            df["q_value"] = _bh(p_all)[: len(df)]
        else:
            df["q_value"] = pd.Series(dtype=float)
        df["significant"] = df["q_value"] <= self.alpha
        return df

    def _boot_ci(self, draws: np.ndarray) -> tuple[float, float]:
        d = draws[np.isfinite(draws)]
        return (
            float(np.quantile(d, self.alpha / 2)),
            float(np.quantile(d, 1 - self.alpha / 2)),
        )

    def _stability(self, ref_s: np.ndarray, cur_s: np.ndarray) -> tuple[pd.DataFrame, float, float]:
        edges = band_edges(ref_s, self.n_bands)
        nb = len(edges) + 1
        e_cnt = np.bincount(assign_bands(ref_s, edges), minlength=nb).astype(float)
        a_cnt = np.bincount(assign_bands(cur_s, edges), minlength=nb).astype(float)
        e = e_cnt / e_cnt.sum()
        a = a_cnt / a_cnt.sum()
        contrib = psi(e, a)
        # chi-square goodness of fit of the current counts to reference shares,
        # treating the reference shares as estimated (two-sample homogeneity test)
        table = np.vstack([e_cnt, a_cnt])
        keep = table.sum(axis=0) > 0
        table = table[:, keep]
        expct = table.sum(axis=1, keepdims=True) * table.sum(axis=0) / table.sum()
        stat = float(((table - expct) ** 2 / expct).sum())
        dof = table.shape[1] - 1
        p = float(chi2.sf(stat, dof)) if dof > 0 else float("nan")
        df = pd.DataFrame(
            {
                "band": np.arange(1, nb + 1),
                "reference_share": e,
                "current_share": a,
                "psi": contrib,
            }
        )
        return df, float(contrib.sum()), p

    # -- main -------------------------------------------------------------- #

    def fit(
        self,
        y_true: Sequence[int] | np.ndarray,
        score: Sequence[float] | np.ndarray,
        *,
        reference_score: Sequence[float] | np.ndarray | None = None,
        reference_y: Sequence[int] | np.ndarray | None = None,
        periods: Sequence[Any] | np.ndarray | pd.Series | None = None,
    ) -> ScorecardReport:
        """Audit ``score`` against binary outcomes ``y_true`` (1 = event)."""
        y, s = self._prep(y_true, score, "score")
        rng = np.random.default_rng(self.random_state)
        findings: list[ScorecardFinding] = []

        g = gini(y, s)
        ks, ks_at = ks_statistic(y, s)
        ks_p = float(ks_2samp(s[y == 1], s[y == 0], method="auto").pvalue)
        gb, kb = _stratified_boot(y, s, self.n_boot, rng)
        g_ci, ks_ci = self._boot_ci(gb), self._boot_ci(kb)

        if g_ci[1] < 0:
            findings.append(
                ScorecardFinding(
                    "inverted",
                    "error",
                    f"Gini {g:.3f} is significantly negative: the score ranks the wrong way "
                    f"(check higher_is_riskier).",
                    {"gini": g, "gini_ci": g_ci},
                )
            )
        elif g_ci[1] < self.min_gini:
            findings.append(
                ScorecardFinding(
                    "weak_separation",
                    "warning",
                    f"Gini {g:.3f} (upper bound {g_ci[1]:.3f}) is below {self.min_gini:.2f}.",
                    {"gini": g, "gini_ci": g_ci},
                )
            )

        edges = band_edges(s, self.n_bands)
        gains = self._gains(y, s, edges)
        if len(gains) < self.n_bands:
            findings.append(
                ScorecardFinding(
                    "coarse_score",
                    "info",
                    f"Only {len(gains)} distinct bands of {self.n_bands} requested: the score "
                    "has heavy ties.",
                    {"bands": len(gains)},
                )
            )
        rev = self._reversals(gains)
        tz, tp = cochran_armitage(gains["events"].to_numpy(), gains["n"].to_numpy())
        sig = rev[rev["significant"]] if len(rev) else rev
        for _, r in sig.iterrows():
            findings.append(
                ScorecardFinding(
                    "rank_reversal",
                    "warning",
                    f"Band {int(r['higher_band'])} has a lower event rate "
                    f"({r['higher_rate']:.2%}) than less risky band {int(r['lower_band'])} "
                    f"({r['lower_rate']:.2%}), q={r['q_value']:.2g}.",
                    dict(r),
                )
            )
        if math.isfinite(tp) and tp > self.alpha and g_ci[0] <= 0:
            findings.append(
                ScorecardFinding(
                    "no_trend",
                    "error",
                    f"Event rate shows no increasing trend across bands (Cochran-Armitage "
                    f"z={tz:.2f}, p={tp:.2g}).",
                    {"z": tz, "p_value": tp},
                )
            )

        report = ScorecardReport(
            n=len(y),
            n_events=int(y.sum()),
            event_rate=float(y.mean()),
            gini=g,
            gini_ci=g_ci,
            ks=ks,
            ks_ci=ks_ci,
            ks_score=self._out_score(ks_at),
            ks_pvalue=ks_p,
            gains=gains,
            reversals=rev,
            trend_z=tz,
            trend_pvalue=tp,
        )

        ref_s = None
        if reference_score is not None:
            ref_y, ref_s = self._prep(reference_y, reference_score, "reference_score")
            stab, p_total, p_chi = self._stability(ref_s, s)
            report.stability, report.psi, report.psi_pvalue = stab, p_total, p_chi
            if p_total >= self.psi_warn and p_chi <= self.alpha:
                sev = "error" if p_total >= self.psi_error else "warning"
                top = stab.sort_values("psi", ascending=False).iloc[0]
                findings.append(
                    ScorecardFinding(
                        "population_shift",
                        sev,
                        f"PSI {p_total:.3f} vs reference (chi-square p={p_chi:.2g}); band "
                        f"{int(top['band'])} moved {top['reference_share']:.1%} -> "
                        f"{top['current_share']:.1%}.",
                        {"psi": p_total, "p_value": p_chi, "top_band": int(top["band"])},
                    )
                )
            elif p_total >= self.psi_warn:
                findings.append(
                    ScorecardFinding(
                        "psi_not_significant",
                        "info",
                        f"PSI {p_total:.3f} is above {self.psi_warn:.2f} but the chi-square "
                        f"test does not confirm a shift (p={p_chi:.2g}); likely small-sample "
                        "noise.",
                        {"psi": p_total, "p_value": p_chi},
                    )
                )
            if ref_y is not None:
                rg = gini(ref_y, ref_s)
                rb, _ = _stratified_boot(ref_y, ref_s, self.n_boot, rng)
                drop_draws = rb - gb
                drop = rg - g
                dci = self._boot_ci(drop_draws)
                rel = drop / rg if rg > 0 else float("nan")
                report.reference_gini, report.gini_drop = rg, drop
                report.gini_drop_ci, report.relative_gini_drop = dci, rel
                if dci[0] > 0 and math.isfinite(rel) and rel >= self.gini_drop_warn:
                    sev = "error" if rel >= self.gini_drop_error else "warning"
                    findings.append(
                        ScorecardFinding(
                            "gini_decay",
                            sev,
                            f"Gini fell {rg:.3f} -> {g:.3f} ({rel:.1%} relative, drop CI "
                            f"[{dci[0]:.3f}, {dci[1]:.3f}]).",
                            {"reference_gini": rg, "gini": g, "relative_drop": rel},
                        )
                    )
        elif reference_y is not None:
            raise ValueError("reference_y needs reference_score")

        if periods is not None:
            report.by_period = self._periods(y, s, periods, ref_s, rng, findings)

        report.findings = findings
        report.verdict = self._verdict(findings)
        return report

    def _periods(self, y, s, periods, ref_s, rng, findings) -> pd.DataFrame:
        per = pd.Series(np.asarray(periods)).reset_index(drop=True)
        if len(per) != len(y):
            raise ValueError("periods must have one entry per row")
        if per.isna().any():
            raise ValueError("periods contains missing values")
        keys = sorted(per.unique())
        base = ref_s
        if base is None:
            base = s[(per == keys[0]).to_numpy()]
        rows = []
        psi_p = []
        for k in keys:
            m = (per == k).to_numpy()
            yk, sk = y[m], s[m]
            row: dict[str, Any] = {"period": k, "n": int(m.sum()), "events": int(yk.sum())}
            ok = m.sum() >= self.min_period_rows and 0 < yk.sum() < m.sum()
            if ok:
                gb, kb = _stratified_boot(yk, sk, max(self.n_boot // 2, 20), rng)
                row["gini"] = gini(yk, sk)
                row["gini_lo"], row["gini_hi"] = self._boot_ci(gb)
                row["ks"] = ks_statistic(yk, sk)[0]
                row["ks_lo"], row["ks_hi"] = self._boot_ci(kb)
            else:
                for c in ("gini", "gini_lo", "gini_hi", "ks", "ks_lo", "ks_hi"):
                    row[c] = float("nan")
            if m.sum() >= self.min_period_rows:
                _, p_total, p_chi = self._stability(base, sk)
                row["psi"], row["psi_pvalue"] = p_total, p_chi
            else:
                row["psi"], row["psi_pvalue"] = float("nan"), float("nan")
            psi_p.append(row["psi_pvalue"])
            row["tested"] = bool(ok)
            rows.append(row)
        df = pd.DataFrame(rows)
        df["psi_qvalue"] = _bh(np.asarray(psi_p, dtype=float))
        flag = (df["psi"] >= self.psi_warn) & (df["psi_qvalue"] <= self.alpha)
        if ref_s is None:
            flag &= df["period"] != keys[0]
        if flag.any():
            bad = df[flag]
            findings.append(
                ScorecardFinding(
                    "period_shift",
                    "warning",
                    f"{len(bad)} period(s) shifted (PSI >= {self.psi_warn:.2f}, BH-confirmed): "
                    + ", ".join(f"{p} ({v:.3f})" for p, v in zip(bad["period"], bad["psi"])),
                    {"periods": list(bad["period"]), "psi": list(bad["psi"])},
                )
            )
        tested = df[df["tested"]]
        if len(tested) >= 2:
            best = tested.loc[tested["gini"].idxmax()]
            worst = tested.loc[tested["gini"].idxmin()]
            if worst["gini_hi"] < best["gini_lo"]:
                findings.append(
                    ScorecardFinding(
                        "period_gini_gap",
                        "warning",
                        f"Gini in period {worst['period']} ({worst['gini']:.3f}) is clearly "
                        f"below period {best['period']} ({best['gini']:.3f}); CIs do not overlap.",
                        {"worst": worst["period"], "best": best["period"]},
                    )
                )
        return df

    @staticmethod
    def _verdict(findings: list[ScorecardFinding]) -> str:
        sev = {f.severity for f in findings}
        if "error" in sev:
            return "fail: " + ", ".join(sorted({f.kind for f in findings if f.severity == "error"}))
        if "warning" in sev:
            return "review: " + ", ".join(
                sorted({f.kind for f in findings if f.severity == "warning"})
            )
        return "pass: separates, rank-orders and is stable on the checks run"
