"""Survival / time-to-event model diagnostics (prediction-only).

Does a survival model rank who fails first, and are its survival probabilities
right once censoring is accounted for? :class:`SurvivalDiagnostics` takes the
observed follow-up ``time``, the ``event`` indicator (1 = event, 0 = censored)
and a model's outputs -- a ``risk`` score (higher = earlier event) and/or
predicted survival probabilities ``surv_prob`` at evaluation ``times`` -- and
reports:

* **Discrimination** -- Harrell's C (ties in risk count 1/2) and Uno's
  IPCW C truncated at ``tau`` (robust to the censoring distribution), each with
  a row-bootstrap CI and a one-sided test against 0.5 (random ordering).
* **Censoring checks** -- censoring rate, how many pairs are comparable, and
  whether the risk score predicts *censoring* times (concordance with the
  censoring indicator flipped). Independent censoring is what makes IPCW
  metrics valid, so a score that predicts drop-out is flagged.
* **Time-dependent accuracy** (needs ``surv_prob``) -- Graf's IPCW Brier score
  at each time, the same for the Kaplan-Meier "null" model that predicts the
  marginal survival curve for everyone, Brier skill with a paired bootstrap CI,
  and the integrated Brier score. Times where the censoring survivor ``G(t)``
  is small (unstable weights) are flagged.
* **Calibration at each time** (needs ``surv_prob``) -- rows grouped by
  predicted event probability; the observed probability per group is
  ``1 - KM_group(t)`` with Greenwood variance, giving a chi-square test
  (D'Agostino-Nam style, ``k`` degrees of freedom because the model was not
  fit on this data) and calibration-in-the-large (mean predicted vs overall
  Kaplan-Meier).
* **Weak groups** (``groups=``) -- per-group Harrell C with bootstrap CIs and a
  one-sided test that the group's C is below the rest's, BH-corrected.

``report.ok`` is False when any finding of severity ``"error"`` exists (no
better than random, miscalibrated at a time, worse than the Kaplan-Meier null).
ml-xray never trains models; this only scores predictions you already have.
"""

from __future__ import annotations

import bisect
import json
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "SurvivalDiagnostics",
    "SurvivalReport",
    "SurvivalFinding",
    "kaplan_meier",
    "concordance_index",
]


# --------------------------------------------------------------------------- #
# primitives
# --------------------------------------------------------------------------- #
def kaplan_meier(time, event) -> tuple[np.ndarray, np.ndarray]:
    """Kaplan-Meier estimate. Returns (unique event-or-censor times, S(t) after each).

    At tied times, events are processed before censorings (the usual convention).
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    if time.size == 0:
        return np.array([]), np.array([])
    uniq, inv = np.unique(time, return_inverse=True)
    d = np.bincount(inv, weights=event, minlength=len(uniq))
    c = np.bincount(inv, minlength=len(uniq)).astype(float)
    at_risk = len(time) - np.concatenate([[0.0], np.cumsum(c)[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.where(at_risk > 0, 1.0 - d / at_risk, 1.0)
    return uniq, np.cumprod(factor)


def _km_greenwood(time, event, t: float) -> tuple[float, float]:
    """KM survival at ``t`` and its Greenwood variance."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    if time.size == 0:
        return float("nan"), float("nan")
    uniq, inv = np.unique(time, return_inverse=True)
    d = np.bincount(inv, weights=event, minlength=len(uniq))
    c = np.bincount(inv, minlength=len(uniq)).astype(float)
    at_risk = len(time) - np.concatenate([[0.0], np.cumsum(c)[:-1]])
    keep = uniq <= t
    d, n = d[keep], at_risk[keep]
    if not keep.any():
        return 1.0, 0.0
    s = float(np.prod(1.0 - d / n))
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where((n - d) > 0, d / (n * (n - d)), 0.0)
    return s, s * s * float(terms.sum())


def _step_eval(grid: np.ndarray, values: np.ndarray, t, *, left: bool = False):
    """Evaluate a right-continuous step function (value 1 before ``grid[0]``)."""
    t = np.asarray(t, dtype=float)
    side = "left" if left else "right"
    idx = np.searchsorted(grid, t, side=side) - 1
    out = np.where(idx >= 0, values[np.clip(idx, 0, None)] if len(values) else 1.0, 1.0)
    return out


def _concordance_counts(time, event, risk, weights=None, tau=None) -> tuple[float, float]:
    """Weighted (concordant + 0.5 * risk-tied, comparable) sums in O(n log n).

    A pair (i, j) is comparable when ``event_i == 1`` and ``time_i < time_j``
    (and ``time_i < tau`` if given); it is concordant when ``risk_i > risk_j``.
    Each pair carries weight ``weights[i]``.
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    risk = np.asarray(risk, dtype=float)
    w = np.ones(len(time)) if weights is None else np.asarray(weights, dtype=float)
    order = np.argsort(-time, kind="mergesort")
    t_sorted = time[order]
    seen: list[float] = []
    num = 0.0
    den = 0.0
    start = 0
    n = len(order)
    while start < n:
        stop = start
        while stop < n and t_sorted[stop] == t_sorted[start]:
            stop += 1
        group = order[start:stop]
        total = len(seen)
        if total:
            for i in group:
                if event[i] != 1 or (tau is not None and time[i] >= tau):
                    continue
                lo = bisect.bisect_left(seen, risk[i])
                hi = bisect.bisect_right(seen, risk[i])
                num += w[i] * (lo + 0.5 * (hi - lo))
                den += w[i] * total
        for i in group:
            bisect.insort(seen, risk[i])
        start = stop
    return num, den


def concordance_index(time, event, risk) -> float:
    """Harrell's C: share of comparable pairs ordered correctly by ``risk``."""
    num, den = _concordance_counts(time, event, risk)
    return num / den if den > 0 else float("nan")


def _censor_weights(time, event, tau=None):
    """1 / G(T_i-)^2 for Uno's C, with G the censoring KM. Zero where G==0."""
    g_grid, g_vals = kaplan_meier(time, 1 - np.asarray(event, dtype=int))
    g_left = _step_eval(g_grid, g_vals, time, left=True)
    with np.errstate(divide="ignore"):
        w = np.where(g_left > 0, 1.0 / np.square(g_left), 0.0)
    return w


def uno_c(time, event, risk, tau=None) -> float:
    """Uno's IPCW C-statistic truncated at ``tau``."""
    w = _censor_weights(time, event)
    num, den = _concordance_counts(time, event, risk, weights=w, tau=tau)
    return num / den if den > 0 else float("nan")


def _brier_ipcw(time, event, surv_t, t, g_grid, g_vals) -> np.ndarray:
    """Per-row IPCW (Graf) Brier contributions at time ``t``."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    g_left = _step_eval(g_grid, g_vals, time, left=True)
    g_t = float(_step_eval(g_grid, g_vals, [t])[0])
    out = np.zeros(len(time))
    died = (time <= t) & (event == 1)
    alive = time > t
    with np.errstate(divide="ignore", invalid="ignore"):
        out[died] = np.where(g_left[died] > 0, surv_t[died] ** 2 / g_left[died], 0.0)
        if g_t > 0:
            out[alive] = (1.0 - surv_t[alive]) ** 2 / g_t
    return out


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2.0)


def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    vals = np.empty(m)
    vals[order] = np.clip(ranked, 0, 1)
    q[ok] = vals
    return q


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
@dataclass
class SurvivalFinding:
    """One issue found by :class:`SurvivalDiagnostics`."""

    kind: str
    severity: str  # "error" | "warning" | "info"
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class SurvivalReport:
    """Result of :meth:`SurvivalDiagnostics.fit`.

    Attributes
    ----------
    n, n_events, censoring_rate:
        Sample size, observed events, share censored.
    discrimination:
        ``{"harrell_c": {...}, "uno_c": {...}}`` -- each with ``estimate``,
        ``ci_low``, ``ci_high``, ``se``, ``p_value`` (one-sided vs 0.5) and
        ``comparable_pairs`` (Harrell only). Empty without ``risk``.
    censoring:
        ``censoring_rate``, ``comparable_pair_share``, ``censoring_c`` (risk vs
        censoring) with CI, and ``informative`` flag.
    time_metrics:
        One row per evaluation time: ``time``, ``at_risk``, ``events_by_t``,
        ``censor_survival`` (G(t)), ``brier``, ``brier_km`` (null), ``skill``,
        ``skill_ci_low``, ``skill_ci_high``, ``mean_pred_event``,
        ``km_event`` (overall observed event probability), ``calib_chi2``,
        ``calib_df``, ``calib_p``. Empty without ``surv_prob``.
    integrated_brier, integrated_brier_km:
        Trapezoid-integrated Brier over ``times`` (divided by the time span).
    calibration:
        One row per (time, group) with ``pred``, ``obs``, ``obs_se``, ``n``.
    groups:
        Per-group Harrell C with CI, ``c_rest``, ``p_value`` (group below
        rest), ``q_value`` (BH) and ``weak`` flag.
    findings:
        List of :class:`SurvivalFinding`.
    """

    n: int
    n_events: int
    censoring_rate: float
    discrimination: dict[str, dict[str, float]]
    censoring: dict[str, Any]
    time_metrics: pd.DataFrame
    integrated_brier: float | None
    integrated_brier_km: float | None
    calibration: pd.DataFrame
    groups: pd.DataFrame
    findings: list[SurvivalFinding]

    @property
    def ok(self) -> bool:
        return not any(f.severity == "error" for f in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            {
                "n": self.n,
                "n_events": self.n_events,
                "censoring_rate": self.censoring_rate,
                "discrimination": self.discrimination,
                "censoring": self.censoring,
                "time_metrics": self.time_metrics.to_dict(orient="records"),
                "integrated_brier": self.integrated_brier,
                "integrated_brier_km": self.integrated_brier_km,
                "calibration": self.calibration.to_dict(orient="records"),
                "groups": self.groups.to_dict(orient="records"),
                "findings": [f.to_dict() for f in self.findings],
                "ok": self.ok,
            }
        )

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def summary(self) -> str:
        lines = [
            f"Survival diagnostics: n={self.n}, events={self.n_events}, "
            f"censored={self.censoring_rate:.1%}"
        ]
        for name, d in self.discrimination.items():
            lines.append(
                f"  {name}: {d['estimate']:.3f} [{d['ci_low']:.3f}, {d['ci_high']:.3f}]"
                f" p(vs 0.5)={d['p_value']:.3g}"
            )
        if self.censoring.get("censoring_c") is not None:
            lines.append(f"  risk vs censoring C: {self.censoring['censoring_c']:.3f}")
        if len(self.time_metrics):
            for _, r in self.time_metrics.iterrows():
                lines.append(
                    f"  t={r['time']:g}: Brier {r['brier']:.4f} (KM {r['brier_km']:.4f}, "
                    f"skill {r['skill']:+.3f}), pred {r['mean_pred_event']:.3f} vs "
                    f"KM {r['km_event']:.3f}, calib p={r['calib_p']:.3g}"
                )
        if self.integrated_brier is not None:
            lines.append(
                f"  integrated Brier {self.integrated_brier:.4f} "
                f"(KM null {self.integrated_brier_km:.4f})"
            )
        if self.findings:
            lines.append("Findings:")
            for f in self.findings:
                lines.append(f"  [{f.severity}] {f.kind}: {f.message}")
        else:
            lines.append("No findings.")
        lines.append(f"ok: {self.ok}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# diagnostics
# --------------------------------------------------------------------------- #
class SurvivalDiagnostics:
    """Evaluate survival-model predictions on censored data.

    Parameters
    ----------
    n_boot:
        Row-bootstrap resamples for CIs and tests (0 disables CIs/p-values).
    alpha:
        Significance level for findings and two-sided CIs (``1 - alpha``).
    n_calibration_groups:
        Quantile groups of predicted event probability per evaluation time.
    min_group_size:
        Smallest group (in ``groups=``) to score.
    min_censor_survival:
        Flag evaluation times where the censoring survivor ``G(t)`` is below
        this (IPCW weights become unstable).
    informative_censoring_margin:
        Flag informative censoring when the risk-vs-censoring C differs from
        0.5 significantly and by at least this margin.
    random_state:
        Seed for the bootstrap.
    """

    def __init__(
        self,
        *,
        n_boot: int = 200,
        alpha: float = 0.05,
        n_calibration_groups: int = 5,
        min_group_size: int = 30,
        min_censor_survival: float = 0.1,
        informative_censoring_margin: float = 0.05,
        random_state: int | None = 0,
    ) -> None:
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if n_boot < 0:
            raise ValueError("n_boot must be >= 0")
        if n_calibration_groups < 1:
            raise ValueError("n_calibration_groups must be >= 1")
        self.n_boot = int(n_boot)
        self.alpha = float(alpha)
        self.n_calibration_groups = int(n_calibration_groups)
        self.min_group_size = int(min_group_size)
        self.min_censor_survival = float(min_censor_survival)
        self.informative_censoring_margin = float(informative_censoring_margin)
        self.random_state = random_state

    # ------------------------------------------------------------------ #
    def fit(
        self,
        time,
        event,
        *,
        risk=None,
        surv_prob=None,
        times=None,
        tau: float | None = None,
        groups=None,
    ) -> SurvivalReport:
        """Score predictions.

        Parameters
        ----------
        time, event:
            Observed follow-up time (> = 0) and event indicator (1 event, 0 censored).
        risk:
            Risk score per row (higher = earlier event). If omitted and
            ``surv_prob`` is given, ``1 - surv_prob`` at the last time is used.
        surv_prob:
            Predicted survival probabilities, shape ``(n, len(times))``
            (a 1-D array is accepted with a single time).
        times:
            Evaluation times matching ``surv_prob`` columns (increasing).
        tau:
            Truncation time for Uno's C (default: largest observed event time).
        groups:
            Optional group label per row for weak-group analysis.
        """
        time = np.asarray(time, dtype=float).ravel()
        event = np.asarray(event).ravel()
        n = len(time)
        if n == 0:
            raise ValueError("time is empty")
        if len(event) != n:
            raise ValueError("time and event must have the same length")
        if not np.all(np.isfinite(time)) or np.any(time < 0):
            raise ValueError("time must be finite and non-negative")
        if not np.isin(event, [0, 1, True, False]).all():
            raise ValueError("event must be 0/1 (or boolean)")
        event = event.astype(int)

        sp = None
        if surv_prob is not None:
            if times is None:
                raise ValueError("times is required with surv_prob")
            times = np.atleast_1d(np.asarray(times, dtype=float))
            sp = np.asarray(surv_prob, dtype=float)
            if sp.ndim == 1:
                sp = sp.reshape(-1, 1)
            if sp.shape != (n, len(times)):
                raise ValueError(f"surv_prob must have shape ({n}, {len(times)}), got {sp.shape}")
            if np.any(np.diff(times) <= 0):
                raise ValueError("times must be strictly increasing")
            if not np.all(np.isfinite(sp)) or sp.min() < 0 or sp.max() > 1:
                raise ValueError("surv_prob must be finite probabilities in [0, 1]")
        elif times is not None:
            raise ValueError("times given without surv_prob")

        if risk is None and sp is not None:
            risk = 1.0 - sp[:, -1]
        if risk is not None:
            risk = np.asarray(risk, dtype=float).ravel()
            if len(risk) != n:
                raise ValueError("risk must have one value per row")
            if not np.all(np.isfinite(risk)):
                raise ValueError("risk must be finite")

        n_events = int(event.sum())
        cens_rate = float(1 - event.mean())
        findings: list[SurvivalFinding] = []
        rng = np.random.default_rng(self.random_state)
        boot_idx = [rng.integers(0, n, n) for _ in range(self.n_boot)]

        if n_events == 0:
            findings.append(
                SurvivalFinding("no_events", "error", "No observed events; nothing to evaluate.")
            )

        # ---------------- discrimination ---------------- #
        discrimination: dict[str, dict[str, float]] = {}
        censoring: dict[str, Any] = {"censoring_rate": cens_rate}
        if risk is not None and n_events > 0:
            if tau is None:
                tau = float(time[event == 1].max()) + 1e-12 * max(1.0, abs(time.max()))
            num, den = _concordance_counts(time, event, risk)
            total_pairs = n * (n - 1) / 2
            harrell = num / den if den > 0 else float("nan")
            uno = uno_c(time, event, risk, tau=tau)
            hb, ub = [], []
            for idx in boot_idx:
                hb.append(concordance_index(time[idx], event[idx], risk[idx]))
                ub.append(uno_c(time[idx], event[idx], risk[idx], tau=tau))
            discrimination["harrell_c"] = self._interval(harrell, hb)
            discrimination["harrell_c"]["comparable_pairs"] = float(den)
            discrimination["uno_c"] = self._interval(uno, ub)
            discrimination["uno_c"]["tau"] = float(tau)
            censoring["comparable_pair_share"] = float(den / total_pairs) if total_pairs else 0.0

            h = discrimination["harrell_c"]
            if np.isfinite(h["p_value"]) and h["p_value"] >= self.alpha:
                findings.append(
                    SurvivalFinding(
                        "no_discrimination",
                        "error",
                        f"Harrell's C {harrell:.3f} is not significantly above 0.5 "
                        f"(one-sided p={h['p_value']:.3g}).",
                        {"harrell_c": harrell, "p_value": h["p_value"]},
                    )
                )
            if np.isfinite(harrell) and harrell < 0.5 and h["ci_high"] < 0.5:
                findings.append(
                    SurvivalFinding(
                        "reversed_risk",
                        "error",
                        f"Harrell's C {harrell:.3f} is significantly below 0.5 -- the risk score "
                        "may be oriented backwards (higher should mean earlier event).",
                        {"harrell_c": harrell},
                    )
                )
            if np.isfinite(uno) and np.isfinite(harrell) and abs(uno - harrell) > 0.05:
                findings.append(
                    SurvivalFinding(
                        "harrell_uno_gap",
                        "warning",
                        f"Harrell's C ({harrell:.3f}) and Uno's C ({uno:.3f}) differ by "
                        f"{abs(uno - harrell):.3f}; Harrell's C depends on the censoring "
                        "pattern, so prefer Uno's.",
                        {"harrell_c": harrell, "uno_c": uno},
                    )
                )

            # risk vs censoring: treat censoring as the "event"
            if 0 < n_events < n:
                cflip = 1 - event
                cc = concordance_index(time, cflip, risk)
                cb = [concordance_index(time[i], cflip[i], risk[i]) for i in boot_idx]
                ci = self._interval(cc, cb, two_sided=True)
                informative = bool(
                    np.isfinite(ci["p_value"])
                    and ci["p_value"] < self.alpha
                    and abs(cc - 0.5) >= self.informative_censoring_margin
                )
                censoring.update(
                    {
                        "censoring_c": cc,
                        "censoring_c_ci": [ci["ci_low"], ci["ci_high"]],
                        "censoring_c_p": ci["p_value"],
                        "informative": informative,
                    }
                )
                if informative:
                    findings.append(
                        SurvivalFinding(
                            "informative_censoring",
                            "warning",
                            f"The risk score predicts censoring times (C={cc:.3f}, "
                            f"p={ci['p_value']:.3g}); IPCW metrics assume censoring is "
                            "independent of risk.",
                            {"censoring_c": cc},
                        )
                    )

        # ---------------- time-dependent ---------------- #
        time_rows: list[dict[str, Any]] = []
        calib_rows: list[dict[str, Any]] = []
        ibs = ibs_km = None
        if sp is not None:
            g_grid, g_vals = kaplan_meier(time, 1 - event)
            km_grid, km_vals = kaplan_meier(time, event)
            for k, t in enumerate(times):
                s_t = sp[:, k]
                km_t = float(_step_eval(km_grid, km_vals, [t])[0])
                g_t = float(_step_eval(g_grid, g_vals, [t])[0])
                b = _brier_ipcw(time, event, s_t, t, g_grid, g_vals)
                b0 = _brier_ipcw(time, event, np.full(n, km_t), t, g_grid, g_vals)
                brier, brier_km = float(b.mean()), float(b0.mean())
                skill = 1 - brier / brier_km if brier_km > 0 else float("nan")
                sk_boot = []
                for idx in boot_idx:
                    bk = b0[idx].mean()
                    if bk > 0:
                        sk_boot.append(1 - b[idx].mean() / bk)
                lo, hi = self._ci(sk_boot)
                pred_event = 1 - s_t
                chi2, df, calib_p, rows = self._calibration(time, event, pred_event, t)
                for r in rows:
                    r["time"] = float(t)
                calib_rows.extend(rows)
                time_rows.append(
                    {
                        "time": float(t),
                        "at_risk": int((time > t).sum()),
                        "events_by_t": int(((time <= t) & (event == 1)).sum()),
                        "censor_survival": g_t,
                        "brier": brier,
                        "brier_km": brier_km,
                        "skill": skill,
                        "skill_ci_low": lo,
                        "skill_ci_high": hi,
                        "mean_pred_event": float(pred_event.mean()),
                        "km_event": 1 - km_t,
                        "calib_chi2": chi2,
                        "calib_df": df,
                        "calib_p": calib_p,
                    }
                )
                if g_t < self.min_censor_survival:
                    findings.append(
                        SurvivalFinding(
                            "unstable_weights",
                            "warning",
                            f"At t={t:g} only {g_t:.1%} of rows remain uncensored (G(t)); "
                            "IPCW Brier/calibration there is unstable.",
                            {"time": float(t), "censor_survival": g_t},
                        )
                    )
                if np.isfinite(hi) and hi < 0:
                    findings.append(
                        SurvivalFinding(
                            "worse_than_km",
                            "error",
                            f"At t={t:g} the Brier score ({brier:.4f}) is significantly worse "
                            f"than the Kaplan-Meier null ({brier_km:.4f}).",
                            {"time": float(t), "skill": skill},
                        )
                    )
                if np.isfinite(calib_p) and calib_p < self.alpha:
                    findings.append(
                        SurvivalFinding(
                            "miscalibrated",
                            "error",
                            f"At t={t:g} predicted event probabilities are miscalibrated "
                            f"(chi2={chi2:.1f}, df={df}, p={calib_p:.3g}; mean predicted "
                            f"{pred_event.mean():.3f} vs Kaplan-Meier {1 - km_t:.3f}).",
                            {"time": float(t), "chi2": chi2, "p_value": calib_p},
                        )
                    )
            if len(times) >= 2:
                span = times[-1] - times[0]
                tm = pd.DataFrame(time_rows)
                ibs = float(_trapz(tm["brier"].to_numpy(), times) / span)
                ibs_km = float(_trapz(tm["brier_km"].to_numpy(), times) / span)

        # ---------------- groups ---------------- #
        group_df = pd.DataFrame(
            columns=[
                "group",
                "n",
                "events",
                "c",
                "ci_low",
                "ci_high",
                "c_rest",
                "p_value",
                "q_value",
                "weak",
            ]
        )
        if groups is not None and risk is not None and n_events > 0:
            group_df = self._groups(time, event, risk, groups, rng)
            for _, r in group_df[group_df["weak"]].iterrows():
                findings.append(
                    SurvivalFinding(
                        "weak_group",
                        "warning",
                        f"Group {r['group']!r}: C={r['c']:.3f} vs {r['c_rest']:.3f} for the rest "
                        f"(q={r['q_value']:.3g}).",
                        {"group": r["group"], "c": r["c"], "c_rest": r["c_rest"]},
                    )
                )

        return SurvivalReport(
            n=n,
            n_events=n_events,
            censoring_rate=cens_rate,
            discrimination=discrimination,
            censoring=censoring,
            time_metrics=pd.DataFrame(time_rows),
            integrated_brier=ibs,
            integrated_brier_km=ibs_km,
            calibration=pd.DataFrame(calib_rows),
            groups=group_df,
            findings=findings,
        )

    # ------------------------------------------------------------------ #
    def _ci(self, boots) -> tuple[float, float]:
        boots = np.asarray([b for b in boots if np.isfinite(b)], dtype=float)
        if len(boots) < 2:
            return float("nan"), float("nan")
        return (
            float(np.quantile(boots, self.alpha / 2)),
            float(np.quantile(boots, 1 - self.alpha / 2)),
        )

    def _interval(self, est: float, boots, *, two_sided: bool = False) -> dict[str, float]:
        lo, hi = self._ci(boots)
        b = np.asarray([x for x in boots if np.isfinite(x)], dtype=float)
        se = float(b.std(ddof=1)) if len(b) >= 2 else float("nan")
        if np.isfinite(se) and se > 0 and np.isfinite(est):
            z = (est - 0.5) / se
            p = float(2 * stats.norm.sf(abs(z))) if two_sided else float(stats.norm.sf(z))
        elif np.isfinite(se) and se == 0 and np.isfinite(est):
            p = 0.0 if (est != 0.5 and (two_sided or est > 0.5)) else 1.0
        else:
            p = float("nan")
        return {"estimate": float(est), "ci_low": lo, "ci_high": hi, "se": se, "p_value": p}

    def _calibration(self, time, event, pred_event, t):
        k = min(self.n_calibration_groups, len(np.unique(pred_event)))
        if k < 1:
            return float("nan"), 0, float("nan"), []
        ranks = pd.Series(pred_event).rank(method="first").to_numpy()
        bins = np.minimum((ranks - 1) * k // len(pred_event), k - 1).astype(int)
        chi2 = 0.0
        df = 0
        rows = []
        for g in range(k):
            m = bins == g
            s, var = _km_greenwood(time[m], event[m], t)
            obs = 1 - s
            pred = float(pred_event[m].mean())
            se = float(np.sqrt(var)) if np.isfinite(var) else float("nan")
            rows.append({"group": g, "n": int(m.sum()), "pred": pred, "obs": obs, "obs_se": se})
            if np.isfinite(var) and var > 0:
                chi2 += (obs - pred) ** 2 / var
                df += 1
        p = float(stats.chi2.sf(chi2, df)) if df > 0 else float("nan")
        return float(chi2), df, p, rows

    def _groups(self, time, event, risk, groups, rng) -> pd.DataFrame:
        labels = pd.Series(np.asarray(groups, dtype=object)).reset_index(drop=True)
        if len(labels) != len(time):
            raise ValueError("groups must have one value per row")
        rows = []
        for g in pd.unique(labels.dropna()):
            m = (labels == g).to_numpy()
            if m.sum() < self.min_group_size or event[m].sum() == 0 or (~m).sum() < 2:
                continue
            c_g = concordance_index(time[m], event[m], risk[m])
            c_r = concordance_index(time[~m], event[~m], risk[~m])
            gi, ri = np.flatnonzero(m), np.flatnonzero(~m)
            bg, br = [], []
            for _ in range(self.n_boot):
                a = rng.choice(gi, len(gi))
                b = rng.choice(ri, len(ri))
                bg.append(concordance_index(time[a], event[a], risk[a]))
                br.append(concordance_index(time[b], event[b], risk[b]))
            lo, hi = self._ci(bg)
            diff = np.asarray(bg) - np.asarray(br)
            diff = diff[np.isfinite(diff)]
            se = diff.std(ddof=1) if len(diff) >= 2 else float("nan")
            p = (
                float(stats.norm.cdf((c_g - c_r) / se))
                if np.isfinite(se) and se > 0
                else float("nan")
            )
            rows.append(
                {
                    "group": g,
                    "n": int(m.sum()),
                    "events": int(event[m].sum()),
                    "c": c_g,
                    "ci_low": lo,
                    "ci_high": hi,
                    "c_rest": c_r,
                    "p_value": p,
                }
            )
        df = pd.DataFrame(rows)
        if df.empty:
            return pd.DataFrame(
                columns=[
                    "group",
                    "n",
                    "events",
                    "c",
                    "ci_low",
                    "ci_high",
                    "c_rest",
                    "p_value",
                    "q_value",
                    "weak",
                ]
            )
        df["q_value"] = _bh(df["p_value"].to_numpy())
        df["weak"] = (df["q_value"] < self.alpha) & (df["c"] < df["c_rest"])
        return df.sort_values("p_value", na_position="last").reset_index(drop=True)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.bool_ | bool):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    return obj
