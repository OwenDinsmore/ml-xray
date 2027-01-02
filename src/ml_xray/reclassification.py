"""Does the new risk model actually improve on the old one? Reclassification audit.

When a risk model is replaced (a new feature, a new lab value, a retrain on a
richer dataset) the question is rarely "is the AUC higher?" alone. The usual
evidence for an incremental predictor is a set of paired comparisons on the
same evaluation rows, each with known pitfalls. :class:`Reclassification`
computes them together, with the checks that keep each one honest:

- **Discrimination.** DeLong's paired test of the AUC difference (the
  structural-component variance of DeLong, DeLong & Clarke-Pearson, 1988, in
  the midrank form of Sun & Xu, 2014), with a CI for each AUC and for the
  difference.
- **Reclassification across risk categories.** With clinical ``cutoffs``
  (e.g. ``(0.05, 0.20)``), the old x new category table split by outcome, the
  categorical net reclassification improvement (NRI; Pencina et al., 2008) as
  its event and non-event components (never only the sum, which hides which
  side moved), the continuous NRI (``NRI>0``, any upward move counts) and the
  integrated discrimination improvement (IDI, the change in discrimination
  slope) with Pencina's asymptotic tests and class-stratified bootstrap CIs.
- **Are the moves right?** Reclassification calibration (Cook & Ridker, 2009):
  for every populated old x new cell, the observed event rate against each
  model's mean prediction, summed into a Hosmer-Lemeshow-style statistic per
  model. Separately, for the rows the candidate moved *up* and *down* a
  category, whether the observed event rate (Wilson CI) agrees with the old or
  the new prediction — the rows where the models disagree are exactly where
  one of them must be wrong.
- **Proper scores.** Paired Brier-score and log-loss differences with
  z-tests. NRI and IDI can be positive for a *worse* model — a miscalibrated
  candidate that spreads its probabilities out gains NRI for free (Pepe, Kerr
  & Bansal; Hilden & Gerds, 2014) — so a significant NRI/IDI that neither the
  AUC nor either proper score backs is flagged ``nri_without_score_gain``.
- **For whom?** With ``groups``, the paired DeLong AUC difference within each
  group (BH-adjusted), flagging groups where the candidate discriminates
  significantly worse than the baseline.

All p-values of the primary tests share one Benjamini-Hochberg family. The
tool never trains anything; it only inspects predicted probabilities already
scored on an evaluation set.

Example
-------
>>> from ml_xray.reclassification import Reclassification
>>> report = Reclassification(cutoffs=(0.05, 0.20)).fit(
...     y_true, p_old, p_new, groups=X_eval["site"]
... )
>>> print(report.summary())
>>> report.auc, report.nri, report.tables["events"], report.cells
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

__all__ = [
    "Reclassification",
    "ReclassificationReport",
    "ReclassificationFinding",
    "delong_test",
    "nri",
    "idi",
    "risk_categories",
]

_EPS = 1e-15


# --------------------------------------------------------------------------- #
# Closed-form helpers
# --------------------------------------------------------------------------- #


def _midrank(x: np.ndarray) -> np.ndarray:
    """1-based midranks (ties share the average rank)."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=float)
    out[order] = ranks
    return out


def _delong_components(y: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """AUCs (k,) and DeLong covariance (k, k) for ``scores`` of shape (k, n)."""
    pos = y == 1
    m, n = int(pos.sum()), int((~pos).sum())
    if m < 2 or n < 2:
        raise ValueError("DeLong needs at least two positives and two negatives")
    k = scores.shape[0]
    v10 = np.empty((k, m))
    v01 = np.empty((k, n))
    aucs = np.empty(k)
    for r in range(k):
        x, z = scores[r, pos], scores[r, ~pos]
        tz = _midrank(np.concatenate([x, z]))
        tx, ty = _midrank(x), _midrank(z)
        aucs[r] = (tz[:m].sum() - m * (m + 1) / 2.0) / (m * n)
        v10[r] = (tz[:m] - tx) / n
        v01[r] = 1.0 - (tz[m:] - ty) / m
    s10 = np.atleast_2d(np.cov(v10))
    s01 = np.atleast_2d(np.cov(v01))
    return aucs, s10 / m + s01 / n


def delong_test(
    y_true: Sequence[int] | np.ndarray,
    proba_a: Sequence[float] | np.ndarray,
    proba_b: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired DeLong test of ``AUC(b) - AUC(a)`` on the same rows.

    Returns both AUCs with their standard errors, the difference, its CI and a
    two-sided p-value. Ties count one half, as in the Mann-Whitney AUC.
    """
    y = np.asarray(y_true).astype(int)
    s = np.vstack([np.asarray(proba_a, float), np.asarray(proba_b, float)])
    aucs, cov = _delong_components(y, s)
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    diff = float(aucs[1] - aucs[0])
    zc = norm.ppf(1 - alpha / 2)
    se = math.sqrt(max(var, 0.0))
    if se > 1e-12:
        p = float(2 * norm.sf(abs(diff) / se))
    else:
        p = 1.0 if abs(diff) < 1e-12 else 0.0
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "se_a": math.sqrt(max(cov[0, 0], 0.0)),
        "se_b": math.sqrt(max(cov[1, 1], 0.0)),
        "diff": diff,
        "se_diff": se,
        "lo": diff - zc * se,
        "hi": diff + zc * se,
        "p_value": p,
    }


def risk_categories(proba: Sequence[float] | np.ndarray, cutoffs: Sequence[float]) -> np.ndarray:
    """Category per row: 0 below ``cutoffs[0]``, ..., ``len(cutoffs)`` at/above the last."""
    return np.searchsorted(np.asarray(cutoffs, float), np.asarray(proba, float), side="right")


def _nri_parts(y: np.ndarray, move: np.ndarray) -> dict[str, float]:
    ev, ne = y == 1, y == 0
    ev_n, ne_n = int(ev.sum()), int(ne.sum())
    up_e = float(np.mean(move[ev] > 0)) if ev_n else np.nan
    dn_e = float(np.mean(move[ev] < 0)) if ev_n else np.nan
    up_n = float(np.mean(move[ne] > 0)) if ne_n else np.nan
    dn_n = float(np.mean(move[ne] < 0)) if ne_n else np.nan
    nri_e, nri_n = up_e - dn_e, dn_n - up_n
    # Pencina et al. (2008): events and non-events treated as independent samples.
    var_e = (up_e + dn_e - (up_e - dn_e) ** 2) / ev_n if ev_n else np.nan
    var_n = (up_n + dn_n - (dn_n - up_n) ** 2) / ne_n if ne_n else np.nan
    return {
        "event": nri_e,
        "nonevent": nri_n,
        "total": nri_e + nri_n,
        "se_event": math.sqrt(max(var_e, 0.0)),
        "se_nonevent": math.sqrt(max(var_n, 0.0)),
        "se_total": math.sqrt(max(var_e + var_n, 0.0)),
        "up_event": up_e,
        "down_event": dn_e,
        "up_nonevent": up_n,
        "down_nonevent": dn_n,
    }


def nri(
    y_true: Sequence[int] | np.ndarray,
    proba_old: Sequence[float] | np.ndarray,
    proba_new: Sequence[float] | np.ndarray,
    cutoffs: Sequence[float] | None = None,
) -> dict[str, float]:
    """Net reclassification improvement of ``proba_new`` over ``proba_old``.

    With ``cutoffs`` the categorical NRI (moves between risk categories);
    without, the continuous ``NRI>0`` (any increase counts as up). Returns the
    event and non-event components, the total, Pencina's standard errors and
    the up/down proportions.
    """
    y = np.asarray(y_true).astype(int)
    po, pn = np.asarray(proba_old, float), np.asarray(proba_new, float)
    if cutoffs is None:
        move = np.sign(pn - po)
    else:
        move = np.sign(risk_categories(pn, cutoffs) - risk_categories(po, cutoffs))
    return _nri_parts(y, move)


def idi(
    y_true: Sequence[int] | np.ndarray,
    proba_old: Sequence[float] | np.ndarray,
    proba_new: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Integrated discrimination improvement (change in discrimination slope).

    ``IDI = [mean(p_new|event) - mean(p_new|non-event)] - [same for p_old]``,
    with Pencina's standard error from the paired per-row changes.
    """
    y = np.asarray(y_true).astype(int)
    po, pn = np.asarray(proba_old, float), np.asarray(proba_new, float)
    ev, ne = y == 1, y == 0
    d = pn - po
    slope_old = po[ev].mean() - po[ne].mean()
    slope_new = pn[ev].mean() - pn[ne].mean()
    se = math.sqrt(d[ev].var(ddof=1) / ev.sum() + d[ne].var(ddof=1) / ne.sum())
    return {
        "idi": float(slope_new - slope_old),
        "slope_old": float(slope_old),
        "slope_new": float(slope_new),
        "se": se,
        "relative_idi": float((slope_new - slope_old) / slope_old) if slope_old else np.nan,
    }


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


def _wilson(k: float, n: float, alpha: float) -> tuple[float, float]:
    if n <= 0:
        return (np.nan, np.nan)
    z = norm.ppf(1 - alpha / 2)
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def _z_p(est: float, se: float) -> float:
    if not np.isfinite(est) or not np.isfinite(se):
        return np.nan
    if se <= 1e-12:
        return 1.0 if abs(est) < 1e-12 else 0.0
    return float(2 * norm.sf(abs(est) / se))


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, np.ndarray):
        return [_jsonable(v) for v in x.tolist()]
    return x


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


@dataclass
class ReclassificationFinding:
    """One flagged result. ``severity`` is ``"warning"`` or ``"info"``."""

    kind: str
    severity: str
    message: str
    q_value: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            {
                "kind": self.kind,
                "severity": self.severity,
                "message": self.message,
                "q_value": self.q_value,
                "details": self.details,
            }
        )


@dataclass
class ReclassificationReport:
    """Result of :meth:`Reclassification.fit`.

    Attributes
    ----------
    auc : DataFrame
        Rows ``baseline``, ``candidate`` and ``difference``: estimate, SE, CI;
        the difference row carries DeLong's p and q.
    nri : DataFrame
        Indexed by (``kind``, ``component``): kinds ``categorical`` (with
        cutoffs) and ``continuous``, components ``event`` / ``nonevent`` /
        ``total``; estimate, Pencina SE, bootstrap CI, p, q, up/down shares.
    idi : dict
        IDI, both discrimination slopes, SE, bootstrap CI, p and q.
    scores : DataFrame
        Brier and log loss per model and the paired difference (candidate
        minus baseline; negative is better), with CI, p, q and skill.
    tables : dict[str, DataFrame]
        Old x new category counts for ``events``, ``nonevents`` and ``all``.
    cells : DataFrame
        Reclassification calibration per populated cell: n, events, observed
        rate, mean baseline and candidate prediction.
    calibration : DataFrame
        Cook-Ridker chi-square per model over cells with ``min_cell_size`` rows.
    reclassified : DataFrame
        Rows moved ``up`` / ``down`` a category: observed rate with Wilson CI
        against each model's mean prediction.
    groups : DataFrame or None
        Per-group paired DeLong AUC difference with q-values.
    findings : list[ReclassificationFinding]
    """

    n: int
    prevalence: float
    cutoffs: tuple[float, ...]
    auc: pd.DataFrame
    nri: pd.DataFrame
    idi: dict[str, Any]
    scores: pd.DataFrame
    tables: dict[str, pd.DataFrame]
    cells: pd.DataFrame
    calibration: pd.DataFrame
    reclassified: pd.DataFrame
    groups: pd.DataFrame | None
    findings: list[ReclassificationFinding]
    alpha: float = 0.05

    @property
    def verdict(self) -> str:
        """``"improves"``, ``"worse"``, ``"mixed"``, ``"nri_only"`` or ``"no_difference"``.

        Based on the AUC and the two proper scores; ``"nri_only"`` means only
        NRI/IDI moved (see ``nri_without_score_gain``).
        """
        kinds = {f.kind for f in self.findings}
        better = {"auc_improved", "brier_improved", "log_loss_improved"} & kinds
        worse = {"auc_worse", "brier_worse", "log_loss_worse"} & kinds
        if better and worse:
            return "mixed"
        if worse:
            return "worse"
        if better:
            return "improves"
        if "nri_without_score_gain" in kinds:
            return "nri_only"
        return "no_difference"

    def summary(self) -> str:
        d = self.auc.loc["difference"]
        lines = [
            f"Reclassification audit: n={self.n}, prevalence={self.prevalence:.3f}, "
            f"cutoffs={list(self.cutoffs)}",
            f"  AUC baseline {self.auc.loc['baseline', 'estimate']:.3f} -> candidate "
            f"{self.auc.loc['candidate', 'estimate']:.3f} (diff {d['estimate']:+.3f}, "
            f"CI {d['lo']:+.3f}..{d['hi']:+.3f}, DeLong p={d['p_value']:.3g})",
        ]
        for kind in pd.unique(self.nri["kind"]):
            ev = self.nri.loc[(kind, "event"), "estimate"]
            ne = self.nri.loc[(kind, "nonevent"), "estimate"]
            tot = self.nri.loc[(kind, "total")]
            lines.append(
                f"  NRI {kind}: event {ev:+.3f}, non-event {ne:+.3f}, "
                f"total {tot['estimate']:+.3f} (p={tot['p_value']:.3g})"
            )
        lines.append(f"  IDI {self.idi['idi']:+.4f} (p={self.idi['p_value']:.3g})")
        for m in ("brier", "log_loss"):
            r = self.scores.loc[m]
            lines.append(
                f"  {m}: {r['baseline']:.4f} -> {r['candidate']:.4f} "
                f"(diff {r['difference']:+.4f}, p={r['p_value']:.3g})"
            )
        lines.append(f"  verdict: {self.verdict}")
        for f in self.findings:
            lines.append(f"  [{f.severity}] {f.kind}: {f.message}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        def frame(df: pd.DataFrame | None, index: bool = True) -> list[dict[str, Any]] | None:
            if df is None:
                return None
            out = df.reset_index() if index else df.reset_index(drop=True)
            return _jsonable(out.to_dict(orient="records"))

        return _jsonable(
            {
                "n": self.n,
                "prevalence": self.prevalence,
                "cutoffs": list(self.cutoffs),
                "verdict": self.verdict,
                "auc": frame(self.auc),
                "nri": frame(self.nri, index=False),
                "idi": self.idi,
                "scores": frame(self.scores),
                "tables": {k: frame(v) for k, v in self.tables.items()},
                "cells": frame(self.cells, index=False),
                "calibration": frame(self.calibration),
                "reclassified": frame(self.reclassified),
                "groups": frame(self.groups),
                "findings": [f.to_dict() for f in self.findings],
            }
        )

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def plot(self, y_true: Any, baseline: Any, candidate: Any, ax: Any = None) -> Any:
        """Baseline vs candidate risk by outcome with cutoff lines (needs ``matplotlib``)."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(5.5, 5.5))
        y = np.asarray(y_true).astype(int)
        po, pn = np.asarray(baseline, float), np.asarray(candidate, float)
        ax.scatter(po[y == 0], pn[y == 0], s=6, alpha=0.35, label="non-event")
        ax.scatter(po[y == 1], pn[y == 1], s=8, alpha=0.6, label="event")
        ax.plot([0, 1], [0, 1], color="grey", lw=0.8)
        for c in self.cutoffs:
            ax.axvline(c, color="grey", ls=":", lw=0.8)
            ax.axhline(c, color="grey", ls=":", lw=0.8)
        ax.set_xlabel("baseline risk")
        ax.set_ylabel("candidate risk")
        ax.set_title(f"Reclassification ({self.verdict})")
        ax.legend(loc="upper left")
        return ax


# --------------------------------------------------------------------------- #
# Analyzer
# --------------------------------------------------------------------------- #


class Reclassification:
    """Paired audit of a candidate risk model against a baseline on the same rows.

    Parameters
    ----------
    cutoffs : sequence of float or None
        Risk-category boundaries in (0, 1), e.g. ``(0.05, 0.20)``. With
        ``None`` only the continuous NRI is computed and the table / cell
        sections are empty.
    n_boot : int
        Class-stratified bootstrap replicates for the NRI / IDI CIs.
    alpha : float
        Test level, ``1 - alpha`` CI coverage and the BH q threshold.
    min_cell_size : int
        Old x new cells (and moved-up / moved-down subsets) with fewer rows are
        not tested for calibration.
    min_group_events : int
        Groups with fewer events or non-events are skipped.
    random_state : int or None
    """

    def __init__(
        self,
        cutoffs: Sequence[float] | None = (0.05, 0.20),
        *,
        n_boot: int = 1000,
        alpha: float = 0.05,
        min_cell_size: int = 20,
        min_group_events: int = 10,
        random_state: int | None = 0,
    ) -> None:
        if cutoffs is not None:
            c = tuple(float(x) for x in cutoffs)
            if not c or any(not 0 < x < 1 for x in c) or list(c) != sorted(set(c)):
                raise ValueError("cutoffs must be strictly increasing values in (0, 1)")
            self.cutoffs: tuple[float, ...] = c
        else:
            self.cutoffs = ()
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if n_boot < 1:
            raise ValueError("n_boot must be >= 1")
        self.n_boot = int(n_boot)
        self.alpha = float(alpha)
        self.min_cell_size = int(min_cell_size)
        self.min_group_events = int(min_group_events)
        self.random_state = random_state

    # ------------------------------------------------------------------ #
    @staticmethod
    def _proba(p: Any, n: int, name: str) -> np.ndarray:
        a = np.asarray(p, dtype=float)
        if a.ndim == 2 and a.shape[1] == 2:
            a = a[:, 1]
        if a.ndim != 1 or len(a) != n:
            raise ValueError(f"{name} must be 1-D probabilities with one value per row")
        if not np.all(np.isfinite(a)) or a.min() < 0 or a.max() > 1:
            raise ValueError(f"{name} must be finite probabilities in [0, 1]")
        return a

    @staticmethod
    def _labels(y_true: Any, pos_label: Any) -> np.ndarray:
        y = np.asarray(y_true)
        if y.ndim != 1:
            raise ValueError("y_true must be 1-D")
        if pos_label is not None:
            return (y == pos_label).astype(int)
        vals = set(pd.unique(y).tolist())
        if not vals <= {0, 1}:
            raise ValueError("y_true must be binary 0/1 (or pass pos_label)")
        return y.astype(int)

    def fit(
        self,
        y_true: Any,
        baseline: Any,
        candidate: Any,
        *,
        groups: Any = None,
        pos_label: Any = None,
    ) -> ReclassificationReport:
        """Compare ``candidate`` against ``baseline`` probabilities on the same rows."""
        y = self._labels(y_true, pos_label)
        n = len(y)
        po = self._proba(baseline, n, "baseline")
        pn = self._proba(candidate, n, "candidate")
        n_ev = int(y.sum())
        if n_ev < 2 or n - n_ev < 2:
            raise ValueError("need at least two events and two non-events")
        a = self.alpha
        zc = norm.ppf(1 - a / 2)
        rng = np.random.default_rng(self.random_state)

        # Discrimination ---------------------------------------------------
        dl = delong_test(y, po, pn, alpha=a)
        auc = pd.DataFrame(
            {
                "estimate": [dl["auc_a"], dl["auc_b"], dl["diff"]],
                "se": [dl["se_a"], dl["se_b"], dl["se_diff"]],
                "lo": [dl["auc_a"] - zc * dl["se_a"], dl["auc_b"] - zc * dl["se_b"], dl["lo"]],
                "hi": [dl["auc_a"] + zc * dl["se_a"], dl["auc_b"] + zc * dl["se_b"], dl["hi"]],
                "p_value": [np.nan, np.nan, dl["p_value"]],
            },
            index=pd.Index(["baseline", "candidate", "difference"], name="model"),
        )

        # Reclassification (NRI / IDI) with class-stratified bootstrap -------
        cat_o = risk_categories(po, self.cutoffs) if self.cutoffs else None
        cat_n = risk_categories(pn, self.cutoffs) if self.cutoffs else None
        moves: dict[str, np.ndarray] = {}
        if cat_o is not None and cat_n is not None:
            moves["categorical"] = np.sign(cat_n - cat_o).astype(float)
        moves["continuous"] = np.sign(pn - po)
        boot = self._bootstrap(y, po, pn, moves, rng)
        lo_q, hi_q = 100 * a / 2, 100 * (1 - a / 2)

        nri_rows = []
        for kind, mv in moves.items():
            parts = _nri_parts(y, mv)
            for comp in ("event", "nonevent", "total"):
                est, se = parts[comp], parts[f"se_{comp}"]
                b = boot[f"{kind}_{comp}"]
                side = {"event": "event", "nonevent": "nonevent"}.get(comp)
                nri_rows.append(
                    {
                        "kind": kind,
                        "component": comp,
                        "estimate": est,
                        "se": se,
                        "lo": float(np.percentile(b, lo_q)),
                        "hi": float(np.percentile(b, hi_q)),
                        "p_value": _z_p(est, se),
                        "up_share": parts[f"up_{side}"] if side else np.nan,
                        "down_share": parts[f"down_{side}"] if side else np.nan,
                    }
                )
        nri_df = pd.DataFrame(nri_rows)
        nri_df.index = pd.MultiIndex.from_frame(
            nri_df[["kind", "component"]], names=["kind_", "component_"]
        )

        idi_d: dict[str, Any] = idi(y, po, pn)
        idi_d["lo"] = float(np.percentile(boot["idi"], lo_q))
        idi_d["hi"] = float(np.percentile(boot["idi"], hi_q))
        idi_d["p_value"] = _z_p(idi_d["idi"], idi_d["se"])

        # Proper scores ----------------------------------------------------
        po_c, pn_c = np.clip(po, _EPS, 1 - _EPS), np.clip(pn, _EPS, 1 - _EPS)
        losses = {
            "brier": ((po - y) ** 2, (pn - y) ** 2),
            "log_loss": (
                -(y * np.log(po_c) + (1 - y) * np.log(1 - po_c)),
                -(y * np.log(pn_c) + (1 - y) * np.log(1 - pn_c)),
            ),
        }
        scores_rows = {}
        for name, (l_old, l_new) in losses.items():
            d = l_new - l_old
            se = float(d.std(ddof=1) / math.sqrt(n))
            est = float(d.mean())
            scores_rows[name] = {
                "baseline": float(l_old.mean()),
                "candidate": float(l_new.mean()),
                "difference": est,
                "se": se,
                "lo": est - zc * se,
                "hi": est + zc * se,
                "p_value": _z_p(est, se),
                "skill": float(1 - l_new.mean() / l_old.mean()) if l_old.mean() > 0 else np.nan,
            }
        scores = pd.DataFrame.from_dict(scores_rows, orient="index")
        scores.index.name = "score"

        # Tables, cells, calibration ----------------------------------------
        tables, cells, calib, reclass = self._cells(y, po, pn, cat_o, cat_n)

        # Groups -----------------------------------------------------------
        groups_df = self._groups(y, po, pn, groups) if groups is not None else None

        # One BH family ------------------------------------------------------
        fam: list[tuple[str, float]] = [("auc", dl["p_value"])]
        for kind, comp in nri_df.index:
            fam.append((f"nri:{kind}:{comp}", nri_df.loc[(kind, comp), "p_value"]))
        fam.append(("idi", idi_d["p_value"]))
        for name in scores.index:
            fam.append((f"score:{name}", scores.loc[name, "p_value"]))
        for m in calib.index:
            fam.append((f"calib:{m}", calib.loc[m, "p_value"]))
        for i in reclass.index:
            fam.append((f"reclass:{i}:baseline", reclass.loc[i, "p_baseline"]))
            fam.append((f"reclass:{i}:candidate", reclass.loc[i, "p_candidate"]))
        if groups_df is not None:
            for g in groups_df.index:
                fam.append((f"group:{g}", groups_df.loc[g, "p_value"]))
        qs = _bh(np.array([p for _, p in fam], dtype=float))
        qmap = dict(zip([k for k, _ in fam], qs))

        auc["q_value"] = [np.nan, np.nan, qmap["auc"]]
        nri_df["q_value"] = [qmap[f"nri:{k}:{c}"] for k, c in nri_df.index]
        idi_d["q_value"] = qmap["idi"]
        scores["q_value"] = [qmap[f"score:{s}"] for s in scores.index]
        if len(calib):
            calib["q_value"] = [qmap[f"calib:{m}"] for m in calib.index]
        if len(reclass):
            reclass["q_baseline"] = [qmap[f"reclass:{i}:baseline"] for i in reclass.index]
            reclass["q_candidate"] = [qmap[f"reclass:{i}:candidate"] for i in reclass.index]
        if groups_df is not None and len(groups_df):
            groups_df["q_value"] = [qmap[f"group:{g}"] for g in groups_df.index]

        findings = self._findings(auc, nri_df, idi_d, scores, calib, reclass, groups_df)
        return ReclassificationReport(
            n=n,
            prevalence=float(y.mean()),
            cutoffs=self.cutoffs,
            auc=auc,
            nri=nri_df,
            idi=idi_d,
            scores=scores,
            tables=tables,
            cells=cells,
            calibration=calib,
            reclassified=reclass,
            groups=groups_df,
            findings=findings,
            alpha=a,
        )

    # ------------------------------------------------------------------ #
    def _bootstrap(
        self,
        y: np.ndarray,
        po: np.ndarray,
        pn: np.ndarray,
        moves: dict[str, np.ndarray],
        rng: np.random.Generator,
    ) -> dict[str, np.ndarray]:
        """Class-stratified bootstrap of the NRI components and the IDI."""
        ev_idx, ne_idx = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        B = self.n_boot
        out: dict[str, np.ndarray] = {"idi": np.empty(B)}
        for kind in moves:
            for comp in ("event", "nonevent", "total"):
                out[f"{kind}_{comp}"] = np.empty(B)
        for b in range(B):
            e = ev_idx[rng.integers(0, len(ev_idx), len(ev_idx))]
            z = ne_idx[rng.integers(0, len(ne_idx), len(ne_idx))]
            for kind, mv in moves.items():
                ce = float(mv[e].mean())
                cn = -float(mv[z].mean())
                out[f"{kind}_event"][b] = ce
                out[f"{kind}_nonevent"][b] = cn
                out[f"{kind}_total"][b] = ce + cn
            out["idi"][b] = (pn[e].mean() - pn[z].mean()) - (po[e].mean() - po[z].mean())
        return out

    def _category_labels(self) -> list[str]:
        c = self.cutoffs
        labs = [f"<{c[0]:g}"]
        labs += [f"{c[i]:g}-{c[i + 1]:g}" for i in range(len(c) - 1)]
        labs.append(f">={c[-1]:g}")
        return labs

    def _cells(
        self,
        y: np.ndarray,
        po: np.ndarray,
        pn: np.ndarray,
        cat_o: np.ndarray | None,
        cat_n: np.ndarray | None,
    ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        if cat_o is None or cat_n is None:
            return {}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        a = self.alpha
        labs = self._category_labels()
        k = len(labs)

        def table(mask: np.ndarray) -> pd.DataFrame:
            t = np.zeros((k, k), dtype=int)
            np.add.at(t, (cat_o[mask], cat_n[mask]), 1)
            return pd.DataFrame(
                t,
                index=pd.Index(labs, name="baseline"),
                columns=pd.Index(labs, name="candidate"),
            )

        tables = {
            "events": table(y == 1),
            "nonevents": table(y == 0),
            "all": table(np.ones(len(y), dtype=bool)),
        }

        rows = []
        for i in range(k):
            for j in range(k):
                m = (cat_o == i) & (cat_n == j)
                cnt = int(m.sum())
                if cnt == 0:
                    continue
                rows.append(
                    {
                        "baseline_cat": labs[i],
                        "candidate_cat": labs[j],
                        "n": cnt,
                        "events": int(y[m].sum()),
                        "observed": float(y[m].mean()),
                        "mean_baseline": float(po[m].mean()),
                        "mean_candidate": float(pn[m].mean()),
                        "tested": cnt >= self.min_cell_size,
                    }
                )
        cells = pd.DataFrame(rows)

        # Cook & Ridker (2009) reclassification calibration statistic.
        calib_rows = {}
        tested = cells[cells["tested"]]
        if len(tested):
            for model, col in (("baseline", "mean_baseline"), ("candidate", "mean_candidate")):
                pbar = tested[col].clip(1e-6, 1 - 1e-6)
                terms = tested["n"] * (tested["observed"] - pbar) ** 2 / (pbar * (1 - pbar))
                stat = float(terms.sum())
                df = max(len(tested) - 2, 1)
                calib_rows[model] = {
                    "chi2": stat,
                    "df": df,
                    "cells": len(tested),
                    "p_value": float(chi2.sf(stat, df)),
                }
        calib = pd.DataFrame.from_dict(calib_rows, orient="index")
        if len(calib):
            calib.index.name = "model"

        rec_rows = {}
        for name, m in (("up", cat_n > cat_o), ("down", cat_n < cat_o)):
            cnt = int(m.sum())
            if cnt < self.min_cell_size:
                continue
            ev = float(y[m].sum())
            obs = ev / cnt
            lo, hi = _wilson(ev, cnt, a)
            mb, mc = float(po[m].mean()), float(pn[m].mean())
            # Test "observed rate = mean prediction" with the Poisson-binomial
            # variance implied by that model's own row probabilities.
            sb = math.sqrt(float((po[m] * (1 - po[m])).sum())) / cnt
            sc = math.sqrt(float((pn[m] * (1 - pn[m])).sum())) / cnt
            rec_rows[name] = {
                "n": cnt,
                "events": int(ev),
                "observed": obs,
                "lo": lo,
                "hi": hi,
                "mean_baseline": mb,
                "mean_candidate": mc,
                "p_baseline": _z_p(obs - mb, sb),
                "p_candidate": _z_p(obs - mc, sc),
                "closer": "candidate" if abs(obs - mc) < abs(obs - mb) else "baseline",
            }
        reclass = pd.DataFrame.from_dict(rec_rows, orient="index")
        if len(reclass):
            reclass.index.name = "direction"
        return tables, cells, calib, reclass

    def _groups(self, y: np.ndarray, po: np.ndarray, pn: np.ndarray, groups: Any) -> pd.DataFrame:
        g = np.asarray(groups)
        if g.ndim != 1 or len(g) != len(y):
            raise ValueError("groups must have one value per row")
        rows = {}
        for level in pd.unique(g):
            m = g == level
            ne, nn = int(y[m].sum()), int((1 - y[m]).sum())
            if ne < self.min_group_events or nn < self.min_group_events:
                continue
            dl = delong_test(y[m], po[m], pn[m], alpha=self.alpha)
            rows[level] = {
                "n": int(m.sum()),
                "events": ne,
                "auc_baseline": dl["auc_a"],
                "auc_candidate": dl["auc_b"],
                "diff": dl["diff"],
                "lo": dl["lo"],
                "hi": dl["hi"],
                "p_value": dl["p_value"],
            }
        out = pd.DataFrame.from_dict(rows, orient="index")
        if len(out):
            out.index.name = "group"
        return out

    def _findings(
        self,
        auc: pd.DataFrame,
        nri_df: pd.DataFrame,
        idi_d: dict[str, Any],
        scores: pd.DataFrame,
        calib: pd.DataFrame,
        reclass: pd.DataFrame,
        groups_df: pd.DataFrame | None,
    ) -> list[ReclassificationFinding]:
        a = self.alpha
        out: list[ReclassificationFinding] = []
        d = auc.loc["difference"]
        auc_better = bool(d["q_value"] <= a and d["estimate"] > 0)
        if d["q_value"] <= a:
            good = d["estimate"] > 0
            out.append(
                ReclassificationFinding(
                    "auc_improved" if good else "auc_worse",
                    "info" if good else "warning",
                    f"AUC {auc.loc['baseline', 'estimate']:.3f} -> "
                    f"{auc.loc['candidate', 'estimate']:.3f} ({d['estimate']:+.3f}, "
                    f"CI {d['lo']:+.3f}..{d['hi']:+.3f}, DeLong)",
                    float(d["q_value"]),
                    {"diff": d["estimate"], "lo": d["lo"], "hi": d["hi"]},
                )
            )
        score_better = False
        for name in scores.index:
            r = scores.loc[name]
            if r["q_value"] <= a:
                good = bool(r["difference"] < 0)
                score_better |= good
                out.append(
                    ReclassificationFinding(
                        f"{name}_{'improved' if good else 'worse'}",
                        "info" if good else "warning",
                        f"{name} {r['baseline']:.4f} -> {r['candidate']:.4f} "
                        f"({r['difference']:+.4f}, skill {r['skill']:+.1%})",
                        float(r["q_value"]),
                        {"difference": r["difference"], "lo": r["lo"], "hi": r["hi"]},
                    )
                )
        nri_sig = []
        for kind, comp in nri_df.index:
            r = nri_df.loc[(kind, comp)]
            if comp == "total" or r["q_value"] > a:
                continue
            side = "events" if comp == "event" else "non-events"
            good = r["estimate"] > 0
            if good:
                nri_sig.append(f"{kind} {comp} NRI")
            out.append(
                ReclassificationFinding(
                    f"nri_{comp}_{'gain' if good else 'loss'}",
                    "info" if good else "warning",
                    f"{kind} NRI for {side} {r['estimate']:+.3f} "
                    f"(up {r['up_share']:.1%}, down {r['down_share']:.1%})",
                    float(r["q_value"]),
                    {"kind": kind, "estimate": r["estimate"], "lo": r["lo"], "hi": r["hi"]},
                )
            )
        idi_sig = bool(idi_d["q_value"] <= a and idi_d["idi"] > 0)
        if (nri_sig or idi_sig) and not auc_better and not score_better:
            what = nri_sig + (["IDI"] if idi_sig else [])
            out.append(
                ReclassificationFinding(
                    "nri_without_score_gain",
                    "warning",
                    f"{', '.join(what)} positive but neither AUC nor Brier/log loss "
                    "improved significantly; NRI/IDI reward spreading probabilities out, "
                    "so check the candidate's calibration before crediting the gain",
                    None,
                    {"signals": what},
                )
            )
        for m in calib.index:
            r = calib.loc[m]
            if r["q_value"] <= a:
                out.append(
                    ReclassificationFinding(
                        "cells_miscalibrated",
                        "warning",
                        f"{m} predictions disagree with observed rates across the "
                        f"old x new cells (chi2 {r['chi2']:.1f} on {int(r['df'])} df)",
                        float(r["q_value"]),
                        {"model": m, "chi2": r["chi2"], "df": r["df"]},
                    )
                )
        for direction in reclass.index:
            r = reclass.loc[direction]
            for m in ("baseline", "candidate"):
                if r[f"q_{m}"] <= a:
                    out.append(
                        ReclassificationFinding(
                            "reclassified_miscalibrated",
                            "warning" if m == "candidate" else "info",
                            f"rows moved {direction} (n={int(r['n'])}): observed "
                            f"{r['observed']:.3f} (CI {r['lo']:.3f}..{r['hi']:.3f}) vs "
                            f"{m} mean {r[f'mean_{m}']:.3f}",
                            float(r[f"q_{m}"]),
                            {"direction": direction, "model": m},
                        )
                    )
        if groups_df is not None:
            for g in groups_df.index:
                r = groups_df.loc[g]
                if r["q_value"] <= a and r["diff"] < 0:
                    out.append(
                        ReclassificationFinding(
                            "group_auc_worse",
                            "warning",
                            f"group {g!r}: AUC {r['auc_baseline']:.3f} -> "
                            f"{r['auc_candidate']:.3f} ({r['diff']:+.3f})",
                            float(r["q_value"]),
                            {"group": g, "diff": r["diff"]},
                        )
                    )
        return out
