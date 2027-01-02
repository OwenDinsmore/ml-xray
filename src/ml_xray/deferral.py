"""Should the model hand cases to a human, and which ones?

Many models are deployed next to people: a triage model with a nurse, a fraud
model with an analyst, a moderation model with a reviewer. The usual question
"is the model better than the human?" is the wrong one. What matters is whether
the *team* beats either on its own, and whether the model's confidence knows
which cases to hand over. :class:`DeferralAudit` answers that from predictions
already collected on the same rows (the model's prediction and confidence, the
human's decision, the true label):

- **Who is better, really?** Model and human accuracy, the paired difference
  with a bootstrap CI and the exact McNemar test on the discordant rows.
- **Is there anything to gain?** The agreement table (both right, model only,
  human only, both wrong) and the *oracle* accuracy, the ceiling of any
  routing rule: a case is lost only when both get it wrong.
- **Does low confidence pick the right cases?** Among discordant rows, the
  probability that a human-only-correct case has lower model confidence than a
  model-only-correct case (AUC, with a one-sided Mann-Whitney p-value). At 0.5
  confidence is useless for routing, however well calibrated it is.
- **How much to defer?** The deferral curve: team accuracy when the least
  confident share ``r`` of cases goes to the human, against random deferral
  (a straight line between the two agents) and the oracle curve, with
  bootstrap bands.
- **What does a deferral policy actually buy?** The best threshold is picked
  on training folds and scored on held-out folds (cross-fitting), so the gain
  is not the in-sample maximum of a noisy curve. It is compared with the best
  single agent, net of an optional ``defer_cost`` per deferred case (in units
  of accuracy), with a paired bootstrap CI.
- **Where does the ranking flip?** With ``groups``, per-group accuracy of each
  agent with BH-adjusted McNemar tests and the team accuracy under the global
  policy, so a segment where the human should take every case stands out.
- **Does the human follow the model when it is wrong?** With
  ``advised=True`` (the human saw the model's output), over-reliance (human
  agrees with a wrong model), under-reliance (human overrides a right model)
  and override success.

The tool never trains anything; it only inspects predictions and outcomes.

Example
-------
>>> from ml_xray.deferral import DeferralAudit
>>> report = DeferralAudit(defer_cost=0.02).fit(
...     y_true, human_pred, model_proba=proba, groups=df["site"]
... )
>>> print(report.summary())
>>> report.curve, report.policy, report.by_group
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu, rankdata

__all__ = [
    "DeferralAudit",
    "DeferralReport",
    "DeferralFinding",
    "deferral_curve",
    "oracle_curve",
    "mcnemar_exact",
    "routing_auc",
]


# --------------------------------------------------------------------------- #
# Closed-form helpers
# --------------------------------------------------------------------------- #


def mcnemar_exact(model_correct: np.ndarray, human_correct: np.ndarray) -> float:
    """Exact two-sided McNemar p-value on the discordant rows (1.0 if none)."""
    m = np.asarray(model_correct, dtype=bool)
    h = np.asarray(human_correct, dtype=bool)
    b = int(np.sum(m & ~h))
    c = int(np.sum(~m & h))
    if b + c == 0:
        return 1.0
    return float(binomtest(c, b + c, 0.5).pvalue)


def _order(confidence: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Ascending confidence order with ties broken at random (not by row order)."""
    perm = rng.permutation(len(confidence))
    return perm[np.argsort(confidence[perm], kind="stable")]


def deferral_curve(
    model_correct: np.ndarray,
    human_correct: np.ndarray,
    confidence: np.ndarray,
    rates: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Team accuracy when the least-confident ``rate`` share of rows goes to the human."""
    m = np.asarray(model_correct, dtype=float)
    h = np.asarray(human_correct, dtype=float)
    n = len(m)
    rng = np.random.default_rng(0) if rng is None else rng
    order = _order(np.asarray(confidence, dtype=float), rng)
    ch = np.concatenate([[0.0], np.cumsum(h[order])])
    cm = np.concatenate([[0.0], np.cumsum(m[order])])
    k = np.rint(np.asarray(rates, dtype=float) * n).astype(int)
    return (ch[k] + cm[-1] - cm[k]) / n


def oracle_curve(
    model_correct: np.ndarray, human_correct: np.ndarray, rates: np.ndarray
) -> np.ndarray:
    """Best possible team accuracy at each deferral budget (defer human-only wins first)."""
    m = np.asarray(model_correct, dtype=bool)
    h = np.asarray(human_correct, dtype=bool)
    n = len(m)
    gain = int(np.sum(~m & h))
    k = np.rint(np.asarray(rates, dtype=float) * n).astype(int)
    return (m.sum() + np.minimum(k, gain)) / n


def routing_auc(
    model_correct: np.ndarray, human_correct: np.ndarray, confidence: np.ndarray
) -> tuple[float, float, int]:
    """AUC that low confidence ranks human-only wins below model-only wins.

    Returns ``(auc, one-sided p-value, n_discordant)``. Ties count one half.
    """
    m = np.asarray(model_correct, dtype=bool)
    h = np.asarray(human_correct, dtype=bool)
    c = np.asarray(confidence, dtype=float)
    hw = c[~m & h]
    mw = c[m & ~h]
    nd = len(hw) + len(mw)
    if len(hw) == 0 or len(mw) == 0:
        return float("nan"), float("nan"), nd
    r = rankdata(np.concatenate([hw, mw]))
    # P(conf_humanwin < conf_modelwin): rank-sum of the model-win group.
    u = r[len(hw) :].sum() - len(mw) * (len(mw) + 1) / 2
    auc = u / (len(hw) * len(mw))
    p = mannwhitneyu(hw, mw, alternative="less").pvalue
    return float(auc), float(p), nd


def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    q = p[ok]
    n = len(q)
    order = np.argsort(q)
    adj = q[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty(n)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


@dataclass
class DeferralFinding:
    """One flagged issue with the human-model team."""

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
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


@dataclass
class DeferralReport:
    """Result of :meth:`DeferralAudit.fit`."""

    n: int
    model_accuracy: float
    human_accuracy: float
    difference: float  # human - model
    difference_ci: tuple[float, float]
    mcnemar_pvalue: float
    agreement: pd.DataFrame
    oracle_accuracy: float
    curve: pd.DataFrame
    policy: dict[str, Any]
    routing_auc: float | None = None
    routing_pvalue: float | None = None
    n_discordant: int = 0
    by_group: pd.DataFrame | None = None
    reliance: dict[str, float] | None = None
    findings: list[DeferralFinding] = field(default_factory=list)
    verdict: str = ""

    def summary(self) -> str:
        lo, hi = self.difference_ci
        lines = [
            f"Deferral audit: n={self.n}",
            f"  model {self.model_accuracy:.3f}  human {self.human_accuracy:.3f}  "
            f"human-model {self.difference:+.3f} [{lo:+.3f}, {hi:+.3f}] "
            f"(McNemar p={self.mcnemar_pvalue:.2g})",
            f"  oracle team {self.oracle_accuracy:.3f}; {self.n_discordant} discordant rows",
        ]
        if self.routing_auc is not None and math.isfinite(self.routing_auc):
            lines.append(
                f"  routing AUC of low confidence {self.routing_auc:.3f} "
                f"(p={self.routing_pvalue:.2g})"
            )
        p = self.policy
        if p.get("available"):
            g = p["gain_ci"]
            lines.append(
                f"  cross-fitted policy: defer {p['defer_rate']:.1%}, team {p['accuracy']:.3f}, "
                f"utility {p['utility']:.3f} vs best single ({p['best_single']}) "
                f"{p['best_single_utility']:.3f}: gain {p['gain']:+.3f} [{g[0]:+.3f}, {g[1]:+.3f}]"
            )
        if self.reliance is not None:
            r = self.reliance
            lines.append(
                f"  reliance: over {r['over_reliance']:.1%}, under {r['under_reliance']:.1%}, "
                f"override success {r['override_success']:.1%}"
            )
        if self.by_group is not None:
            lines.append(f"  {len(self.by_group)} groups checked")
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
                "model_accuracy": self.model_accuracy,
                "human_accuracy": self.human_accuracy,
                "difference": self.difference,
                "difference_ci": list(self.difference_ci),
                "mcnemar_pvalue": self.mcnemar_pvalue,
                "oracle_accuracy": self.oracle_accuracy,
                "routing_auc": self.routing_auc,
                "routing_pvalue": self.routing_pvalue,
                "n_discordant": self.n_discordant,
                "agreement": frame(self.agreement),
                "curve": frame(self.curve),
                "policy": self.policy,
                "by_group": frame(self.by_group),
                "reliance": self.reliance,
                "findings": [f.to_dict() for f in self.findings],
                "verdict": self.verdict,
            }
        )

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)


# --------------------------------------------------------------------------- #
# Audit
# --------------------------------------------------------------------------- #


class DeferralAudit:
    """Audit a model-plus-human team from predictions on the same rows.

    Parameters
    ----------
    n_rates:
        Number of evenly spaced deferral rates in the curve (0 to 1 inclusive).
    defer_cost:
        Cost of sending one case to the human, in units of accuracy (0.02 means
        a deferral must buy two points of accuracy per hundred cases deferred).
    n_folds:
        Folds for cross-fitting the deferral threshold.
    n_boot:
        Bootstrap resamples for the CIs and curve bands.
    alpha:
        Significance level (CIs are ``1 - alpha``).
    min_group_size:
        Groups smaller than this are reported but never flagged.
    advised:
        ``True`` if the human saw the model's output before deciding; enables
        over-/under-reliance findings.
    random_state:
        Seed for tie-breaking, folds and bootstraps.
    """

    def __init__(
        self,
        n_rates: int = 21,
        defer_cost: float = 0.0,
        n_folds: int = 5,
        n_boot: int = 500,
        alpha: float = 0.05,
        min_group_size: int = 30,
        advised: bool = False,
        random_state: int | None = 0,
    ) -> None:
        if n_rates < 2:
            raise ValueError("n_rates must be at least 2")
        if defer_cost < 0:
            raise ValueError("defer_cost must be non-negative")
        if n_folds < 2:
            raise ValueError("n_folds must be at least 2")
        if n_boot < 1:
            raise ValueError("n_boot must be positive")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.n_rates = n_rates
        self.defer_cost = float(defer_cost)
        self.n_folds = n_folds
        self.n_boot = n_boot
        self.alpha = alpha
        self.min_group_size = min_group_size
        self.advised = advised
        self.random_state = random_state

    # ------------------------------------------------------------------ inputs
    @staticmethod
    def _model_from_proba(proba: np.ndarray, classes: Sequence[Any] | None):
        p = np.asarray(proba, dtype=float)
        if p.ndim == 1:
            if np.any((p < 0) | (p > 1)):
                raise ValueError("1-D model_proba must be probabilities in [0, 1]")
            labels = np.array([0, 1]) if classes is None else np.asarray(classes)
            if len(labels) != 2:
                raise ValueError("1-D model_proba needs exactly two classes")
            pred = np.where(p >= 0.5, labels[1], labels[0])
            return pred, np.maximum(p, 1 - p)
        if p.ndim != 2:
            raise ValueError("model_proba must be 1-D or 2-D")
        labels = np.arange(p.shape[1]) if classes is None else np.asarray(classes)
        if len(labels) != p.shape[1]:
            raise ValueError("classes must have one entry per model_proba column")
        return labels[np.argmax(p, axis=1)], p.max(axis=1)

    # ------------------------------------------------------------------ policy
    def _thresholds(self, conf: np.ndarray, rates: np.ndarray) -> np.ndarray:
        """Candidate thresholds: defer rows with confidence strictly below t."""
        s = np.sort(conf)
        k = np.rint(rates * len(s)).astype(int)
        t = np.empty(len(k))
        for i, kk in enumerate(k):
            t[i] = -np.inf if kk == 0 else (np.inf if kk >= len(s) else s[kk])
        return np.unique(t)

    def _best_threshold(self, m, h, conf, rates) -> float:
        best_t, best_u = -np.inf, -np.inf
        for t in self._thresholds(conf, rates):
            d = conf < t
            u = np.where(d, h, m).mean() - self.defer_cost * d.mean()
            if u > best_u + 1e-12:
                best_t, best_u = t, u
        return best_t

    def _policy(self, m, h, conf, rates, rng) -> tuple[dict[str, Any], np.ndarray]:
        n = len(m)
        folds = rng.permutation(n) % self.n_folds
        deferred = np.zeros(n, dtype=bool)
        for f in range(self.n_folds):
            test = folds == f
            t = self._best_threshold(m[~test], h[~test], conf[~test], rates)
            deferred[test] = conf[test] < t
        team = np.where(deferred, h, m).astype(float)
        row_u = team - self.defer_cost * deferred
        u_model = m.mean()
        u_human = h.mean() - self.defer_cost
        best = "model" if u_model >= u_human else "human"
        base = m.astype(float) if best == "model" else h.astype(float) - self.defer_cost
        diff = row_u - base
        boot = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(self.n_boot)])
        lo, hi = np.quantile(boot, [self.alpha / 2, 1 - self.alpha / 2])
        full_t = self._best_threshold(m, h, conf, rates)
        policy = {
            "available": True,
            "defer_rate": float(deferred.mean()),
            "accuracy": float(team.mean()),
            "utility": float(row_u.mean()),
            "best_single": best,
            "best_single_utility": float(max(u_model, u_human)),
            "gain": float(diff.mean()),
            "gain_ci": [float(lo), float(hi)],
            "threshold": float(full_t),
            "threshold_defer_rate": float(np.mean(conf < full_t)),
        }
        return policy, deferred

    # ------------------------------------------------------------------ main
    def fit(
        self,
        y_true: Sequence[Any] | np.ndarray,
        human_pred: Sequence[Any] | np.ndarray,
        model_pred: Sequence[Any] | np.ndarray | None = None,
        *,
        model_proba: np.ndarray | None = None,
        confidence: Sequence[float] | np.ndarray | None = None,
        classes: Sequence[Any] | None = None,
        groups: Sequence[Any] | np.ndarray | None = None,
    ) -> DeferralReport:
        """Audit the team.

        Give the model's output as ``model_pred`` (labels, with an optional
        ``confidence``) or as ``model_proba`` (1-D positive-class probability or
        an ``(n, k)`` matrix whose columns follow ``classes``). Without any
        confidence the deferral curve and policy are skipped.
        """
        y = np.asarray(y_true)
        hp = np.asarray(human_pred)
        n = len(y)
        if n == 0:
            raise ValueError("no rows")
        if len(hp) != n:
            raise ValueError("human_pred must have the same length as y_true")
        conf = None
        if model_proba is not None:
            if model_pred is not None:
                raise ValueError("pass model_pred or model_proba, not both")
            mp, conf = self._model_from_proba(model_proba, classes)
        elif model_pred is not None:
            mp = np.asarray(model_pred)
        else:
            raise ValueError("model_pred or model_proba is required")
        if len(mp) != n:
            raise ValueError("model predictions must have the same length as y_true")
        if confidence is not None:
            conf = np.asarray(confidence, dtype=float)
            if len(conf) != n:
                raise ValueError("confidence must have the same length as y_true")
        if conf is not None and not np.all(np.isfinite(conf)):
            raise ValueError("confidence must be finite")
        if pd.isna(pd.Series(y, dtype=object)).any():
            raise ValueError("y_true contains missing values")

        rng = np.random.default_rng(self.random_state)
        m = mp == y
        h = hp == y
        mf, hf = m.astype(float), h.astype(float)
        acc_m, acc_h = float(mf.mean()), float(hf.mean())
        d = hf - mf
        boot = np.array([d[rng.integers(0, n, n)].mean() for _ in range(self.n_boot)])
        diff_ci = tuple(float(x) for x in np.quantile(boot, [self.alpha / 2, 1 - self.alpha / 2]))
        p_mc = mcnemar_exact(m, h)

        cells = {
            "both_right": int(np.sum(m & h)),
            "model_only": int(np.sum(m & ~h)),
            "human_only": int(np.sum(~m & h)),
            "both_wrong": int(np.sum(~m & ~h)),
        }
        agreement = pd.DataFrame({"cell": list(cells), "n": list(cells.values())}).assign(
            share=lambda df: df["n"] / n
        )
        oracle = 1 - cells["both_wrong"] / n
        n_disc = cells["model_only"] + cells["human_only"]

        rates = np.linspace(0, 1, self.n_rates)
        curve = pd.DataFrame(
            {
                "defer_rate": rates,
                "random": acc_m + rates * (acc_h - acc_m),
                "oracle": oracle_curve(m, h, rates),
            }
        )
        r_auc = r_p = None
        policy: dict[str, Any] = {"available": False}
        deferred = None
        if conf is not None:
            curve["team"] = deferral_curve(m, h, conf, rates, rng)
            bands = np.empty((self.n_boot, len(rates)))
            for b in range(self.n_boot):
                idx = rng.integers(0, n, n)
                bands[b] = deferral_curve(m[idx], h[idx], conf[idx], rates, rng)
            curve["team_lo"] = np.quantile(bands, self.alpha / 2, axis=0)
            curve["team_hi"] = np.quantile(bands, 1 - self.alpha / 2, axis=0)
            curve["utility"] = curve["team"] - self.defer_cost * rates
            r_auc, r_p, _ = routing_auc(m, h, conf)
            policy, deferred = self._policy(m, h, conf, rates, rng)
            curve = curve[
                ["defer_rate", "team", "team_lo", "team_hi", "random", "oracle", "utility"]
            ]

        by_group = None
        if groups is not None:
            by_group = self._groups(np.asarray(groups), m, h, deferred, n)

        reliance = self._reliance(m, h, mp == hp)
        findings = self._findings(
            acc_m, acc_h, diff_ci, p_mc, oracle, n_disc, r_auc, r_p, policy, by_group, reliance
        )
        return DeferralReport(
            n=n,
            model_accuracy=acc_m,
            human_accuracy=acc_h,
            difference=acc_h - acc_m,
            difference_ci=diff_ci,
            mcnemar_pvalue=p_mc,
            agreement=agreement,
            oracle_accuracy=float(oracle),
            curve=curve,
            policy=policy,
            routing_auc=r_auc,
            routing_pvalue=r_p,
            n_discordant=n_disc,
            by_group=by_group,
            reliance=reliance,
            findings=findings,
            verdict=self._verdict(findings, policy),
        )

    # ------------------------------------------------------------------ parts
    def _groups(self, g, m, h, deferred, n) -> pd.DataFrame:
        if len(g) != n:
            raise ValueError("groups must have the same length as y_true")
        rows = []
        for key in pd.unique(g):
            sel = g == key
            gm, gh = m[sel], h[sel]
            row = {
                "group": key,
                "n": int(sel.sum()),
                "model_accuracy": float(gm.mean()),
                "human_accuracy": float(gh.mean()),
                "difference": float(gh.mean() - gm.mean()),
                "pvalue": mcnemar_exact(gm, gh),
            }
            if deferred is not None:
                gd = deferred[sel]
                row["defer_rate"] = float(gd.mean())
                row["team_accuracy"] = float(np.where(gd, gh, gm).mean())
            rows.append(row)
        df = pd.DataFrame(rows)
        df["pvalue_adj"] = _bh(df["pvalue"].to_numpy())
        df["better"] = np.where(
            df["pvalue_adj"] < self.alpha,
            np.where(df["difference"] > 0, "human", "model"),
            "tie",
        )
        return df.sort_values("difference", ascending=False, ignore_index=True)

    @staticmethod
    def _reliance(m, h, agree) -> dict[str, float]:
        def rate(num, den):
            den = int(np.sum(den))
            return float(np.sum(num) / den) if den else float("nan")

        return {
            "agreement": float(np.mean(agree)),
            "over_reliance": rate(agree & ~m, ~m),  # followed a wrong model
            "under_reliance": rate(~agree & m, m),  # overrode a right model
            "override_success": rate(~agree & h, ~agree),
        }

    def _findings(
        self, acc_m, acc_h, diff_ci, p_mc, oracle, n_disc, r_auc, r_p, policy, by_group, rel
    ) -> list[DeferralFinding]:
        out: list[DeferralFinding] = []
        if p_mc < self.alpha:
            who = "human" if acc_h > acc_m else "model"
            out.append(
                DeferralFinding(
                    f"{who}_better",
                    "info",
                    f"the {who} is more accurate ({acc_h - acc_m:+.3f} human-model, "
                    f"CI [{diff_ci[0]:+.3f}, {diff_ci[1]:+.3f}], McNemar p={p_mc:.2g})",
                    {"difference": acc_h - acc_m, "pvalue": p_mc},
                )
            )
        best = max(acc_m, acc_h)
        if oracle - best < 0.01:
            out.append(
                DeferralFinding(
                    "no_headroom",
                    "warning",
                    f"oracle routing reaches only {oracle:.3f} vs {best:.3f} for the best agent: "
                    "the two make the same mistakes, so no deferral rule can help",
                    {"oracle": oracle, "best_single": best},
                )
            )
        if r_auc is not None and n_disc >= 20 and math.isfinite(r_auc):
            if r_p >= self.alpha:
                out.append(
                    DeferralFinding(
                        "confidence_uninformative",
                        "warning",
                        f"model confidence does not single out the cases the human gets right "
                        f"(routing AUC {r_auc:.3f}, p={r_p:.2g} over {n_disc} discordant rows)",
                        {"routing_auc": r_auc, "pvalue": r_p},
                    )
                )
        if policy.get("available"):
            lo, hi = policy["gain_ci"]
            who = policy["best_single"]
            if lo > 0:
                out.append(
                    DeferralFinding(
                        "deferral_helps",
                        "info",
                        f"deferring {policy['defer_rate']:.1%} of cases beats the {who} alone"
                        f" by {policy['gain']:+.3f} (CI [{lo:+.3f}, {hi:+.3f}], cross-fitted)",
                        {"gain": policy["gain"], "defer_rate": policy["defer_rate"]},
                    )
                )
            elif hi < 0:
                out.append(
                    DeferralFinding(
                        "deferral_hurts",
                        "error",
                        f"the learned deferral policy is worse than the {who} alone "
                        f"({policy['gain']:+.3f}, CI [{lo:+.3f}, {hi:+.3f}])",
                        {"gain": policy["gain"]},
                    )
                )
            else:
                out.append(
                    DeferralFinding(
                        "deferral_no_gain",
                        "warning",
                        f"no significant gain from deferral over the {policy['best_single']} alone "
                        f"({policy['gain']:+.3f}, CI [{lo:+.3f}, {hi:+.3f}])",
                        {"gain": policy["gain"]},
                    )
                )
        if by_group is not None:
            overall = "human" if acc_h > acc_m else "model"
            sel = by_group[
                (by_group["n"] >= self.min_group_size)
                & (by_group["better"] != "tie")
                & (by_group["better"] != overall)
            ]
            for _, r in sel.iterrows():
                out.append(
                    DeferralFinding(
                        "group_reversal",
                        "warning",
                        f"in group {r['group']!r} the {r['better']} is better "
                        f"({r['difference']:+.3f} human-model, adj. p={r['pvalue_adj']:.2g}), "
                        f"unlike overall",
                        {"group": r["group"], "difference": r["difference"]},
                    )
                )
        if self.advised and math.isfinite(rel["over_reliance"]) and rel["over_reliance"] > 0.5:
            out.append(
                DeferralFinding(
                    "over_reliance",
                    "warning",
                    f"the human agreed with the model on {rel['over_reliance']:.1%} of the cases "
                    "the model got wrong",
                    {"over_reliance": rel["over_reliance"]},
                )
            )
        return out

    @staticmethod
    def _verdict(findings: list[DeferralFinding], policy: dict[str, Any]) -> str:
        kinds = {f.kind for f in findings}
        if "deferral_helps" in kinds:
            return f"defer: send the {policy['defer_rate']:.0%} least confident cases to the human"
        if policy.get("available"):
            return f"no deferral: use the {policy['best_single']} alone"
        if "no_headroom" in kinds:
            return "no headroom: model and human fail on the same cases"
        return "no confidence given: deferral policy not evaluated"
