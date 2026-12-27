"""Evaluation from pairwise preferences (arena battles, A/B judgments, LLM judges).

:class:`PairwiseEval` takes one row per comparison -- the model shown in
position A, the model shown in position B and the verdict (``"a"``, ``"b"``
or ``"tie"``) -- optionally with the item (prompt) and the judge, and answers:

1. **Who is better, and by how much?** A Bradley-Terry fit (ties count as half
   a win for each side) with a joint **position effect**, on an Elo-like scale.
   Confidence intervals, rank intervals, ``P(best)`` and the pairwise
   ``P(i stronger than j)`` matrix come from a bootstrap of the battles
   (resampling whole items when ``item`` is given, so several battles on one
   prompt don't count as independent evidence).
2. **Are the ratings comparable at all?** Connectivity of the comparison
   graph: models in different components have never been compared, directly
   or through others, and their gap is not identified.
3. **Does one number per model describe the data?** Per pair, observed vs
   Bradley-Terry expected score (z with BH q-values), and **intransitive
   triads** (A beats B, B beats C, C beats A) in the observed head-to-heads,
   with the weakest edge's p-value.
4. **Is the judge biased or noisy?** The position effect (does the first
   shown answer win more at equal strength?), **order-swap consistency**
   (the same item and pair judged in both orders: does the verdict follow the
   answer or the slot?), and with several judges per item, **inter-judge
   agreement** (raw agreement, Fleiss' kappa) plus each judge's agreement
   with the leave-one-out majority of the others.

ml-xray never trains models: everything here works from recorded verdicts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..lint.base import Finding, Severity

__all__ = [
    "PairwiseEval",
    "PairwiseReport",
    "bradley_terry",
    "normalize_outcomes",
    "ELO_SCALE",
]

ELO_SCALE = 400.0 / np.log(10.0)  # Elo points per logit
_A_WORDS = frozenset({"a", "model_a", "left", "first", "1"})
_B_WORDS = frozenset({"b", "model_b", "right", "second", "2"})
_TIE_WORDS = frozenset(
    {"tie", "draw", "tie (bothbad)", "both_bad", "bothbad", "both_good", "equal", "0.5", "="}
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def normalize_outcomes(winner: Any, model_a: Any = None, model_b: Any = None) -> np.ndarray:
    """Map verdicts to the score of the model in position A (1, 0.5, 0, or NaN).

    Accepts numeric scores (1 / 0.5 / 0), the words ``a``/``b``/``tie`` (and
    common aliases such as ``model_a``, ``draw``, ``tie (bothbad)``), or the
    winning model's name when ``model_a`` / ``model_b`` are given. Anything
    else (including missing values) becomes NaN.
    """
    w = pd.Series(np.asarray(winner, dtype=object))
    out = np.full(len(w), np.nan)
    num = pd.to_numeric(w, errors="coerce").to_numpy(dtype=float)
    is_num = np.isin(num, (0.0, 0.5, 1.0))
    out[is_num] = num[is_num]
    names_a = None if model_a is None else np.asarray(model_a, dtype=object)
    names_b = None if model_b is None else np.asarray(model_b, dtype=object)
    for k in np.flatnonzero(~is_num):
        v = w.iat[k]
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        s = str(v).strip().lower()
        if s in _A_WORDS:
            out[k] = 1.0
        elif s in _B_WORDS:
            out[k] = 0.0
        elif s in _TIE_WORDS or s.startswith("tie"):
            out[k] = 0.5
        elif names_a is not None and str(v) == str(names_a[k]):
            out[k] = 1.0
        elif names_b is not None and str(v) == str(names_b[k]):
            out[k] = 0.0
    return out


def _bh(p: np.ndarray) -> np.ndarray:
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
    res = np.empty(m)
    res[order] = np.minimum(ranked, 1.0)
    q[ok] = res
    return q


def _fit_bt(
    ia: np.ndarray,
    ib: np.ndarray,
    s: np.ndarray,
    n: np.ndarray,
    k: int,
    position: bool,
    reg: float,
    init: np.ndarray | None = None,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Penalised Newton fit on aggregated (a, b, score, count) cells.

    Returns ``(params, covariance)`` where ``params`` holds ``k`` strengths
    (logits, summing to zero because of the ridge penalty) and, last, the
    position effect (0 when ``position`` is False).
    """
    p_dim = k + 1
    beta = np.zeros(p_dim) if init is None else init.copy()
    if not position:
        beta[-1] = 0.0
    pen = np.full(p_dim, reg)
    pen[-1] = 1e-8
    cov = np.full((p_dim, p_dim), np.nan)
    for _ in range(max_iter):
        eta = beta[ia] - beta[ib] + beta[-1]
        pr = 1.0 / (1.0 + np.exp(-eta))
        r = s - n * pr
        wgt = n * pr * (1.0 - pr)
        g = np.zeros(p_dim)
        np.add.at(g, ia, r)
        np.add.at(g, ib, -r)
        g[-1] = r.sum()
        g -= pen * beta
        h = np.zeros((p_dim, p_dim))
        np.add.at(h, (ia, ia), wgt)
        np.add.at(h, (ib, ib), wgt)
        np.add.at(h, (ia, ib), -wgt)
        np.add.at(h, (ib, ia), -wgt)
        h[-1, -1] = wgt.sum()
        ga = np.bincount(ia, weights=wgt, minlength=k) - np.bincount(ib, weights=wgt, minlength=k)
        h[:k, -1] = ga
        h[-1, :k] = ga
        h += np.diag(pen)
        if not position:
            h[-1, :] = 0.0
            h[:, -1] = 0.0
            h[-1, -1] = 1.0
            g[-1] = 0.0
        step = np.linalg.solve(h, g)
        # damp very large steps (near-separated data)
        big = np.max(np.abs(step))
        if big > 5.0:
            step *= 5.0 / big
        beta += step
        if big < tol:
            break
    try:
        cov = np.linalg.inv(h)
        # the ridge alone pins the mean strength, so its variance (~1/reg) leaks
        # into every model: report covariance of the centred strengths instead
        proj = np.eye(p_dim)
        proj[:k, :k] -= 1.0 / k
        cov = proj @ cov @ proj.T
        if not position:
            cov[-1, :] = 0.0
            cov[:, -1] = 0.0
    except np.linalg.LinAlgError:  # pragma: no cover - ridge keeps h PD
        pass
    return beta, cov


def _cells(
    ia: np.ndarray, ib: np.ndarray, score: np.ndarray, w: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cid = ia * k + ib
    n = np.bincount(cid, weights=w, minlength=k * k)
    s = np.bincount(cid, weights=w * score, minlength=k * k)
    keep = n > 0
    idx = np.flatnonzero(keep)
    return idx // k, idx % k, s[keep], n[keep]


def bradley_terry(
    model_a: Any,
    model_b: Any,
    winner: Any,
    *,
    position_effect: bool = True,
    reg: float = 1e-4,
    scale: str = "elo",
    base: float = 1000.0,
) -> pd.DataFrame:
    """Bradley-Terry ratings (ties = half a win) with an optional position effect.

    Returns a DataFrame indexed by model with ``rating`` and ``se`` (on the
    chosen ``scale``: ``"elo"`` points around ``base``, or raw ``"logit"``).
    The position effect is stored in ``DataFrame.attrs["position_effect"]``.
    """
    a = np.asarray(model_a, dtype=object).astype(str)
    b = np.asarray(model_b, dtype=object).astype(str)
    sc = normalize_outcomes(winner, a, b)
    ok = np.isfinite(sc) & (a != b)
    models = np.unique(np.concatenate([a[ok], b[ok]]))
    k = len(models)
    code = {m: i for i, m in enumerate(models)}
    ia = np.array([code[x] for x in a[ok]], dtype=int)
    ib = np.array([code[x] for x in b[ok]], dtype=int)
    ca, cb, s, n = _cells(ia, ib, sc[ok], np.ones(len(ia)), k)
    beta, cov = _fit_bt(ca, cb, s, n, k, position_effect, reg)
    mult = ELO_SCALE if scale == "elo" else 1.0
    off = base if scale == "elo" else 0.0
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    out = pd.DataFrame(
        {"rating": beta[:k] * mult + off, "se": se[:k] * mult}, index=pd.Index(models, name="model")
    )
    out.attrs["position_effect"] = float(beta[-1])
    out.attrs["position_effect_se"] = float(se[-1])
    return out


def _components(pairs: list[tuple[int, int]], k: int) -> list[list[int]]:
    parent = list(range(k))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    groups: dict[int, list[int]] = {}
    for i in range(k):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


def _fleiss(counts: np.ndarray) -> float:
    """Fleiss' kappa for items with a varying number of ratings (rows = items)."""
    m = counts.sum(axis=1)
    keep = m >= 2
    counts, m = counts[keep], m[keep]
    if len(m) == 0:
        return float("nan")
    p_i = ((counts**2).sum(axis=1) - m) / (m * (m - 1))
    p_bar = p_i.mean()
    p_k = counts.sum(axis=0) / m.sum()
    p_e = float((p_k**2).sum())
    if p_e >= 1.0:
        return float("nan")
    return float((p_bar - p_e) / (1.0 - p_e))


def _jsonable(v: Any) -> Any:
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, float) and np.isnan(v):
        return None
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
@dataclass
class PairwiseReport:
    """Result of :meth:`PairwiseEval.fit`.

    Attributes
    ----------
    models : pandas.DataFrame
        One row per model, best first: ``rating`` with bootstrap ``ci_low`` /
        ``ci_high``, ``se``, ``rank`` with ``rank_low`` / ``rank_high``,
        ``p_best``, ``n_battles``, ``win_rate`` / ``tie_rate`` /
        ``loss_rate``, ``score`` (wins + half ties, share), ``component``.
    win_matrix, count_matrix : pandas.DataFrame
        Observed score share of the row model against the column model (both
        positions pooled) and the number of battles behind each cell.
    expected_matrix : pandas.DataFrame
        Bradley-Terry win probability of row vs column at neutral position.
    p_stronger : pandas.DataFrame
        Bootstrap share of resamples in which the row model's strength
        exceeds the column model's.
    pairs : pandas.DataFrame
        Per compared pair: battles, observed and expected score of
        ``model_i``, ``z``, ``p_value``, ``q_value``.
    triads : pandas.DataFrame
        Intransitive cycles ``a > b > c > a`` in the observed head-to-heads
        with each edge's score share and the weakest edge's ``p_value``.
    position : dict
        Joint position effect (logit, SE, z, p), implied first-slot win
        probability at equal strength, and the raw first-slot score.
    consistency : dict
        Order-swap consistency (needs ``item``): pairs judged in both orders,
        share consistent, and among inconsistent pairs the share that sided
        with the same slot both times.
    agreement : dict
        Inter-judge agreement (needs ``item`` and ``judge``): items with 2+
        judges, raw agreement, Fleiss' kappa.
    judges : pandas.DataFrame
        Per judge: verdicts, tie rate, first-slot score, order-swap
        consistency and agreement with the leave-one-out majority.
    components : list of list of str
        Connected components of the comparison graph (largest first).
    findings : list of Finding
    """

    n_battles: int
    n_dropped: int
    scale: str
    models: pd.DataFrame
    win_matrix: pd.DataFrame
    count_matrix: pd.DataFrame
    expected_matrix: pd.DataFrame
    p_stronger: pd.DataFrame
    pairs: pd.DataFrame
    triads: pd.DataFrame
    position: dict[str, float]
    consistency: dict[str, float]
    agreement: dict[str, float]
    judges: pd.DataFrame
    components: list[list[str]]
    findings: list[Finding] = field(default_factory=list)

    def summary(self) -> str:
        top = self.models.iloc[0]
        txt = (
            f"{len(self.models)} models, {self.n_battles} battles; leader {top.name} "
            f"({top.rating:.1f} [{top.ci_low:.1f}, {top.ci_high:.1f}], P(best)={top.p_best:.2f})"
        )
        if np.isfinite(self.position.get("p_value", np.nan)):
            txt += (
                f"; first-slot win prob {self.position['first_slot_win_prob']:.3f} "
                f"(p={self.position['p_value']:.3g})"
            )
        return txt

    def to_dict(self) -> dict[str, Any]:
        def _df(df: pd.DataFrame, index: bool = False) -> list[dict[str, Any]]:
            d = df.reset_index() if index else df
            return [{k: _jsonable(v) for k, v in r.items()} for r in d.to_dict("records")]

        return {
            "n_battles": self.n_battles,
            "n_dropped": self.n_dropped,
            "scale": self.scale,
            "models": _df(self.models, index=True),
            "win_matrix": _jsonable(self.win_matrix.to_dict()),
            "count_matrix": _jsonable(self.count_matrix.to_dict()),
            "pairs": _df(self.pairs),
            "triads": _df(self.triads),
            "position": _jsonable(self.position),
            "consistency": _jsonable(self.consistency),
            "agreement": _jsonable(self.agreement),
            "judges": _df(self.judges),
            "components": self.components,
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_markdown(self, max_rows: int = 15) -> str:
        lines = [
            "## Pairwise evaluation",
            "",
            self.summary(),
            "",
            "| rank | model | rating | 95% CI | rank range | P(best) | battles | win/tie/loss |",
            "|---:|---|---:|---|---|---:|---:|---|",
        ]
        for r in self.models.head(max_rows).itertuples():
            lines.append(
                f"| {r.rank} | {r.Index} | {r.rating:.1f} | [{r.ci_low:.1f}, {r.ci_high:.1f}] | "
                f"{r.rank_low}-{r.rank_high} | {r.p_best:.2f} | {r.n_battles} | "
                f"{r.win_rate:.0%}/{r.tie_rate:.0%}/{r.loss_rate:.0%} |"
            )
        pos = self.position
        if np.isfinite(pos.get("p_value", np.nan)):
            lines += [
                "",
                f"Position effect: {pos['effect']:+.3f} logits (p={pos['p_value']:.3g}); "
                f"first slot wins {pos['first_slot_win_prob']:.1%} at equal strength.",
            ]
        if self.consistency.get("n_pairs", 0):
            c = self.consistency
            lines.append(
                f"Order-swap consistency: {c['consistent_rate']:.1%} of {c['n_pairs']} "
                f"swapped pairs; {c['same_slot_share']:.0%} of flips followed the slot."
            )
        if self.agreement.get("n_items", 0):
            a = self.agreement
            lines.append(
                f"Inter-judge agreement: {a['raw_agreement']:.1%} raw, Fleiss kappa "
                f"{a['fleiss_kappa']:.3f} over {a['n_items']} items."
            )
        bad = self.pairs[self.pairs["q_value"] < 0.05] if len(self.pairs) else self.pairs
        if len(bad):
            lines += [
                "",
                "| pair | battles | observed | expected | q |",
                "|---|---:|---:|---:|---:|",
            ]
            for r in bad.head(max_rows).itertuples():
                lines.append(
                    f"| {r.model_i} vs {r.model_j} | {r.n} | {r.observed:.3f} | "
                    f"{r.expected:.3f} | {r.q_value:.3g} |"
                )
        if len(self.triads):
            lines += ["", "**Intransitive triads**", ""]
            for r in self.triads.head(max_rows).itertuples():
                lines.append(f"- {r.a} > {r.b} > {r.c} > {r.a} (weakest edge p={r.p_value:.3g})")
        if self.findings:
            lines += ["", "**Findings**", ""]
            for f in sorted(self.findings, key=lambda f: -f.severity):
                lines.append(f"- [{f.severity.name}] {f.message}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# evaluator
# --------------------------------------------------------------------------- #
class PairwiseEval:
    """Ratings and judge diagnostics from pairwise comparisons.

    Parameters
    ----------
    n_boot : int
        Bootstrap resamples for rating CIs, rank ranges and ``P(best)``.
    alpha : float
        Two-sided level for intervals and flags.
    position_effect : bool
        Fit a shared first-slot advantage jointly with the strengths.
    scale : {"elo", "logit"}
        Report strengths as Elo-like points (``400/ln 10`` per logit around
        ``base``) or as raw logits.
    base : float
        Elo-scale centre (strengths sum to zero, so the mean model is
        ``base``).
    reg : float
        Ridge penalty on the logit strengths; keeps undefeated models and
        disconnected graphs finite.
    min_pair_battles : int
        Battles a pair needs before it enters the triad search.
    min_model_battles : int
        Models with fewer battles are flagged.
    random_state : int, optional
    """

    def __init__(
        self,
        n_boot: int = 300,
        alpha: float = 0.05,
        position_effect: bool = True,
        scale: str = "elo",
        base: float = 1000.0,
        reg: float = 1e-4,
        min_pair_battles: int = 10,
        min_model_battles: int = 30,
        random_state: int | None = 0,
    ) -> None:
        if scale not in ("elo", "logit"):
            raise ValueError("scale must be 'elo' or 'logit'")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if n_boot < 0:
            raise ValueError("n_boot must be >= 0")
        self.n_boot = int(n_boot)
        self.alpha = float(alpha)
        self.position_effect = bool(position_effect)
        self.scale = scale
        self.base = float(base)
        self.reg = float(reg)
        self.min_pair_battles = int(min_pair_battles)
        self.min_model_battles = int(min_model_battles)
        self.random_state = random_state
        self.report_: PairwiseReport | None = None

    # ------------------------------------------------------------------ #
    def fit(
        self,
        model_a: Any,
        model_b: Any,
        winner: Any,
        *,
        item: Any = None,
        judge: Any = None,
    ) -> PairwiseEval:
        """Fit on one row per comparison.

        Parameters
        ----------
        model_a, model_b : array-like
            Model shown in the first and second slot.
        winner : array-like
            ``"a"`` / ``"b"`` / ``"tie"`` (aliases accepted), the winning
            model's name, or the first slot's score (1 / 0.5 / 0). Rows with
            an unreadable verdict or ``model_a == model_b`` are dropped.
        item : array-like, optional
            Prompt / example id. Enables the item-clustered bootstrap,
            order-swap consistency and inter-judge agreement.
        judge : array-like, optional
            Who gave the verdict (human rater, LLM judge).
        """
        a = np.asarray(model_a, dtype=object).astype(str)
        b = np.asarray(model_b, dtype=object).astype(str)
        if len(a) != len(b) or len(np.asarray(winner, dtype=object)) != len(a):
            raise ValueError("model_a, model_b and winner must have the same length")
        sc = normalize_outcomes(winner, a, b)
        it = None if item is None else np.asarray(item, dtype=object)
        jd = None if judge is None else np.asarray(judge, dtype=object).astype(str)
        for name, arr in (("item", it), ("judge", jd)):
            if arr is not None and len(arr) != len(a):
                raise ValueError(f"{name} must have the same length as model_a")
        ok = np.isfinite(sc) & (a != b)
        n_dropped = int((~ok).sum())
        a, b, sc = a[ok], b[ok], sc[ok]
        it = None if it is None else it[ok]
        jd = None if jd is None else jd[ok]
        if len(a) == 0:
            raise ValueError("no usable comparisons (check verdict values)")
        names = np.unique(np.concatenate([a, b]))
        k = len(names)
        if k < 2:
            raise ValueError("need at least two distinct models")
        code = {m: i for i, m in enumerate(names)}
        ia = np.fromiter((code[x] for x in a), dtype=int, count=len(a))
        ib = np.fromiter((code[x] for x in b), dtype=int, count=len(b))
        n = len(a)

        ca, cb, cs, cn = _cells(ia, ib, sc, np.ones(n), k)
        beta, cov = _fit_bt(ca, cb, cs, cn, k, self.position_effect, self.reg)
        mult = ELO_SCALE if self.scale == "elo" else 1.0
        off = self.base if self.scale == "elo" else 0.0
        theta = beta[:k]

        # ---- bootstrap ---------------------------------------------------- #
        rng = np.random.default_rng(self.random_state)
        boots = np.empty((self.n_boot, k))
        if it is not None:
            _, cl = np.unique(pd.Series(it).astype(str).to_numpy(), return_inverse=True)
            n_cl = int(cl.max()) + 1
        for r in range(self.n_boot):
            if it is not None:
                cw = np.bincount(rng.integers(0, n_cl, n_cl), minlength=n_cl)
                w = cw[cl].astype(float)
            else:
                w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
            ba, bb, bs, bn = _cells(ia, ib, sc, w, k)
            bt, _ = _fit_bt(ba, bb, bs, bn, k, self.position_effect, self.reg, init=beta)
            boots[r] = bt[:k]
        se_model = np.sqrt(np.clip(np.diag(cov)[:k], 0, None))
        lo_q, hi_q = 100 * self.alpha / 2, 100 * (1 - self.alpha / 2)
        if self.n_boot:
            ci_lo = np.percentile(boots, lo_q, axis=0)
            ci_hi = np.percentile(boots, hi_q, axis=0)
            ranks_b = (-boots).argsort(axis=1).argsort(axis=1) + 1
            rank_lo = np.floor(np.percentile(ranks_b, lo_q, axis=0)).astype(int)
            rank_hi = np.ceil(np.percentile(ranks_b, hi_q, axis=0)).astype(int)
            p_best = np.bincount(boots.argmax(axis=1), minlength=k) / self.n_boot
            p_str = (boots[:, :, None] > boots[:, None, :]).mean(axis=0)
        else:
            z = stats.norm.ppf(1 - self.alpha / 2)
            ci_lo, ci_hi = theta - z * se_model, theta + z * se_model
            rank_lo = rank_hi = (-theta).argsort().argsort() + 1
            p_best = (np.arange(k) == theta.argmax()).astype(float)
            p_str = (theta[:, None] > theta[None, :]).astype(float)
        np.fill_diagonal(p_str, np.nan)

        # ---- per-model table ---------------------------------------------- #
        wins = np.bincount(ia, weights=(sc == 1), minlength=k) + np.bincount(
            ib, weights=(sc == 0), minlength=k
        )
        ties = np.bincount(ia, weights=(sc == 0.5), minlength=k) + np.bincount(
            ib, weights=(sc == 0.5), minlength=k
        )
        games = np.bincount(ia, minlength=k) + np.bincount(ib, minlength=k)
        und = sorted({(min(i, j), max(i, j)) for i, j in zip(ia, ib)})
        comps = _components(und, k)
        comp_of = np.empty(k, dtype=int)
        for ci, g in enumerate(comps):
            comp_of[g] = ci
        rank = (-theta).argsort().argsort() + 1
        models = pd.DataFrame(
            {
                "rating": theta * mult + off,
                "ci_low": ci_lo * mult + off,
                "ci_high": ci_hi * mult + off,
                "se": se_model * mult,
                "rank": rank,
                "rank_low": rank_lo,
                "rank_high": rank_hi,
                "p_best": p_best,
                "n_battles": games,
                "win_rate": wins / games,
                "tie_rate": ties / games,
                "loss_rate": (games - wins - ties) / games,
                "score": (wins + 0.5 * ties) / games,
                "component": comp_of,
            },
            index=pd.Index(names, name="model"),
        ).sort_values("rating", ascending=False)

        # ---- matrices ----------------------------------------------------- #
        score_mat = np.zeros((k, k))
        cnt = np.zeros((k, k))
        np.add.at(score_mat, (ia, ib), sc)
        np.add.at(score_mat, (ib, ia), 1.0 - sc)
        np.add.at(cnt, (ia, ib), 1.0)
        np.add.at(cnt, (ib, ia), 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(cnt > 0, score_mat / cnt, np.nan)
        order = [code[m] for m in models.index]
        lab = list(models.index)

        def _mat(x: np.ndarray) -> pd.DataFrame:
            return pd.DataFrame(x[np.ix_(order, order)], index=lab, columns=lab)

        expected = 1.0 / (1.0 + np.exp(-(theta[:, None] - theta[None, :])))
        np.fill_diagonal(expected, np.nan)

        # ---- pair goodness of fit ----------------------------------------- #
        eta = theta[ia] - theta[ib] + beta[-1]
        pr = 1.0 / (1.0 + np.exp(-eta))
        lo_i = np.minimum(ia, ib)
        flip = ia != lo_i
        obs_lo = np.where(flip, 1.0 - sc, sc)
        exp_lo = np.where(flip, 1.0 - pr, pr)
        var = pr * (1.0 - pr)
        pid = lo_i * k + np.maximum(ia, ib)
        uniq, inv = np.unique(pid, return_inverse=True)
        o_sum = np.bincount(inv, weights=obs_lo)
        e_sum = np.bincount(inv, weights=exp_lo)
        v_sum = np.bincount(inv, weights=var)
        n_sum = np.bincount(inv)
        with np.errstate(invalid="ignore", divide="ignore"):
            zz = (o_sum - e_sum) / np.sqrt(v_sum)
        pv = 2 * stats.norm.sf(np.abs(zz))
        pairs = pd.DataFrame(
            {
                "model_i": names[uniq // k],
                "model_j": names[uniq % k],
                "n": n_sum,
                "observed": o_sum / n_sum,
                "expected": e_sum / n_sum,
                "z": zz,
                "p_value": pv,
            }
        )
        pairs["q_value"] = _bh(pairs["p_value"].to_numpy())
        pairs = pairs.sort_values("p_value").reset_index(drop=True)

        triads = self._triads(share, cnt, names)

        # ---- position ----------------------------------------------------- #
        position: dict[str, float] = {"raw_first_slot_score": float(sc.mean())}
        if self.position_effect:
            g_se = float(np.sqrt(max(cov[-1, -1], 0.0)))
            zg = beta[-1] / g_se if g_se > 0 else np.nan
            position.update(
                effect=float(beta[-1]),
                se=g_se,
                z=float(zg),
                p_value=float(2 * stats.norm.sf(abs(zg))) if np.isfinite(zg) else np.nan,
                first_slot_win_prob=float(1.0 / (1.0 + np.exp(-beta[-1]))),
            )

        consistency, judges_cons = self._consistency(a, b, sc, it, jd)
        agreement, judges = self._agreement(a, b, sc, it, jd, judges_cons)

        comps_named = [[str(names[i]) for i in g] for g in comps]
        report = PairwiseReport(
            n_battles=n,
            n_dropped=n_dropped,
            scale=self.scale,
            models=models,
            win_matrix=_mat(share),
            count_matrix=_mat(cnt).astype(int),
            expected_matrix=_mat(expected),
            p_stronger=_mat(p_str),
            pairs=pairs,
            triads=triads,
            position=position,
            consistency=consistency,
            agreement=agreement,
            judges=judges,
            components=comps_named,
        )
        report.findings = self._findings(report)
        self.report_ = report
        return self

    def report(self) -> PairwiseReport:
        if self.report_ is None:
            raise RuntimeError("call fit() first")
        return self.report_

    # ------------------------------------------------------------------ #
    def _triads(self, share: np.ndarray, cnt: np.ndarray, names: np.ndarray) -> pd.DataFrame:
        k = len(names)
        ok = cnt >= self.min_pair_battles
        beats = ok & (share > 0.5)
        with np.errstate(invalid="ignore", divide="ignore"):
            zmat = (share - 0.5) / np.sqrt(0.25 / cnt)
        pmat = 2 * stats.norm.sf(np.abs(zmat))
        rows = []
        for i in range(k):
            for j in np.flatnonzero(beats[i]):
                for m in np.flatnonzero(beats[j]):
                    # report each cycle once, starting from its smallest index
                    if beats[m, i] and i < j and i < m:
                        edges = [(i, j), (j, m), (m, i)]
                        rows.append(
                            {
                                "a": names[i],
                                "b": names[j],
                                "c": names[m],
                                "share_ab": share[i, j],
                                "share_bc": share[j, m],
                                "share_ca": share[m, i],
                                "p_value": max(pmat[e] for e in edges),
                            }
                        )
        cols = ["a", "b", "c", "share_ab", "share_bc", "share_ca", "p_value"]
        return pd.DataFrame(rows, columns=cols).sort_values("p_value").reset_index(drop=True)

    @staticmethod
    def _canon(a: np.ndarray, b: np.ndarray, sc: np.ndarray) -> tuple[np.ndarray, ...]:
        """Unordered pair key plus verdict as 'lo' / 'hi' / 'tie' and swapped flag."""
        swapped = a > b
        lo = np.where(swapped, b, a)
        hi = np.where(swapped, a, b)
        s_lo = np.where(swapped, 1.0 - sc, sc)
        verdict = np.where(s_lo == 1.0, "lo", np.where(s_lo == 0.0, "hi", "tie"))
        return lo, hi, verdict, swapped

    def _consistency(
        self,
        a: np.ndarray,
        b: np.ndarray,
        sc: np.ndarray,
        it: np.ndarray | None,
        jd: np.ndarray | None,
    ) -> tuple[dict[str, float], pd.DataFrame]:
        empty = pd.DataFrame(columns=["judge", "swap_pairs", "swap_consistent_rate"])
        if it is None:
            return {"n_pairs": 0}, empty
        lo, hi, verdict, swapped = self._canon(a, b, sc)
        df = pd.DataFrame(
            {
                "judge": jd if jd is not None else "<all>",
                "item": pd.Series(it).astype(str).to_numpy(),
                "lo": lo,
                "hi": hi,
                "verdict": verdict,
                "swapped": swapped,
                "first_wins": sc == 1.0,
                "second_wins": sc == 0.0,
            }
        )
        keys = ["judge", "item", "lo", "hi"]
        fwd = df[~df["swapped"]].drop_duplicates(keys)
        rev = df[df["swapped"]].drop_duplicates(keys)
        m = fwd.merge(rev, on=keys, suffixes=("_f", "_r"))
        if m.empty:
            return {"n_pairs": 0}, empty
        same = m["verdict_f"] == m["verdict_r"]
        slot = (m["first_wins_f"] & m["first_wins_r"]) | (m["second_wins_f"] & m["second_wins_r"])
        n_inc = int((~same).sum())
        out = {
            "n_pairs": int(len(m)),
            "consistent_rate": float(same.mean()),
            "n_inconsistent": n_inc,
            "same_slot_share": float(slot[~same].mean()) if n_inc else float("nan"),
        }
        per = (
            m.assign(consistent=same)
            .groupby("judge")["consistent"]
            .agg(swap_pairs="size", swap_consistent_rate="mean")
            .reset_index()
        )
        return out, per

    def _agreement(
        self,
        a: np.ndarray,
        b: np.ndarray,
        sc: np.ndarray,
        it: np.ndarray | None,
        jd: np.ndarray | None,
        judges_cons: pd.DataFrame,
    ) -> tuple[dict[str, float], pd.DataFrame]:
        judges = pd.DataFrame(columns=["judge", "n", "tie_rate", "first_slot_score"])
        if jd is not None:
            judges = (
                pd.DataFrame({"judge": jd, "s": sc})
                .groupby("judge")["s"]
                .agg(n="size", tie_rate=lambda s: float((s == 0.5).mean()), first_slot_score="mean")
                .reset_index()
            )
            if len(judges_cons):
                judges = judges.merge(judges_cons, on="judge", how="left")
        if it is None or jd is None:
            return {"n_items": 0}, judges
        lo, hi, verdict, _ = self._canon(a, b, sc)
        df = pd.DataFrame(
            {
                "item": pd.Series(it).astype(str).to_numpy(),
                "lo": lo,
                "hi": hi,
                "judge": jd,
                "verdict": verdict,
            }
        ).drop_duplicates(["item", "lo", "hi", "judge"])
        df["unit"] = df["item"] + "\x1f" + df["lo"] + "\x1f" + df["hi"]
        size = df.groupby("unit")["judge"].transform("size")
        df = df[size >= 2]
        if df.empty:
            return {"n_items": 0}, judges
        cats = ["lo", "hi", "tie"]
        counts = (
            pd.crosstab(df["unit"], df["verdict"]).reindex(columns=cats, fill_value=0).to_numpy()
        )
        m = counts.sum(axis=1)
        raw = float((((counts * (counts - 1)).sum(axis=1)) / (m * (m - 1))).mean())
        agreement = {
            "n_items": int(len(counts)),
            "n_judges": int(df["judge"].nunique()),
            "raw_agreement": raw,
            "fleiss_kappa": _fleiss(counts),
        }
        # leave-one-out majority per verdict
        ct = pd.crosstab(df["unit"], df["verdict"]).reindex(columns=cats, fill_value=0)
        own = pd.get_dummies(df["verdict"]).reindex(columns=cats, fill_value=0).to_numpy(int)
        others = ct.loc[df["unit"]].to_numpy() - own
        top = others.max(axis=1)
        unique_top = (others == top[:, None]).sum(axis=1) == 1
        maj = np.array(cats)[others.argmax(axis=1)]
        use = unique_top & (top > 0)
        loo = pd.DataFrame(
            {
                "judge": df["judge"].to_numpy()[use],
                "agree": maj[use] == df["verdict"].to_numpy()[use],
            }
        )
        per = (
            loo.groupby("judge")["agree"].agg(loo_items="size", loo_agreement="mean").reset_index()
        )
        judges = judges.merge(per, on="judge", how="left")
        return agreement, judges

    # ------------------------------------------------------------------ #
    def _findings(self, r: PairwiseReport) -> list[Finding]:
        out: list[Finding] = []
        name = "pairwise"
        if len(r.components) > 1:
            out.append(
                Finding(
                    name,
                    Severity.ERROR,
                    f"comparison graph has {len(r.components)} disconnected groups; ratings "
                    "across groups are not comparable",
                    detail={"components": r.components},
                )
            )
        pos = r.position
        if pos.get("p_value", 1.0) < self.alpha:
            out.append(
                Finding(
                    name,
                    Severity.WARN,
                    f"position bias: the first slot wins {pos['first_slot_win_prob']:.1%} of "
                    f"equal-strength battles (effect {pos['effect']:+.3f} logits, "
                    f"p={pos['p_value']:.3g}); randomise or balance slot order",
                    detail=dict(pos),
                )
            )
        c = r.consistency
        if c.get("n_pairs", 0) >= 10 and c["consistent_rate"] < 0.8:
            out.append(
                Finding(
                    name,
                    Severity.WARN,
                    f"verdict changes when the answer order is swapped in "
                    f"{1 - c['consistent_rate']:.0%} of {c['n_pairs']} pairs",
                    detail=dict(c),
                )
            )
        ag = r.agreement
        if ag.get("n_items", 0) >= 10 and np.isfinite(ag["fleiss_kappa"]):
            if ag["fleiss_kappa"] < 0.4:
                out.append(
                    Finding(
                        name,
                        Severity.WARN,
                        f"judges agree poorly: Fleiss kappa {ag['fleiss_kappa']:.2f} over "
                        f"{ag['n_items']} multiply-judged items",
                        detail=dict(ag),
                    )
                )
        if "loo_agreement" in r.judges and r.judges["loo_agreement"].notna().sum() >= 3:
            j = r.judges.dropna(subset=["loo_agreement"])
            j = j[j["loo_items"] >= 10]
            if len(j) >= 3:
                med = float(j["loo_agreement"].median())
                for row in j.itertuples():
                    if row.loo_agreement < med - 0.2:
                        out.append(
                            Finding(
                                name,
                                Severity.WARN,
                                f"judge {row.judge} agrees with the other judges' majority on "
                                f"{row.loo_agreement:.0%} of items (median judge {med:.0%})",
                                detail={"judge": row.judge, "loo_items": int(row.loo_items)},
                            )
                        )
        misfit = r.pairs[r.pairs["q_value"] < self.alpha]
        if len(misfit):
            top = misfit.iloc[0]
            out.append(
                Finding(
                    name,
                    Severity.WARN,
                    f"{len(misfit)} pair(s) don't fit a single rating per model (worst "
                    f"{top.model_i} vs {top.model_j}: observed {top.observed:.2f}, expected "
                    f"{top.expected:.2f}, q={top.q_value:.3g})",
                    detail={"pairs": misfit.head(10).to_dict("records")},
                )
            )
        sig = r.triads[r.triads["p_value"] < self.alpha]
        if len(sig):
            t = sig.iloc[0]
            out.append(
                Finding(
                    name,
                    Severity.WARN,
                    f"{len(sig)} significant intransitive triad(s), e.g. {t.a} > {t.b} > {t.c} "
                    f"> {t.a}; a single leaderboard hides these",
                    detail={"triads": sig.head(10).to_dict("records")},
                )
            )
        top = r.models.iloc[0]
        if len(r.models) > 1 and top.p_best < 1 - self.alpha:
            runner = r.models.index[1]
            out.append(
                Finding(
                    name,
                    Severity.INFO,
                    f"leader {top.name} is not clearly best: P(best)={top.p_best:.2f}, rank "
                    f"range {top.rank_low}-{top.rank_high} (next: {runner})",
                    detail={"p_best": float(top.p_best)},
                )
            )
        few = r.models[r.models["n_battles"] < self.min_model_battles]
        if len(few):
            out.append(
                Finding(
                    name,
                    Severity.INFO,
                    f"{len(few)} model(s) have fewer than {self.min_model_battles} battles: "
                    f"{', '.join(map(str, few.index[:5]))}",
                    detail={"models": [str(m) for m in few.index]},
                )
            )
        return out
