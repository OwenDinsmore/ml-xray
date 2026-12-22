"""Ranking diagnostics for search, recommendation and learning-to-rank outputs.

:class:`RankingDiagnostics` takes one row per (query, item) -- a query / group
id, the item's graded relevance label and the model's score -- and answers the
questions a single averaged NDCG hides:

* **How good is the ranking, with uncertainty?**  Per-query NDCG@k, MRR@k,
  MAP@k, recall@k and precision@k, averaged over queries with percentile
  bootstrap CIs that resample *queries* (the unit of independence), not rows.
* **Is it better than random order?**  Every metric is compared with its
  *exact* expected value when the query's items are shuffled uniformly at
  random (no simulation needed: that expectation is the metric with every score
  tied).  A one-sided t-test on the mean per-query lift checks that the
  model beats the shuffle.
* **Do tied scores make the number unreliable?**  Tied scores are resolved by
  their expectation under random tie-breaking (``ties="average"``, which is what
  :func:`sklearn.metrics.ndcg_score` does) or by the worst / best case.  The
  optimistic-minus-pessimistic NDCG gap per query measures how much of the
  score is decided by arbitrary tie order; constant-score queries (the model
  does not rank at all) are flagged.
* **Where does ranking fail?**  Queries are sliced by size, by number of
  relevant items and by any query-level features you pass; each slice's
  per-query metric is compared with the remaining queries (one-sided
  Welch t-test on the lift over random), with one Benjamini-Hochberg family over all slices.
* **Which queries can't be scored?**  Queries with no relevant item have no
  defined NDCG / recall; they are counted and excluded (or scored 0 to match
  scikit-learn with ``empty="zero"``).

Expected metrics under ties are exact (McSherry & Najork, 2008 style): for a
tie group of ``g`` items holding ``r`` relevant ones, every position in the
group is relevant with probability ``r/g`` and two positions are both relevant
with probability ``r(r-1)/(g(g-1))``, which gives closed forms for DCG, hits,
reciprocal rank and average precision.

Like the rest of ml-xray this is prediction-only: nothing is trained.

Example
-------
>>> from ml_xray.ranking import RankingDiagnostics
>>> report = RankingDiagnostics(k=10).fit(query_id, relevance, score)  # doctest: +SKIP
>>> print(report.summary())  # doctest: +SKIP
>>> assert report.ok  # doctest: +SKIP
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "RankingDiagnostics",
    "RankingReport",
    "query_metrics",
    "bh_qvalues",
    "METRICS",
]

METRICS = ("ndcg", "mrr", "map", "recall", "precision")
_TIES = ("average", "pessimistic", "optimistic")
_GAINS = ("linear", "exponential")
_EMPTY = ("exclude", "zero")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def bh_qvalues(p_values) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values); NaN entries stay NaN."""
    p = np.asarray(p_values, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(ranked, 0.0, 1.0)
    q[ok] = out
    return q


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, pd.DataFrame):
        return [_jsonable(r) for r in value.to_dict(orient="records")]
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (pd.Interval, pd.Timestamp)):
        return str(value)
    if value is None or isinstance(value, (str, int)):
        return value
    return str(value)


def _discounts(n: int) -> np.ndarray:
    return 1.0 / np.log2(np.arange(n) + 2.0)


def _groups(rel: np.ndarray, score: np.ndarray, ties: str) -> list[np.ndarray]:
    """Items of one query in rank order, split into tie groups (index arrays)."""
    if ties == "average":
        order = np.argsort(-score, kind="mergesort")
        s = score[order]
        cut = np.flatnonzero(np.diff(s) != 0) + 1
        return np.split(order, cut)
    # worst case: among equal scores the least relevant come first; best: the most.
    second = rel if ties == "pessimistic" else -rel
    order = np.lexsort((second, -score))
    return [np.array([i]) for i in order]


def query_metrics(
    relevance,
    score,
    k: int | None = 10,
    *,
    ties: str = "average",
    gain: str = "linear",
    relevance_threshold: float = 1.0,
) -> dict[str, float]:
    """Exact (tie-aware) ranking metrics for a single query.

    Parameters
    ----------
    relevance : array-like
        Graded, non-negative relevance labels of the query's items.
    score : array-like
        Model scores; higher means ranked earlier.
    k : int or None
        Cutoff; ``None`` uses the full list.
    ties : {"average", "pessimistic", "optimistic"}
        ``"average"`` returns the expectation over uniformly random tie-breaking
        (matches :func:`sklearn.metrics.ndcg_score` with ``ignore_ties=False``);
        the others break ties with the least / most relevant item first.
    gain : {"linear", "exponential"}
        DCG gain ``rel`` (scikit-learn's convention) or ``2**rel - 1``.
    relevance_threshold : float
        Labels ``>=`` this count as relevant for MRR, MAP, recall and precision.

    Returns
    -------
    dict
        ``ndcg``, ``mrr``, ``map``, ``recall``, ``precision`` (NaN where the
        query has no relevant item / zero ideal DCG) plus ``n_items`` and
        ``n_relevant``.
    """
    rel = np.asarray(relevance, dtype=float)
    sc = np.asarray(score, dtype=float)
    n = rel.size
    kk = n if k is None else min(int(k), n)
    gains = rel if gain == "linear" else np.power(2.0, rel) - 1.0
    binary = (rel >= relevance_threshold).astype(float)
    n_rel = int(binary.sum())
    disc = _discounts(n)

    ideal = np.sort(gains)[::-1][:kk]
    idcg = float(np.sum(ideal * disc[: ideal.size]))

    dcg = 0.0
    hits = 0.0
    ap_sum = 0.0
    rr = 0.0
    rr_done = False
    start = 0
    rel_before = 0.0
    for grp in _groups(rel, sc, ties):
        g = grp.size
        if start >= kk:
            break
        r = float(binary[grp].sum())
        end = min(start + g, kk)
        m = end - start  # positions of this group inside the cutoff
        dcg += float(gains[grp].sum()) / g * float(disc[start:end].sum())
        hits += r * m / g
        if r > 0:
            j = np.arange(1, m + 1, dtype=float)
            pos = start + j
            p_rel = r / g
            p_both = r * (r - 1) / (g * (g - 1)) if g > 1 else 0.0
            ap_sum += float(np.sum((p_rel * (rel_before + 1.0) + (j - 1) * p_both) / pos))
            if not rr_done:
                # P(first relevant at offset j) = prod_{t<j-1}(g-r-t)/(g-t) * r/(g-j+1)
                jj = np.arange(1, min(int(g - r) + 1, m) + 1)
                surv = np.concatenate(
                    ([1.0], np.cumprod((g - r - (jj[:-1] - 1)) / (g - (jj[:-1] - 1))))
                )
                p_first = surv * r / (g - jj + 1)
                rr = float(np.sum(p_first / (start + jj)))
                rr_done = True
        rel_before += r
        start += g

    out = {
        "ndcg": dcg / idcg if idcg > 0 else np.nan,
        "mrr": rr if n_rel > 0 else np.nan,
        "map": ap_sum / min(n_rel, kk) if n_rel > 0 and kk > 0 else np.nan,
        "recall": hits / n_rel if n_rel > 0 else np.nan,
        "precision": hits / kk if n_rel > 0 and kk > 0 else np.nan,
        "n_items": n,
        "n_relevant": n_rel,
    }
    return out


def _mean_greater_pvalue(diff: np.ndarray) -> float:
    """One-sided one-sample t-test p-value for ``mean(diff) > 0``.

    Per-query differences from the random-order expectation are skewed (a
    query's metric is bounded and discrete), so signed-rank tests that assume
    symmetry are miscalibrated; the mean test relies only on independence of
    queries and the CLT.
    """
    diff = np.asarray(diff, dtype=float)
    if diff.size < 2:
        return 1.0
    sd = diff.std(ddof=1)
    if sd == 0:
        return 0.0 if diff.mean() > 0 else 1.0
    t = diff.mean() / (sd / math.sqrt(diff.size))
    return float(stats.t.sf(t, df=diff.size - 1))


def _welch_less_pvalue(a: np.ndarray, b: np.ndarray) -> float:
    """One-sided Welch t-test p-value for ``mean(a) < mean(b)``."""
    va = a.var(ddof=1) / a.size if a.size > 1 else 0.0
    vb = b.var(ddof=1) / b.size if b.size > 1 else 0.0
    se = math.sqrt(va + vb)
    d = a.mean() - b.mean()
    if se == 0:
        return 0.0 if d < 0 else 1.0
    dof = (va + vb) ** 2 / (
        (va**2 / (a.size - 1) if a.size > 1 else 0.0)
        + (vb**2 / (b.size - 1) if b.size > 1 else 0.0)
    )
    return float(stats.t.cdf(d / se, df=max(dof, 1.0)))


def _random_metrics(rel, k, gain, threshold) -> dict[str, float]:
    """Exact expectation under a uniformly random order = all scores tied."""
    return query_metrics(
        rel, np.zeros(len(rel)), k, ties="average", gain=gain, relevance_threshold=threshold
    )


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


@dataclass
class RankingReport:
    """Result of :meth:`RankingDiagnostics.fit`."""

    k: int | None
    primary: str
    metrics: pd.DataFrame
    """Overall table: one row per metric with mean, CI, random baseline, lift, p."""
    per_query: pd.DataFrame
    """One row per query: metrics, random baselines, tie diagnostics, flags."""
    slices: pd.DataFrame
    """Query slices tested against the rest (BH q-values, ``flagged``)."""
    ties: dict
    counts: dict
    findings: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """``True`` when there are no findings (suitable as a CI gate)."""
        return not self.findings

    @property
    def weak_slices(self) -> pd.DataFrame:
        if self.slices.empty:
            return self.slices
        return self.slices[self.slices["flagged"]].reset_index(drop=True)

    def worst_queries(self, n: int = 10, metric: str | None = None) -> pd.DataFrame:
        """Scored, non-trivial queries with the lowest ``metric`` (default primary)."""
        metric = metric or self.primary
        pq = self.per_query[self.per_query["scored"] & ~self.per_query["trivial"]]
        return pq.nsmallest(n, metric).reset_index(drop=True)

    def frame(self) -> pd.DataFrame:
        return self.metrics.copy()

    def summary(self) -> str:
        k = "full list" if self.k is None else f"k={self.k}"
        c = self.counts
        lines = [
            f"RankingReport ({k}): {c['n_queries']} queries, {c['n_scored']} scored, "
            f"{c['n_empty']} without relevant items, {c['n_trivial']} trivial",
        ]
        for _, row in self.metrics.iterrows():
            lines.append(
                f"  {row['metric']:<9} {row['mean']:.4f} "
                f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}]  random {row['random']:.4f}  "
                f"lift {row['lift']:+.4f}  p={row['p_value']:.3g}"
            )
        t = self.ties
        lines.append(
            f"  ties: {t['share_queries_with_topk_ties']:.1%} of queries have tied scores in "
            f"the top-k; mean NDCG tie gap {t['mean_ndcg_gap']:.4f} "
            f"(max {t['max_ndcg_gap']:.4f}); {t['n_constant_queries']} constant-score queries"
        )
        if self.findings:
            lines.append("Findings:")
            lines += [f"  [{f['severity']}] {f['check']}: {f['message']}" for f in self.findings]
        else:
            lines.append("No findings.")
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return _jsonable(
            {
                "k": self.k,
                "primary": self.primary,
                "ok": self.ok,
                "counts": self.counts,
                "metrics": self.metrics,
                "ties": self.ties,
                "slices": self.slices,
                "findings": self.findings,
                "notes": self.notes,
            }
        )

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def __repr__(self) -> str:
        row = self.metrics.set_index("metric").loc[self.primary]
        return (
            f"RankingReport({self.primary}@{self.k}={row['mean']:.4f}, "
            f"queries={self.counts['n_scored']}, findings={len(self.findings)})"
        )


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------


class RankingDiagnostics:
    """Tie-aware ranking metrics with uncertainty, random baseline and weak slices.

    Parameters
    ----------
    k : int or None
        Rank cutoff for all metrics (``None`` = whole list).
    ties : {"average", "pessimistic", "optimistic"}
        How tied scores are resolved for the headline metrics.
    gain : {"linear", "exponential"}
        DCG gain function.
    relevance_threshold : float
        Labels ``>=`` this are "relevant" for MRR / MAP / recall / precision.
    primary : str
        Metric used for the random-baseline gate and slice tests.
    empty : {"exclude", "zero"}
        Queries with no relevant item: excluded from averages (default) or
        scored 0 for every metric (scikit-learn's NDCG convention).
    n_bootstrap : int
        Query-level bootstrap resamples for CIs.
    confidence : float
        CI level.
    alpha : float
        Significance level for the random-baseline test and the slice FDR.
    min_queries : int
        Minimum queries in a slice (and in its complement) to test it.
    min_effect : float
        Minimum shortfall of a slice's mean primary metric vs the rest to flag.
    tie_tolerance : float
        Flag ties when the mean optimistic-pessimistic NDCG gap exceeds this.
    max_slice_levels : int
        Numeric query descriptors with more distinct values are cut into this
        many quantile bins.
    slice_on : {"lift", "metric"}
        What slices are compared on.  ``"lift"`` (default) tests the primary
        metric *minus its random-order expectation*, so long queries or queries
        with few relevant items are not flagged merely for being intrinsically
        harder; ``"metric"`` tests the raw metric users experience.
    random_state : int or None
        Seed for the bootstrap.
    """

    def __init__(
        self,
        k: int | None = 10,
        *,
        ties: str = "average",
        gain: str = "linear",
        relevance_threshold: float = 1.0,
        primary: str = "ndcg",
        empty: str = "exclude",
        n_bootstrap: int = 1000,
        confidence: float = 0.95,
        alpha: float = 0.05,
        min_queries: int = 20,
        min_effect: float = 0.02,
        tie_tolerance: float = 0.01,
        max_slice_levels: int = 4,
        slice_on: str = "lift",
        random_state: int | None = 0,
    ) -> None:
        if k is not None and (not isinstance(k, (int, np.integer)) or k < 1):
            raise ValueError("k must be a positive integer or None")
        if ties not in _TIES:
            raise ValueError(f"ties must be one of {_TIES}")
        if gain not in _GAINS:
            raise ValueError(f"gain must be one of {_GAINS}")
        if primary not in METRICS:
            raise ValueError(f"primary must be one of {METRICS}")
        if empty not in _EMPTY:
            raise ValueError(f"empty must be one of {_EMPTY}")
        if not 0 < confidence < 1:
            raise ValueError("confidence must be in (0, 1)")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if n_bootstrap < 0:
            raise ValueError("n_bootstrap must be >= 0")
        if min_queries < 1:
            raise ValueError("min_queries must be >= 1")
        if max_slice_levels < 2:
            raise ValueError("max_slice_levels must be >= 2")
        if slice_on not in ("lift", "metric"):
            raise ValueError("slice_on must be 'lift' or 'metric'")
        if relevance_threshold <= 0:
            raise ValueError("relevance_threshold must be > 0")
        self.k = None if k is None else int(k)
        self.ties = ties
        self.gain = gain
        self.relevance_threshold = float(relevance_threshold)
        self.primary = primary
        self.empty = empty
        self.n_bootstrap = int(n_bootstrap)
        self.confidence = float(confidence)
        self.alpha = float(alpha)
        self.min_queries = int(min_queries)
        self.min_effect = float(min_effect)
        self.tie_tolerance = float(tie_tolerance)
        self.max_slice_levels = int(max_slice_levels)
        self.slice_on = slice_on
        self.random_state = random_state

    # -- input --------------------------------------------------------------

    @staticmethod
    def _prepare(query_id, y_true, y_score):
        q = np.asarray(query_id)
        rel = np.asarray(y_true)
        sc = np.asarray(y_score)
        if q.ndim != 1 or rel.ndim != 1 or sc.ndim != 1:
            raise ValueError("query_id, y_true and y_score must be 1-D")
        if not (q.size == rel.size == sc.size):
            raise ValueError(
                f"length mismatch: query_id={q.size}, y_true={rel.size}, y_score={sc.size}"
            )
        if q.size == 0:
            raise ValueError("no rows")
        try:
            rel = rel.astype(float)
            sc = sc.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError("y_true and y_score must be numeric") from exc
        if not np.all(np.isfinite(rel)):
            raise ValueError("y_true contains NaN or infinite values")
        if np.any(rel < 0):
            raise ValueError("y_true (relevance) must be non-negative")
        if not np.all(np.isfinite(sc)):
            raise ValueError("y_score contains NaN or infinite values")
        if pd.isna(q).any():
            raise ValueError("query_id contains missing values")
        return q, rel, sc

    # -- fit -------------------------------------------------------------------

    def fit(self, query_id, y_true, y_score, query_features=None) -> RankingReport:
        """Analyse a ranking.

        Parameters
        ----------
        query_id : array-like
            Query / group identifier per row.
        y_true : array-like
            Non-negative graded relevance per row.
        y_score : array-like
            Model score per row (higher = ranked earlier).
        query_features : pandas.DataFrame, optional
            Query-level attributes indexed by query id (e.g. locale, device,
            query length) used as extra slice dimensions.
        """
        q, rel, sc = self._prepare(query_id, y_true, y_score)
        codes, uniques = pd.factorize(q, sort=False)
        order = np.argsort(codes, kind="mergesort")
        bounds = np.flatnonzero(np.diff(codes[order])) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [order.size]))

        rows = []
        thr = self.relevance_threshold
        for a, b in zip(starts, ends):
            idx = order[a:b]
            r, s = rel[idx], sc[idx]
            m = query_metrics(r, s, self.k, ties=self.ties, gain=self.gain, relevance_threshold=thr)
            rnd = _random_metrics(r, self.k, self.gain, thr)
            kw = {"gain": self.gain, "relevance_threshold": thr}
            pes = query_metrics(r, s, self.k, ties="pessimistic", **kw)["ndcg"]
            opt = query_metrics(r, s, self.k, ties="optimistic", **kw)["ndcg"]
            row = {"query_id": uniques[codes[idx[0]]]}
            row.update({mt: m[mt] for mt in METRICS})
            row.update({f"random_{mt}": rnd[mt] for mt in METRICS})
            row["n_items"] = m["n_items"]
            row["n_relevant"] = m["n_relevant"]
            row["ndcg_pessimistic"] = pes
            row["ndcg_optimistic"] = opt
            row["ndcg_tie_gap"] = opt - pes if np.isfinite(opt) else np.nan
            row["constant_score"] = bool(s.size > 1 and np.all(s == s[0]))
            row["equal_relevance"] = bool(np.all(r == r[0]))
            row["topk_tied"] = self._topk_tied(s)
            rows.append(row)
        pq = pd.DataFrame(rows)

        gains_all_zero = pq["ndcg"].isna()
        pq["empty"] = gains_all_zero | (pq["n_relevant"] == 0)
        if self.empty == "zero":
            for mt in METRICS:
                pq.loc[pq["empty"], mt] = 0.0
                pq.loc[pq["empty"], f"random_{mt}"] = 0.0
            pq["scored"] = True
        else:
            pq["scored"] = ~pq["empty"]
        # Ranking cannot change the outcome: random order already scores as well
        # as the ideal order (single item, or every item equally relevant).
        pq["trivial"] = pq["scored"] & (pq["equal_relevance"] | pq["empty"])
        if not pq["scored"].any():
            raise ValueError("no query has a relevant item; nothing to score")

        scored = pq[pq["scored"]]
        metrics = self._overall(scored)
        ties = self._ties(scored)
        slices = self._slices(scored, query_features)
        counts = {
            "n_rows": int(q.size),
            "n_queries": int(len(pq)),
            "n_scored": int(pq["scored"].sum()),
            "n_empty": int(pq["empty"].sum()),
            "n_trivial": int((pq["trivial"] & ~pq["empty"]).sum()),
            "n_worse_than_random": int(
                (scored[self.primary] < scored[f"random_{self.primary}"] - 1e-12).sum()
            ),
        }
        findings, notes = self._findings(metrics, ties, slices, counts)
        return RankingReport(
            k=self.k,
            primary=self.primary,
            metrics=metrics,
            per_query=pq,
            slices=slices,
            ties=ties,
            counts=counts,
            findings=findings,
            notes=notes,
        )

    def _topk_tied(self, s: np.ndarray) -> bool:
        """Does any top-k item share its score with another item of the query?"""
        if s.size < 2:
            return False
        kk = s.size if self.k is None else min(self.k, s.size)
        values, counts = np.unique(s, return_counts=True)
        tied = values[counts > 1]
        return bool(tied.size and np.isin(np.sort(s)[::-1][:kk], tied).any())

    def _bootstrap(self, values: np.ndarray) -> np.ndarray:
        """Bootstrap means over queries; ``values`` is (n_queries, n_cols)."""
        n = values.shape[0]
        if self.n_bootstrap == 0 or n < 2:
            return np.empty((0, values.shape[1]))
        rng = np.random.default_rng(self.random_state)
        out = np.empty((self.n_bootstrap, values.shape[1]))
        chunk = max(1, int(2e6 // max(n, 1)))
        for a in range(0, self.n_bootstrap, chunk):
            b = min(a + chunk, self.n_bootstrap)
            idx = rng.integers(0, n, size=(b - a, n))
            out[a:b] = values[idx].mean(axis=1)
        return out

    def _overall(self, scored: pd.DataFrame) -> pd.DataFrame:
        vals = scored[list(METRICS)].to_numpy(float)
        rnd = scored[[f"random_{m}" for m in METRICS]].to_numpy(float)
        boot = self._bootstrap(np.hstack([vals, vals - rnd]))
        lo_q, hi_q = (1 - self.confidence) / 2, 1 - (1 - self.confidence) / 2
        nontriv = ~scored["trivial"].to_numpy()
        rows = []
        for j, mt in enumerate(METRICS):
            diff = (vals[:, j] - rnd[:, j])[nontriv]
            p = _mean_greater_pvalue(diff)
            if boot.shape[0]:
                ci = np.quantile(boot[:, j], [lo_q, hi_q])
                lci = np.quantile(boot[:, len(METRICS) + j], [lo_q, hi_q])
            else:
                ci = lci = (np.nan, np.nan)
            rows.append(
                {
                    "metric": mt,
                    "mean": float(vals[:, j].mean()),
                    "ci_low": float(ci[0]),
                    "ci_high": float(ci[1]),
                    "random": float(rnd[:, j].mean()),
                    "lift": float((vals[:, j] - rnd[:, j]).mean()),
                    "lift_ci_low": float(lci[0]),
                    "lift_ci_high": float(lci[1]),
                    "p_value": p,
                    "n_queries": int(vals.shape[0]),
                }
            )
        return pd.DataFrame(rows)

    def _ties(self, scored: pd.DataFrame) -> dict:
        gap = scored["ndcg_tie_gap"].astype(float)
        return {
            "share_queries_with_topk_ties": float(scored["topk_tied"].mean()),
            "mean_ndcg_gap": float(gap.mean()),
            "max_ndcg_gap": float(gap.max()),
            "ndcg_pessimistic": float(scored["ndcg_pessimistic"].mean()),
            "ndcg_optimistic": float(scored["ndcg_optimistic"].mean()),
            "n_constant_queries": int((scored["constant_score"] & ~scored["trivial"]).sum()),
        }

    def _descriptor_levels(self, values: pd.Series) -> pd.Series:
        v = values
        if pd.api.types.is_bool_dtype(v) or not pd.api.types.is_numeric_dtype(v):
            return v.astype("object").where(v.notna(), "<missing>").astype(str)
        if v.nunique(dropna=True) <= self.max_slice_levels:
            return v.astype("object").where(v.notna(), "<missing>").astype(str)
        try:
            binned = pd.qcut(v, self.max_slice_levels, duplicates="drop")
        except ValueError:
            return v.astype(str)
        return binned.astype("object").where(binned.notna(), "<missing>").astype(str)

    def _slices(self, scored: pd.DataFrame, query_features) -> pd.DataFrame:
        cols = {
            "n_items": scored["n_items"],
            "n_relevant": scored["n_relevant"],
        }
        if query_features is not None:
            if not isinstance(query_features, pd.DataFrame):
                raise ValueError("query_features must be a DataFrame indexed by query id")
            qf = query_features.reindex(scored["query_id"].to_numpy())
            missing = int(qf.isna().all(axis=1).sum())
            if missing == len(qf):
                raise ValueError("query_features index matches no query id")
            for c in qf.columns:
                if c in cols:
                    raise ValueError(f"query_features column {c!r} clashes with a built-in")
                cols[c] = pd.Series(qf[c].to_numpy(), index=scored.index)
        raw = scored[self.primary].to_numpy(float)
        rnd = scored[f"random_{self.primary}"].to_numpy(float)
        tested = raw - rnd if self.slice_on == "lift" else raw
        rows = []
        for name, series in cols.items():
            levels = self._descriptor_levels(series)
            for level in pd.unique(levels):
                mask = (levels == level).to_numpy()
                n_in, n_out = int(mask.sum()), int((~mask).sum())
                if n_in < self.min_queries or n_out < self.min_queries:
                    continue
                inside, outside = tested[mask], tested[~mask]
                rows.append(
                    {
                        "feature": name,
                        "level": level,
                        "n_queries": n_in,
                        "mean": float(raw[mask].mean()),
                        "rest_mean": float(raw[~mask].mean()),
                        "random_mean": float(rnd[mask].mean()),
                        "lift": float((raw[mask] - rnd[mask]).mean()),
                        "rest_lift": float((raw[~mask] - rnd[~mask]).mean()),
                        "delta": float(inside.mean() - outside.mean()),
                        "p_value": _welch_less_pvalue(inside, outside),
                    }
                )
        cols_out = [
            "feature",
            "level",
            "n_queries",
            "mean",
            "rest_mean",
            "random_mean",
            "lift",
            "rest_lift",
            "delta",
            "p_value",
            "q_value",
            "flagged",
        ]
        if not rows:
            return pd.DataFrame(columns=cols_out)
        df = pd.DataFrame(rows)
        df["q_value"] = bh_qvalues(df["p_value"].to_numpy())
        df["flagged"] = (df["q_value"] < self.alpha) & (df["delta"] <= -self.min_effect)
        return df.sort_values(["flagged", "delta"], ascending=[False, True]).reset_index(drop=True)[
            cols_out
        ]

    def _findings(self, metrics, ties, slices, counts):
        findings: list[dict] = []
        notes: list[str] = []
        prim = metrics.set_index("metric").loc[self.primary]
        n_nontriv = counts["n_scored"] - counts["n_trivial"]
        if n_nontriv == 0:
            notes.append("every scored query is trivial (ranking cannot change the metric)")
        elif prim["p_value"] >= self.alpha:
            findings.append(
                {
                    "check": "no_better_than_random",
                    "severity": "warning",
                    "message": (
                        f"{self.primary} {prim['mean']:.4f} vs random order "
                        f"{prim['random']:.4f} (lift {prim['lift']:+.4f}, one-sided "
                        f"t-test p={prim['p_value']:.3g} >= {self.alpha})"
                    ),
                    "p_value": float(prim["p_value"]),
                    "lift": float(prim["lift"]),
                }
            )
        if ties["mean_ndcg_gap"] > self.tie_tolerance:
            findings.append(
                {
                    "check": "score_ties",
                    "severity": "warning",
                    "message": (
                        f"tied scores decide {ties['mean_ndcg_gap']:.4f} NDCG per query on "
                        f"average (pessimistic {ties['ndcg_pessimistic']:.4f} vs optimistic "
                        f"{ties['ndcg_optimistic']:.4f}); break ties or add score precision"
                    ),
                    "mean_ndcg_gap": ties["mean_ndcg_gap"],
                }
            )
        if ties["n_constant_queries"] > 0:
            findings.append(
                {
                    "check": "constant_scores",
                    "severity": "warning",
                    "message": (
                        f"{ties['n_constant_queries']} non-trivial queries give every item "
                        f"the same score (the model does not rank them)"
                    ),
                    "n_queries": ties["n_constant_queries"],
                }
            )
        for _, s in slices[slices["flagged"]].iterrows() if not slices.empty else []:
            findings.append(
                {
                    "check": "weak_slice",
                    "severity": "warning",
                    "message": (
                        f"{s['feature']}={s['level']} (n={s['n_queries']} queries): "
                        f"{self.primary} {s['mean']:.4f} vs {s['rest_mean']:.4f} elsewhere, "
                        f"lift over random {s['lift']:+.4f} vs {s['rest_lift']:+.4f} "
                        f"(q={s['q_value']:.3g})"
                    ),
                    "feature": s["feature"],
                    "level": s["level"],
                    "delta": float(s["delta"]),
                    "q_value": float(s["q_value"]),
                }
            )
        if counts["n_empty"]:
            how = "excluded" if self.empty == "exclude" else "scored 0"
            notes.append(
                f"{counts['n_empty']} of {counts['n_queries']} queries have no relevant item "
                f"({how})"
            )
        if counts["n_worse_than_random"]:
            notes.append(
                f"{counts['n_worse_than_random']} scored queries rank worse than their "
                f"random-order expectation"
            )
        return findings, notes
