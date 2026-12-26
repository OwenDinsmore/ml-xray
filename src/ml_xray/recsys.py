"""Beyond-accuracy audit for recommender top-k lists.

Accuracy metrics (NDCG, recall) say whether the held-out item was found. They
do not say *what kind* of lists a recommender hands out: whether it shows the
same 50 blockbusters to everybody, pushes niche users toward popular items,
ignores most of the catalogue, keeps re-recommending things users already
consumed, or crowds whole genres out of a user's feed. :class:`RecsysAudit`
answers those questions from the lists alone (plus, optionally, the training
interactions, item vectors and item categories). It never needs the model.

Measured
--------
* **Coverage** - share of the catalogue recommended at least once, of the
  long tail, and of cold (never-interacted) items; unknown/duplicate/short
  lists.
* **Exposure concentration** - Gini, effective number of items and top-1%
  share of recommendation exposure (uniform or rank-discounted) versus the
  same statistics of training popularity ("does the recommender amplify
  concentration?"), with user-bootstrap CIs.
* **Popularity bias** - average recommendation popularity (ARP), average
  share of long-tail items (APLT), and where the recommender sits between a
  random recommender (0) and a pure most-popular recommender (1).
* **Popularity calibration by user type** - users split by the popularity of
  their own history (niche / diverse / blockbuster); the relative popularity
  lift ``GAP_rec / GAP_profile - 1`` for each group (Abdollahpouri et al.,
  2019) with CIs, and the niche-minus-blockbuster gap. Users are grouped on
  one random half of their history and the profile is measured on the other
  half, so a recommender that matches each user's taste scores ~0 in every
  group instead of a spurious regression-to-the-mean lift for niche users.
* **Novelty** - mean self-information ``-log2 p(item)`` of recommended items.
* **Already-consumed items** - share of list slots spent on items in the
  user's own history.
* **Personalisation** - ``1 - mean pairwise Jaccard`` overlap between users'
  lists (exact on a user sample) and the share of users that receive the
  single most common list.
* **Intra-list diversity** (``item_vectors``) - mean pairwise cosine distance
  inside each list, against the exact expected value for random lists.
* **Category calibration** (``item_categories``) - Steck (2018) calibration
  KL between each user's history genre mix and the recommended mix, and
  per-genre recommended/profile share ratios that flag crowded-out or
  over-served genres.
* **User groups** (``user_groups``) - every per-user metric per declared
  group versus the rest, bootstrap CI and p-value, Benjamini-Hochberg
  adjusted across all group x metric tests.

All intervals are percentile bootstraps over users (the unit that receives a
list). Everything is seeded and deterministic.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from math import ceil

import numpy as np
import pandas as pd
from scipy import sparse

from .lint.base import Severity

__all__ = ["Estimate", "RecsysFinding", "RecsysReport", "RecsysAudit"]

_CAL_ALPHA = 0.01  # Steck's mixing weight that keeps the KL finite.


@dataclass(frozen=True)
class Estimate:
    """A point estimate with a percentile-bootstrap interval."""

    value: float
    lo: float = float("nan")
    hi: float = float("nan")

    def excludes(self, x: float) -> bool:
        """True when the whole interval lies strictly on one side of ``x``."""
        return bool(self.lo > x or self.hi < x)

    def as_dict(self) -> dict[str, float]:
        return {"value": self.value, "lo": self.lo, "hi": self.hi}

    def __str__(self) -> str:  # pragma: no cover - formatting helper
        if np.isnan(self.lo):
            return f"{self.value:.4g}"
        return f"{self.value:.4g} [{self.lo:.4g}, {self.hi:.4g}]"


@dataclass
class RecsysFinding:
    """A plain-language issue found by the audit."""

    severity: Severity
    code: str
    message: str
    value: float | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "severity": self.severity.name,
            "code": self.code,
            "message": self.message,
            "value": self.value,
        }


@dataclass
class RecsysReport:
    """Result of :meth:`RecsysAudit.fit`. See the module docstring."""

    k: int
    n_users: int
    n_catalog: int
    lists: dict[str, float]
    coverage: dict[str, float]
    concentration: dict[str, Estimate]
    popularity: dict[str, Estimate]
    novelty: Estimate | None
    seen_share: Estimate | None
    personalization: dict[str, float]
    popularity_groups: pd.DataFrame | None
    diversity: dict[str, Estimate | float] | None
    calibration: Estimate | None
    genres: pd.DataFrame | None
    groups: pd.DataFrame | None
    users: pd.DataFrame
    findings: list[RecsysFinding] = field(default_factory=list)

    # ------------------------------------------------------------------ export
    def to_dict(self) -> dict[str, object]:
        """JSON-safe nested dictionary of every headline number."""

        def conv(v: object) -> object:
            if isinstance(v, Estimate):
                return v.as_dict()
            if isinstance(v, dict):
                return {str(k): conv(x) for k, x in v.items()}
            if isinstance(v, pd.DataFrame):
                return v.reset_index().to_dict(orient="records")
            if isinstance(v, (np.floating, np.integer)):
                return v.item()
            return v

        return {
            "k": self.k,
            "n_users": self.n_users,
            "n_catalog": self.n_catalog,
            "lists": conv(self.lists),
            "coverage": conv(self.coverage),
            "concentration": conv(self.concentration),
            "popularity": conv(self.popularity),
            "novelty": conv(self.novelty),
            "seen_share": conv(self.seen_share),
            "personalization": conv(self.personalization),
            "popularity_groups": conv(self.popularity_groups),
            "diversity": conv(self.diversity),
            "calibration": conv(self.calibration),
            "genres": conv(self.genres),
            "groups": conv(self.groups),
            "findings": [f.as_dict() for f in self.findings],
        }

    def to_markdown(self) -> str:
        """Compact Markdown summary (for PR comments / job summaries)."""

        def fmt(e: object) -> str:
            if e is None:
                return "-"
            if isinstance(e, Estimate):
                if np.isnan(e.lo):
                    return f"{e.value:.3f}"
                return f"{e.value:.3f} [{e.lo:.3f}, {e.hi:.3f}]"
            if isinstance(e, float):
                return f"{e:.3f}"
            return str(e)

        out = [
            f"## Recommender audit (top-{self.k}, {self.n_users:,} users, "
            f"{self.n_catalog:,} catalogue items)",
            "",
            "| Metric | Value [95% CI] |",
            "| --- | --- |",
            f"| Catalogue coverage | {fmt(self.coverage['catalog'])} |",
            f"| Long-tail coverage | {fmt(self.coverage.get('tail'))} |",
        ]
        for name, est in self.concentration.items():
            out.append(f"| {name} | {fmt(est)} |")
        for name, est in self.popularity.items():
            out.append(f"| {name} | {fmt(est)} |")
        out.append(f"| novelty (bits) | {fmt(self.novelty)} |")
        out.append(f"| already-consumed share | {fmt(self.seen_share)} |")
        out.append(f"| personalization | {fmt(self.personalization.get('personalization'))} |")
        if self.diversity is not None:
            out.append(f"| intra-list diversity | {fmt(self.diversity['ild'])} |")
            out.append(f"| ILD of random lists | {fmt(self.diversity['ild_random'])} |")
        if self.calibration is not None:
            out.append(f"| calibration KL | {fmt(self.calibration)} |")
        out.append("")
        if self.findings:
            out.append("### Findings")
            out.append("")
            for f in self.findings:
                out.append(f"- **{f.severity.name}** `{f.code}`: {f.message}")
        else:
            out.append("No findings.")
        return "\n".join(out)


# ---------------------------------------------------------------------- helpers
class _Bootstrap:
    """Deterministic user-resampling bootstrap via count matrices."""

    def __init__(self, n: int, n_boot: int, seed: int, chunk: int = 50) -> None:
        self.n = n
        self.n_boot = n_boot
        self.seed = seed
        self.chunk = chunk

    def weights(self) -> Iterable[np.ndarray]:
        rng = np.random.default_rng(self.seed)
        done = 0
        while done < self.n_boot:
            m = min(self.chunk, self.n_boot - done)
            idx = rng.integers(0, self.n, size=(m, self.n))
            w = np.empty((m, self.n))
            for r in range(m):
                w[r] = np.bincount(idx[r], minlength=self.n)
            done += m
            yield w

    def ratio(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Bootstrap draws of ``sum(a) / sum(b)`` (``a`` may be 2-D: users x m)."""
        outs = []
        for w in self.weights():
            with np.errstate(invalid="ignore", divide="ignore"):
                num = w @ a
                den = w @ b
                outs.append(num / (den if num.ndim == den.ndim else den[:, None]))
        return np.concatenate(outs, axis=0) if outs else np.empty((0,))


def _ci(draws: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    draws = np.asarray(draws, dtype=float)
    draws = draws[np.isfinite(draws)]
    if draws.size < 2:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    lo, hi = np.quantile(draws, [a, 1 - a])
    return float(lo), float(hi)


def _ci_cols(draws: np.ndarray, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    a = (1 - level) / 2
    with np.errstate(all="ignore"):
        lo = np.nanquantile(draws, a, axis=0) if draws.size else np.array([])
        hi = np.nanquantile(draws, 1 - a, axis=0) if draws.size else np.array([])
    return lo, hi


def _boot_p(draws: np.ndarray) -> float:
    """Two-sided bootstrap p-value for H0: statistic = 0."""
    d = draws[np.isfinite(draws)]
    if d.size == 0:
        return float("nan")
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(min(1.0, max(p, 1.0 / d.size)))


def _bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (step-up, monotone)."""
    p = np.asarray(p, dtype=float)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    return out


def _gini(x: np.ndarray) -> np.ndarray:
    """Gini coefficient along the last axis (0 = equal, ->1 = concentrated)."""
    x = np.sort(np.asarray(x, dtype=float), axis=-1)
    n = x.shape[-1]
    tot = x.sum(axis=-1)
    i = np.arange(1, n + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = (2 * (x * i).sum(axis=-1)) / (n * tot) - (n + 1) / n
    return g


def _effective_n(x: np.ndarray) -> np.ndarray:
    """exp(Shannon entropy) of the exposure distribution along the last axis."""
    x = np.asarray(x, dtype=float)
    tot = x.sum(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = x / tot
        h = -np.where(p > 0, p * np.log(p), 0.0).sum(axis=-1)
    return np.exp(h)


def _top_share(x: np.ndarray, frac: float = 0.01) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    n = x.shape[-1]
    m = max(1, int(ceil(frac * n)))
    part = -np.partition(-x, m - 1, axis=-1)[..., :m]
    with np.errstate(invalid="ignore", divide="ignore"):
        return part.sum(axis=-1) / x.sum(axis=-1)


def _row_mean(mat: sparse.csr_matrix, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row mean of ``values`` over the row's nonzero columns; (mean, count)."""
    cnt = np.asarray(mat.getnnz(axis=1), dtype=float)
    s = mat @ values
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, s / np.where(cnt > 0, cnt, 1), np.nan), cnt


# ------------------------------------------------------------------------ audit
class RecsysAudit:
    """Beyond-accuracy diagnostics for recommender top-k lists.

    Parameters
    ----------
    k : int
        List cutoff. Longer lists are truncated; shorter ones are counted.
    exposure : {"uniform", "log"}
        Weight of a slot in the exposure-concentration statistics: every slot
        counts once, or rank ``r`` (0-based) counts ``1 / log2(r + 2)``.
    head_fraction : float
        Share of the catalogue (most popular first) treated as the short head;
        the rest is the long tail.
    niche_quantile, blockbuster_quantile : float
        Profile-popularity quantiles that split users with history into niche
        (below the first), blockbuster (above the second) and diverse users.
    min_group_users : int
        Smallest group (popularity group or user group) that is reported.
    max_pair_users : int
        Users sampled for the exact pairwise-overlap personalisation score.
    n_boot : int
        Bootstrap resamples over users.
    alpha : float
        Significance level for findings (after BH correction where noted).
    seed : int
        Seed for every random draw.
    """

    def __init__(
        self,
        k: int = 10,
        *,
        exposure: str = "uniform",
        head_fraction: float = 0.2,
        niche_quantile: float = 0.2,
        blockbuster_quantile: float = 0.8,
        min_group_users: int = 30,
        max_pair_users: int = 1000,
        n_boot: int = 500,
        alpha: float = 0.05,
        seed: int = 0,
    ) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        if exposure not in {"uniform", "log"}:
            raise ValueError("exposure must be 'uniform' or 'log'")
        if not 0 < head_fraction < 1:
            raise ValueError("head_fraction must be in (0, 1)")
        if not 0 < niche_quantile < blockbuster_quantile < 1:
            raise ValueError("need 0 < niche_quantile < blockbuster_quantile < 1")
        if n_boot < 0:
            raise ValueError("n_boot must be >= 0")
        self.k = int(k)
        self.exposure = exposure
        self.head_fraction = float(head_fraction)
        self.niche_quantile = float(niche_quantile)
        self.blockbuster_quantile = float(blockbuster_quantile)
        self.min_group_users = int(min_group_users)
        self.max_pair_users = int(max_pair_users)
        self.n_boot = int(n_boot)
        self.alpha = float(alpha)
        self.seed = int(seed)
        self.report_: RecsysReport | None = None

    # -------------------------------------------------------------- input prep
    @staticmethod
    def _lists_from(
        recommendations: object,
        user_col: str,
        item_col: str,
        rank_col: str | None,
        score_col: str | None,
    ) -> dict[Hashable, list[Hashable]]:
        if isinstance(recommendations, pd.DataFrame):
            df = recommendations
            for c in (user_col, item_col):
                if c not in df.columns:
                    raise KeyError(f"recommendations has no column {c!r}")
            df = df.reset_index(drop=True)
            order = np.arange(len(df))
            if rank_col is not None:
                if rank_col not in df.columns:
                    raise KeyError(f"recommendations has no column {rank_col!r}")
                df = df.assign(_o=order).sort_values([rank_col, "_o"], kind="mergesort")
            elif score_col is not None:
                if score_col not in df.columns:
                    raise KeyError(f"recommendations has no column {score_col!r}")
                df = df.assign(_o=order, _s=-df[score_col].astype(float))
                df = df.sort_values(["_s", "_o"], kind="mergesort")
            out: dict[Hashable, list[Hashable]] = {}
            for u, i in zip(df[user_col].tolist(), df[item_col].tolist()):
                out.setdefault(u, []).append(i)
            # sort_values reorders users; restore first-appearance order.
            first = list(dict.fromkeys(recommendations[user_col].tolist()))
            return {u: out[u] for u in first}
        if isinstance(recommendations, Mapping):
            return {u: list(v) for u, v in recommendations.items()}
        raise TypeError("recommendations must be a DataFrame or a mapping user -> items")

    # --------------------------------------------------------------------- fit
    def fit(
        self,
        recommendations: pd.DataFrame | Mapping[Hashable, Iterable[Hashable]],
        interactions: pd.DataFrame | None = None,
        *,
        catalog: Iterable[Hashable] | None = None,
        item_vectors: pd.DataFrame | None = None,
        item_categories: Mapping[Hashable, object] | pd.Series | None = None,
        user_groups: Mapping[Hashable, Hashable] | pd.Series | None = None,
        user_col: str = "user",
        item_col: str = "item",
        rank_col: str | None = None,
        score_col: str | None = None,
    ) -> RecsysAudit:
        """Audit ``recommendations`` (DataFrame of user/item[/rank|score] rows
        listed best-first, or a mapping ``user -> ordered items``).

        ``interactions`` (user/item rows from training) enables popularity,
        novelty, tail, already-consumed and calibration metrics.
        ``item_vectors`` is a numeric DataFrame indexed by item;
        ``item_categories`` maps item -> label or list of labels;
        ``user_groups`` maps user -> group label.
        """
        raw = self._lists_from(recommendations, user_col, item_col, rank_col, score_col)
        if not raw:
            raise ValueError("no recommendation lists")

        users = list(raw.keys())
        n_users = len(users)
        user_pos = {u: j for j, u in enumerate(users)}

        # Item index: catalogue first (if given), then any extra items seen.
        item_pos: dict[Hashable, int] = {}
        if catalog is not None:
            for it in catalog:
                item_pos.setdefault(it, len(item_pos))
            n_cat_declared = len(item_pos)
        hist_pairs: pd.DataFrame | None = None
        if interactions is not None:
            for c in (user_col, item_col):
                if c not in interactions.columns:
                    raise KeyError(f"interactions has no column {c!r}")
            hist_pairs = interactions[[user_col, item_col]].drop_duplicates()
            if catalog is None:
                for it in hist_pairs[item_col].tolist():
                    item_pos.setdefault(it, len(item_pos))

        # Truncate / dedupe lists; count anomalies.
        n_dup = 0
        n_short = 0
        n_unknown_slots = 0
        n_slots = 0
        lists: list[list[int]] = []
        for u in users:
            seen: set[Hashable] = set()
            row: list[int] = []
            for it in raw[u]:
                if it in seen:
                    n_dup += 1
                    continue
                seen.add(it)
                if len(row) >= self.k:
                    break
                if catalog is not None and it not in item_pos:
                    n_unknown_slots += 1
                if it not in item_pos:
                    item_pos[it] = len(item_pos)
                row.append(item_pos[it])
            if len(row) < self.k:
                n_short += 1
            n_slots += len(row)
            lists.append(row)
        n_items = len(item_pos)
        if catalog is None:
            in_catalog = np.ones(n_items, dtype=bool)
        else:
            in_catalog = np.zeros(n_items, dtype=bool)
            in_catalog[:n_cat_declared] = True
        n_catalog = int(in_catalog.sum())

        # Recommendation matrix (binary) and rank-weighted exposure matrix.
        indptr = np.zeros(n_users + 1, dtype=np.int64)
        indptr[1:] = np.cumsum([len(r) for r in lists])
        indices = np.fromiter((i for r in lists for i in r), dtype=np.int64, count=indptr[-1])
        ranks = np.fromiter((p for r in lists for p in range(len(r))), dtype=float)
        R = sparse.csr_matrix((np.ones(indices.size), indices, indptr), shape=(n_users, n_items))
        ew = np.ones(indices.size) if self.exposure == "uniform" else 1.0 / np.log2(ranks + 2)
        E = sparse.csr_matrix((ew, indices, indptr), shape=(n_users, n_items))
        list_len = np.diff(indptr).astype(float)
        has_list = list_len > 0

        boot = _Bootstrap(n_users, self.n_boot, self.seed)
        findings: list[RecsysFinding] = []

        def est_mean(v: np.ndarray, mask: np.ndarray | None = None) -> Estimate:
            m = np.isfinite(v) if mask is None else (mask & np.isfinite(v))
            if not m.any():
                return Estimate(float("nan"))
            a = np.where(m, v, 0.0)
            b = m.astype(float)
            val = float(a.sum() / b.sum())
            if self.n_boot == 0:
                return Estimate(val)
            return Estimate(val, *_ci(boot.ratio(a, b)))

        # ---------------------------------------------------------- coverage
        rec_count = np.asarray(R.sum(axis=0)).ravel()
        recommended = rec_count > 0
        coverage: dict[str, float] = {
            "catalog": float((recommended & in_catalog).sum() / max(n_catalog, 1)),
            "items_recommended": int((recommended & in_catalog).sum()),
        }
        list_stats = {
            "mean_length": float(list_len.mean()),
            "short_lists": int(n_short),
            "empty_lists": int((~has_list).sum()),
            "duplicate_items_dropped": int(n_dup),
            "unknown_item_slots": int(n_unknown_slots),
        }
        if n_unknown_slots:
            findings.append(
                RecsysFinding(
                    Severity.WARN,
                    "unknown_items",
                    f"{n_unknown_slots} of {n_slots} list slots hold items outside the "
                    "declared catalogue (stale or invalid item ids?)",
                    float(n_unknown_slots / max(n_slots, 1)),
                )
            )
        if n_dup:
            findings.append(
                RecsysFinding(
                    Severity.WARN,
                    "duplicate_items",
                    f"{n_dup} duplicate items inside lists were dropped (a slot wasted each)",
                    float(n_dup),
                )
            )
        if n_short:
            findings.append(
                RecsysFinding(
                    Severity.INFO,
                    "short_lists",
                    f"{n_short} of {n_users} users got fewer than {self.k} items",
                    float(n_short / n_users),
                )
            )
        if coverage["catalog"] < 0.1 and n_catalog >= 10 * self.k:
            findings.append(
                RecsysFinding(
                    Severity.WARN,
                    "low_coverage",
                    f"only {coverage['catalog']:.1%} of the catalogue is ever recommended "
                    f"({coverage['items_recommended']} of {n_catalog} items)",
                    coverage["catalog"],
                )
            )

        # --------------------------------------------------- exposure concentration
        cat_idx = np.flatnonzero(in_catalog)
        Ec = E[:, cat_idx].tocsc()
        exposure_total = np.asarray(Ec.sum(axis=0)).ravel()

        def conc_draws(fn) -> np.ndarray:
            out = []
            for w in boot.weights():
                ex = np.asarray((Ec.T @ w.T).T)
                out.append(fn(ex))
            return np.concatenate(out) if out else np.empty(0)

        concentration: dict[str, Estimate] = {}
        for name, fn in (
            ("exposure_gini", _gini),
            ("exposure_effective_items", _effective_n),
            ("exposure_top1pct_share", _top_share),
        ):
            val = float(fn(exposure_total))
            if self.n_boot and n_catalog > 1:
                # Resampling users with replacement inflates concentration (duplicated
                # users stack exposure), so shift the percentile interval by the
                # bootstrap bias: [lo - b, hi - b] with b = mean(draws) - value.
                dr = conc_draws(fn)
                dr = dr[np.isfinite(dr)]
                bias = float(dr.mean() - val) if dr.size else 0.0
                lo, hi = _ci(dr)
                concentration[name] = Estimate(val, lo - bias, hi - bias)
            else:
                concentration[name] = Estimate(val)

        # ---------------------------------------------------- popularity / history
        popularity: dict[str, Estimate] = {}
        novelty: Estimate | None = None
        seen_share: Estimate | None = None
        pop_groups: pd.DataFrame | None = None
        per_user: dict[str, np.ndarray] = {"list_length": list_len}
        H: sparse.csr_matrix | None = None
        has_hist = np.zeros(n_users, dtype=bool)
        if hist_pairs is not None and len(hist_pairs):
            hu = hist_pairs[user_col].to_numpy()
            hi = hist_pairs[item_col].map(item_pos)
            known = hi.notna().to_numpy()
            hi = hi.to_numpy()[known].astype(np.int64)
            hu = hu[known]
            n_hist_users = int(pd.unique(hu).size)
            pop = np.bincount(hi, minlength=n_items).astype(float)
            pop_frac = pop / max(n_hist_users, 1)
            ju = pd.Series(hu).map(user_pos)
            in_rec = ju.notna().to_numpy()
            H = sparse.csr_matrix(
                (np.ones(int(in_rec.sum())), (ju.to_numpy()[in_rec].astype(np.int64), hi[in_rec])),
                shape=(n_users, n_items),
            )
            H.data[:] = 1.0
            has_hist = H.getnnz(axis=1) > 0
            # Split-half history: users are *grouped* on one random half and their
            # profile popularity is *measured* on the other, so selecting "niche"
            # users on a noisy mean does not manufacture a popularity lift
            # (regression to the mean).
            Hc = H.tocoo()
            half = np.random.default_rng(self.seed + 2).random(Hc.nnz) < 0.5
            HA = sparse.csr_matrix((Hc.data[half], (Hc.row[half], Hc.col[half])), shape=H.shape)
            HB = sparse.csr_matrix((Hc.data[~half], (Hc.row[~half], Hc.col[~half])), shape=H.shape)

            # Concentration of training popularity (fixed reference).
            pc = pop[cat_idx]
            ref = {
                "exposure_gini": _gini(pc),
                "exposure_effective_items": _effective_n(pc),
                "exposure_top1pct_share": _top_share(pc),
            }
            for name, val in ref.items():
                concentration[name.replace("exposure", "history")] = Estimate(float(val))
            g_rec = concentration["exposure_gini"]
            g_hist = float(ref["exposure_gini"])
            n_rec = concentration["exposure_effective_items"]
            n_hist = float(ref["exposure_effective_items"])
            if (np.isfinite(g_hist) and g_rec.lo > g_hist + 0.02) or (
                np.isfinite(n_hist) and n_rec.hi < 0.8 * n_hist
            ):
                findings.append(
                    RecsysFinding(
                        Severity.WARN,
                        "amplifies_concentration",
                        "recommendation exposure is more concentrated than training "
                        f"popularity (Gini {g_rec.value:.3f} vs {g_hist:.3f}, effective "
                        f"items {n_rec.value:.0f} vs {n_hist:.0f}): the recommender "
                        "amplifies popularity",
                        g_rec.value - g_hist,
                    )
                )

            # Head / tail split over catalogue items by popularity.
            order = cat_idx[np.argsort(-pop[cat_idx], kind="mergesort")]
            n_head = max(1, int(ceil(self.head_fraction * n_catalog)))
            is_tail = np.zeros(n_items, dtype=bool)
            is_tail[order[n_head:]] = True
            is_cold = in_catalog & (pop == 0)
            coverage["tail"] = float((recommended & is_tail).sum() / max(int(is_tail.sum()), 1))
            coverage["cold"] = (
                float((recommended & is_cold).sum() / is_cold.sum()) if is_cold.any() else np.nan
            )
            coverage["n_tail_items"] = int(is_tail.sum())
            coverage["n_cold_items"] = int(is_cold.sum())

            arp_u, _ = _row_mean(R, pop_frac)
            aplt_u, _ = _row_mean(R, is_tail.astype(float))
            nov_val = -np.log2((pop + 1) / (n_hist_users + 1))
            nov_u, _ = _row_mean(R, nov_val)
            prof_u, _ = _row_mean(H, pop_frac)
            seen_cnt = np.asarray(R.multiply(H).sum(axis=1)).ravel()
            with np.errstate(invalid="ignore", divide="ignore"):
                seen_u = np.where(has_list, seen_cnt / np.where(has_list, list_len, 1), np.nan)
            seen_u = np.where(has_hist, seen_u, np.nan)
            per_user.update(
                arp=arp_u, aplt=aplt_u, novelty=nov_u, profile_popularity=prof_u, seen=seen_u
            )

            arp = est_mean(arp_u)
            popularity["arp"] = arp
            popularity["aplt"] = est_mean(aplt_u)
            novelty = est_mean(nov_u)
            seen_share = est_mean(seen_u)

            # Random (0) to most-popular (1) position.
            arp_rand = float(pop_frac[cat_idx].mean())
            arp_pop = float(pop_frac[order[: min(self.k, n_catalog)]].mean())
            span = arp_pop - arp_rand
            if span > 1e-12:
                popularity["popularity_position"] = Estimate(
                    (arp.value - arp_rand) / span,
                    (arp.lo - arp_rand) / span,
                    (arp.hi - arp_rand) / span,
                )
                pp = popularity["popularity_position"]
                if pp.lo > 0.5:
                    findings.append(
                        RecsysFinding(
                            Severity.WARN,
                            "popularity_bias",
                            f"lists sit {pp.value:.0%} of the way from a random to a pure "
                            "most-popular recommender (average recommended item reaches "
                            f"{arp.value:.1%} of users vs {arp_rand:.1%} for a random item)",
                            pp.value,
                        )
                    )
            if seen_share.value > 0 and (np.isnan(seen_share.lo) or seen_share.lo > 0.01):
                findings.append(
                    RecsysFinding(
                        Severity.WARN,
                        "recommends_consumed",
                        f"{seen_share.value:.1%} of list slots are items the user already "
                        "interacted with (intended for repeat consumption? otherwise filter)",
                        seen_share.value,
                    )
                )

            # Popularity calibration by user type.
            prof_a, n_a = _row_mean(HA, pop_frac)
            prof_b, n_b = _row_mean(HB, pop_frac)
            pop_groups = self._popularity_groups(
                prof_a,
                prof_b,
                arp_u,
                aplt_u,
                nov_u,
                (n_a > 0) & (n_b > 0) & has_list,
                boot,
                findings,
            )
        elif hist_pairs is not None:
            raise ValueError("interactions is empty")

        # ---------------------------------------------------------- personalisation
        personalization = self._personalization(R, lists, has_list, findings)

        # ---------------------------------------------------------------- diversity
        diversity: dict[str, Estimate | float] | None = None
        if item_vectors is not None:
            diversity, ild_u = self._diversity(item_vectors, item_pos, R, cat_idx, est_mean)
            per_user["ild"] = ild_u
            d = diversity["ild"]
            rnd = diversity["ild_random"]
            if isinstance(d, Estimate) and np.isfinite(rnd) and d.hi < 0.5 * rnd:
                findings.append(
                    RecsysFinding(
                        Severity.WARN,
                        "homogeneous_lists",
                        f"intra-list diversity {d.value:.3f} is under half that of random "
                        f"lists ({rnd:.3f}): lists are near-duplicates of one item",
                        d.value,
                    )
                )

        # -------------------------------------------------------------- calibration
        calibration: Estimate | None = None
        genres: pd.DataFrame | None = None
        if item_categories is not None:
            if H is None:
                raise ValueError("item_categories needs interactions (user history)")
            calibration, genres, kl_u = self._calibration(
                item_categories, item_pos, R, H, boot, est_mean, findings
            )
            per_user["calibration_kl"] = kl_u

        # -------------------------------------------------------------- user groups
        groups: pd.DataFrame | None = None
        if user_groups is not None:
            groups = self._user_groups(user_groups, users, per_user, boot, findings)

        users_df = pd.DataFrame(per_user, index=pd.Index(users, name="user"))
        findings.sort(key=lambda f: -int(f.severity))
        self.report_ = RecsysReport(
            k=self.k,
            n_users=n_users,
            n_catalog=n_catalog,
            lists=list_stats,
            coverage=coverage,
            concentration=concentration,
            popularity=popularity,
            novelty=novelty,
            seen_share=seen_share,
            personalization=personalization,
            popularity_groups=pop_groups,
            diversity=diversity,
            calibration=calibration,
            genres=genres,
            groups=groups,
            users=users_df,
            findings=findings,
        )
        return self

    def report(self) -> RecsysReport:
        if self.report_ is None:
            raise RuntimeError("call fit() first")
        return self.report_

    # ---------------------------------------------------------------- sections
    def _popularity_groups(
        self,
        prof_split: np.ndarray,
        prof_u: np.ndarray,
        arp_u: np.ndarray,
        aplt_u: np.ndarray,
        nov_u: np.ndarray,
        valid: np.ndarray,
        boot: _Bootstrap,
        findings: list[RecsysFinding],
    ) -> pd.DataFrame | None:
        if valid.sum() < 3 * self.min_group_users:
            return None
        ps = prof_split
        q_lo, q_hi = np.quantile(ps[valid], [self.niche_quantile, self.blockbuster_quantile])
        label = np.full(ps.shape, "", dtype=object)
        label[valid & (ps < q_lo)] = "niche"
        label[valid & (ps > q_hi)] = "blockbuster"
        label[valid & (ps >= q_lo) & (ps <= q_hi)] = "diverse"

        rows = []
        lift_draws: dict[str, np.ndarray] = {}
        p0 = np.where(valid, prof_u, 0.0)
        r0 = np.where(valid, arp_u, 0.0)
        for g in ("niche", "diverse", "blockbuster"):
            m = (label == g).astype(float)
            n_g = int(m.sum())
            if n_g < self.min_group_users:
                continue
            gap_p = float((p0 * m).sum() / n_g)
            gap_r = float((r0 * m).sum() / n_g)
            lift = gap_r / gap_p - 1 if gap_p > 0 else np.nan
            if self.n_boot:
                d = boot.ratio(r0 * m, p0 * m) - 1
                lift_draws[g] = d
                lo, hi = _ci(d)
            else:
                lo = hi = np.nan
            rows.append(
                {
                    "group": g,
                    "n_users": n_g,
                    "profile_popularity": gap_p,
                    "rec_popularity": gap_r,
                    "popularity_lift": lift,
                    "lift_lo": lo,
                    "lift_hi": hi,
                    "aplt": float(np.nanmean(np.where(m > 0, aplt_u, np.nan))),
                    "novelty": float(np.nanmean(np.where(m > 0, nov_u, np.nan))),
                }
            )
        if not rows:
            return None
        df = pd.DataFrame(rows).set_index("group")
        if "niche" in df.index:
            n = df.loc["niche"]
            if n["lift_lo"] > 0.25:
                findings.append(
                    RecsysFinding(
                        Severity.WARN,
                        "niche_users_mainstreamed",
                        f"niche users' lists are {n['popularity_lift']:.0%} more popular than "
                        f"their own history (CI {n['lift_lo']:.0%}..{n['lift_hi']:.0%})",
                        float(n["popularity_lift"]),
                    )
                )
            if "blockbuster" in df.index and "niche" in lift_draws:
                diff = lift_draws["niche"] - lift_draws["blockbuster"]
                lo, hi = _ci(diff)
                df.attrs["niche_minus_blockbuster"] = Estimate(
                    float(n["popularity_lift"] - df.loc["blockbuster", "popularity_lift"]), lo, hi
                )
                if lo > 0:
                    findings.append(
                        RecsysFinding(
                            Severity.INFO,
                            "unequal_popularity_calibration",
                            "popularity lift is larger for niche than for blockbuster users "
                            f"(difference {df.attrs['niche_minus_blockbuster'].value:.2f}, "
                            f"CI {lo:.2f}..{hi:.2f})",
                            df.attrs["niche_minus_blockbuster"].value,
                        )
                    )
        return df

    def _personalization(
        self,
        R: sparse.csr_matrix,
        lists: list[list[int]],
        has_list: np.ndarray,
        findings: list[RecsysFinding],
    ) -> dict[str, float]:
        idx = np.flatnonzero(has_list)
        out: dict[str, float] = {}
        if idx.size >= 2:
            if idx.size > self.max_pair_users:
                rng = np.random.default_rng(self.seed + 1)
                idx = np.sort(rng.choice(idx, size=self.max_pair_users, replace=False))
            S = R[idx]
            inter = (S @ S.T).toarray()
            size = np.asarray(S.getnnz(axis=1), dtype=float)
            union = size[:, None] + size[None, :] - inter
            iu = np.triu_indices(idx.size, 1)
            jac = inter[iu] / union[iu]
            out["mean_jaccard"] = float(jac.mean())
            out["personalization"] = float(1 - jac.mean())
            out["pair_users"] = int(idx.size)
        else:
            out["mean_jaccard"] = float("nan")
            out["personalization"] = float("nan")
            out["pair_users"] = int(idx.size)
        counts = Counter(frozenset(r) for r, h in zip(lists, has_list) if h)
        top = counts.most_common(1)[0][1] if counts else 0
        out["modal_list_share"] = float(top / max(int(has_list.sum()), 1))
        out["distinct_lists"] = int(len(counts))
        if out["modal_list_share"] > 0.2 and has_list.sum() >= 20:
            findings.append(
                RecsysFinding(
                    Severity.WARN,
                    "identical_lists",
                    f"{out['modal_list_share']:.0%} of users receive the same item set "
                    "(non-personalised fallback?)",
                    out["modal_list_share"],
                )
            )
        elif np.isfinite(out["personalization"]) and out["personalization"] < 0.5:
            findings.append(
                RecsysFinding(
                    Severity.WARN,
                    "low_personalization",
                    f"two users' lists share {out['mean_jaccard']:.0%} of items on average "
                    "(Jaccard)",
                    out["personalization"],
                )
            )
        return out

    def _diversity(self, item_vectors, item_pos, R, cat_idx, est_mean):
        if not isinstance(item_vectors, pd.DataFrame):
            raise TypeError("item_vectors must be a DataFrame indexed by item")
        V = item_vectors.to_numpy(dtype=float)
        norms = np.linalg.norm(V, axis=1)
        ok = np.isfinite(V).all(axis=1) & (norms > 0)
        d = V.shape[1]
        Vn = np.zeros((R.shape[1], d))
        has_vec = np.zeros(R.shape[1], dtype=bool)
        for it, v, n, good in zip(item_vectors.index, V, norms, ok):
            j = item_pos.get(it)
            if j is not None and good:
                Vn[j] = v / n
                has_vec[j] = True
        Rv = R[:, np.flatnonzero(has_vec)]
        Vv = Vn[has_vec]
        m = np.asarray(Rv.getnnz(axis=1), dtype=float)
        s = np.asarray(Rv @ Vv)
        sq = (s * s).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_sim = np.where(m >= 2, (sq - m) / (m * (m - 1)), np.nan)
        ild_u = 1 - mean_sim
        # Exact expectation over random distinct pairs from catalogue items.
        cv = Vn[cat_idx][has_vec[cat_idx]]
        N = cv.shape[0]
        if N >= 2:
            tot = cv.sum(axis=0)
            rand = 1 - ((tot @ tot) - N) / (N * (N - 1))
        else:
            rand = float("nan")
        slots = R.nnz
        return (
            {
                "ild": est_mean(ild_u),
                "ild_random": float(rand),
                "vector_coverage": float(Rv.nnz / max(slots, 1)),
            },
            ild_u,
        )

    def _calibration(self, item_categories, item_pos, R, H, boot, est_mean, findings):
        cats = (
            item_categories.to_dict()
            if isinstance(item_categories, pd.Series)
            else dict(item_categories)
        )
        labels: dict[Hashable, int] = {}
        rows, cols, vals = [], [], []
        for it, lab in cats.items():
            j = item_pos.get(it)
            if j is None or lab is None:
                continue
            if isinstance(lab, (list, tuple, set, frozenset, np.ndarray)):
                labs = [x for x in lab if x is not None and x == x]
            else:
                labs = [lab] if lab == lab else []
            labs = list(dict.fromkeys(labs))
            for x in labs:
                rows.append(j)
                cols.append(labels.setdefault(x, len(labels)))
                vals.append(1.0 / len(labs))
        if not labels:
            raise ValueError("item_categories matched no items")
        C = sparse.csr_matrix((vals, (rows, cols)), shape=(R.shape[1], len(labels)))
        P = np.asarray((H @ C).todense())
        Q = np.asarray((R @ C).todense())
        ps = P.sum(axis=1, keepdims=True)
        qs = Q.sum(axis=1, keepdims=True)
        valid = (ps[:, 0] > 0) & (qs[:, 0] > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            P = np.where(valid[:, None], P / np.where(ps > 0, ps, 1), 0.0)
            Q = np.where(valid[:, None], Q / np.where(qs > 0, qs, 1), 0.0)
            Qt = (1 - _CAL_ALPHA) * Q + _CAL_ALPHA * P
            terms = np.where(P > 0, P * np.log(P / np.where(Qt > 0, Qt, 1)), 0.0)
        kl_u = np.where(valid, terms.sum(axis=1), np.nan)
        cal = est_mean(kl_u)

        vm = valid.astype(float)[:, None]
        prof_share = (P * vm).sum(axis=0) / max(vm.sum(), 1)
        rec_share = (Q * vm).sum(axis=0) / max(vm.sum(), 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = rec_share / prof_share
        if self.n_boot:
            draws = boot.ratio(Q * vm, P * vm)
            lo, hi = _ci_cols(draws)
        else:
            lo = hi = np.full(len(labels), np.nan)
        names = list(labels.keys())
        genres = pd.DataFrame(
            {
                "profile_share": prof_share,
                "rec_share": rec_share,
                "ratio": ratio,
                "ratio_lo": lo,
                "ratio_hi": hi,
            },
            index=pd.Index(names, name="category"),
        ).sort_values("ratio")
        for g, r in genres.iterrows():
            if r["profile_share"] < 0.02:
                continue
            if r["ratio_hi"] < 0.5:
                findings.append(
                    RecsysFinding(
                        Severity.WARN,
                        "category_crowded_out",
                        f"category {g!r} is {r['profile_share']:.1%} of user histories but "
                        f"{r['rec_share']:.1%} of recommendations (x{r['ratio']:.2f})",
                        float(r["ratio"]),
                    )
                )
            elif r["ratio_lo"] > 2:
                findings.append(
                    RecsysFinding(
                        Severity.INFO,
                        "category_over_served",
                        f"category {g!r} gets {r['rec_share']:.1%} of recommendations vs "
                        f"{r['profile_share']:.1%} of histories (x{r['ratio']:.2f})",
                        float(r["ratio"]),
                    )
                )
        return cal, genres, kl_u

    def _user_groups(self, user_groups, users, per_user, boot, findings):
        g = user_groups.to_dict() if isinstance(user_groups, pd.Series) else dict(user_groups)
        lab = pd.Series([g.get(u) for u in users], dtype=object)
        metrics = {k: v for k, v in per_user.items() if k != "list_length"}
        metrics["list_length"] = per_user["list_length"]
        rows = []
        present = list(pd.unique(lab.dropna()))
        # With exactly two groups (and every user labelled) the second is a mirror.
        if len(present) == 2 and lab.notna().all():
            present = present[:1]
        for grp in present:
            m = (lab == grp).to_numpy()
            if m.sum() < self.min_group_users or (~m).sum() < self.min_group_users:
                continue
            for name, v in metrics.items():
                ok = np.isfinite(v)
                a_in, b_in = np.where(ok & m, v, 0.0), (ok & m).astype(float)
                a_out, b_out = np.where(ok & ~m, v, 0.0), (ok & ~m).astype(float)
                if b_in.sum() < self.min_group_users or b_out.sum() < self.min_group_users:
                    continue
                v_in = a_in.sum() / b_in.sum()
                v_out = a_out.sum() / b_out.sum()
                if self.n_boot:
                    d = boot.ratio(np.c_[a_in, a_out], np.c_[b_in, b_out])
                    diff = d[:, 0] - d[:, 1]
                    lo, hi = _ci(diff)
                    p = _boot_p(diff)
                else:
                    lo = hi = p = np.nan
                rows.append(
                    {
                        "group": grp,
                        "metric": name,
                        "n_users": int(b_in.sum()),
                        "group_value": float(v_in),
                        "rest_value": float(v_out),
                        "diff": float(v_in - v_out),
                        "diff_lo": lo,
                        "diff_hi": hi,
                        "p_value": p,
                    }
                )
        if not rows:
            return None
        df = pd.DataFrame(rows)
        pv = df["p_value"].to_numpy(dtype=float)
        adj = np.full(pv.shape, np.nan)
        fin = np.isfinite(pv)
        if fin.any():
            adj[fin] = _bh_adjust(pv[fin])
        df["p_adjusted"] = adj
        df["significant"] = df["p_adjusted"] < self.alpha
        for _, r in df[df["significant"]].iterrows():
            findings.append(
                RecsysFinding(
                    Severity.INFO,
                    "group_gap",
                    f"group {r['group']!r}: {r['metric']} {r['group_value']:.3g} vs "
                    f"{r['rest_value']:.3g} for other users (adj. p={r['p_adjusted']:.3g})",
                    float(r["diff"]),
                )
            )
        return df.set_index(["group", "metric"])
