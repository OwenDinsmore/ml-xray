"""Novelty audit: does evaluation performance depend on closeness to the training data?

A held-out score is an average over rows that can sit anywhere from "an exact copy
of a training row" to "far outside anything the model saw".  When the evaluation
set has many near-copies of training rows (duplicated records, augmented images,
the same user on both sides of a random split), the headline score measures
lookup, not generalisation.  When production rows are more novel than the
evaluation rows, the headline score is optimistic.

:class:`NoveltyAudit` answers, from predictions only (no model is trained):

- **How close is each evaluation row to training?**  Nearest-training-row
  distance on standardised features, turned into a *novelty percentile* against
  the training set's own leave-one-out nearest-neighbour distances.  Exact and
  near duplicates and out-of-support rows (beyond the training set's 99th
  percentile of leave-one-out distance) are counted.
- **Does the score fall with distance?**  Near duplicates form their own stratum;
  the remaining (clean) rows are split into equal-count distance bins.  Each
  stratum gets a bootstrap CI, plus the far-minus-near bin gap and a permutation
  test of the rank correlation between distance and per-row loss (clean rows).
- **How much do near duplicates inflate the score?**  Score on all rows minus the
  score on the clean (non-near-duplicate) rows, with a bootstrap CI and a Welch
  test of duplicate vs clean loss.
- **Is the model worse out of support?**  Out-of-support vs in-support loss.
- **Does it beat a lookup?**  With ``y_train``, the nearest training row's label
  is a 1-NN "memorisation" baseline; the paired model-minus-lookup difference is
  reported overall and per bin.
- **What score should production expect?**  With unlabelled ``X_target`` rows,
  their distances are binned on the evaluation bin edges and the per-bin scores
  are reweighted to the target's novelty mix (bootstrap CI over both sets).  The
  near-duplicate share in evaluation vs target is tested too.

All p-values share one Benjamini-Hochberg family, so a model whose errors don't
depend on distance raises a finding in roughly ``alpha`` of datasets.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, ttest_ind
from sklearn.neighbors import NearestNeighbors

__all__ = ["NoveltyAudit", "NoveltyReport"]

_METRICS = {
    # name: higher_is_better
    "accuracy": True,
    "log_loss": False,
    "brier": False,
    "abs_error": False,
    "squared_error": False,
    "custom": False,
}


def _bh(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values (NaN entries pass through)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out.tolist()
    q = p[ok]
    m = q.size
    order = np.argsort(q)
    ranked = q[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.clip(ranked, 0.0, 1.0)
    out[ok] = adj
    return out.tolist()


def _encode(X_train: Any, others: list[Any]) -> tuple[np.ndarray, list[np.ndarray | None]]:
    """Standardise numeric columns (train mean/std) and one-hot categoricals."""
    if isinstance(X_train, pd.DataFrame):
        frames = [X_train] + [o for o in others if o is not None]
        cols = list(X_train.columns)
        for o in frames[1:]:
            if not isinstance(o, pd.DataFrame):
                raise TypeError("X_eval / X_target must be DataFrames when X_train is")
            missing = set(cols) - set(o.columns)
            if missing:
                raise ValueError(f"columns missing from an evaluation frame: {sorted(missing)}")
        num = [c for c in cols if pd.api.types.is_numeric_dtype(X_train[c])]
        cat = [c for c in cols if c not in num]
        tr_num = X_train[num].astype(float)
        mu = tr_num.mean()
        sd = tr_num.std(ddof=0).replace(0.0, 1.0).fillna(1.0)
        mu = mu.fillna(0.0)

        def enc(df: pd.DataFrame) -> np.ndarray:
            parts = []
            if num:
                z = (df[num].astype(float) - mu) / sd
                parts.append(z.fillna(0.0).to_numpy())
            if cat:
                levels = {c: pd.Index(X_train[c].astype(str).unique()) for c in cat}
                for c in cat:
                    vals = df[c].astype(str).to_numpy()
                    # one-hot scaled so a differing level adds 1 to the squared distance
                    oh = (vals[:, None] == levels[c].to_numpy()[None, :]).astype(float)
                    parts.append(oh / np.sqrt(2.0))
            return np.hstack(parts) if parts else np.zeros((len(df), 0))

        out_tr = enc(X_train)
        outs = [None if o is None else enc(o) for o in others]
        return out_tr, outs

    tr = np.asarray(X_train, dtype=float)
    if tr.ndim == 1:
        tr = tr[:, None]
    mu = np.nanmean(tr, axis=0)
    sd = np.nanstd(tr, axis=0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    mu[~np.isfinite(mu)] = 0.0

    def enc_arr(a: Any) -> np.ndarray:
        a = np.asarray(a, dtype=float)
        if a.ndim == 1:
            a = a[:, None]
        if a.shape[1] != tr.shape[1]:
            raise ValueError(f"feature count mismatch: {a.shape[1]} vs {tr.shape[1]} in X_train")
        z = (a - mu) / sd
        return np.where(np.isfinite(z), z, 0.0)

    return enc_arr(tr), [None if o is None else enc_arr(o) for o in others]


def _row_scores(
    metric: str,
    y: np.ndarray,
    y_pred: np.ndarray | None,
    y_proba: np.ndarray | None,
    classes: np.ndarray | None,
) -> np.ndarray:
    if metric == "accuracy":
        return (np.asarray(y_pred) == y).astype(float)
    if metric == "abs_error":
        return np.abs(np.asarray(y_pred, dtype=float) - y.astype(float))
    if metric == "squared_error":
        return (np.asarray(y_pred, dtype=float) - y.astype(float)) ** 2
    P = np.asarray(y_proba, dtype=float)
    if P.ndim == 1:
        P = np.column_stack([1.0 - P, P])
        cls = np.array([0, 1]) if classes is None else np.asarray(classes)
    else:
        cls = np.arange(P.shape[1]) if classes is None else np.asarray(classes)
    if len(cls) != P.shape[1]:
        raise ValueError("classes must have one entry per probability column")
    pos = {c: i for i, c in enumerate(cls.tolist())}
    try:
        idx = np.array([pos[v] for v in y.tolist()])
    except KeyError as e:
        raise ValueError(f"label {e.args[0]!r} not among the probability classes") from e
    if metric == "log_loss":
        p = np.clip(P[np.arange(len(y)), idx], 1e-15, 1.0)
        return -np.log(p)
    onehot = np.zeros_like(P)
    onehot[np.arange(len(y)), idx] = 1.0
    return ((P - onehot) ** 2).sum(axis=1)


@dataclass
class NoveltyReport:
    """Result of :meth:`NoveltyAudit.fit`."""

    metric: str
    higher_is_better: bool
    n_eval: int
    n_train: int
    score: float
    score_ci: tuple[float, float]
    distance_scale: float
    exact_dup_share: float
    near_dup_share: float
    out_of_support_share: float
    near_dup_threshold: float
    support_threshold: float
    clean_score: float
    inflation: float
    inflation_ci: tuple[float, float]
    inflation_p: float
    trend_rho: float
    trend_p: float
    gap_far_minus_near: float
    gap_ci: tuple[float, float]
    oos_score: float
    in_support_score: float
    oos_p: float
    lookup_score: float | None
    lookup_diff: float | None
    lookup_diff_ci: tuple[float, float] | None
    target_n: int | None
    target_score: float | None
    target_score_ci: tuple[float, float] | None
    target_near_dup_share: float | None
    target_dup_p: float | None
    bins: pd.DataFrame
    rows: pd.DataFrame
    findings: list[dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(f["severity"] == "warning" for f in self.findings)

    def bins_frame(self) -> pd.DataFrame:
        return self.bins.copy()

    def to_frame(self) -> pd.DataFrame:
        """Per evaluation row: distance, novelty percentile, flags, score."""
        return self.rows.copy()

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {}
        for k, v in self.__dict__.items():
            if k in ("bins", "rows"):
                continue
            d[k] = v
        d["bins"] = json.loads(self.bins.to_json(orient="records"))
        d["ok"] = self.ok
        return json.loads(json.dumps(d, default=_jsonable))

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def summary(self) -> str:
        arrow = "higher is better" if self.higher_is_better else "lower is better"
        lines = [
            f"NoveltyAudit — {self.metric} ({arrow}), {self.n_eval} eval rows vs "
            f"{self.n_train} train rows",
            f"  score {self.score:.4f} [{self.score_ci[0]:.4f}, {self.score_ci[1]:.4f}]",
            f"  exact dups {self.exact_dup_share:.1%}, near dups {self.near_dup_share:.1%}, "
            f"out of support {self.out_of_support_share:.1%}",
            f"  clean score {self.clean_score:.4f}; inflation {self.inflation:+.4f} "
            f"[{self.inflation_ci[0]:+.4f}, {self.inflation_ci[1]:+.4f}]",
            f"  far-minus-near gap {self.gap_far_minus_near:+.4f} "
            f"[{self.gap_ci[0]:+.4f}, {self.gap_ci[1]:+.4f}], "
            f"rank corr(distance, loss) {self.trend_rho:+.3f} (p={self.trend_p:.3g})",
        ]
        if self.lookup_diff is not None:
            lo, hi = self.lookup_diff_ci  # type: ignore[misc]
            lines.append(
                f"  1-NN lookup score {self.lookup_score:.4f}; model minus lookup "
                f"{self.lookup_diff:+.4f} [{lo:+.4f}, {hi:+.4f}]"
            )
        if self.target_score is not None:
            lo, hi = self.target_score_ci  # type: ignore[misc]
            lines.append(
                f"  expected score at target novelty mix ({self.target_n} rows): "
                f"{self.target_score:.4f} [{lo:.4f}, {hi:.4f}]; target near dups "
                f"{self.target_near_dup_share:.1%}"
            )
        if self.findings:
            lines.append("  findings:")
            lines += [f"   - [{f['severity']}] {f['message']}" for f in self.findings]
        else:
            lines.append("  no findings")
        return "\n".join(lines)

    def to_html(self) -> str:
        items = "".join(f"<li>[{f['severity']}] {f['message']}</li>" for f in self.findings)
        return (
            "<section class='ml-xray-novelty'><h2>Novelty audit</h2>"
            f"<pre>{_escape(self.summary())}</pre>"
            f"<ul>{items}</ul>{self.bins.to_html(index=False, float_format='%.4f')}</section>"
        )


def _escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _jsonable(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


class NoveltyAudit:
    """Audit how evaluation performance depends on distance to the training data.

    Parameters
    ----------
    metric : {"auto", "accuracy", "log_loss", "brier", "abs_error", "squared_error"}
        Per-row score. ``"auto"`` picks ``log_loss`` when only ``y_proba`` is
        given, ``abs_error`` for float predictions with many distinct values and
        ``accuracy`` otherwise.  A per-row ``loss`` passed to :meth:`fit`
        overrides this (lower is better).
    distance : {"euclidean", "cosine"}
        Distance on the standardised feature space.
    n_bins : int
        Equal-count bins of distance over the clean (non-near-duplicate) rows.
    near_dup_factor : float
        A row is a near duplicate when its distance is at most this multiple of
        the median training leave-one-out nearest-neighbour distance.
    support_quantile : float
        Rows beyond this quantile of the training leave-one-out distances are
        out of support.
    n_boot, n_perm : int
        Bootstrap replicates for CIs and permutations for the trend test.
    alpha : float
        FDR level for findings (one BH family).
    max_reference : int
        Training rows sampled to build the leave-one-out reference distribution.
    min_rows : int
        Minimum rows on each side of a two-group comparison before it is tested.
    """

    def __init__(
        self,
        metric: str = "auto",
        distance: str = "euclidean",
        n_bins: int = 5,
        near_dup_factor: float = 0.1,
        support_quantile: float = 0.99,
        n_boot: int = 500,
        n_perm: int = 999,
        alpha: float = 0.05,
        max_reference: int = 5000,
        min_rows: int = 20,
        random_state: int = 0,
    ) -> None:
        if metric != "auto" and metric not in _METRICS:
            raise ValueError(f"unknown metric {metric!r}; choose from {sorted(_METRICS)}")
        if distance not in ("euclidean", "cosine"):
            raise ValueError("distance must be 'euclidean' or 'cosine'")
        if n_bins < 2:
            raise ValueError("n_bins must be at least 2")
        if not 0.5 < support_quantile < 1.0:
            raise ValueError("support_quantile must be in (0.5, 1)")
        if near_dup_factor < 0:
            raise ValueError("near_dup_factor must be non-negative")
        self.metric = metric
        self.distance = distance
        self.n_bins = n_bins
        self.near_dup_factor = near_dup_factor
        self.support_quantile = support_quantile
        self.n_boot = n_boot
        self.n_perm = n_perm
        self.alpha = alpha
        self.max_reference = max_reference
        self.min_rows = min_rows
        self.random_state = random_state

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        X_train: Any,
        X_eval: Any,
        y_eval: Any,
        y_pred: Any = None,
        y_proba: Any = None,
        *,
        y_train: Any = None,
        X_target: Any = None,
        loss: Any = None,
        classes: Any = None,
    ) -> NoveltyReport:
        rng = np.random.default_rng(self.random_state)
        y = np.asarray(y_eval)
        n = len(y)
        if n < 2 * self.n_bins:
            raise ValueError(f"need at least {2 * self.n_bins} evaluation rows")
        metric = self._resolve_metric(y_pred, y_proba, loss)
        hib = _METRICS[metric]
        for arr in (y_pred, y_proba, loss):
            if arr is not None and len(arr) != n:
                raise ValueError("predictions / loss must have one entry per evaluation row")
        if loss is not None:
            scores = np.asarray(loss, dtype=float)
        else:
            scores = _row_scores(
                metric,
                y,
                None if y_pred is None else np.asarray(y_pred),
                y_proba,
                None if classes is None else np.asarray(classes),
            )
        if scores.shape != (n,):
            raise ValueError("predictions / loss must have one entry per evaluation row")
        if not np.all(np.isfinite(scores)):
            raise ValueError("non-finite per-row scores")

        Xtr, (Xev, Xtg) = _encode(X_train, [X_eval, X_target])
        assert Xev is not None
        if len(Xev) != n:
            raise ValueError("X_eval and y_eval lengths differ")
        n_train = len(Xtr)
        if n_train < 3:
            raise ValueError("need at least 3 training rows")

        nn = NearestNeighbors(n_neighbors=1, metric=self.distance).fit(Xtr)
        d_eval, j_eval = nn.kneighbors(Xev, n_neighbors=1)
        d_eval, j_eval = d_eval[:, 0], j_eval[:, 0]

        m_ref = min(n_train, self.max_reference)
        ref_idx = np.sort(rng.choice(n_train, size=m_ref, replace=False))
        d_ref_all, j_ref_all = nn.kneighbors(Xtr[ref_idx], n_neighbors=2)
        # leave-one-out: drop the self-match (it may not be in column 0 when ties exist)
        self_first = j_ref_all[:, 0] == ref_idx
        d_ref = np.where(self_first, d_ref_all[:, 1], d_ref_all[:, 0])
        d_ref_sorted = np.sort(d_ref)
        scale = float(np.median(d_ref))
        if scale <= 0:
            pos = d_ref[d_ref > 0]
            scale = float(np.median(pos)) if pos.size else 1.0

        exact_tol = 1e-9 * max(scale, 1.0)
        near_thr = self.near_dup_factor * scale
        support_thr = float(np.quantile(d_ref, self.support_quantile))
        pct = np.searchsorted(d_ref_sorted, d_eval, side="right") / m_ref
        exact = d_eval <= exact_tol
        near = d_eval <= max(near_thr, exact_tol)
        oos = d_eval > support_thr

        # strata: 0 = near duplicates, 1..K = equal-count distance bins over the clean rows
        clean = ~near
        n_clean = int(clean.sum())
        K = max(1, min(self.n_bins, n_clean // 2)) if n_clean else 0
        strata = np.zeros(n, dtype=int)
        edges = np.array([])
        if K:
            dc = d_eval[clean]
            rank = np.argsort(np.argsort(dc, kind="stable"), kind="stable")
            cb = np.minimum(rank * K // n_clean, K - 1)
            strata[clean] = cb + 1
            edges = np.array([dc[cb == b].max() for b in range(K - 1)])
        S = K + 1
        members = [np.flatnonzero(strata == k) for k in range(S)]

        lookup = None
        if y_train is not None and metric in ("accuracy", "abs_error", "squared_error"):
            ytr = np.asarray(y_train)
            if len(ytr) != n_train:
                raise ValueError("y_train length differs from X_train")
            lookup = _row_scores(metric, y, ytr[j_eval], None, None)

        tstrata = None
        tnear = None
        if Xtg is not None:
            d_tg = nn.kneighbors(Xtg, n_neighbors=1)[0][:, 0]
            tnear = d_tg <= max(near_thr, exact_tol)
            tstrata = np.where(
                tnear, 0, np.minimum(np.searchsorted(edges, d_tg, side="left"), K - 1) + 1
            )
            if K == 0:
                tstrata = np.zeros(len(d_tg), dtype=int)

        # -------------------------------------------------------- statistics
        sgn = -1.0 if hib else 1.0  # loss = sgn * score (higher loss = worse)
        lossv = sgn * scores
        score = float(scores.mean())
        clean_score = float(scores[clean].mean()) if n_clean else float("nan")
        inflation = score - clean_score
        cnt = np.array([m.size for m in members], dtype=float)

        def smeans(s: np.ndarray, st: np.ndarray) -> np.ndarray:
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.bincount(st, weights=s, minlength=S) / cnt

        st_mean = smeans(scores, strata)
        gap = float(st_mean[K] - st_mean[1]) if K >= 2 else float("nan")
        oos_score = float(scores[oos].mean()) if oos.any() else float("nan")
        ins_score = float(scores[~oos].mean()) if (~oos).any() else float("nan")
        if lookup is not None:
            lk_mean = smeans(lookup, strata)
            lookup_score = float(lookup.mean())
            lookup_diff = score - lookup_score
        target_score = float("nan")
        if tstrata is not None:
            t_share = np.bincount(tstrata, minlength=S) / len(tstrata)
            target_score = _mix(t_share, st_mean)

        B = self.n_boot
        bs_score = np.empty(B)
        bs_infl = np.empty(B)
        bs_gap = np.empty(B)
        bs_st = np.empty((B, S))
        bs_lk = np.empty(B)
        bs_lk_st = np.empty((B, S))
        bs_tg = np.empty(B)
        for b in range(B):
            # stratified resampling keeps every stratum at its observed size
            idx = np.concatenate([rng.choice(m, size=m.size) for m in members if m.size])
            s = scores[idx]
            st = strata[idx]
            bs_score[b] = s.mean()
            bm = smeans(s, st)
            bs_st[b] = bm
            bs_infl[b] = s.mean() - (s[st > 0].mean() if n_clean else np.nan)
            bs_gap[b] = bm[K] - bm[1] if K >= 2 else np.nan
            if lookup is not None:
                lk = lookup[idx]
                bs_lk[b] = s.mean() - lk.mean()
                bs_lk_st[b] = bm - smeans(lk, st)
            if tstrata is not None:
                tb = tstrata[rng.integers(0, len(tstrata), size=len(tstrata))]
                bs_tg[b] = _mix(np.bincount(tb, minlength=S) / len(tb), bm)

        def ci(a: np.ndarray) -> tuple[float, float]:
            a = a[np.isfinite(a)]
            if a.size == 0:
                return (float("nan"), float("nan"))
            lo, hi = np.quantile(a, [0.025, 0.975])
            return (float(lo), float(hi))

        # trend among clean rows: rank corr(distance, loss) with a permutation p-value
        rho, trend_p = float("nan"), float("nan")
        if n_clean >= self.min_rows:
            rd = _ranks(d_eval[clean])
            rl = _ranks(lossv[clean])
            rho = _corr(rd, rl)
            if np.isfinite(rho):
                perm = np.array([_corr(rd, rng.permutation(rl)) for _ in range(self.n_perm)])
                hits = np.sum(np.abs(perm) >= abs(rho) - 1e-12)
                trend_p = float((1 + hits) / (self.n_perm + 1))

        infl_p = self._two_group_p(lossv[near], lossv[clean])
        oos_p = self._two_group_p(lossv[oos], lossv[~oos])
        dup_p = float("nan")
        if tnear is not None:
            dup_p = _two_prop_p(int(near.sum()), n, int(tnear.sum()), len(tnear))

        # -------------------------------------------------------- strata table
        def per(fn: Any) -> list[float]:
            return [float(fn(m)) if m.size else float("nan") for m in members]

        st_ci = [ci(bs_st[:, k]) if cnt[k] else (np.nan, np.nan) for k in range(S)]
        tab: dict[str, Any] = {
            "stratum": ["near_dup"] + [f"d{k}" for k in range(1, S)],
            "n": cnt.astype(int),
            "distance_min": per(lambda m: d_eval[m].min()),
            "distance_max": per(lambda m: d_eval[m].max()),
            "novelty_pct_mean": per(lambda m: pct[m].mean()),
            "oos_share": per(lambda m: oos[m].mean()),
            "score": st_mean,
            "score_lo": [c[0] for c in st_ci],
            "score_hi": [c[1] for c in st_ci],
        }
        if lookup is not None:
            dci = [ci(bs_lk_st[:, k]) if cnt[k] else (np.nan, np.nan) for k in range(S)]
            tab["lookup_score"] = lk_mean
            tab["model_minus_lookup"] = st_mean - lk_mean
            tab["diff_lo"] = [c[0] for c in dci]
            tab["diff_hi"] = [c[1] for c in dci]
        if tstrata is not None:
            tab["target_share"] = t_share
        bins_df = pd.DataFrame(tab)

        rows_df = pd.DataFrame(
            {
                "distance": d_eval,
                "novelty_pct": pct,
                "nearest_train_index": j_eval,
                "stratum": strata,
                "exact_dup": exact,
                "near_dup": near,
                "out_of_support": oos,
                "score": scores,
            }
        )
        if lookup is not None:
            rows_df["lookup_score"] = lookup

        report = NoveltyReport(
            metric=metric,
            higher_is_better=hib,
            n_eval=n,
            n_train=n_train,
            score=score,
            score_ci=ci(bs_score),
            distance_scale=scale,
            exact_dup_share=float(exact.mean()),
            near_dup_share=float(near.mean()),
            out_of_support_share=float(oos.mean()),
            near_dup_threshold=float(near_thr),
            support_threshold=support_thr,
            clean_score=clean_score,
            inflation=float(inflation),
            inflation_ci=ci(bs_infl),
            inflation_p=infl_p,
            trend_rho=float(rho),
            trend_p=trend_p,
            gap_far_minus_near=gap,
            gap_ci=ci(bs_gap),
            oos_score=oos_score,
            in_support_score=ins_score,
            oos_p=oos_p,
            lookup_score=None if lookup is None else lookup_score,
            lookup_diff=None if lookup is None else float(lookup_diff),
            lookup_diff_ci=None if lookup is None else ci(bs_lk),
            target_n=None if tstrata is None else int(len(tstrata)),
            target_score=None if tstrata is None else target_score,
            target_score_ci=None if tstrata is None else ci(bs_tg),  # type: ignore[arg-type]
            target_near_dup_share=None if tnear is None else float(tnear.mean()),
            target_dup_p=None if tnear is None else dup_p,
            bins=bins_df,
            rows=rows_df,
        )
        report.findings = self._findings(report)
        return report

    # -------------------------------------------------------------- helpers
    def _resolve_metric(self, y_pred: Any, y_proba: Any, loss: Any) -> str:
        if loss is not None:
            return "custom"
        if self.metric != "auto":
            if self.metric in ("log_loss", "brier") and y_proba is None:
                raise ValueError(f"metric {self.metric!r} needs y_proba")
            if self.metric in ("accuracy", "abs_error", "squared_error") and y_pred is None:
                raise ValueError(f"metric {self.metric!r} needs y_pred")
            return self.metric
        if y_pred is None:
            if y_proba is None:
                raise ValueError("pass y_pred, y_proba or loss")
            return "log_loss"
        p = np.asarray(y_pred)
        if p.dtype.kind == "f" and np.unique(p).size > 20:
            return "abs_error"
        return "accuracy"

    def _two_group_p(self, a: np.ndarray, b: np.ndarray) -> float:
        if a.size < self.min_rows or b.size < self.min_rows:
            return float("nan")
        if np.var(a) == 0 and np.var(b) == 0:
            return 1.0 if a.mean() == b.mean() else 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return float(ttest_ind(a, b, equal_var=False).pvalue)

    def _findings(self, r: NoveltyReport) -> list[dict[str, Any]]:
        better = "higher" if r.higher_is_better else "lower"
        tests = [
            ("near_dup_inflation", r.inflation_p),
            ("distance_trend", r.trend_p),
            ("out_of_support_gap", r.oos_p),
            ("target_dup_shift", r.target_dup_p if r.target_dup_p is not None else np.nan),
        ]
        adj = dict(zip([t[0] for t in tests], _bh([t[1] for t in tests])))
        out: list[dict[str, Any]] = []

        def sig(k: str) -> bool:
            q = adj[k]
            return bool(np.isfinite(q) and q <= self.alpha)

        def worse(delta: float) -> bool:
            # delta is (score of first group - second); "worse" means first is worse
            return delta < 0 if r.higher_is_better else delta > 0

        if sig("near_dup_inflation") and worse(-r.inflation):
            out.append(
                {
                    "check": "near_dup_inflation",
                    "severity": "warning",
                    "p_adj": adj["near_dup_inflation"],
                    "message": (
                        f"{r.near_dup_share:.1%} of eval rows are near copies of training rows "
                        f"and score {better}; the headline {r.metric} {r.score:.4f} becomes "
                        f"{r.clean_score:.4f} without them (inflation {r.inflation:+.4f})"
                    ),
                }
            )
        if sig("distance_trend") and r.trend_rho > 0:
            out.append(
                {
                    "check": "distance_trend",
                    "severity": "warning",
                    "p_adj": adj["distance_trend"],
                    "message": (
                        f"{r.metric} gets worse with distance from the training data "
                        f"(rank corr {r.trend_rho:+.3f}; far-minus-near bin gap "
                        f"{r.gap_far_minus_near:+.4f})"
                    ),
                }
            )
        if sig("out_of_support_gap") and worse(r.oos_score - r.in_support_score):
            out.append(
                {
                    "check": "out_of_support_gap",
                    "severity": "warning",
                    "p_adj": adj["out_of_support_gap"],
                    "message": (
                        f"{r.out_of_support_share:.1%} of eval rows are out of training support; "
                        f"{r.metric} there is {r.oos_score:.4f} vs {r.in_support_score:.4f} "
                        "in support"
                    ),
                }
            )
        if sig("target_dup_shift"):
            out.append(
                {
                    "check": "target_dup_shift",
                    "severity": "warning",
                    "p_adj": adj["target_dup_shift"],
                    "message": (
                        f"near-duplicate share differs between eval ({r.near_dup_share:.1%}) and "
                        f"target ({r.target_near_dup_share:.1%}); expected target {r.metric} "
                        f"{r.target_score:.4f} vs eval {r.score:.4f}"
                    ),
                }
            )
        if r.lookup_diff_ci is not None and r.lookup_diff is not None:
            lo, hi = r.lookup_diff_ci
            not_better = hi <= 0 if r.higher_is_better else lo >= 0
            if not_better:
                out.append(
                    {
                        "check": "no_better_than_lookup",
                        "severity": "info",
                        "p_adj": float("nan"),
                        "message": (
                            f"the model does not beat copying the nearest training row's label "
                            f"(model minus lookup {r.lookup_diff:+.4f}, CI [{lo:+.4f}, {hi:+.4f}])"
                        ),
                    }
                )
        return out


def _mix(share: np.ndarray, means: np.ndarray) -> float:
    """Reweight stratum means to a target mix; empty eval strata make it undefined."""
    used = share > 0
    if np.any(~np.isfinite(means[used])):
        return float("nan")
    return float(share[used] @ means[used])


def _ranks(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank(method="average").to_numpy()


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / den) if den > 0 else float("nan")


def _two_prop_p(x1: int, n1: int, x2: int, n2: int) -> float:
    p = (x1 + x2) / (n1 + n2)
    if p in (0.0, 1.0):
        return 1.0
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = (x1 / n1 - x2 / n2) / se
    return float(2 * norm.sf(abs(z)))
