"""Multi-model, multi-dataset benchmark comparison (Demšar 2006 and Bayesian follow-ups).

Typical question: *"I have scores for k models on N datasets (or N CV folds).
Which model is best, which differences are real, and which are practically
nothing?"* :class:`BenchmarkEval` answers it from the recorded scores alone:

* **Ranks** -- per-dataset ranks (ties averaged), mean rank, mean/median
  score, number of datasets each model wins.
* **Omnibus test** -- Friedman chi-square (tie-corrected, matches
  :func:`scipy.stats.friedmanchisquare`) and the less conservative
  Iman-Davenport F.
* **Post-hoc** -- Nemenyi critical difference (CD) with the groups of models
  that are not significantly different (the bars of a CD diagram), all-pairs
  Nemenyi p-values, Holm-adjusted rank z-tests, and Holm-adjusted rank tests
  against a ``control`` model.
* **Pairwise** -- wins/ties/losses with a sign test, Wilcoxon signed-rank
  (Pratt-style zero split as recommended by Demšar) with Holm adjustment
  across pairs, and the Bayesian signed-rank test (Benavoli et al. 2017)
  giving ``P(a better)``, ``P(practically equivalent)`` and ``P(b better)``
  for a region of practical equivalence (``rope``).
* **Fold level** -- when scores come per CV fold, per dataset and pair the
  naive paired t-test next to the Nadeau-Bengio corrected resampled t-test
  and the Bayesian correlated t-test (Corani & Benavoli 2015), which both
  account for overlapping training sets.

Like the rest of ml-xray nothing is trained here: inputs are scores you
already have.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..lint.base import Finding, Severity

__all__ = [
    "BenchmarkEval",
    "BenchmarkReport",
    "bayesian_correlated_ttest",
    "bayesian_signed_rank",
    "corrected_ttest",
    "friedman_test",
    "holm",
    "nemenyi_cd",
]


# --------------------------------------------------------------------------- #
# stand-alone helpers
# --------------------------------------------------------------------------- #
def holm(p_values: Any) -> np.ndarray:
    """Holm step-down adjusted p-values (family-wise error control).

    NaNs are ignored and stay NaN.
    """
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv, kind="mergesort")
    adj = np.minimum(1.0, (m - np.arange(m)) * pv[order])
    adj = np.maximum.accumulate(adj)
    res = np.empty(m)
    res[order] = adj
    out[ok] = res
    return out


def _ranks(goodness: np.ndarray) -> np.ndarray:
    """Per-row ranks, 1 = best (largest goodness), ties averaged."""
    return stats.rankdata(-goodness, axis=1)


def friedman_test(goodness: Any) -> dict[str, float]:
    """Friedman test on an ``(n_datasets, n_models)`` matrix, larger = better.

    Returns the tie-corrected chi-square statistic (identical to
    :func:`scipy.stats.friedmanchisquare`), its p-value, and the
    Iman-Davenport F statistic with its p-value.
    """
    g = np.asarray(goodness, dtype=float)
    n, k = g.shape
    if n < 2 or k < 2:
        raise ValueError("need at least 2 datasets and 2 models")
    r = _ranks(g)
    mean_r = r.mean(axis=0)
    chi2 = 12.0 * n / (k * (k + 1)) * (np.sum(mean_r**2) - k * (k + 1) ** 2 / 4.0)
    ties = 0.0
    for row in g:
        _, counts = np.unique(row, return_counts=True)
        ties += float(np.sum(counts**3 - counts))
    denom = 1.0 - ties / (n * k * (k**2 - 1))
    chi2 = chi2 / denom if denom > 0 else 0.0
    p = float(stats.chi2.sf(chi2, k - 1)) if denom > 0 else 1.0
    df1, df2 = k - 1, (k - 1) * (n - 1)
    den = n * (k - 1) - chi2
    if den <= 1e-12:
        f_stat, f_p = np.inf, 0.0
    else:
        f_stat = (n - 1) * chi2 / den
        f_p = float(stats.f.sf(f_stat, df1, df2))
    return {
        "chi2": float(chi2),
        "p_value": p,
        "iman_davenport_F": float(f_stat),
        "iman_davenport_p": f_p,
        "df1": float(df1),
        "df2": float(df2),
        "n_datasets": float(n),
        "n_models": float(k),
    }


def _q_alpha(k: int, alpha: float) -> float:
    """Studentized-range critical value / sqrt(2) (Demšar's q_alpha)."""
    return float(stats.studentized_range.ppf(1.0 - alpha, k, np.inf) / np.sqrt(2.0))


def nemenyi_cd(n_models: int, n_datasets: int, alpha: float = 0.05) -> float:
    """Nemenyi critical difference in mean rank: ``q_alpha * sqrt(k(k+1)/(6N))``."""
    k, n = int(n_models), int(n_datasets)
    if k < 2 or n < 1:
        raise ValueError("need at least 2 models and 1 dataset")
    return _q_alpha(k, alpha) * np.sqrt(k * (k + 1) / (6.0 * n))


def _nemenyi_p(rank_diff: float, k: int, n: int) -> float:
    se = np.sqrt(k * (k + 1) / (6.0 * n))
    return float(stats.studentized_range.sf(abs(rank_diff) / se * np.sqrt(2.0), k, np.inf))


def corrected_ttest(
    diffs: Any, test_train_ratio: float, alternative: str = "two-sided"
) -> dict[str, float]:
    """Nadeau-Bengio corrected resampled t-test on per-fold score differences.

    The variance of the mean difference is inflated from ``s²/n`` to
    ``(1/n + n_test/n_train) s²`` because CV folds share training data.
    ``test_train_ratio = 0`` gives the ordinary paired t-test.
    """
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 2:
        return {"t": np.nan, "p_value": np.nan, "mean": np.nan, "se": np.nan, "df": np.nan}
    mean = float(d.mean())
    var = 0.0 if np.ptp(d) == 0 else float(d.var(ddof=1))
    se = float(np.sqrt((1.0 / n + test_train_ratio) * var))
    if se == 0.0:
        t = 0.0 if mean == 0.0 else np.copysign(np.inf, mean)
    else:
        t = mean / se
    df = n - 1
    if alternative == "two-sided":
        p = 2.0 * stats.t.sf(abs(t), df)
    elif alternative == "greater":
        p = stats.t.sf(t, df)
    elif alternative == "less":
        p = stats.t.cdf(t, df)
    else:
        raise ValueError("alternative must be 'two-sided', 'greater' or 'less'")
    return {"t": float(t), "p_value": float(p), "mean": mean, "se": se, "df": float(df)}


def bayesian_correlated_ttest(
    diffs: Any, test_train_ratio: float, rope: float = 0.0
) -> dict[str, float]:
    """Bayesian correlated t-test (Corani & Benavoli 2015).

    The posterior of the mean difference is Student-t with ``n-1`` degrees of
    freedom, location ``mean(d)`` and scale ``sqrt((1/n + rho/(1-rho)) s²)``,
    with ``rho/(1-rho) = n_test/n_train``. Returns ``p_left`` (difference
    below ``-rope``), ``p_rope`` and ``p_right`` (above ``+rope``).
    """
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 2:
        return {"p_left": np.nan, "p_rope": np.nan, "p_right": np.nan, "mean": np.nan}
    mean = float(d.mean())
    var = 0.0 if np.ptp(d) == 0 else float(d.var(ddof=1))
    scale = float(np.sqrt((1.0 / n + test_train_ratio) * var))
    if scale == 0.0:
        left = float(mean < -rope)
        right = float(mean > rope)
        return {"p_left": left, "p_rope": 1.0 - left - right, "p_right": right, "mean": mean}
    post = stats.t(df=n - 1, loc=mean, scale=scale)
    left = float(post.cdf(-rope))
    right = float(post.sf(rope))
    return {
        "p_left": left,
        "p_rope": max(0.0, 1.0 - left - right),
        "p_right": right,
        "mean": mean,
    }


def bayesian_signed_rank(
    diffs: Any,
    rope: float = 0.0,
    prior: float = 1.0,
    n_samples: int = 20000,
    seed: int = 0,
) -> dict[str, float]:
    """Bayesian signed-rank test (Benavoli et al. 2017).

    A Dirichlet-process posterior over the distribution of differences, with a
    pseudo-observation of strength ``prior`` at 0. For each posterior draw of
    weights ``w`` the probabilities that a random pair-average of differences
    lies left of, inside, or right of the rope are ``w' M w``. The returned
    ``p_left`` / ``p_rope`` / ``p_right`` are the posterior shares of draws in
    which that region is the most probable (the usual decision quantities).
    """
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {"p_left": np.nan, "p_rope": np.nan, "p_right": np.nan}
    z = np.concatenate([[0.0], d])
    s = z[:, None] + z[None, :]
    right_m = (s > 2.0 * rope).astype(float)
    left_m = (s < -2.0 * rope).astype(float)
    rng = np.random.default_rng(seed)
    alpha = np.concatenate([[prior], np.ones(d.size)])
    counts = np.zeros(3)
    chunk = max(1, min(n_samples, int(4e6 // (z.size**2) + 1)))
    done = 0
    while done < n_samples:
        m = min(chunk, n_samples - done)
        w = rng.dirichlet(alpha, size=m)
        p_left = np.sum((w @ left_m) * w, axis=1)
        p_right = np.sum((w @ right_m) * w, axis=1)
        probs = np.stack([p_left, 1.0 - p_left - p_right, p_right], axis=1)
        win = np.argmax(probs, axis=1)
        counts += np.bincount(win, minlength=3)
        done += m
    counts /= n_samples
    return {"p_left": float(counts[0]), "p_rope": float(counts[1]), "p_right": float(counts[2])}


def _sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    return float(stats.binomtest(wins, n, 0.5).pvalue)


def _wilcoxon(d: np.ndarray) -> tuple[float, float]:
    d = d[np.isfinite(d)]
    if d.size == 0 or np.all(d == 0):
        return np.nan, 1.0
    try:
        res = stats.wilcoxon(d, zero_method="zsplit")
    except ValueError:
        return np.nan, 1.0
    return float(res.statistic), float(res.pvalue)


def _jsonable(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if np.isfinite(f) else None
    if v is pd.NA or v is None:
        return None
    return v


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
@dataclass
class BenchmarkReport:
    """Result of :meth:`BenchmarkEval.fit`.

    Attributes
    ----------
    scores : DataFrame
        Dataset x model scores used (fold means when fold-level data was given).
    ranks : DataFrame
        Dataset x model ranks (1 = best, ties averaged).
    models : DataFrame
        One row per model sorted by mean rank: ``mean_rank``, ``mean_score``,
        ``median_score``, ``std_score``, ``n_best`` (datasets ranked first,
        ties shared) and ``in_top_group`` (within the CD of the best model).
    friedman : dict
        Friedman chi-square / Iman-Davenport F statistics and p-values.
    cd : float
        Nemenyi critical difference in mean rank at ``alpha``.
    cliques : list of list of str
        Maximal groups of models (by mean rank) whose rank spread is below
        ``cd`` -- the bars of a CD diagram.
    pairs : DataFrame
        One row per model pair (``model_a`` ranked better): rank difference,
        Nemenyi p, Holm-adjusted rank z p, wins/ties/losses of ``a`` vs ``b``,
        sign-test p, Wilcoxon statistic/p/Holm p, mean and median score
        difference (positive = ``a`` better), and Bayesian signed-rank
        ``p_a_better`` / ``p_rope`` / ``p_b_better``.
    control : DataFrame
        Rank tests of each model vs ``control`` (empty without a control).
    folds : DataFrame
        Per dataset and pair fold-level tests (empty without fold data).
    test_train_ratio : float or None
        ``n_test / n_train`` used for the fold-level corrections.
    dropped_datasets : list of str
        Datasets dropped because some model had no score.
    """

    n_datasets: int
    n_models: int
    higher_is_better: bool
    alpha: float
    rope: float
    scores: pd.DataFrame
    ranks: pd.DataFrame
    models: pd.DataFrame
    friedman: dict[str, float]
    cd: float
    cliques: list[list[str]]
    pairs: pd.DataFrame
    control: pd.DataFrame
    folds: pd.DataFrame
    control_model: str | None = None
    test_train_ratio: float | None = None
    dropped_datasets: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)

    @property
    def significant(self) -> bool:
        """Whether the Iman-Davenport omnibus test rejects equal performance."""
        return bool(self.friedman["iman_davenport_p"] < self.alpha)

    def summary(self) -> str:
        top = self.models.iloc[0]
        return (
            f"{self.n_models} models on {self.n_datasets} datasets; best mean rank "
            f"{top.name} ({top.mean_rank:.2f}); Friedman chi2={self.friedman['chi2']:.2f} "
            f"(p={self.friedman['p_value']:.3g}), Iman-Davenport "
            f"p={self.friedman['iman_davenport_p']:.3g}; Nemenyi CD={self.cd:.2f}"
        )

    def to_dict(self) -> dict[str, Any]:
        def _df(df: pd.DataFrame, index: bool = False) -> list[dict[str, Any]]:
            d = df.reset_index() if index else df
            return [{str(k): _jsonable(v) for k, v in r.items()} for r in d.to_dict("records")]

        return {
            "n_datasets": self.n_datasets,
            "n_models": self.n_models,
            "higher_is_better": self.higher_is_better,
            "alpha": self.alpha,
            "rope": self.rope,
            "models": _df(self.models, index=True),
            "friedman": _jsonable(self.friedman),
            "cd": _jsonable(self.cd),
            "cliques": self.cliques,
            "pairs": _df(self.pairs),
            "control_model": self.control_model,
            "control": _df(self.control),
            "folds": _df(self.folds),
            "test_train_ratio": _jsonable(self.test_train_ratio),
            "dropped_datasets": self.dropped_datasets,
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_markdown(self, max_rows: int = 20) -> str:
        lines = [
            "## Benchmark comparison",
            "",
            self.summary(),
            "",
            "| model | mean rank | mean score | median | datasets won | top group |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for r in self.models.head(max_rows).itertuples():
            lines.append(
                f"| {r.Index} | {r.mean_rank:.2f} | {r.mean_score:.4g} | {r.median_score:.4g} | "
                f"{r.n_best:.1f} | {'yes' if r.in_top_group else ''} |"
            )
        if self.cliques:
            lines += ["", "Not significantly different (Nemenyi):"]
            lines += [f"- {', '.join(c)}" for c in self.cliques]
        if len(self.pairs):
            lines += [
                "",
                "| a | b | rank diff | Nemenyi p | W/T/L | Wilcoxon p (Holm) | "
                "P(a better) | P(rope) | P(b better) |",
                "|---|---|---:|---:|---|---:|---:|---:|---:|",
            ]
            for r in self.pairs.head(max_rows).itertuples():
                lines.append(
                    f"| {r.model_a} | {r.model_b} | {r.rank_diff:.2f} | {r.nemenyi_p:.3g} | "
                    f"{r.wins}/{r.ties}/{r.losses} | {r.wilcoxon_p_holm:.3g} | "
                    f"{r.p_a_better:.2f} | {r.p_rope:.2f} | {r.p_b_better:.2f} |"
                )
        if len(self.control):
            lines += [
                "",
                f"Versus control `{self.control_model}`:",
                "",
                "| model | rank diff | z | p (Holm) |",
                "|---|---:|---:|---:|",
            ]
            for r in self.control.itertuples():
                lines.append(f"| {r.model} | {r.rank_diff:+.2f} | {r.z:.2f} | {r.p_holm:.3g} |")
        if len(self.folds):
            n_over = int(
                ((self.folds["p_naive"] < self.alpha) & (self.folds["p_corrected"] >= self.alpha))
                .fillna(False)
                .sum()
            )
            lines += [
                "",
                f"Fold-level tests: {len(self.folds)} dataset-pair comparisons; the naive "
                f"paired t-test is significant but the corrected one is not in {n_over}.",
            ]
        if self.findings:
            lines += ["", "**Findings**", ""]
            lines += [f"- [{f.severity.name}] {f.message}" for f in self.findings]
        return "\n".join(lines)

    def plot_cd(self, ax: Any = None) -> Any:
        """Draw a Demšar critical-difference diagram with matplotlib."""
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("plot_cd needs matplotlib: pip install 'ml-xray[viz]'") from exc
        k = self.n_models
        mr = self.models["mean_rank"]
        half = (k + 1) // 2
        top = 0.5 + 0.3 * len(self.cliques)
        bottom = top + 0.5 * half + 0.3
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 0.9 + 0.35 * (bottom + 2)))
        ax.set_xlim(k + 0.5, 0.5)
        ax.set_ylim(-bottom, 1.8)
        ax.axhline(0, color="black", lw=1)
        for i in range(1, k + 1):
            ax.plot([i, i], [0, 0.15], color="black", lw=1)
            ax.text(i, 0.3, str(i), ha="center", va="bottom", fontsize=8)
        for j, (name, r) in enumerate(mr.items()):
            best_side = j < half  # best models (low ranks) labelled on the right
            y = -(top + 0.5 * (j if best_side else k - 1 - j))
            xt = 0.6 if best_side else k + 0.4
            ax.plot([r, r, xt], [0, y, y], color="0.3", lw=0.8)
            ax.text(
                xt,
                y,
                f"{name} ({r:.2f})",
                ha="left" if best_side else "right",
                va="center",
                fontsize=8,
            )
        for c_i, clique in enumerate(self.cliques):
            lo, hi = mr[clique].min(), mr[clique].max()
            y = -0.3 - 0.3 * c_i
            ax.plot([lo - 0.03, hi + 0.03], [y, y], color="crimson", lw=3)
        ax.plot([1, 1 + self.cd], [1.3, 1.3], color="black", lw=2)
        ax.text(1 + self.cd / 2, 1.45, f"CD={self.cd:.2f}", ha="center", fontsize=8)
        ax.axis("off")
        return ax


# --------------------------------------------------------------------------- #
# evaluator
# --------------------------------------------------------------------------- #
class BenchmarkEval:
    """Compare models across datasets (or CV folds) from their scores.

    Parameters
    ----------
    higher_is_better : bool
        ``True`` for accuracy/AUC-like scores, ``False`` for losses/errors.
    alpha : float
        Significance level for the frequentist tests and findings.
    rope : float
        Half-width of the region of practical equivalence for the Bayesian
        tests, in score units (e.g. ``0.01`` = one accuracy point).
    control : str, optional
        Model to test every other model against (Holm-adjusted rank tests).
    tie_tol : float
        Absolute score difference counted as a tie in win/tie/loss counts.
    n_samples : int
        Posterior draws for the Bayesian signed-rank test.
    seed : int
        Seed for the Bayesian sampling.
    """

    def __init__(
        self,
        higher_is_better: bool = True,
        alpha: float = 0.05,
        rope: float = 0.01,
        control: str | None = None,
        tie_tol: float = 0.0,
        n_samples: int = 20000,
        seed: int = 0,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if rope < 0 or tie_tol < 0:
            raise ValueError("rope and tie_tol must be non-negative")
        if n_samples < 100:
            raise ValueError("n_samples must be at least 100")
        self.higher_is_better = higher_is_better
        self.alpha = alpha
        self.rope = rope
        self.control = control
        self.tie_tol = tie_tol
        self.n_samples = n_samples
        self.seed = seed

    # ------------------------------------------------------------------ #
    def fit(
        self,
        data: Any,
        *,
        dataset: str = "dataset",
        model: str = "model",
        score: str = "score",
        fold: str | list[str] | None = None,
        test_train_ratio: float | None = None,
    ) -> BenchmarkReport:
        """Run the comparison.

        Parameters
        ----------
        data : DataFrame or dict
            Either *wide* (rows = datasets, columns = models, or a dict
            ``{model: scores}``) or *long* with ``dataset``, ``model`` and
            ``score`` columns (plus ``fold`` columns for per-fold scores).
        fold : str or list of str, optional
            Column(s) identifying a CV fold within a dataset in long data, e.g.
            ``["repeat", "fold"]`` for repeated k-fold. Dataset-level scores are
            the fold means, and fold-level corrected tests are added.
        test_train_ratio : float, optional
            ``n_test / n_train`` of each fold for the Nadeau-Bengio and
            Bayesian correlated tests. Defaults to ``1 / (k - 1)`` for k-fold,
            with k the number of distinct values of the last ``fold`` column.
        """
        wide, fold_long = self._prepare(data, dataset, model, score, fold)
        models = [str(c) for c in wide.columns]
        if self.control is not None and self.control not in models:
            raise ValueError(f"control model {self.control!r} not in {models}")
        missing = wide.isna().any(axis=1)
        dropped = [str(i) for i in wide.index[missing]]
        wide = wide.loc[~missing]
        n, k = wide.shape
        if k < 2:
            raise ValueError("need at least 2 models")
        if n < 2:
            raise ValueError("need at least 2 datasets with scores for every model")
        sign = 1.0 if self.higher_is_better else -1.0
        good = sign * wide.to_numpy(dtype=float)
        ranks = pd.DataFrame(_ranks(good), index=wide.index, columns=wide.columns)
        fr = friedman_test(good)
        cd = nemenyi_cd(k, n, self.alpha)
        mean_rank = ranks.mean(axis=0)
        n_best = (ranks == ranks.min(axis=1).to_numpy()[:, None]).astype(float)
        n_best = n_best.div(n_best.sum(axis=1), axis=0).sum(axis=0)
        mdf = pd.DataFrame(
            {
                "mean_rank": mean_rank,
                "mean_score": wide.mean(axis=0),
                "median_score": wide.median(axis=0),
                "std_score": wide.std(axis=0, ddof=1),
                "n_best": n_best,
            }
        )
        mdf.index = [str(i) for i in mdf.index]
        mdf.index.name = "model"
        mdf = mdf.sort_values(["mean_rank", "mean_score"], ascending=[True, not sign > 0])
        mdf["in_top_group"] = (mdf["mean_rank"] - mdf["mean_rank"].iloc[0]) < cd
        cliques = self._cliques(mdf["mean_rank"], cd)

        pairs = self._pairs(wide, good, mdf, n, k)
        control = self._control(mdf, n, k)
        folds, ratio = (
            self._folds(fold_long, fold, test_train_ratio, mdf.index.tolist(), sign)
            if fold_long is not None
            else (pd.DataFrame(), None)
        )
        rep = BenchmarkReport(
            n_datasets=n,
            n_models=k,
            higher_is_better=self.higher_is_better,
            alpha=self.alpha,
            rope=self.rope,
            scores=wide,
            ranks=ranks,
            models=mdf,
            friedman=fr,
            cd=float(cd),
            cliques=cliques,
            pairs=pairs,
            control=control,
            folds=folds,
            control_model=self.control,
            test_train_ratio=ratio,
            dropped_datasets=dropped,
        )
        rep.findings = self._findings(rep)
        return rep

    # ------------------------------------------------------------------ #
    @staticmethod
    def _prepare(
        data: Any, dataset: str, model: str, score: str, fold: str | list[str] | None
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        if isinstance(data, dict):
            data = pd.DataFrame(data)
        if not isinstance(data, pd.DataFrame):
            data = pd.DataFrame(np.asarray(data, dtype=float))
        fold_cols = [fold] if isinstance(fold, str) else list(fold or [])
        if model in data.columns and score in data.columns:
            if dataset not in data.columns:
                raise ValueError(f"long data needs a {dataset!r} column")
            for c in fold_cols:
                if c not in data.columns:
                    raise ValueError(f"fold column {c!r} not found")
            df = data[[dataset, model, score, *fold_cols]].copy()
            df[model] = df[model].astype(str)
            df[score] = pd.to_numeric(df[score], errors="coerce")
            keys = [dataset, *fold_cols, model]
            if df.duplicated(keys).any():
                raise ValueError(
                    f"duplicate scores for the same {keys}; pass fold= for per-fold data"
                )
            wide = df.groupby([dataset, model])[score].mean().unstack(model)
            wide.columns.name = None
            fold_long = df if fold_cols else None
            if fold_long is not None:
                fold_long = fold_long.rename(columns={dataset: "_ds", model: "_m", score: "_s"})
            return wide, fold_long
        if fold_cols:
            raise ValueError("fold= needs long data with dataset/model/score columns")
        wide = data.apply(pd.to_numeric, errors="coerce")
        wide.columns = [str(c) for c in wide.columns]
        return wide, None

    @staticmethod
    def _cliques(mean_rank: pd.Series, cd: float) -> list[list[str]]:
        names = mean_rank.index.tolist()
        r = mean_rank.to_numpy()
        out: list[list[str]] = []
        last_end = -1
        for i in range(len(r)):
            j = i
            while j + 1 < len(r) and r[j + 1] - r[i] < cd:
                j += 1
            if j > i and j > last_end:
                out.append(names[i : j + 1])
                last_end = j
        return out

    def _pairs(
        self, wide: pd.DataFrame, good: np.ndarray, mdf: pd.DataFrame, n: int, k: int
    ) -> pd.DataFrame:
        col = {c: i for i, c in enumerate(wide.columns)}
        order = mdf.index.tolist()
        se = np.sqrt(k * (k + 1) / (6.0 * n))
        rows = []
        for a, b in combinations(order, 2):
            d = good[:, col[a]] - good[:, col[b]]
            wins = int(np.sum(d > self.tie_tol))
            losses = int(np.sum(d < -self.tie_tol))
            ties = n - wins - losses
            w_stat, w_p = _wilcoxon(d)
            bsr = bayesian_signed_rank(
                d, self.rope, n_samples=self.n_samples, seed=self.seed + len(rows)
            )
            rdiff = float(mdf.at[b, "mean_rank"] - mdf.at[a, "mean_rank"])
            rows.append(
                {
                    "model_a": a,
                    "model_b": b,
                    "rank_diff": rdiff,
                    "nemenyi_p": _nemenyi_p(rdiff, k, n),
                    "rank_z_p": float(2.0 * stats.norm.sf(abs(rdiff) / se)),
                    "nemenyi_significant": bool(abs(rdiff) >= nemenyi_cd(k, n, self.alpha)),
                    "wins": wins,
                    "ties": ties,
                    "losses": losses,
                    "sign_p": _sign_test(wins, losses),
                    "wilcoxon_stat": w_stat,
                    "wilcoxon_p": w_p,
                    "mean_diff": float(np.mean(d)),
                    "median_diff": float(np.median(d)),
                    "p_a_better": bsr["p_right"],
                    "p_rope": bsr["p_rope"],
                    "p_b_better": bsr["p_left"],
                }
            )
        pairs = pd.DataFrame(rows)
        pairs.insert(5, "rank_z_p_holm", holm(pairs["rank_z_p"]))
        pairs.insert(
            pairs.columns.get_loc("wilcoxon_p") + 1, "wilcoxon_p_holm", holm(pairs["wilcoxon_p"])
        )
        return pairs

    def _control(self, mdf: pd.DataFrame, n: int, k: int) -> pd.DataFrame:
        if self.control is None:
            return pd.DataFrame(columns=["model", "rank_diff", "z", "p_value", "p_holm"])
        se = np.sqrt(k * (k + 1) / (6.0 * n))
        rc = mdf.at[self.control, "mean_rank"]
        rows = []
        for m, r in mdf["mean_rank"].items():
            if m == self.control:
                continue
            z = (r - rc) / se
            rows.append(
                {
                    "model": m,
                    "rank_diff": float(r - rc),
                    "z": float(z),
                    "p_value": float(2 * stats.norm.sf(abs(z))),
                }
            )
        out = pd.DataFrame(rows)
        out["p_holm"] = holm(out["p_value"])
        out["significant"] = out["p_holm"] < self.alpha
        out["direction"] = np.where(out["rank_diff"] > 0, "worse", "better")
        return out

    def _folds(
        self,
        long: pd.DataFrame,
        fold: str | list[str],
        ratio: float | None,
        order: list[str],
        sign: float,
    ) -> tuple[pd.DataFrame, float]:
        fold_cols = [fold] if isinstance(fold, str) else list(fold)
        if ratio is None:
            k_folds = long.groupby("_ds")[fold_cols[-1]].nunique()
            kmin = int(k_folds.min())
            if kmin < 2:
                raise ValueError(
                    "cannot infer test_train_ratio from a single fold; pass test_train_ratio="
                )
            if k_folds.nunique() > 1:
                raise ValueError(
                    "datasets have different fold counts; pass test_train_ratio= explicitly"
                )
            ratio = 1.0 / (kmin - 1)
        if ratio < 0:
            raise ValueError("test_train_ratio must be non-negative")
        rows = []
        for ds, g in long.groupby("_ds", sort=True):
            piv = g.pivot_table(index=fold_cols, columns="_m", values="_s", aggfunc="first")
            for a, b in combinations(order, 2):
                if a not in piv.columns or b not in piv.columns:
                    continue
                d = sign * (piv[a] - piv[b]).to_numpy(dtype=float)
                d = d[np.isfinite(d)]
                naive = corrected_ttest(d, 0.0)
                corr = corrected_ttest(d, ratio)
                bct = bayesian_correlated_ttest(d, ratio, self.rope)
                rows.append(
                    {
                        "dataset": ds,
                        "model_a": a,
                        "model_b": b,
                        "n_folds": int(d.size),
                        "mean_diff": corr["mean"],
                        "t_naive": naive["t"],
                        "p_naive": naive["p_value"],
                        "t_corrected": corr["t"],
                        "p_corrected": corr["p_value"],
                        "p_a_better": bct["p_right"],
                        "p_rope": bct["p_rope"],
                        "p_b_better": bct["p_left"],
                    }
                )
        return pd.DataFrame(rows), float(ratio)

    # ------------------------------------------------------------------ #
    def _findings(self, r: BenchmarkReport) -> list[Finding]:
        name = "benchmark"
        out: list[Finding] = []
        if r.dropped_datasets:
            out.append(
                Finding(
                    name,
                    Severity.WARN,
                    f"dropped {len(r.dropped_datasets)} dataset(s) missing a score for some "
                    "model; rank tests need complete blocks",
                    detail={"datasets": r.dropped_datasets[:50]},
                )
            )
        if r.n_datasets < 6:
            out.append(
                Finding(
                    name,
                    Severity.WARN,
                    f"only {r.n_datasets} datasets: a two-sided Wilcoxon test cannot reach "
                    "p<0.05 and rank tests have very little power; add datasets or rely on "
                    "fold-level tests",
                    detail={"n_datasets": r.n_datasets},
                )
            )
        fr = r.friedman
        if not r.significant:
            out.append(
                Finding(
                    name,
                    Severity.INFO,
                    f"no detectable difference among the {r.n_models} models over "
                    f"{r.n_datasets} datasets (Iman-Davenport p={fr['iman_davenport_p']:.3g}); "
                    "do not read post-hoc differences as real",
                    detail=dict(fr),
                )
            )
        best = r.models.index[0]
        tied = [m for m in r.models.index[1:] if r.models.at[m, "in_top_group"]]
        if tied:
            out.append(
                Finding(
                    name,
                    Severity.INFO,
                    f"best-ranked {best} is not significantly better than "
                    f"{', '.join(tied[:8])}{' ...' if len(tied) > 8 else ''} (Nemenyi CD "
                    f"{r.cd:.2f})",
                    detail={"best": best, "tied": tied, "cd": r.cd},
                )
            )
        elif r.significant:
            out.append(
                Finding(
                    name,
                    Severity.INFO,
                    f"{best} ranks significantly better than every other model (Nemenyi CD "
                    f"{r.cd:.2f})",
                    detail={"best": best, "cd": r.cd},
                )
            )
        if len(r.control):
            sig = r.control[r.control["significant"]]
            for row in sig.itertuples():
                out.append(
                    Finding(
                        name,
                        Severity.INFO,
                        f"{row.model} ranks significantly {row.direction} than control "
                        f"{r.control_model} (rank diff {row.rank_diff:+.2f}, Holm p="
                        f"{row.p_holm:.3g})",
                        detail={"model": row.model, "p_holm": row.p_holm, "z": row.z},
                    )
                )
        if len(r.pairs) and r.rope > 0:
            eq = r.pairs[r.pairs["p_rope"] > 0.95]
            if len(eq):
                pairs_txt = ", ".join(f"{a}~{b}" for a, b in zip(eq.model_a, eq.model_b))
                out.append(
                    Finding(
                        name,
                        Severity.INFO,
                        f"{len(eq)} pair(s) practically equivalent within rope={r.rope:g} "
                        f"(P(rope)>0.95): {pairs_txt[:300]}",
                        detail={"pairs": list(zip(eq.model_a, eq.model_b))},
                    )
                )
            # frequentist significant but practically meaningless
            hollow = r.pairs[(r.pairs["wilcoxon_p_holm"] < r.alpha) & (r.pairs["p_rope"] > 0.5)]
            for row in hollow.itertuples():
                out.append(
                    Finding(
                        name,
                        Severity.INFO,
                        f"{row.model_a} vs {row.model_b}: Wilcoxon significant (Holm p="
                        f"{row.wilcoxon_p_holm:.3g}) but the difference is most likely inside "
                        f"rope={r.rope:g} (P(rope)={row.p_rope:.2f})",
                        detail={"model_a": row.model_a, "model_b": row.model_b},
                    )
                )
        if len(r.folds):
            f = r.folds
            over = f[(f["p_naive"] < r.alpha) & (f["p_corrected"] >= r.alpha)]
            if len(over):
                out.append(
                    Finding(
                        name,
                        Severity.WARN,
                        f"naive paired t-test over CV folds is significant but the Nadeau-"
                        f"Bengio corrected test is not in {len(over)} of {len(f)} dataset-pair "
                        "comparisons; overlapping training sets inflate naive significance",
                        detail={
                            "n_overstated": len(over),
                            "n_comparisons": len(f),
                            "test_train_ratio": r.test_train_ratio,
                        },
                    )
                )
        return out
