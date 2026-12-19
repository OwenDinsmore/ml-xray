"""Embedding health: quality checks on a *single* embedding space.

:class:`~ml_xray.embed.EmbeddingDiff` answers "what moved between two spaces".
Before that question makes sense, each space has to be usable for
nearest-neighbor search at all. :class:`EmbeddingHealth` looks for the failure
modes that silently wreck retrieval, clustering and k-NN evaluation:

- **non_finite** -- rows containing NaN/inf (most ANN indexes reject or corrupt
  on them);
- **zero_vectors** -- all-zero rows (cosine similarity is undefined; often an
  empty-string or failed-request placeholder);
- **duplicate_vectors** -- bit-identical rows for different ids (a collapsed
  encoder, or a default vector returned on errors);
- **dead_dimensions** -- dimensions that are constant across all rows;
- **norm_outliers** -- rows whose L2 norm is far from the rest (median/MAD
  robust z), or, when the space is unit-normalized, rows that are *not*
  unit-norm (dot-product search then ranks them by length, not direction);
- **anisotropy** -- the mean cosine similarity between distinct rows. Contextual
  encoders often put every vector in a narrow cone (mean cosine 0.6-0.9), so
  cosine scores are all "high" and poorly discriminative; mean-centering fixes it;
- **dimensional_collapse** -- the effective rank (Roy & Vetterli, 2007) of the
  centered matrix is a small fraction of the available dimensions;
- **dominant_direction** -- the first principal component carries most of the
  variance (a common-direction artifact distances are dominated by);
- **hubness** -- the k-occurrence distribution (how often each row appears in
  other rows' k-NN lists) is right-skewed: a few *hubs* are everyone's
  neighbor and many *anti-hubs* are nobody's (Radovanovic et al., 2010).

Findings reuse :class:`~ml_xray.lint.Finding` / :class:`~ml_xray.lint.Severity`
so they read, sort and serialize like dataset-lint findings.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..lint.base import Finding, Severity

__all__ = ["EmbeddingHealth", "EmbedHealthReport", "effective_rank", "mean_pairwise_cosine"]

_MAX_LISTED_ROWS = 50


def effective_rank(emb: np.ndarray, *, center: bool = True) -> float:
    """Effective rank of a matrix (Roy & Vetterli, 2007).

    ``exp(H(p))`` where ``p`` are the singular values normalized to sum to one
    and ``H`` is the Shannon entropy. Equals ``r`` for a matrix with ``r`` equal
    non-zero singular values and decays smoothly as the spectrum concentrates.

    Parameters
    ----------
    emb : numpy.ndarray
        Matrix of shape ``(n, d)``; must be finite.
    center : bool
        Subtract the column means first (so a shared offset is not counted as a
        dimension).

    Returns
    -------
    float
        The effective rank, in ``[1, min(n, d)]``; ``nan`` for an empty or
        all-constant matrix.
    """
    s = _singular_values(np.asarray(emb, dtype=float), center=center)
    total = s.sum()
    if s.size == 0 or total <= 0:
        return float("nan")
    p = s / total
    p = p[p > 0]
    return float(np.exp(-np.sum(p * np.log(p))))


def mean_pairwise_cosine(emb: np.ndarray) -> float:
    """Mean cosine similarity over all distinct pairs of rows, computed exactly.

    Uses ``sum_{i != j} u_i . u_j = |sum_i u_i|^2 - n`` for unit vectors ``u``,
    so it is ``O(n d)`` rather than ``O(n^2 d)``. Zero rows are ignored.

    Parameters
    ----------
    emb : numpy.ndarray
        Matrix of shape ``(n, d)``; must be finite.

    Returns
    -------
    float
        Mean cosine in ``[-1, 1]``; ``nan`` with fewer than two non-zero rows.
    """
    x = np.asarray(emb, dtype=float)
    norms = np.linalg.norm(x, axis=1)
    keep = norms > 0
    n = int(keep.sum())
    if n < 2:
        return float("nan")
    u = x[keep] / norms[keep, None]
    total = float(np.dot(u.sum(axis=0), u.sum(axis=0)))
    return (total - n) / (n * (n - 1))


def _singular_values(x: np.ndarray, *, center: bool) -> np.ndarray:
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        return np.empty(0)
    if center:
        x = x - x.mean(axis=0)
    # Eigenvalues of the smaller Gram matrix: cheap for tall or wide inputs.
    gram = x.T @ x if x.shape[1] <= x.shape[0] else x @ x.T
    eig = np.clip(np.linalg.eigvalsh(gram), 0.0, None)[::-1]
    s = np.sqrt(eig)
    # Treat numerically-zero singular values as exactly zero.
    if s.size and s[0] > 0:
        s[s < s[0] * 1e-10] = 0.0
    return s


def _skewness(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if x.size < 3:
        return float("nan")
    sd = x.std()
    if sd == 0:
        return 0.0
    return float(np.mean(((x - x.mean()) / sd) ** 3))


def _to_builtin(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    return value


@dataclass
class EmbedHealthReport:
    """Result of :meth:`EmbeddingHealth.fit`.

    Attributes
    ----------
    findings : list of Finding
        Problems found, most severe first.
    stats : dict
        Every statistic computed, whether or not it triggered a finding
        (``effective_rank``, ``mean_cosine``, ``hubness_skew``...).
    n_points, dim : int
        Shape of the input.
    k : int
        Neighborhood size used for hubness.
    metric : str
        Distance used for hubness (``"cosine"`` or ``"euclidean"``).
    ids : list
        Row ids in input order.
    k_occurrence : numpy.ndarray
        ``N_k`` for each row in :attr:`hubness_rows` (how many other rows list it
        among their k nearest neighbors).
    hubness_rows : numpy.ndarray
        Positional indices of the rows the hubness analysis ran on (all usable
        rows, or a seeded sample of them when the input is large).
    """

    findings: list[Finding] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    n_points: int = 0
    dim: int = 0
    k: int = 0
    metric: str = "cosine"
    ids: list = field(default_factory=list)
    k_occurrence: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    hubness_rows: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))

    def __bool__(self) -> bool:
        """``False`` when any ERROR finding exists (mirrors ``LintReport``)."""
        return not any(f.severity >= Severity.ERROR for f in self.findings)

    @property
    def hubs(self) -> list:
        """Ids of the strongest hubs (``N_k > k + 3 sd``), most frequent first."""
        if self.k_occurrence.size == 0:
            return []
        threshold = self.k + 3.0 * float(self.k_occurrence.std())
        order = np.argsort(-self.k_occurrence, kind="stable")
        rows = [int(self.hubness_rows[i]) for i in order if self.k_occurrence[i] > threshold]
        return [self.ids[r] for r in rows]

    @property
    def antihubs(self) -> list:
        """Ids of rows that appear in nobody's k-NN list (``N_k == 0``)."""
        rows = self.hubness_rows[self.k_occurrence == 0]
        return [self.ids[int(r)] for r in rows]

    def worst(self, n: int = 5) -> list[Finding]:
        """Return the ``n`` most severe findings."""
        return self.findings[:n]

    def by_severity(self, severity: Severity | str) -> list[Finding]:
        """Return findings at or above ``severity``."""
        if isinstance(severity, str):
            severity = Severity.from_name(severity)
        return [f for f in self.findings if f.severity >= severity]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary (no per-row arrays)."""
        counts = {s.name: 0 for s in Severity}
        for f in self.findings:
            counts[f.severity.name] += 1
        return {
            "n_points": self.n_points,
            "dim": self.dim,
            "k": self.k,
            "metric": self.metric,
            "passed": bool(self),
            "counts": counts,
            "stats": _to_builtin(self.stats),
            "findings": [_to_builtin(f.to_dict()) for f in self.findings],
        }

    def summary(self) -> str:
        """Multi-line, human-readable summary."""
        s = self.stats
        lines = [
            f"embedding health: {self.n_points} x {self.dim}"
            f" -- {'PASS' if self else 'FAIL'} ({len(self.findings)} findings)",
            f"  effective rank {s.get('effective_rank', float('nan')):.1f}"
            f" ({s.get('effective_rank_ratio', float('nan')):.0%} of available),"
            f" top PC {s.get('top_pc_share', float('nan')):.0%} of variance,"
            f" mean cosine {s.get('mean_cosine', float('nan')):.3f},"
            f" hubness skew {s.get('hubness_skew', float('nan')):.2f}",
        ]
        for f in self.findings:
            lines.append(f"  [{f.severity.name}] {f.check}: {f.message}")
        return "\n".join(lines)


class EmbeddingHealth:
    """Quality checks for one embedding matrix.

    Parameters
    ----------
    k : int
        Neighborhood size for hubness (k-occurrence).
    metric : {"cosine", "euclidean"}
        Distance the embeddings will be searched with; used for hubness.
    max_points : int
        Hubness is computed on at most this many rows (seeded uniform sample);
        every other statistic uses all rows.
    seed : int
        Seed for the hubness sample.
    anisotropy_threshold : float
        Mean pairwise cosine at or above which ``anisotropy`` is a WARN.
    collapse_ratio : float
        ``effective_rank / min(n - 1, d)`` below which ``dimensional_collapse``
        is a WARN.
    dominant_share : float
        Share of variance on the first principal component at or above which
        ``dominant_direction`` is a WARN.
    hubness_warn, hubness_info : float
        k-occurrence skewness thresholds for WARN and INFO ``hubness`` findings.
    norm_z : float
        Robust (median/MAD) z-score on the L2 norm beyond which a row is a norm outlier.
    """

    def __init__(
        self,
        *,
        k: int = 10,
        metric: str = "cosine",
        max_points: int = 5000,
        seed: int = 0,
        anisotropy_threshold: float = 0.5,
        collapse_ratio: float = 0.1,
        dominant_share: float = 0.5,
        hubness_warn: float = 3.0,
        hubness_info: float = 1.0,
        norm_z: float = 5.0,
    ) -> None:
        if metric not in ("cosine", "euclidean"):
            raise ValueError(f"metric must be 'cosine' or 'euclidean', got {metric!r}")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if max_points < 2:
            raise ValueError(f"max_points must be >= 2, got {max_points}")
        self.k = k
        self.metric = metric
        self.max_points = max_points
        self.seed = seed
        self.anisotropy_threshold = anisotropy_threshold
        self.collapse_ratio = collapse_ratio
        self.dominant_share = dominant_share
        self.hubness_warn = hubness_warn
        self.hubness_info = hubness_info
        self.norm_z = norm_z
        self._report: EmbedHealthReport | None = None

    # ------------------------------------------------------------------ API
    def fit(self, emb: np.ndarray, *, ids: Sequence | None = None) -> EmbeddingHealth:
        """Run every check on ``emb``.

        Parameters
        ----------
        emb : array-like
            Embedding matrix of shape ``(n, d)``.
        ids : sequence, optional
            Row identifiers (defaults to ``range(n)``), used in hub/anti-hub
            lists and finding details.

        Returns
        -------
        EmbeddingHealth
            ``self``, fitted. Call :meth:`report` for results.

        Raises
        ------
        ValueError
            If ``emb`` is not 2-D or ``ids`` has the wrong length.
        """
        x = np.asarray(emb, dtype=float)
        if x.ndim != 2:
            raise ValueError(f"emb must be a 2-D (n, d) matrix, got shape {x.shape}")
        n, d = x.shape
        ids_list = list(ids) if ids is not None else list(range(n))
        if len(ids_list) != n:
            raise ValueError(f"ids has {len(ids_list)} entries but emb has {n} rows")

        self._ids = ids_list
        findings: list[Finding] = []
        stats: dict[str, Any] = {}

        finite = np.isfinite(x).all(axis=1) if d else np.ones(n, dtype=bool)
        findings += self._non_finite(finite, stats)
        norms = np.where(finite, np.linalg.norm(np.where(np.isfinite(x), x, 0.0), axis=1), np.nan)
        zero = finite & (norms == 0)
        findings += self._zero_vectors(zero, stats)

        usable = finite & ~zero
        xu = x[usable]
        rows_u = np.flatnonzero(usable)
        findings += self._duplicates(x, finite, stats)
        findings += self._dead_dimensions(x[finite], stats)
        findings += self._norms(norms[usable], rows_u, stats)
        findings += self._geometry(xu, stats)
        k_occ, hub_rows = self._hubness(x, finite, zero, findings, stats)

        findings.sort(key=lambda f: -int(f.severity))
        self._report = EmbedHealthReport(
            findings=findings,
            stats=stats,
            n_points=n,
            dim=d,
            k=stats.get("hubness_k", 0),
            metric=self.metric,
            ids=ids_list,
            k_occurrence=k_occ,
            hubness_rows=hub_rows,
        )
        return self

    def report(self) -> EmbedHealthReport:
        """Return the :class:`EmbedHealthReport` produced by :meth:`fit`.

        Raises
        ------
        RuntimeError
            If called before :meth:`fit`.
        """
        if self._report is None:
            raise RuntimeError("call fit() before report()")
        return self._report

    # --------------------------------------------------------------- checks
    def _id_sample(self, rows: np.ndarray) -> list:
        return [_to_builtin(self._ids[int(r)]) for r in rows[:_MAX_LISTED_ROWS]]

    def _non_finite(self, finite: np.ndarray, stats: dict) -> list[Finding]:
        bad = np.flatnonzero(~finite)
        stats["non_finite_rows"] = int(bad.size)
        if not bad.size:
            return []
        return [
            Finding(
                check="non_finite",
                severity=Severity.ERROR,
                message=(
                    f"{bad.size} of {finite.size} rows contain NaN/inf; they are excluded "
                    "from every other statistic and will break most vector indexes"
                ),
                detail={"n_rows": int(bad.size), "ids": self._id_sample(bad)},
                rows=bad[:_MAX_LISTED_ROWS].tolist(),
            )
        ]

    def _zero_vectors(self, zero: np.ndarray, stats: dict) -> list[Finding]:
        rows = np.flatnonzero(zero)
        stats["zero_rows"] = int(rows.size)
        if not rows.size:
            return []
        frac = rows.size / zero.size
        return [
            Finding(
                check="zero_vectors",
                severity=Severity.ERROR if frac >= 0.1 else Severity.WARN,
                message=(
                    f"{rows.size} all-zero rows ({frac:.1%}); cosine similarity is undefined "
                    "for them (often a placeholder for empty input or a failed encode call)"
                ),
                detail={"n_rows": int(rows.size), "fraction": frac, "ids": self._id_sample(rows)},
                rows=rows[:_MAX_LISTED_ROWS].tolist(),
            )
        ]

    def _duplicates(self, x: np.ndarray, finite: np.ndarray, stats: dict) -> list[Finding]:
        rows = np.flatnonzero(finite)
        stats["duplicate_rows"] = 0
        stats["duplicate_groups"] = 0
        if rows.size < 2 or x.shape[1] == 0:
            return []
        # +0.0 folds -0.0 into 0.0 so they hash equal, as they compare equal.
        sub = np.ascontiguousarray(x[rows] + 0.0)
        _, inverse, counts = np.unique(sub, axis=0, return_inverse=True, return_counts=True)
        inverse = np.asarray(inverse).reshape(-1)
        dup_mask = counts[inverse] > 1
        n_groups = int((counts > 1).sum())
        # Rows beyond the first of each group are the redundant ones.
        n_redundant = int((counts[counts > 1] - 1).sum())
        stats["duplicate_rows"] = n_redundant
        stats["duplicate_groups"] = n_groups
        if not n_groups:
            return []
        frac = n_redundant / x.shape[0]
        largest = int(counts.max())
        dup_rows = rows[dup_mask]
        order = np.argsort(-counts[inverse][dup_mask], kind="stable")
        dup_rows = dup_rows[order]
        return [
            Finding(
                check="duplicate_vectors",
                severity=Severity.WARN if frac >= 0.01 or largest >= 10 else Severity.INFO,
                message=(
                    f"{n_groups} groups of identical vectors ({n_redundant} redundant rows, "
                    f"{frac:.1%}); largest group has {largest} rows -- different inputs mapping "
                    "to the same vector usually means a default/fallback embedding"
                ),
                detail={
                    "n_groups": n_groups,
                    "n_redundant_rows": n_redundant,
                    "fraction": frac,
                    "largest_group": largest,
                    "ids": self._id_sample(dup_rows),
                },
                rows=dup_rows[:_MAX_LISTED_ROWS].tolist(),
            )
        ]

    def _dead_dimensions(self, xf: np.ndarray, stats: dict) -> list[Finding]:
        d = xf.shape[1]
        stats["dead_dimensions"] = 0
        if xf.shape[0] < 2 or d == 0:
            return []
        spread = xf.max(axis=0) - xf.min(axis=0)
        scale = float(np.abs(xf).max()) or 1.0
        dead = np.flatnonzero(spread <= scale * 1e-12)
        stats["dead_dimensions"] = int(dead.size)
        if not dead.size:
            return []
        frac = dead.size / d
        return [
            Finding(
                check="dead_dimensions",
                severity=Severity.WARN if frac >= 0.1 else Severity.INFO,
                message=(
                    f"{dead.size} of {d} dimensions ({frac:.0%}) are constant across all rows "
                    "and carry no information"
                ),
                detail={"n_dims": int(dead.size), "fraction": frac, "dims": dead[:100].tolist()},
            )
        ]

    def _norms(self, norms: np.ndarray, rows: np.ndarray, stats: dict) -> list[Finding]:
        stats["unit_normalized"] = False
        if norms.size == 0:
            return []
        med = float(np.median(norms))
        stats["norm_median"] = med
        stats["norm_min"] = float(norms.min())
        stats["norm_max"] = float(norms.max())
        rel = np.abs(norms / med - 1.0)
        near_unit = np.abs(norms - 1.0) <= 1e-3
        if near_unit.mean() >= 0.5:
            # Mostly unit-norm: any row that isn't is a pipeline inconsistency,
            # because dot-product search will rank it by length.
            stats["unit_normalized"] = bool(near_unit.all())
            out = np.flatnonzero(~near_unit)
            if not out.size:
                return []
            order = np.argsort(-np.abs(norms[out] - 1.0), kind="stable")
            out = out[order]
            return [
                Finding(
                    check="norm_outliers",
                    severity=Severity.WARN,
                    message=(
                        f"{out.size} rows are not unit-norm while {near_unit.sum()} are "
                        f"(norms {norms[out].min():.3g}..{norms[out].max():.3g}); inner-product "
                        "search will rank them by length -- normalize every row the same way"
                    ),
                    detail={
                        "n_rows": int(out.size),
                        "mode": "not_unit_norm",
                        "ids": self._id_sample(rows[out]),
                    },
                    rows=rows[out][:_MAX_LISTED_ROWS].tolist(),
                )
            ]
        mad = float(np.median(np.abs(norms - med))) * 1.4826
        if mad <= med * 1e-9:
            out = np.flatnonzero(rel > 1e-3)
            z = np.where(rel > 1e-3, np.inf, 0.0)
        else:
            z = (norms - med) / mad
            out = np.flatnonzero(np.abs(z) > self.norm_z)
        if not out.size:
            return []
        out = out[np.argsort(-np.abs(z[out]), kind="stable")]
        return [
            Finding(
                check="norm_outliers",
                severity=Severity.WARN,
                message=(
                    f"{out.size} rows have extreme L2 norms (robust |z| > {self.norm_z:g}; "
                    f"median {med:.3g}, outliers {norms[out].min():.3g}.."
                    f"{norms[out].max():.3g})"
                ),
                detail={
                    "n_rows": int(out.size),
                    "mode": "robust_z",
                    "median_norm": med,
                    "ids": self._id_sample(rows[out]),
                },
                rows=rows[out][:_MAX_LISTED_ROWS].tolist(),
            )
        ]

    def _geometry(self, xu: np.ndarray, stats: dict) -> list[Finding]:
        findings: list[Finding] = []
        n, d = xu.shape
        mean_cos = mean_pairwise_cosine(xu) if n >= 2 else float("nan")
        stats["mean_cosine"] = mean_cos
        if np.isfinite(mean_cos) and mean_cos >= self.anisotropy_threshold:
            findings.append(
                Finding(
                    check="anisotropy",
                    severity=Severity.WARN,
                    message=(
                        f"mean cosine similarity between distinct rows is {mean_cos:.2f}: vectors "
                        "sit in a narrow cone, so cosine scores are uniformly high and poorly "
                        "discriminative -- subtract the mean vector (and re-normalize) before "
                        "cosine search"
                    ),
                    detail={"mean_cosine": mean_cos, "threshold": self.anisotropy_threshold},
                )
            )

        s = _singular_values(xu, center=True) if n >= 2 else np.empty(0)
        if s.size == 0 or s.sum() <= 0:
            stats.update(effective_rank=float("nan"), effective_rank_ratio=float("nan"))
            stats["top_pc_share"] = float("nan")
            return findings
        p = s / s.sum()
        p = p[p > 0]
        erank = float(np.exp(-np.sum(p * np.log(p))))
        available = max(1, min(n - 1, d))
        ratio = erank / available
        var = s**2
        top_share = float(var[0] / var.sum())
        stats["effective_rank"] = erank
        stats["effective_rank_ratio"] = ratio
        stats["top_pc_share"] = top_share
        # Components needed for 90% of variance -- an intuitive companion number.
        stats["dims_for_90pct_variance"] = int(np.searchsorted(np.cumsum(var) / var.sum(), 0.9) + 1)

        if available >= 8 and ratio < self.collapse_ratio:
            findings.append(
                Finding(
                    check="dimensional_collapse",
                    severity=Severity.WARN,
                    message=(
                        f"effective rank {erank:.1f} is {ratio:.1%} of the {available} available "
                        f"dimensions ({stats['dims_for_90pct_variance']} components hold 90% of "
                        "the variance): the encoder uses a small subspace"
                    ),
                    detail={
                        "effective_rank": erank,
                        "ratio": ratio,
                        "available": available,
                        "dims_for_90pct_variance": stats["dims_for_90pct_variance"],
                    },
                )
            )
        if d >= 4 and top_share >= self.dominant_share:
            findings.append(
                Finding(
                    check="dominant_direction",
                    severity=Severity.WARN,
                    message=(
                        f"the first principal component carries {top_share:.0%} of the variance; "
                        "distances are dominated by one direction (consider removing the top "
                        "component, 'all-but-the-top' post-processing)"
                    ),
                    detail={"top_pc_share": top_share, "threshold": self.dominant_share},
                )
            )
        return findings

    def _hubness(
        self,
        x: np.ndarray,
        finite: np.ndarray,
        zero: np.ndarray,
        findings: list[Finding],
        stats: dict,
    ) -> tuple[np.ndarray, np.ndarray]:
        from sklearn.neighbors import NearestNeighbors

        usable = finite & ~zero if self.metric == "cosine" else finite
        rows = np.flatnonzero(usable)
        empty = (np.empty(0, dtype=int), np.empty(0, dtype=int))
        stats["hubness_k"] = 0
        stats["hubness_skew"] = float("nan")
        if rows.size < 3:
            return empty
        if rows.size > self.max_points:
            rng = np.random.default_rng(self.seed)
            rows = np.sort(rng.choice(rows, size=self.max_points, replace=False))
        stats["hubness_sampled"] = bool(rows.size < usable.sum())
        m = rows.size
        k = min(self.k, m - 1)
        stats["hubness_k"] = k
        nn = NearestNeighbors(n_neighbors=k + 1, metric=self.metric).fit(x[rows])
        idx = nn.kneighbors(x[rows], return_distance=False)
        # Drop each row's own index; with duplicate vectors self may not be in
        # column 0 (or at all), in which case drop the farthest neighbor.
        neigh = np.empty((m, k), dtype=int)
        for i in range(m):
            r = idx[i]
            hit = np.flatnonzero(r == i)
            neigh[i] = np.delete(r, hit[0]) if hit.size else r[:k]
        k_occ = np.bincount(neigh.ravel(), minlength=m)
        skew = _skewness(k_occ)
        antihub = float(np.mean(k_occ == 0))
        stats["hubness_skew"] = skew
        stats["antihub_fraction"] = antihub
        stats["max_k_occurrence"] = int(k_occ.max())
        order = np.argsort(-k_occ, kind="stable")
        threshold = k + 3.0 * float(k_occ.std())
        hub_pos = [int(i) for i in order if k_occ[i] > threshold]
        stats["n_hubs"] = len(hub_pos)

        if np.isfinite(skew) and skew >= self.hubness_info:
            hub_rows = rows[hub_pos]
            sev = Severity.WARN if skew >= self.hubness_warn else Severity.INFO
            top = int(k_occ[order[0]])
            findings.append(
                Finding(
                    check="hubness",
                    severity=sev,
                    message=(
                        f"k-occurrence skewness {skew:.2f} (k={k}): {len(hub_pos)} hubs appear in "
                        f"far more neighbor lists than average (max {top} vs mean {k}) while "
                        f"{antihub:.0%} of rows are nobody's neighbor -- retrieval keeps returning "
                        "the same items; centering, cosine distance, or CSLS / mutual-proximity "
                        "rescaling reduce it"
                    ),
                    detail={
                        "skewness": skew,
                        "k": k,
                        "n_hubs": len(hub_pos),
                        "max_k_occurrence": top,
                        "antihub_fraction": antihub,
                        "sampled_rows": int(m),
                        "ids": self._id_sample(hub_rows),
                    },
                    rows=hub_rows[:_MAX_LISTED_ROWS].tolist(),
                )
            )
        return k_occ, rows
