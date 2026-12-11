"""Embedding diff.

Compare two embedding spaces -- model v1 vs v2, or embeddings over time -- to see
what moved:

- **local structure**: mean Jaccard overlap of each point's k-NN set before/after;
- **per-point drift**: how much each point's neighborhood changed (``1 - Jaccard``);
- **global structure**: cluster stability via the Adjusted Rand Index between
  KMeans clusterings of A and B;
- **movers**: the ids whose neighborhoods changed most;
- **chance level**: the overlap two unrelated spaces would give at this ``k`` and
  ``n``, so a raw overlap can be read against a floor;
- **label purity** (when ``labels`` are given): the share of each point's
  neighbors that carry its label, in each space, overall and per class.

Neighbors are found with Euclidean distance by default, or cosine distance
(``metric="cosine"``), which ignores vector norms -- the usual choice for text
and sentence embeddings, whose length carries little meaning.

Spaces may differ in dimensionality; neighborhood overlap is dimension-free, so
alignment is only needed for the projection scatter.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = ["EmbedDiffReport", "EmbeddingDiff", "chance_overlap"]


_METRICS = ("euclidean", "cosine")


def _knn_indices(emb: np.ndarray, k: int, metric: str = "euclidean") -> np.ndarray:
    """Return the indices of each row's ``k`` nearest neighbors (excluding self).

    Self is removed by index, not by position: when a row has an exact duplicate
    (identical texts embed identically) the tie can put the duplicate in column 0
    and self in column 1, and dropping column 0 would keep the row as its own
    neighbor and lose the duplicate.
    """
    from sklearn.neighbors import NearestNeighbors

    n = emb.shape[0]
    k_eff = min(k, n - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric=metric).fit(emb)
    idx = nn.kneighbors(emb, return_distance=False)
    is_self = idx == np.arange(n)[:, None]
    # Rows where self wasn't returned (more than k+1 exact ties): drop the last column.
    no_self = ~is_self.any(axis=1)
    is_self[no_self, -1] = True
    return idx[~is_self].reshape(n, k_eff)


def chance_overlap(n: int, k: int) -> float:
    """Expected Jaccard overlap of two independent random k-subsets of ``n - 1`` points.

    The floor that ``neighbor_overlap`` should be read against: unrelated spaces
    sit near it, identical ones at 1.0. Exact expectation of ``|A∩B| / |A∪B|``
    under the hypergeometric distribution of the intersection size.
    """
    from scipy.stats import hypergeom

    m = n - 1
    k = min(k, m)
    if k <= 0:
        return float("nan")
    i = np.arange(0, k + 1)
    pmf = hypergeom(m, k, k).pmf(i)
    return float(np.sum(pmf * i / (2 * k - i)))


def _label_purity(knn: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Per-point share of neighbors that carry the point's own label."""
    if knn.shape[1] == 0:
        return np.full(knn.shape[0], np.nan)
    return (codes[knn] == codes[:, None]).mean(axis=1)


def _validate(name: str, emb: np.ndarray) -> None:
    if emb.ndim != 2:
        raise ValueError(f"{name} must be a 2-D matrix, got shape {emb.shape}")
    bad = ~np.isfinite(emb).all(axis=1)
    if bad.any():
        rows = np.flatnonzero(bad)[:5].tolist()
        raise ValueError(
            f"{name} has {int(bad.sum())} rows with NaN/inf values (first: {rows}); "
            "drop or impute them before comparing spaces"
        )


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = set(a.tolist()), set(b.tolist())
    union = len(sa | sb)
    if union == 0:
        return 1.0
    return len(sa & sb) / union


@dataclass
class EmbedDiffReport:
    """Result of comparing two embedding spaces.

    Attributes
    ----------
    neighbor_overlap : float
        Mean Jaccard overlap of k-NN sets before/after (0..1).
    per_point_drift : numpy.ndarray
        Per-point neighborhood change (``1 - Jaccard``), one value per row.
    cluster_stability : float
        Adjusted Rand Index between KMeans clusterings of A and B (-1..1).
    movers : list
        Ids whose neighborhoods changed most, worst first.
    ids : list
        Row ids in the original order.
    k : int
        Neighborhood size used.
    metric : str
        Distance used for neighbors (``"euclidean"`` or ``"cosine"``).
    overlap_chance : float
        Expected overlap of two unrelated spaces at this ``k`` and ``n``.
    label_purity_a, label_purity_b : float
        Mean share of a point's neighbors with its label, in A and B (NaN
        without ``labels``).
    label_purity_by_class : dict
        ``{label: {"a": purity, "b": purity, "n": count}}`` (empty without labels).
    """

    neighbor_overlap: float = float("nan")
    per_point_drift: np.ndarray = field(default_factory=lambda: np.empty(0))
    cluster_stability: float = float("nan")
    movers: list = field(default_factory=list)
    ids: list = field(default_factory=list)
    k: int = 0
    metric: str = "euclidean"
    overlap_chance: float = float("nan")
    label_purity_a: float = float("nan")
    label_purity_b: float = float("nan")
    label_purity_by_class: dict = field(default_factory=dict)
    _emb_a: np.ndarray | None = field(default=None, repr=False)
    _emb_b: np.ndarray | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        """Return a JSON-serializable summary (per-point drift is summarized)."""
        drift = self.per_point_drift
        out = {
            "neighbor_overlap": self.neighbor_overlap,
            "overlap_chance": self.overlap_chance,
            "cluster_stability": self.cluster_stability,
            "k": self.k,
            "metric": self.metric,
            "n_points": int(drift.size),
            "mean_drift": float(np.mean(drift)) if drift.size else float("nan"),
            "max_drift": float(np.max(drift)) if drift.size else float("nan"),
            "movers": list(self.movers),
        }
        if self.label_purity_by_class:
            out["label_purity_a"] = self.label_purity_a
            out["label_purity_b"] = self.label_purity_b
            out["label_purity_by_class"] = {
                str(c): dict(v) for c, v in self.label_purity_by_class.items()
            }
        return out

    def plot_projection(self, seed: int = 0):
        """Linked before/after 2D scatter via the viz backend.

        Parameters
        ----------
        seed : int
            Seed for the projection.

        Returns
        -------
        object
            A matplotlib ``Figure`` when matplotlib is available.

        Raises
        ------
        ImportError
            If no plotting backend is installed.
        RuntimeError
            If the source embeddings were not retained on the report.
        """
        from ..report import embed_projection_figure

        return embed_projection_figure(self, seed=seed)

    def to_html(self, path: str) -> None:
        """Render the embedding-diff report to a self-contained HTML file.

        Parameters
        ----------
        path : str
            Destination file path.
        """
        from ..report import embed_report_html

        with open(path, "w", encoding="utf-8") as fh:
            fh.write(embed_report_html(self))


class EmbeddingDiff:
    """Compare two row-aligned embedding matrices.

    Parameters
    ----------
    k : int
        Neighborhood size for k-NN overlap and drift.
    align : {"procrustes", "none"}
        Cross-space alignment used for the projection scatter. Neighborhood
        metrics are computed in each space natively and do not require alignment.
    projector : {"umap", "pca", "auto"}
        2D projector for the report scatter.
    n_clusters : int
        Number of clusters for the cluster-stability (ARI) metric.
    metric : {"euclidean", "cosine"}
        Distance for k-NN neighborhoods. ``"cosine"`` ignores vector norms (the
        usual choice for text embeddings); KMeans for cluster stability then runs
        on L2-normalized rows so both metrics agree.
    """

    def __init__(
        self,
        *,
        k: int = 10,
        align: str = "procrustes",
        projector: str = "auto",
        n_clusters: int = 8,
        metric: str = "euclidean",
    ) -> None:
        if metric not in _METRICS:
            raise ValueError(f"metric must be one of {_METRICS}, got {metric!r}")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.metric = metric
        self.k = k
        self.align = align
        self.projector = projector
        self.n_clusters = n_clusters
        self._report: EmbedDiffReport | None = None

    def fit(
        self,
        emb_a: np.ndarray,
        emb_b: np.ndarray,
        *,
        ids: Sequence | None = None,
        labels: Sequence | None = None,
    ) -> EmbeddingDiff:
        """Compute the diff between two embedding spaces.

        Parameters
        ----------
        emb_a, emb_b : numpy.ndarray
            Embedding matrices of shape ``(n, d_a)`` and ``(n, d_b)``, row-aligned
            by id. Dimensions may differ.
        ids : sequence, optional
            Row identifiers (defaults to ``range(n)``), used to label ``movers``.
        labels : sequence, optional
            One label per row (e.g. the class). Adds label purity -- the share
            of each point's neighbors with the same label -- in A and B, overall
            and per class, so you can see whether B separates classes better.

        Returns
        -------
        EmbeddingDiff
            ``self``, fitted. Call :meth:`report` for results.

        Raises
        ------
        ValueError
            If the two matrices have different row counts, fewer than two rows,
            non-finite values, all-zero rows under ``metric="cosine"``, or
            ``ids``/``labels`` of the wrong length.
        """
        a = np.asarray(emb_a, dtype=float)
        b = np.asarray(emb_b, dtype=float)
        _validate("emb_a", a)
        _validate("emb_b", b)
        if a.shape[0] != b.shape[0]:
            raise ValueError("emb_a and emb_b must have the same number of rows")
        n = a.shape[0]
        if n < 2:
            raise ValueError(f"need at least 2 rows to compare neighborhoods, got {n}")
        ids_list = list(ids) if ids is not None else list(range(n))
        if len(ids_list) != n:
            raise ValueError(f"ids has {len(ids_list)} entries for {n} rows")
        if self.metric == "cosine":
            for name, m in (("emb_a", a), ("emb_b", b)):
                zero = np.flatnonzero(~np.any(m != 0, axis=1))
                if zero.size:
                    raise ValueError(
                        f"{name} has {zero.size} all-zero rows (first: {zero[:5].tolist()}); "
                        "cosine distance is undefined for them"
                    )

        knn_a = _knn_indices(a, self.k, self.metric)
        knn_b = _knn_indices(b, self.k, self.metric)
        per_point_jaccard = np.array([_jaccard(knn_a[i], knn_b[i]) for i in range(n)])
        per_point_drift = 1.0 - per_point_jaccard
        neighbor_overlap = float(np.mean(per_point_jaccard)) if n else float("nan")

        purity_a = purity_b = float("nan")
        by_class: dict = {}
        if labels is not None:
            lab = np.asarray(list(labels), dtype=object)
            if lab.shape[0] != n:
                raise ValueError(f"labels has {lab.shape[0]} entries for {n} rows")
            classes, codes = np.unique(lab.astype(str), return_inverse=True)
            pa, pb = _label_purity(knn_a, codes), _label_purity(knn_b, codes)
            purity_a, purity_b = float(np.mean(pa)), float(np.mean(pb))
            # Keep the caller's label objects as keys (first occurrence per class).
            first = {c: lab[np.argmax(codes == j)] for j, c in enumerate(classes)}
            for j, c in enumerate(classes):
                m = codes == j
                by_class[first[c]] = {
                    "a": float(np.mean(pa[m])),
                    "b": float(np.mean(pb[m])),
                    "n": int(m.sum()),
                }

        if self.metric == "cosine":
            a_c = a / np.linalg.norm(a, axis=1, keepdims=True)
            b_c = b / np.linalg.norm(b, axis=1, keepdims=True)
            cluster_stability = self._cluster_stability(a_c, b_c)
        else:
            cluster_stability = self._cluster_stability(a, b)
        n_movers = min(n, max(10, int(0.1 * n)))
        order = np.argsort(-per_point_drift)[:n_movers]
        movers = [ids_list[i] for i in order]

        self._report = EmbedDiffReport(
            neighbor_overlap=neighbor_overlap,
            per_point_drift=per_point_drift,
            cluster_stability=cluster_stability,
            movers=movers,
            ids=ids_list,
            k=min(self.k, max(n - 1, 0)),
            metric=self.metric,
            overlap_chance=chance_overlap(n, self.k),
            label_purity_a=purity_a,
            label_purity_b=purity_b,
            label_purity_by_class=by_class,
            _emb_a=a,
            _emb_b=b,
        )
        return self

    def report(self) -> EmbedDiffReport:
        """Return the :class:`EmbedDiffReport` produced by :meth:`fit`.

        Raises
        ------
        RuntimeError
            If called before :meth:`fit`.
        """
        if self._report is None:
            raise RuntimeError("call fit() before report()")
        return self._report

    def _cluster_stability(self, a: np.ndarray, b: np.ndarray) -> float:
        from sklearn.cluster import KMeans
        from sklearn.metrics import adjusted_rand_score

        n = a.shape[0]
        n_clusters = min(self.n_clusters, n)
        if n_clusters < 2:
            return float("nan")
        km_a = KMeans(n_clusters=n_clusters, n_init=10, random_state=0).fit_predict(a)
        km_b = KMeans(n_clusters=n_clusters, n_init=10, random_state=0).fit_predict(b)
        return float(adjusted_rand_score(km_a, km_b))
