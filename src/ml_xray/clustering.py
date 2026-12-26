"""``ml_xray.clustering`` -- clustering evaluation and error analysis.

A clustering is usually judged by one number (ARI, NMI or a silhouette) that
says nothing about *which* clusters are wrong, whether the score beats chance
or how much it would move on another sample. :class:`ClusteringEval` takes the
cluster assignments you already have -- optionally with reference classes
``y_true``, the feature matrix ``X`` and a second clustering ``labels_alt``
(another seed, subsample or algorithm) -- and reports:

* **Agreement with reference classes** -- ARI, AMI, NMI (= V-measure),
  homogeneity, completeness, Fowlkes-Mallows, purity and inverse purity. Every
  score except AMI (point estimate only) gets a percentile **bootstrap CI**
  (row resampling) and a **permutation null** with fixed cluster sizes: the
  ARI p-value says whether the clustering beats chance at all, and the chance
  NMI shows how much NMI is inflated by having many small clusters.
* **Where it goes wrong** -- per cluster: majority class, purity, class entropy
  and how many classes it takes to cover 90% of it (*merged* clusters); per
  class: the share that lands in its best cluster and how many clusters it is
  spread over (*split* classes).
* **Geometry** (with ``X``) -- per-point silhouettes computed exactly (chunked,
  on a fixed-seed subsample above ``sample_size`` rows), mean silhouette with a
  bootstrap CI, per-cluster mean silhouette, share of members with a negative
  silhouette and each cluster's nearest neighbouring cluster; Davies-Bouldin
  and Calinski-Harabasz on all non-noise rows.
* **Stability** (with ``labels_alt``) -- ARI between the two clusterings with a
  CI, and per cluster the best Jaccard match in the other clustering (Hennig's
  clusterwise stability: below 0.5 the cluster has *dissolved*).
* **Size profile** -- cluster count, effective number of clusters, singletons,
  the largest cluster's share and the noise share.
* **Findings** -- chance-level agreement, merged clusters, split classes,
  poorly separated or unstable clusters, a dominant cluster, heavy noise and
  NMI inflation.

Noise points (``noise_label``, ``-1`` by default as in DBSCAN/HDBSCAN) never
enter the geometry metrics. For agreement scores ``noise="singletons"``
(default) treats each noise point as its own cluster, so labelling points as
noise is not free; ``"cluster"`` pools them into one cluster and ``"exclude"``
drops them (which flatters the scores -- the report says how many were
dropped).

Caveat: bootstrap resamples repeat rows, and a repeated row always agrees with
itself, so pair-counting scores (ARI, FMI) have a slight upward bias in the
bootstrap; the CI is still a useful measure of sampling spread.

The module only *evaluates* assignments; it never fits a clustering model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import (
    adjusted_mutual_info_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)

__all__ = ["ClusteringEval", "ClusteringReport", "contingency_scores"]

_EXTERNAL = (
    "ari",
    "nmi",
    "homogeneity",
    "completeness",
    "fmi",
    "purity",
    "inverse_purity",
)
_NOISE_MODES = ("singletons", "cluster", "exclude")


def _comb2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x * (x - 1.0) / 2.0


def _entropy(counts: np.ndarray, axis: int = -1) -> np.ndarray:
    counts = np.asarray(counts, dtype=float)
    tot = counts.sum(axis=axis, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(tot > 0, counts / tot, 0.0)
        logp = np.where(p > 0, np.log(np.where(p > 0, p, 1.0)), 0.0)
    return -(p * logp).sum(axis=axis)


def contingency_scores(table: np.ndarray) -> dict[str, np.ndarray]:
    """External agreement scores from contingency table(s).

    ``table`` has shape ``(..., n_classes, n_clusters)`` (rows = reference
    classes, columns = clusters). Leading axes are batched, which is how the
    bootstrap and permutation nulls are computed. Returns ARI, NMI (arithmetic
    normalisation, identical to the V-measure), homogeneity, completeness,
    Fowlkes-Mallows, purity and inverse purity, each of shape ``(...)``.
    Values match scikit-learn's implementations on the same labels.
    """
    t = np.asarray(table, dtype=float)
    n = t.sum(axis=(-2, -1))
    rows = t.sum(axis=-1)
    cols = t.sum(axis=-2)

    sum_cells = _comb2(t).sum(axis=(-2, -1))
    sum_rows = _comb2(rows).sum(axis=-1)
    sum_cols = _comb2(cols).sum(axis=-1)
    total_pairs = _comb2(n)
    with np.errstate(invalid="ignore", divide="ignore"):
        expected = np.where(total_pairs > 0, sum_rows * sum_cols / total_pairs, 0.0)
        max_index = 0.5 * (sum_rows + sum_cols)
        den = max_index - expected
        ari = np.where(den != 0, (sum_cells - expected) / np.where(den != 0, den, 1.0), 1.0)
        fmi_den = np.sqrt(sum_rows * sum_cols)
        fmi = np.where(fmi_den > 0, sum_cells / np.where(fmi_den > 0, fmi_den, 1.0), 0.0)

    h_c = _entropy(rows)
    h_k = _entropy(cols)
    h_ck = _entropy(t.reshape(*t.shape[:-2], -1))
    mi = np.maximum(h_c + h_k - h_ck, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        homogeneity = np.where(h_c > 0, mi / np.where(h_c > 0, h_c, 1.0), 1.0)
        completeness = np.where(h_k > 0, mi / np.where(h_k > 0, h_k, 1.0), 1.0)
        hc = homogeneity + completeness
        nmi = np.where(hc > 0, 2 * homogeneity * completeness / np.where(hc > 0, hc, 1.0), 0.0)
        purity = np.where(n > 0, t.max(axis=-2).sum(axis=-1) / np.where(n > 0, n, 1.0), np.nan)
        inv = np.where(n > 0, t.max(axis=-1).sum(axis=-1) / np.where(n > 0, n, 1.0), np.nan)
    return {
        "ari": ari,
        "nmi": nmi,
        "homogeneity": homogeneity,
        "completeness": completeness,
        "fmi": fmi,
        "purity": purity,
        "inverse_purity": inv,
    }


def _scores_1d(cells: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> dict[str, float]:
    """Scores from the non-zero cell counts and the two marginals (sparse form).

    Same formulas as :func:`contingency_scores` (minus purities), without
    materialising the dense table -- needed when noise points become thousands
    of singleton clusters.
    """
    n = float(rows.sum())
    sum_cells = float(_comb2(cells).sum())
    sum_rows = float(_comb2(rows).sum())
    sum_cols = float(_comb2(cols).sum())
    total = n * (n - 1) / 2
    expected = sum_rows * sum_cols / total if total > 0 else 0.0
    den = 0.5 * (sum_rows + sum_cols) - expected
    ari = (sum_cells - expected) / den if den != 0 else 1.0
    fmi_den = np.sqrt(sum_rows * sum_cols)
    fmi = sum_cells / fmi_den if fmi_den > 0 else 0.0
    h_c, h_k, h_ck = (float(_entropy(v)) for v in (rows, cols, cells))
    mi = max(h_c + h_k - h_ck, 0.0)
    hom = mi / h_c if h_c > 0 else 1.0
    com = mi / h_k if h_k > 0 else 1.0
    nmi = 2 * hom * com / (hom + com) if hom + com > 0 else 0.0
    return {"ari": ari, "nmi": nmi, "homogeneity": hom, "completeness": com, "fmi": fmi}


class _Pairs:
    """Two code vectors with their cells precomputed, for weighted rescoring."""

    def __init__(self, a: np.ndarray, b: np.ndarray) -> None:
        self.a = np.asarray(a, dtype=np.int64)
        self.b = np.asarray(b, dtype=np.int64)
        self.na = int(self.a.max()) + 1
        self.nb = int(self.b.max()) + 1
        _, self.cell = np.unique(self.a * self.nb + self.b, return_inverse=True)
        self.cell = self.cell.reshape(-1)
        self.n_cells = int(self.cell.max()) + 1
        # cell -> (row, col) for purity
        first = np.zeros(self.n_cells, dtype=np.int64)
        first[self.cell] = np.arange(len(self.a))
        self.cell_row = self.a[first]
        self.cell_col = self.b[first]

    def scores(self, w: np.ndarray | None = None) -> dict[str, float]:
        cells = np.bincount(self.cell, weights=w, minlength=self.n_cells)
        rows = np.bincount(self.a, weights=w, minlength=self.na)
        cols = np.bincount(self.b, weights=w, minlength=self.nb)
        out = _scores_1d(cells, rows, cols)
        n = rows.sum()
        col_max = np.zeros(self.nb)
        np.maximum.at(col_max, self.cell_col, cells)
        row_max = np.zeros(self.na)
        np.maximum.at(row_max, self.cell_row, cells)
        out["purity"] = float(col_max.sum() / n) if n > 0 else np.nan
        out["inverse_purity"] = float(row_max.sum() / n) if n > 0 else np.nan
        return out


def _codes(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uniq, codes = np.unique(values, return_inverse=True)
    return uniq, codes.reshape(-1)


def _table(a: np.ndarray, b: np.ndarray, na: int, nb: int) -> np.ndarray:
    return np.bincount(a * nb + b, minlength=na * nb).reshape(na, nb)


def _silhouettes(
    X: np.ndarray, labels: np.ndarray, metric: str, chunk: int = 512
) -> tuple[np.ndarray, np.ndarray]:
    """Exact per-point silhouettes and nearest-other-cluster codes.

    ``labels`` must be integer codes ``0..k-1``. Points in singleton clusters
    get silhouette 0 (scikit-learn convention).
    """
    k = int(labels.max()) + 1
    sizes = np.bincount(labels, minlength=k).astype(float)
    onehot = np.zeros((len(labels), k))
    onehot[np.arange(len(labels)), labels] = 1.0
    sil = np.empty(len(labels))
    nearest = np.empty(len(labels), dtype=int)
    for start in range(0, len(labels), chunk):
        sl = slice(start, start + chunk)
        d = cdist(X[sl], X, metric=metric)
        sums = d @ onehot
        own = labels[sl]
        own_size = sizes[own]
        rows = np.arange(len(own))
        with np.errstate(invalid="ignore", divide="ignore"):
            a = np.where(own_size > 1, sums[rows, own] / np.maximum(own_size - 1, 1), 0.0)
            other = sums / sizes
        other[rows, own] = np.inf
        b = other.min(axis=1)
        nearest[sl] = other.argmin(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            s = (b - a) / np.maximum(a, b)
        s = np.where(own_size > 1, np.nan_to_num(s, nan=0.0), 0.0)
        sil[sl] = s
    return sil, nearest


@dataclass
class ClusteringReport:
    """Result of :meth:`ClusteringEval.report`."""

    summary: dict[str, Any]
    scores: pd.DataFrame
    by_cluster: pd.DataFrame
    by_class: pd.DataFrame | None
    contingency: pd.DataFrame | None
    silhouettes: pd.DataFrame | None
    findings: list[dict[str, Any]] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        """Findings as a DataFrame (one row per finding)."""
        cols = ["kind", "severity", "subject", "value", "message"]
        return pd.DataFrame([{c: f.get(c) for c in cols} for f in self.findings], columns=cols)

    def to_markdown(self) -> str:
        s = self.summary

        def f(x: Any) -> str:
            if x is None:
                return "n/a"
            if isinstance(x, (bool, np.bool_, int, np.integer, str)):
                return str(x)
            try:
                x = float(x)
            except (TypeError, ValueError):
                return str(x)
            if not np.isfinite(x):
                return "n/a"
            return str(int(x)) if x.is_integer() and abs(x) >= 2 else f"{x:.3f}"

        lines = [
            "## Clustering evaluation",
            "",
            f"- rows: {s['n']}, clusters: {s['n_clusters']} "
            f"(effective {f(s['effective_clusters'])}, singletons {s['n_singletons']}), "
            f"largest cluster share {f(s['largest_cluster_share'])}, "
            f"noise share {f(s['noise_share'])}",
        ]
        if not self.scores.empty:
            lines += [
                "",
                "| score | value | CI | chance mean | p (vs chance) |",
                "|---|---|---|---|---|",
            ]
            for name, r in self.scores.iterrows():
                lines.append(
                    f"| {name} | {f(r['value'])} | {f(r['lo'])}–{f(r['hi'])} | "
                    f"{f(r['chance_mean'])} | {f(r['p_value'])} |"
                )
        cols = [
            c
            for c in (
                "size",
                "majority_class",
                "purity",
                "silhouette",
                "negative_share",
                "nearest_cluster",
                "stability_jaccard",
            )
            if c in self.by_cluster.columns
        ]
        lines += [
            "",
            "| cluster | " + " | ".join(cols) + " |",
            "|---|" + "---|" * len(cols),
        ]
        for name, r in self.by_cluster.head(20).to_dict("index").items():
            lines.append(f"| {name} | " + " | ".join(f(r[c]) for c in cols) + " |")
        if self.findings:
            lines += ["", "### Findings", ""]
            lines += [
                f"- **{x['kind']}** ({x['severity']}) — {x['message']}" for x in self.findings
            ]
        return "\n".join(lines) + "\n"


class ClusteringEval:
    """Evaluate a clustering against reference classes, geometry and a rerun.

    Parameters
    ----------
    noise_label:
        Label marking noise / unassigned points (``-1`` for DBSCAN/HDBSCAN).
        ``None`` disables noise handling.
    noise:
        How noise enters the agreement scores: ``"singletons"`` (each noise
        point is its own cluster; default), ``"cluster"`` (one pooled cluster)
        or ``"exclude"`` (dropped). Geometry and size metrics always exclude
        noise.
    n_boot, n_perm:
        Bootstrap replicates for CIs and permutations for the chance null.
    confidence:
        CI level.
    alpha:
        Significance level for the chance-level finding.
    sample_size:
        Maximum rows used for silhouettes (fixed-seed uniform subsample).
    metric:
        Distance for silhouettes (any :func:`scipy.spatial.distance.cdist`
        metric). Davies-Bouldin and Calinski-Harabasz are always Euclidean.
    min_cluster_size:
        Clusters / classes smaller than this get no per-cluster findings.
    merge_purity, split_share:
        A cluster is *merged* when its purity is below ``merge_purity`` and its
        second class holds at least ``split_share`` of it; a class is *split*
        when its best cluster holds less than ``merge_purity`` of it and a
        second cluster holds at least ``split_share``.
    random_state:
        Seed for the bootstrap, permutations and silhouette subsample.
    """

    def __init__(
        self,
        *,
        noise_label: Any = -1,
        noise: str = "singletons",
        n_boot: int = 500,
        n_perm: int = 200,
        confidence: float = 0.95,
        alpha: float = 0.05,
        sample_size: int = 4000,
        metric: str = "euclidean",
        min_cluster_size: int = 5,
        merge_purity: float = 0.6,
        split_share: float = 0.2,
        random_state: int | None = 0,
    ) -> None:
        if noise not in _NOISE_MODES:
            raise ValueError(f"noise must be one of {_NOISE_MODES}, got {noise!r}")
        if not 0 < confidence < 1:
            raise ValueError("confidence must be in (0, 1)")
        if n_boot < 0 or n_perm < 0:
            raise ValueError("n_boot and n_perm must be >= 0")
        if sample_size < 2:
            raise ValueError("sample_size must be >= 2")
        self.noise_label = noise_label
        self.noise = noise
        self.n_boot = int(n_boot)
        self.n_perm = int(n_perm)
        self.confidence = float(confidence)
        self.alpha = float(alpha)
        self.sample_size = int(sample_size)
        self.metric = metric
        self.min_cluster_size = int(min_cluster_size)
        self.merge_purity = float(merge_purity)
        self.split_share = float(split_share)
        self.random_state = random_state
        self._fitted = False

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        labels: Any,
        y_true: Any = None,
        X: Any = None,
        labels_alt: Any = None,
    ) -> ClusteringEval:
        """Store cluster ``labels`` and any of ``y_true``, ``X``, ``labels_alt``."""
        labels = np.asarray(labels).reshape(-1)
        n = len(labels)
        if n < 2:
            raise ValueError("need at least 2 rows")
        if pd.isna(labels).any():
            raise ValueError("labels contain missing values; use noise_label for unassigned rows")
        if y_true is not None:
            y_true = np.asarray(y_true).reshape(-1)
            if len(y_true) != n:
                raise ValueError(f"y_true has {len(y_true)} rows, labels has {n}")
            if pd.isna(y_true).any():
                raise ValueError("y_true contains missing values")
        if X is not None:
            X = np.asarray(X, dtype=float)
            if X.ndim == 1:
                X = X.reshape(-1, 1)
            if X.ndim != 2 or len(X) != n:
                raise ValueError(f"X must be 2-D with {n} rows, got shape {X.shape}")
            if not np.isfinite(X).all():
                raise ValueError("X contains non-finite values")
        if labels_alt is not None:
            labels_alt = np.asarray(labels_alt).reshape(-1)
            if len(labels_alt) != n:
                raise ValueError(f"labels_alt has {len(labels_alt)} rows, labels has {n}")
        self.labels_ = labels
        self.y_true_ = y_true
        self.X_ = X
        self.labels_alt_ = labels_alt
        self._fitted = True
        return self

    # --------------------------------------------------------------- helpers
    def _is_noise(self, labels: np.ndarray) -> np.ndarray:
        if self.noise_label is None:
            return np.zeros(len(labels), dtype=bool)
        return labels == self.noise_label

    def _agreement_codes(
        self, labels: np.ndarray, keep: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cluster codes for agreement scores after applying the noise mode."""
        noise = self._is_noise(labels)
        _, codes = _codes(labels.astype(object).astype(str))
        if self.noise == "singletons" and noise.any():
            k = int(codes.max()) + 1
            codes = codes.copy()
            codes[noise] = k + np.arange(int(noise.sum()))
        return codes[keep], noise

    def _ci(self, boot: np.ndarray) -> tuple[float, float]:
        boot = boot[np.isfinite(boot)]
        if boot.size == 0:
            return (np.nan, np.nan)
        q = (1 - self.confidence) / 2
        return (float(np.quantile(boot, q)), float(np.quantile(boot, 1 - q)))

    def _bootstrap(self, pairs: _Pairs, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Row-bootstrap replicates of every score (weights = resample counts)."""
        n = len(pairs.a)
        reps: dict[str, list[float]] = {m: [] for m in _EXTERNAL}
        for _ in range(self.n_boot):
            w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
            for m, v in pairs.scores(w).items():
                reps[m].append(v)
        return {m: np.asarray(v, dtype=float) for m, v in reps.items()}

    # ---------------------------------------------------------------- report
    def report(self) -> ClusteringReport:
        if not self._fitted:
            raise RuntimeError("call fit() first")
        rng = np.random.default_rng(self.random_state)
        labels = self.labels_
        n = len(labels)
        noise = self._is_noise(labels)
        clean = labels[~noise]
        cl_names, cl_codes = _codes(clean.astype(object).astype(str))
        # keep original label values (not their string form) for display
        first = pd.Series(clean).groupby(cl_codes).first()
        cl_display = [first.iloc[i] for i in range(len(cl_names))]
        sizes = np.bincount(cl_codes, minlength=len(cl_names)) if len(clean) else np.array([])
        k = len(cl_names)
        share = sizes / max(len(clean), 1)
        summary: dict[str, Any] = {
            "n": n,
            "n_clusters": k,
            "n_noise": int(noise.sum()),
            "noise_share": float(noise.mean()),
            "noise_mode": self.noise,
            "n_singletons": int((sizes == 1).sum()),
            "largest_cluster_share": float(share.max()) if k else np.nan,
            "effective_clusters": float(np.exp(_entropy(sizes))) if k else np.nan,
            "median_cluster_size": float(np.median(sizes)) if k else np.nan,
        }
        by_cluster = pd.DataFrame(
            {"size": sizes, "share": share},
            index=pd.Index(cl_display, name="cluster"),
        )

        scores = pd.DataFrame(columns=["value", "lo", "hi", "chance_mean", "p_value"])
        by_class = None
        contingency = None
        if self.y_true_ is not None:
            scores, by_class, contingency = self._external(rng, summary, by_cluster, cl_codes)

        silhouettes = None
        if self.X_ is not None:
            silhouettes = self._geometry(rng, summary, by_cluster, noise, cl_codes, cl_display)

        if self.labels_alt_ is not None:
            self._stability(rng, summary, by_cluster, noise, cl_codes)

        by_cluster = by_cluster.sort_values("size", ascending=False)
        findings = self._findings(summary, scores, by_cluster, by_class)
        return ClusteringReport(
            summary=summary,
            scores=scores,
            by_cluster=by_cluster,
            by_class=by_class,
            contingency=contingency,
            silhouettes=silhouettes,
            findings=findings,
        )

    def _external(
        self,
        rng: np.random.Generator,
        summary: dict[str, Any],
        by_cluster: pd.DataFrame,
        cl_codes: np.ndarray,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        labels, y = self.labels_, self.y_true_
        noise = self._is_noise(labels)
        keep = ~noise if self.noise == "exclude" else np.ones(len(labels), dtype=bool)
        k_codes, _ = self._agreement_codes(labels, keep)
        y_names, y_codes_all = _codes(y.astype(object).astype(str))
        y_first = pd.Series(y).groupby(y_codes_all).first()
        y_display = [y_first.iloc[i] for i in range(len(y_names))]
        y_codes = y_codes_all[keep]
        summary["n_scored"] = int(keep.sum())
        summary["n_classes"] = len(y_names)
        if keep.sum() < 2:
            raise ValueError("fewer than 2 rows left to score after excluding noise")
        na = len(y_names)
        pairs = _Pairs(y_codes, k_codes)
        point = pairs.scores()
        boot = self._bootstrap(pairs, rng)
        null: dict[str, list[float]] = {m: [] for m in _EXTERNAL}
        for _ in range(self.n_perm):
            for m, v in _Pairs(rng.permutation(y_codes), k_codes).scores().items():
                null[m].append(v)

        rows = {}
        for m in _EXTERNAL:
            v = float(point[m])
            lo, hi = self._ci(np.asarray(boot[m]))
            nm = np.asarray(null[m])
            chance = float(nm.mean()) if nm.size else np.nan
            p = float((1 + (nm >= v - 1e-12).sum()) / (1 + nm.size)) if nm.size else np.nan
            rows[m] = {"value": v, "lo": lo, "hi": hi, "chance_mean": chance, "p_value": p}
        ami = float(adjusted_mutual_info_score(y_codes, k_codes))
        rows["ami"] = {"value": ami, "lo": np.nan, "hi": np.nan, "chance_mean": 0.0}
        rows["ami"]["p_value"] = np.nan
        scores = pd.DataFrame.from_dict(rows, orient="index")
        scores.index.name = "score"
        scores = scores.loc[["ari", "ami", *[m for m in _EXTERNAL if m != "ari"]]]
        summary.update({m: float(scores.loc[m, "value"]) for m in scores.index})
        summary["ari_ci"] = (float(scores.loc["ari", "lo"]), float(scores.loc["ari", "hi"]))
        summary["ari_p_value"] = float(scores.loc["ari", "p_value"])
        summary["chance_nmi"] = float(scores.loc["nmi", "chance_mean"])

        # Per-cluster / per-class composition use the non-noise clusters only.
        clean = ~noise
        ct = _table(y_codes_all[clean], cl_codes, na, len(by_cluster))
        contingency = pd.DataFrame(
            ct,
            index=pd.Index(y_display, name="class"),
            columns=pd.Index(list(by_cluster.index), name="cluster"),
        )
        if noise.any():
            contingency["<noise>"] = np.bincount(y_codes_all[noise], minlength=na)

        col_tot = ct.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            comp = ct / np.where(col_tot > 0, col_tot, 1)
        order = np.argsort(-comp, axis=0)
        by_cluster["majority_class"] = [y_display[i] for i in order[0]] if len(ct.T) else []
        by_cluster["purity"] = comp.max(axis=0) if len(ct.T) else []
        by_cluster["second_class_share"] = (
            np.sort(comp, axis=0)[-2] if na > 1 else np.zeros(len(by_cluster))
        )
        by_cluster["class_entropy"] = _entropy(ct.T)
        by_cluster["n_classes_90"] = [_n_to_cover(comp[:, j], 0.9) for j in range(ct.shape[1])]

        row_tot = ct.sum(axis=1) + (
            np.bincount(y_codes_all[noise], minlength=na) if noise.any() else 0
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            spread = ct / np.where(row_tot > 0, row_tot, 1)[:, None]
        best = spread.argmax(axis=1) if ct.shape[1] else np.zeros(na, dtype=int)
        cl_index = list(by_cluster.index)
        by_class = pd.DataFrame(
            {
                "size": row_tot,
                "best_cluster": [cl_index[j] if ct.shape[1] else None for j in best],
                "best_cluster_share": spread.max(axis=1) if ct.shape[1] else np.zeros(na),
                "second_cluster_share": (
                    np.sort(spread, axis=1)[:, -2] if ct.shape[1] > 1 else np.zeros(na)
                ),
                "n_clusters_90": [_n_to_cover(spread[i], 0.9) for i in range(na)],
                "noise_share": (
                    np.bincount(y_codes_all[noise], minlength=na) / np.maximum(row_tot, 1)
                    if noise.any()
                    else np.zeros(na)
                ),
            },
            index=pd.Index(y_display, name="class"),
        ).sort_values("size", ascending=False)
        return scores, by_class, contingency

    def _geometry(
        self,
        rng: np.random.Generator,
        summary: dict[str, Any],
        by_cluster: pd.DataFrame,
        noise: np.ndarray,
        cl_codes: np.ndarray,
        cl_display: list[Any],
    ) -> pd.DataFrame | None:
        Xc = self.X_[~noise]
        k = len(by_cluster)
        for key in ("silhouette", "davies_bouldin", "calinski_harabasz"):
            summary[key] = np.nan
        summary["silhouette_ci"] = (np.nan, np.nan)
        if k < 2 or len(Xc) <= k:
            summary["silhouette_note"] = "needs at least 2 clusters and more rows than clusters"
            by_cluster["silhouette"] = np.nan
            by_cluster["negative_share"] = np.nan
            by_cluster["nearest_cluster"] = None
            return None
        idx = np.flatnonzero(~noise)
        if len(idx) > self.sample_size:
            pick = np.sort(rng.choice(len(idx), self.sample_size, replace=False))
        else:
            pick = np.arange(len(idx))
        sub_codes = cl_codes[pick]
        # re-code so that clusters absent from the sample don't break the maths
        present, sub_local = np.unique(sub_codes, return_inverse=True)
        if len(present) < 2:
            summary["silhouette_note"] = "subsample contains a single cluster"
            by_cluster["silhouette"] = np.nan
            by_cluster["negative_share"] = np.nan
            by_cluster["nearest_cluster"] = None
            return None
        sil, nearest_local = _silhouettes(Xc[pick], sub_local, self.metric)
        nearest = present[nearest_local]
        summary["silhouette"] = float(sil.mean())
        summary["silhouette_rows"] = int(len(pick))
        if self.n_boot:
            bmeans = np.array(
                [sil[rng.integers(0, len(sil), len(sil))].mean() for _ in range(self.n_boot)]
            )
            summary["silhouette_ci"] = self._ci(bmeans)
        summary["davies_bouldin"] = float(davies_bouldin_score(Xc, cl_codes))
        summary["calinski_harabasz"] = float(calinski_harabasz_score(Xc, cl_codes))

        frame = pd.DataFrame(
            {
                "row": idx[pick],
                "cluster": [cl_display[c] for c in sub_codes],
                "silhouette": sil,
                "nearest_cluster": [cl_display[c] for c in nearest],
            }
        )
        g = pd.DataFrame({"c": sub_codes, "s": sil, "nb": nearest})
        mean_s = g.groupby("c")["s"].mean()
        neg = g.groupby("c")["s"].apply(lambda s: float((s < 0).mean()))
        nb_mode = g.groupby("c")["nb"].agg(lambda s: s.value_counts().index[0])
        by_cluster["silhouette"] = [mean_s.get(i, np.nan) for i in range(k)]
        by_cluster["negative_share"] = [neg.get(i, np.nan) for i in range(k)]
        by_cluster["nearest_cluster"] = [
            cl_display[int(nb_mode[i])] if i in nb_mode.index else None for i in range(k)
        ]
        return frame.sort_values("silhouette").reset_index(drop=True)

    def _stability(
        self,
        rng: np.random.Generator,
        summary: dict[str, Any],
        by_cluster: pd.DataFrame,
        noise: np.ndarray,
        cl_codes: np.ndarray,
    ) -> None:
        alt = self.labels_alt_
        alt_noise = self._is_noise(alt)
        both = np.ones(len(alt), dtype=bool)
        a_codes, _ = self._agreement_codes(self.labels_, both)
        b_codes, _ = self._agreement_codes(alt, both)
        pairs = _Pairs(a_codes, b_codes)
        summary["stability_ari"] = float(pairs.scores()["ari"])
        summary["stability_ari_ci"] = (
            self._ci(self._bootstrap(pairs, rng)["ari"]) if self.n_boot else (np.nan, np.nan)
        )
        # clusterwise Jaccard: best match of each (non-noise) cluster among alt clusters
        alt_names, alt_codes = _codes(alt.astype(object).astype(str))
        alt_first = pd.Series(alt).groupby(alt_codes).first()
        alt_codes = np.where(alt_noise, -1, alt_codes)
        own = np.full(len(alt), -1)
        own[~noise] = cl_codes
        inter = _table(
            own[(own >= 0) & (alt_codes >= 0)],
            alt_codes[(own >= 0) & (alt_codes >= 0)],
            len(by_cluster),
            len(alt_names),
        ).astype(float)
        size_a = np.bincount(own[own >= 0], minlength=len(by_cluster)).astype(float)
        size_b = np.bincount(alt_codes[alt_codes >= 0], minlength=len(alt_names)).astype(float)
        union = size_a[:, None] + size_b[None, :] - inter
        with np.errstate(invalid="ignore", divide="ignore"):
            jac = np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)
        if jac.shape[1]:
            by_cluster["stability_jaccard"] = jac.max(axis=1)
            by_cluster["alt_match"] = [alt_first.iloc[j] for j in jac.argmax(axis=1)]
        else:
            by_cluster["stability_jaccard"] = 0.0
            by_cluster["alt_match"] = None
        summary["mean_stability_jaccard"] = (
            float(np.average(by_cluster["stability_jaccard"], weights=by_cluster["size"]))
            if len(by_cluster)
            else np.nan
        )

    # -------------------------------------------------------------- findings
    def _findings(
        self,
        summary: dict[str, Any],
        scores: pd.DataFrame,
        by_cluster: pd.DataFrame,
        by_class: pd.DataFrame | None,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []

        def add(kind: str, severity: str, subject: Any, value: float, message: str) -> None:
            out.append(
                {
                    "kind": kind,
                    "severity": severity,
                    "subject": subject,
                    "value": float(value),
                    "message": message,
                }
            )

        if not scores.empty and np.isfinite(scores.loc["ari", "p_value"]):
            p = scores.loc["ari", "p_value"]
            if p > self.alpha:
                add(
                    "chance_level",
                    "error",
                    None,
                    scores.loc["ari", "value"],
                    f"ARI {scores.loc['ari', 'value']:.3f} is not better than random "
                    f"assignments with the same cluster sizes (permutation p = {p:.3f})",
                )
            chance_nmi = scores.loc["nmi", "chance_mean"]
            if np.isfinite(chance_nmi) and chance_nmi >= 0.1:
                add(
                    "nmi_inflated",
                    "info",
                    None,
                    chance_nmi,
                    f"random assignments with these cluster sizes already score NMI "
                    f"{chance_nmi:.3f}; compare AMI ({scores.loc['ami', 'value']:.3f}) or ARI",
                )

        big = by_cluster["size"] >= self.min_cluster_size
        if "purity" in by_cluster.columns:
            for name, r in by_cluster[big].to_dict("index").items():
                if r["purity"] < self.merge_purity and r["second_class_share"] >= self.split_share:
                    add(
                        "merged_cluster",
                        "warning",
                        name,
                        r["purity"],
                        f"cluster {name} ({int(r['size'])} rows) mixes classes: majority "
                        f"{r['majority_class']} is only {r['purity']:.0%}, "
                        f"{int(r['n_classes_90'])} classes needed to cover 90%",
                    )
        if by_class is not None:
            for name, r in (
                by_class[by_class["size"] >= self.min_cluster_size].to_dict("index").items()
            ):
                if (
                    r["best_cluster_share"] < self.merge_purity
                    and r["second_cluster_share"] >= self.split_share
                ):
                    add(
                        "split_class",
                        "warning",
                        name,
                        r["best_cluster_share"],
                        f"class {name} is split: its best cluster ({r['best_cluster']}) holds "
                        f"{r['best_cluster_share']:.0%}, spread over {int(r['n_clusters_90'])} "
                        "clusters to reach 90%",
                    )
        if "silhouette" in by_cluster.columns:
            for name, r in by_cluster[big].to_dict("index").items():
                if np.isfinite(r["silhouette"]) and (
                    r["silhouette"] < 0 or r["negative_share"] > 0.5
                ):
                    add(
                        "poorly_separated",
                        "warning",
                        name,
                        r["silhouette"],
                        f"cluster {name}: mean silhouette {r['silhouette']:.3f}, "
                        f"{r['negative_share']:.0%} of members sit closer to cluster "
                        f"{r['nearest_cluster']}",
                    )
        if "stability_jaccard" in by_cluster.columns:
            for name, r in by_cluster[big].to_dict("index").items():
                if r["stability_jaccard"] < 0.5:
                    add(
                        "unstable_cluster",
                        "warning",
                        name,
                        r["stability_jaccard"],
                        f"cluster {name} dissolves in the alternative clustering "
                        f"(best Jaccard {r['stability_jaccard']:.2f} with {r['alt_match']})",
                    )
        if summary["n_clusters"] >= 2 and summary["largest_cluster_share"] > 0.8:
            add(
                "dominant_cluster",
                "warning",
                by_cluster.index[0],
                summary["largest_cluster_share"],
                f"one cluster holds {summary['largest_cluster_share']:.0%} of non-noise rows",
            )
        if summary["n_clusters"] < 2:
            add(
                "degenerate",
                "error",
                None,
                summary["n_clusters"],
                f"only {summary['n_clusters']} non-noise cluster(s)",
            )
        if summary["noise_share"] > 0.3:
            add(
                "high_noise",
                "warning",
                None,
                summary["noise_share"],
                f"{summary['noise_share']:.0%} of rows are labelled noise ({self.noise_label})",
            )
        if summary["n_clusters"] and summary["n_singletons"] / summary["n_clusters"] > 0.5:
            add(
                "fragmented",
                "info",
                None,
                summary["n_singletons"],
                f"{summary['n_singletons']} of {summary['n_clusters']} clusters are singletons",
            )
        order = {"error": 0, "warning": 1, "info": 2}
        out.sort(key=lambda f: (order[f["severity"]], f["kind"]))
        return out


def _n_to_cover(shares: np.ndarray, level: float) -> int:
    s = np.sort(np.nan_to_num(np.asarray(shares, dtype=float)))[::-1]
    if s.sum() <= 0:
        return 0
    return int(np.searchsorted(np.cumsum(s), level - 1e-12) + 1)
