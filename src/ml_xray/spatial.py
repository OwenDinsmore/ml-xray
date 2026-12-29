"""``ml_xray.spatial`` -- are the model's errors spatially clustered?

Models of house prices, crop yields, demand, disease rates or sensor readings
are usually scored with a single RMSE, which hides *where* they fail. When the
residuals of nearby rows move together the model is missing a spatial signal,
the reported RMSE CI is too narrow (rows are not independent) and a random
train/test split overstates accuracy. :class:`SpatialEval` takes row
coordinates and residuals (or ``y`` and predictions; it never fits a model) and
answers:

* **Are residuals spatially autocorrelated?** -- global Moran's I on a k-nearest
  neighbour graph (row-standardised), with a permutation p-value and the
  normal-approximation z. ``E[I] = -1/(n-1)`` under no autocorrelation.
* **Up to what distance?** -- a Moran correlogram over distance bands (binary
  band weights, permutation-tested). The first band that is no longer
  significant is reported as the autocorrelation ``range``: a natural block size
  for spatial cross-validation.
* **Where are the clusters?** -- local Moran's I (LISA) with conditional
  permutation p-values, BH-corrected; significant ``high-high`` rows are
  clusters where the model under-predicts, ``low-low`` where it over-predicts.
* **Which regions are biased?** -- mean residual per square spatial block
  (default size: the correlogram range) against the overall mean, Welch t with
  BH (``regional_bias``).
* **Is the naive CI honest?** -- RMSE with row-bootstrap and spatial-block
  bootstrap CIs; their width ratio and the Moran-based effective sample size.
* **Is the candidate better?** -- with ``candidate=`` predictions for the same
  rows, a block-bootstrap CI and block sign-flip test on the per-row squared
  error difference (blocks keep neighbouring rows together).

Coordinates are ``(x, y)`` in any planar unit (``metric="euclidean"``) or
``(lat, lon)`` in degrees (``metric="haversine"``, distances in km).

Example
-------
>>> from ml_xray.spatial import SpatialEval
>>> report = SpatialEval(k=8).fit(coords, y=y, pred=pred, metric="haversine")
>>> print(report.summary())
>>> report.correlogram          # Moran's I by distance band
>>> report.hotspots             # rows in significant residual clusters
>>> report.blocks.query("flag") # regions with biased predictions
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import norm
from scipy.stats import t as student_t
from sklearn.metrics.pairwise import euclidean_distances, haversine_distances
from sklearn.neighbors import NearestNeighbors

__all__ = [
    "SpatialEval",
    "SpatialReport",
    "SpatialFinding",
    "knn_weights",
    "morans_i",
    "local_morans_i",
]

EARTH_RADIUS_KM = 6371.0088
_SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}
_METRICS = ("euclidean", "haversine")


# --------------------------------------------------------------------------- #
# Spatial primitives
# --------------------------------------------------------------------------- #


def _validate_coords(coords: Any, metric: str) -> np.ndarray:
    if metric not in _METRICS:
        raise ValueError(f"metric must be one of {_METRICS}, got {metric!r}")
    c = np.asarray(coords, dtype=float)
    if c.ndim != 2 or c.shape[1] != 2:
        raise ValueError("coords must have shape (n, 2)")
    if not np.all(np.isfinite(c)):
        raise ValueError("coords must be finite")
    if metric == "haversine":
        if np.any(np.abs(c[:, 0]) > 90) or np.any(np.abs(c[:, 1]) > 180):
            raise ValueError("haversine coords must be (lat, lon) in degrees")
    return c


def _knn(coords: np.ndarray, k: int, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Indices and distances of the ``k`` nearest *other* rows."""
    if metric == "haversine":
        nn = NearestNeighbors(n_neighbors=k + 1, metric="haversine", algorithm="ball_tree")
        nn.fit(np.radians(coords))
        dist, idx = nn.kneighbors(np.radians(coords))
        dist = dist * EARTH_RADIUS_KM
    else:
        nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
        dist, idx = nn.kneighbors(coords)
    n = coords.shape[0]
    # Drop self (it is normally column 0, but duplicates can reorder ties).
    keep = idx != np.arange(n)[:, None]
    rows_ok = keep.sum(axis=1) >= k
    out_i = np.empty((n, k), dtype=int)
    out_d = np.empty((n, k), dtype=float)
    for r in range(n):
        sel = np.flatnonzero(keep[r])[:k] if rows_ok[r] else np.arange(1, k + 1)
        out_i[r], out_d[r] = idx[r, sel], dist[r, sel]
    return out_i, out_d


def knn_weights(coords: Any, k: int = 8, metric: str = "euclidean") -> sparse.csr_matrix:
    """Row-standardised k-nearest-neighbour spatial weights (``w_ij = 1/k``)."""
    c = _validate_coords(coords, metric)
    if not 1 <= k < c.shape[0]:
        raise ValueError("k must be between 1 and n - 1")
    idx, _ = _knn(c, k, metric)
    n = c.shape[0]
    rows = np.repeat(np.arange(n), k)
    return sparse.csr_matrix((np.full(n * k, 1.0 / k), (rows, idx.ravel())), shape=(n, n))


def morans_i(x: Any, w: Any) -> float:
    """Global Moran's I, ``(n / S0) * z'Wz / z'z`` for centred ``z``."""
    z = np.asarray(x, dtype=float)
    z = z - z.mean()
    w = sparse.csr_matrix(w)
    s0 = w.sum()
    denom = float(z @ z)
    if denom == 0 or s0 == 0:
        return float("nan")
    return float(z.size / s0 * (z @ (w @ z)) / denom)


def _moran_normal_moments(w: sparse.csr_matrix) -> tuple[float, float]:
    """Mean and variance of Moran's I under the normality assumption."""
    n = w.shape[0]
    s0 = w.sum()
    ws = w + w.T
    s1 = 0.5 * ws.multiply(ws).sum()
    s2 = float(np.sum((np.asarray(w.sum(axis=1)).ravel() + np.asarray(w.sum(axis=0)).ravel()) ** 2))
    e = -1.0 / (n - 1)
    var = (n * n * s1 - n * s2 + 3 * s0 * s0) / ((n * n - 1) * s0 * s0) - e * e
    return e, float(var)


def local_morans_i(x: Any, w: Any) -> np.ndarray:
    """Local Moran's I_i = (z_i / m2) * sum_j w_ij z_j with ``m2 = z'z / n``."""
    z = np.asarray(x, dtype=float)
    z = z - z.mean()
    m2 = float(z @ z) / z.size
    w = sparse.csr_matrix(w)
    if m2 == 0:
        return np.full(z.size, np.nan)
    return z / m2 * (w @ z)


def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    q = p[ok]
    order = np.argsort(q)
    m = q.size
    ranked = q[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(m)
    res[order] = np.minimum(ranked, 1.0)
    out[ok] = res
    return out


def _md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional ``tabulate`` dependency."""

    def cell(v: Any) -> str:
        if isinstance(v, (float, np.floating)):
            return f"{v:.4g}"
        return str(v)

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, pd.DataFrame):
        return [_jsonable(r) for r in x.to_dict(orient="records")]
    if isinstance(x, np.ndarray):
        return [_jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    return x


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


@dataclass
class SpatialFinding:
    code: str
    severity: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "details": _jsonable(self.details),
        }


@dataclass
class SpatialReport:
    """Result of :meth:`SpatialEval.fit`.

    Attributes
    ----------
    n, k, metric:
        Rows, neighbours per row and the distance metric.
    moran:
        Global Moran's I on the k-NN graph: ``I``, ``expected``, ``z``,
        ``p_normal`` and permutation ``p_perm`` (two-sided).
    correlogram:
        One row per distance band: ``d_lo``, ``d_hi``, ``pairs``, ``I``,
        ``p_perm``, ``significant``.
    range:
        Upper edge of the last band before Moran's I stops being significantly
        positive (``nan`` if the first band is not; ``inf``-like last edge if it
        never stops).
    local:
        Per-row residual, spatial lag, local I, permutation p, BH q and
        ``cluster`` (``high-high``, ``low-low``, ``high-low``, ``low-high`` or
        ``""``).
    hotspots:
        ``local`` rows in significant clusters.
    blocks:
        Mean residual per spatial block with Welch t vs the rest, BH q and flag.
    uncertainty:
        RMSE with row- and block-bootstrap CIs, their width ratio and the
        Moran effective sample size.
    comparison:
        Candidate vs baseline squared-error difference (``None`` without one).
    findings:
        Sorted :class:`SpatialFinding` list.
    """

    n: int
    k: int
    metric: str
    moran: dict[str, float]
    correlogram: pd.DataFrame
    range: float
    local: pd.DataFrame
    blocks: pd.DataFrame
    block_size: float
    uncertainty: dict[str, float]
    comparison: dict[str, Any] | None
    findings: list[SpatialFinding]

    @property
    def hotspots(self) -> pd.DataFrame:
        return self.local[self.local["cluster"].isin(["high-high", "low-low"])]

    @property
    def ok(self) -> bool:
        return not any(f.severity == "error" for f in self.findings)

    def __bool__(self) -> bool:
        return self.ok

    def codes(self) -> list[str]:
        return [f.code for f in self.findings]

    def summary(self) -> str:
        m = self.moran
        u = self.uncertainty
        lines = [
            f"SpatialEval: n={self.n}, k={self.k}, metric={self.metric}",
            f"  Moran's I = {m['I']:.3f} (E = {m['expected']:.4f}, z = {m['z']:.2f}, "
            f"p_perm = {m['p_perm']:.4f})",
            f"  autocorrelation range ~ {self.range:.4g}; block size {self.block_size:.4g}",
            f"  hotspot rows: {len(self.hotspots)} "
            f"({len(self.hotspots) / max(self.n, 1):.1%}); biased blocks: "
            f"{int(self.blocks['flag'].sum()) if len(self.blocks) else 0}/{len(self.blocks)}",
            f"  RMSE {u['rmse']:.4g}: row CI [{u['row_lo']:.4g}, {u['row_hi']:.4g}], "
            f"block CI [{u['block_lo']:.4g}, {u['block_hi']:.4g}] "
            f"(width x{u['width_ratio']:.2f}); n_eff ~ {u['n_eff']:.0f}",
        ]
        if self.comparison is not None:
            c = self.comparison
            lines.append(
                f"  candidate - baseline MSE = {c['diff']:.4g} "
                f"[{c['lo']:.4g}, {c['hi']:.4g}], block sign-flip p = {c['p']:.4f}"
            )
        for f in self.findings:
            lines.append(f"  [{f.severity}] {f.code}: {f.message}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            {
                "n": self.n,
                "k": self.k,
                "metric": self.metric,
                "moran": self.moran,
                "correlogram": self.correlogram,
                "range": self.range,
                "block_size": self.block_size,
                "blocks": self.blocks,
                "n_hotspots": len(self.hotspots),
                "uncertainty": self.uncertainty,
                "comparison": self.comparison,
                "findings": [f.to_dict() for f in self.findings],
            }
        )

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def to_markdown(self) -> str:
        out = ["## Spatial residual diagnostics", "", "```", self.summary(), "```", ""]
        if len(self.correlogram):
            out += ["### Correlogram", "", _md_table(self.correlogram), ""]
        flagged = self.blocks[self.blocks["flag"]] if len(self.blocks) else self.blocks
        if len(flagged):
            out += ["### Biased blocks", "", _md_table(flagged), ""]
        return "\n".join(out)

    def plot(self, kind: str = "map", ax: Any = None) -> Any:
        """``map`` (residual scatter with hotspots ringed) or ``correlogram``."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(6, 5))
        if kind == "map":
            loc = self.local
            lim = float(np.nanmax(np.abs(loc["residual"]))) or 1.0
            sc = ax.scatter(
                loc["x"], loc["y"], c=loc["residual"], cmap="RdBu_r", vmin=-lim, vmax=lim, s=8
            )
            hs = self.hotspots
            ax.scatter(hs["x"], hs["y"], facecolors="none", edgecolors="k", s=30, lw=0.6)
            ax.figure.colorbar(sc, ax=ax, label="residual (y - pred)")
            ax.set_title("Residuals (ringed: LISA clusters)")
        elif kind == "correlogram":
            cg = self.correlogram
            mid = (cg["d_lo"] + cg["d_hi"]) / 2
            ax.plot(mid, cg["I"], marker="o")
            ax.scatter(mid[cg["significant"]], cg["I"][cg["significant"]], color="C3", zorder=3)
            ax.axhline(self.moran["expected"], color="grey", ls="--", lw=0.8)
            ax.set_xlabel("distance")
            ax.set_ylabel("Moran's I")
            ax.set_title("Residual correlogram (red: p < alpha)")
        else:
            raise ValueError("kind must be 'map' or 'correlogram'")
        return ax


# --------------------------------------------------------------------------- #
# Evaluator
# --------------------------------------------------------------------------- #


class SpatialEval:
    """Spatial diagnostics for model residuals.

    Parameters
    ----------
    k:
        Neighbours per row for the global and local Moran's I.
    n_permutations:
        Permutations for the global, correlogram and candidate p-values.
    n_local_permutations:
        Conditional permutations per row for local Moran's I. BH over ``n``
        rows needs fine p-values, so this defaults higher.
    n_bootstrap:
        Bootstrap resamples for RMSE and candidate CIs.
    n_bands:
        Distance bands in the correlogram (equal-count bands of pairwise
        distances up to half the maximum distance).
    max_correlogram_rows:
        The correlogram uses a random subsample of at most this many rows.
    alpha:
        Significance level (also the BH FDR level).
    min_block_rows:
        Blocks with fewer rows are not tested for bias.
    seed:
        Random seed.
    """

    def __init__(
        self,
        k: int = 8,
        n_permutations: int = 499,
        n_local_permutations: int = 999,
        n_bootstrap: int = 500,
        n_bands: int = 8,
        max_correlogram_rows: int = 1500,
        alpha: float = 0.05,
        min_block_rows: int = 10,
        seed: int = 0,
    ) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.k = k
        self.n_permutations = n_permutations
        self.n_local_permutations = n_local_permutations
        self.n_bootstrap = n_bootstrap
        self.n_bands = n_bands
        self.max_correlogram_rows = max_correlogram_rows
        self.alpha = alpha
        self.min_block_rows = min_block_rows
        self.seed = seed

    # ------------------------------------------------------------------ #
    def fit(
        self,
        coords: Any,
        y: Any = None,
        pred: Any = None,
        *,
        residuals: Any = None,
        candidate: Any = None,
        metric: str = "euclidean",
        block_size: float | None = None,
    ) -> SpatialReport:
        """Run all diagnostics.

        Pass either ``y`` and ``pred`` or ``residuals`` (``y - pred``; for a
        classifier, ``label - probability`` works). ``candidate`` needs ``y``.
        """
        c = _validate_coords(coords, metric)
        n = c.shape[0]
        if residuals is not None:
            if y is not None or pred is not None:
                raise ValueError("pass either residuals or y and pred, not both")
            r = np.asarray(residuals, dtype=float).ravel()
            yy = None
        else:
            if y is None or pred is None:
                raise ValueError("pass y and pred, or residuals")
            yy = np.asarray(y, dtype=float).ravel()
            pp = np.asarray(pred, dtype=float).ravel()
            if yy.size != pp.size:
                raise ValueError("y and pred must have the same length")
            r = yy - pp
        if r.size != n:
            raise ValueError("coords and residuals must have the same number of rows")
        if not np.all(np.isfinite(r)):
            raise ValueError("residuals must be finite")
        if n < max(self.k + 2, 10):
            raise ValueError(f"need at least {max(self.k + 2, 10)} rows")
        if candidate is not None and yy is None:
            raise ValueError("candidate= needs y and pred")

        rng = np.random.default_rng(self.seed)
        planar = self._planar(c, metric)
        idx, _ = _knn(c, self.k, metric)

        moran = self._global(r, idx, rng)
        corr, rng_dist = self._correlogram(c, r, metric, rng)
        local = self._local(r, idx, planar, rng)
        auto_block = block_size is None
        if auto_block:
            block_size = self._default_block(planar, rng_dist)
        if not block_size > 0:
            raise ValueError("block_size must be > 0")
        block_id = self._block_ids(planar, block_size)
        blocks = self._blocks(r, block_id, planar, block_size)
        unc = self._uncertainty(r, block_id, moran["I"], rng)
        comp = None
        if candidate is not None:
            cand = np.asarray(candidate, dtype=float).ravel()
            if cand.size != n or not np.all(np.isfinite(cand)):
                raise ValueError("candidate must be finite with one value per row")
            r_cand = yy - cand
            cmp_size = float(block_size)
            if auto_block:
                # Blocks must outlast the autocorrelation of the loss difference,
                # which can reach further than the baseline residuals'.
                _, d_range = self._correlogram(c, r_cand**2 - r**2, metric, rng)
                cmp_size = max(cmp_size, self._default_block(planar, d_range))
            cmp_ids = block_id if cmp_size == block_size else self._block_ids(planar, cmp_size)
            comp = self._compare(r, r_cand, cmp_ids, rng)
            comp["block_size"] = cmp_size

        rep = SpatialReport(
            n=n,
            k=self.k,
            metric=metric,
            moran=moran,
            correlogram=corr,
            range=rng_dist,
            local=local,
            blocks=blocks,
            block_size=float(block_size),
            uncertainty=unc,
            comparison=comp,
            findings=[],
        )
        rep.findings = self._findings(rep)
        return rep

    # ------------------------------------------------------------------ #
    @staticmethod
    def _planar(c: np.ndarray, metric: str) -> np.ndarray:
        """Coordinates in a planar frame (km, equirectangular for lat/lon)."""
        if metric == "euclidean":
            return c
        lat0 = np.radians(np.mean(c[:, 0]))
        return np.column_stack(
            [
                np.radians(c[:, 1]) * EARTH_RADIUS_KM * np.cos(lat0),
                np.radians(c[:, 0]) * EARTH_RADIUS_KM,
            ]
        )

    def _perm_p(self, obs: float, sims: np.ndarray, expected: float) -> float:
        dev = np.abs(sims - expected)
        return float((1 + np.sum(dev >= abs(obs - expected) - 1e-12)) / (sims.size + 1))

    def _global(self, r: np.ndarray, idx: np.ndarray, rng) -> dict[str, float]:
        n, k = idx.shape
        z = r - r.mean()
        zz = float(z @ z)
        rows = np.repeat(np.arange(n), k)
        w = sparse.csr_matrix((np.full(n * k, 1.0 / k), (rows, idx.ravel())), shape=(n, n))
        if zz == 0:
            nan = float("nan")
            return {"I": nan, "expected": -1 / (n - 1), "z": nan, "p_normal": nan, "p_perm": nan}
        stat = float(z @ z[idx].mean(axis=1)) / zz
        sims = np.empty(self.n_permutations)
        for b in range(self.n_permutations):
            zp = z[rng.permutation(n)]
            sims[b] = float(zp @ zp[idx].mean(axis=1)) / zz
        e, var = _moran_normal_moments(w)
        zstat = (stat - e) / math.sqrt(var) if var > 0 else float("nan")
        return {
            "I": stat,
            "expected": e,
            "z": zstat,
            "p_normal": float(2 * norm.sf(abs(zstat))),
            "p_perm": self._perm_p(stat, sims, e),
        }

    def _correlogram(self, c, r, metric, rng) -> tuple[pd.DataFrame, float]:
        n = r.size
        m = min(n, self.max_correlogram_rows)
        sub = rng.choice(n, size=m, replace=False) if m < n else np.arange(n)
        cs, z = c[sub], r[sub] - r[sub].mean()
        if metric == "haversine":
            d = haversine_distances(np.radians(cs)) * EARTH_RADIUS_KM
        else:
            d = euclidean_distances(cs)
        iu = np.triu_indices(m, 1)
        dv = d[iu]
        dmax = dv.max() / 2.0
        dv = dv[dv <= dmax]
        empty = pd.DataFrame(columns=["d_lo", "d_hi", "pairs", "I", "p_perm", "significant"])
        zz = float(z @ z)
        if dv.size == 0 or zz == 0 or self.n_bands < 1:
            return empty, float("nan")
        edges = np.unique(np.quantile(dv, np.linspace(0, 1, self.n_bands + 1)))
        edges[0] = 0.0
        nperm = max(99, self.n_permutations // 5)
        perms = np.stack([z[rng.permutation(m)] for _ in range(nperm)], axis=1)
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            band = ((d > lo) & (d <= hi)).astype(float)
            np.fill_diagonal(band, 0.0)
            s0 = band.sum()
            if s0 == 0:
                continue
            stat = m / s0 * float(z @ band @ z) / zz
            sims = m / s0 * (perms * (band @ perms)).sum(axis=0) / zz
            e = -1.0 / (m - 1)
            p = float((1 + np.sum(sims >= stat - 1e-12)) / (nperm + 1))  # one-sided: positive
            rows.append(
                {
                    "d_lo": float(lo),
                    "d_hi": float(hi),
                    "pairs": int(s0 // 2),
                    "I": stat,
                    "expected": e,
                    "p_perm": p,
                    "significant": bool(p < self.alpha and stat > e),
                }
            )
        cg = pd.DataFrame(rows) if rows else empty
        if not len(cg) or not cg["significant"].iloc[0]:
            return cg, float("nan")
        not_sig = np.flatnonzero(~cg["significant"].to_numpy())
        last = (not_sig[0] - 1) if not_sig.size else len(cg) - 1
        return cg, float(cg["d_hi"].iloc[last])

    def _local(self, r, idx, planar, rng) -> pd.DataFrame:
        n, k = idx.shape
        z = r - r.mean()
        m2 = float(z @ z) / n
        lag = z[idx].mean(axis=1)
        li = z / m2 * lag if m2 > 0 else np.full(n, np.nan)
        reps = self.n_local_permutations
        count = np.zeros(n)
        # Conditional permutation: neighbours of i drawn from the other n-1 rows.
        chunk = max(1, int(2_000_000 // max(n * k, 1)))
        done = 0
        while done < reps:
            b = min(chunk, reps - done)
            draw = rng.integers(0, n - 1, size=(b, n, k))
            draw = draw + (draw >= np.arange(n)[None, :, None])
            sim_lag = z[draw].mean(axis=2)
            count += np.sum(np.abs(sim_lag) >= np.abs(lag)[None, :] - 1e-12, axis=0)
            done += b
        p = (1 + count) / (reps + 1)
        q = _bh(p)
        sig = q < self.alpha
        cluster = np.where(
            ~sig,
            "",
            np.where(
                z > 0,
                np.where(lag > 0, "high-high", "high-low"),
                np.where(lag > 0, "low-high", "low-low"),
            ),
        )
        return pd.DataFrame(
            {
                "row": np.arange(n),
                "x": planar[:, 0],
                "y": planar[:, 1],
                "residual": r,
                "lag": lag + r.mean(),
                "local_I": li,
                "p_perm": p,
                "q": q,
                "cluster": cluster,
            }
        )

    @staticmethod
    def _default_block(planar: np.ndarray, rng_dist: float) -> float:
        extent = float(np.max(np.ptp(planar, axis=0)))
        if extent == 0:
            return 1.0
        if math.isfinite(rng_dist) and rng_dist > 0:
            return float(min(max(rng_dist, extent / 20), extent / 2))
        return extent / 8

    @staticmethod
    def _block_ids(planar: np.ndarray, size: float) -> np.ndarray:
        g = np.floor((planar - planar.min(axis=0)) / size).astype(np.int64)
        _, ids = np.unique(g, axis=0, return_inverse=True)
        return ids.ravel()

    def _blocks(self, r, block_id, planar, size) -> pd.DataFrame:
        rows = []
        for b in np.unique(block_id):
            mask = block_id == b
            nb = int(mask.sum())
            rest = r[~mask]
            mean = float(r[mask].mean())
            t_stat = p = float("nan")
            if nb >= self.min_block_rows and rest.size >= 2:
                va, vb = r[mask].var(ddof=1) / nb, rest.var(ddof=1) / rest.size
                se = math.sqrt(va + vb)
                if se > 0:
                    t_stat = (mean - rest.mean()) / se
                    dof = (va + vb) ** 2 / (va**2 / max(nb - 1, 1) + vb**2 / max(rest.size - 1, 1))
                    p = float(2 * student_t.sf(abs(t_stat), dof))
            rows.append(
                {
                    "block": int(b),
                    "x_center": float(planar[mask, 0].mean()),
                    "y_center": float(planar[mask, 1].mean()),
                    "n": nb,
                    "mean_residual": mean,
                    "rmse": float(np.sqrt(np.mean(r[mask] ** 2))),
                    "t": t_stat,
                    "p": p,
                }
            )
        df = pd.DataFrame(rows)
        df["q"] = _bh(df["p"].to_numpy())
        df["flag"] = df["q"] < self.alpha
        return df.sort_values("q", na_position="last").reset_index(drop=True)

    def _uncertainty(self, r, block_id, moran_i, rng) -> dict[str, float]:
        n = r.size
        sq = r**2
        rmse = float(np.sqrt(sq.mean()))
        a = self.alpha
        boot_row = np.sqrt(
            np.array([sq[rng.integers(0, n, n)].mean() for _ in range(self.n_bootstrap)])
        )
        nb = int(block_id.max()) + 1
        bsum = np.bincount(block_id, weights=sq, minlength=nb)
        bcnt = np.bincount(block_id, minlength=nb).astype(float)
        boot_blk = np.empty(self.n_bootstrap)
        for i in range(self.n_bootstrap):
            pick = rng.integers(0, nb, nb)
            boot_blk[i] = math.sqrt(bsum[pick].sum() / max(bcnt[pick].sum(), 1.0))
        rlo, rhi = np.quantile(boot_row, [a / 2, 1 - a / 2])
        blo, bhi = np.quantile(boot_blk, [a / 2, 1 - a / 2])
        rho = min(max(moran_i, 0.0), 0.99) if math.isfinite(moran_i) else 0.0
        return {
            "rmse": rmse,
            "row_lo": float(rlo),
            "row_hi": float(rhi),
            "block_lo": float(blo),
            "block_hi": float(bhi),
            "width_ratio": float((bhi - blo) / (rhi - rlo)) if rhi > rlo else float("nan"),
            "n_blocks": nb,
            "n_eff": float(n * (1 - rho) / (1 + rho)),
        }

    def _compare(self, r_base, r_cand, block_id, rng) -> dict[str, Any]:
        d = r_cand**2 - r_base**2
        nb = int(block_id.max()) + 1
        bsum = np.bincount(block_id, weights=d, minlength=nb)
        bcnt = np.bincount(block_id, minlength=nb).astype(float)
        diff = float(d.mean())
        boot = np.empty(self.n_bootstrap)
        for i in range(self.n_bootstrap):
            pick = rng.integers(0, nb, nb)
            boot[i] = bsum[pick].sum() / bcnt[pick].sum()
        # Block sign-flip test on block-centred sums under H0: E[d] = 0.
        flips = rng.choice([-1.0, 1.0], size=(self.n_permutations, nb))
        null = flips @ bsum / d.size
        p = float((1 + np.sum(np.abs(null) >= abs(diff) - 1e-15)) / (self.n_permutations + 1))
        lo, hi = np.quantile(boot, [self.alpha / 2, 1 - self.alpha / 2])
        return {
            "diff": diff,
            "lo": float(lo),
            "hi": float(hi),
            "p": p,
            "n_blocks": nb,
            "baseline_mse": float(np.mean(r_base**2)),
            "candidate_mse": float(np.mean(r_cand**2)),
        }

    # ------------------------------------------------------------------ #
    def _findings(self, rep: SpatialReport) -> list[SpatialFinding]:
        out: list[SpatialFinding] = []
        m = rep.moran
        if math.isfinite(m["p_perm"]) and m["p_perm"] < self.alpha and m["I"] > m["expected"]:
            out.append(
                SpatialFinding(
                    "spatial_autocorrelation",
                    "warning",
                    f"residuals are spatially autocorrelated (Moran's I {m['I']:.3f}, "
                    f"p {m['p_perm']:.4f}): the model misses a spatial signal and random "
                    "train/test splits overstate accuracy; use spatial-block CV",
                    {"I": m["I"], "p_perm": m["p_perm"], "range": rep.range},
                )
            )
        hs = rep.hotspots
        if len(hs):
            hh = int((hs["cluster"] == "high-high").sum())
            ll = int((hs["cluster"] == "low-low").sum())
            out.append(
                SpatialFinding(
                    "residual_hotspot",
                    "warning",
                    f"{len(hs)} rows in significant residual clusters (BH q < {self.alpha}): "
                    f"{hh} under-predicted (high-high), {ll} over-predicted (low-low)",
                    {"high_high": hh, "low_low": ll, "share": len(hs) / rep.n},
                )
            )
        if len(rep.blocks) and rep.blocks["flag"].any():
            fb = rep.blocks[rep.blocks["flag"]]
            worst = fb.iloc[np.argmax(np.abs(fb["mean_residual"].to_numpy()))]
            out.append(
                SpatialFinding(
                    "regional_bias",
                    "warning",
                    f"{len(fb)} of {len(rep.blocks)} spatial blocks have biased residuals; "
                    f"worst block mean residual {worst['mean_residual']:.4g} "
                    f"(n {int(worst['n'])})",
                    {"blocks": fb["block"].tolist(), "block_size": rep.block_size},
                )
            )
        u = rep.uncertainty
        if math.isfinite(u["width_ratio"]) and u["width_ratio"] > 1.5 and u["n_blocks"] >= 10:
            out.append(
                SpatialFinding(
                    "naive_ci_too_narrow",
                    "info",
                    f"block-bootstrap RMSE CI is {u['width_ratio']:.1f}x wider than the "
                    "row bootstrap; report the block CI",
                    {"width_ratio": u["width_ratio"], "n_eff": u["n_eff"]},
                )
            )
        c = rep.comparison
        if c is not None and c["p"] < self.alpha:
            worse = c["diff"] > 0
            out.append(
                SpatialFinding(
                    "candidate_worse" if worse else "candidate_better",
                    "error" if worse else "info",
                    f"candidate MSE {'higher' if worse else 'lower'} by {abs(c['diff']):.4g} "
                    f"(block sign-flip p {c['p']:.4f}, {c['n_blocks']} blocks)",
                    dict(c),
                )
            )
        out.sort(key=lambda f: _SEVERITY_ORDER[f.severity])
        return out
