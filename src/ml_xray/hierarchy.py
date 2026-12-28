"""``ml_xray.hierarchy`` -- error analysis for hierarchical (taxonomy) classifiers.

When the classes form a tree (product categories, ICD codes, species, a
support-ticket taxonomy), "wrong" is not one thing: calling a *tabby* a
*siamese* is a much smaller mistake than calling it a *truck*. Flat accuracy
and confusion matrices hide that. :class:`HierarchyEval` takes true and
predicted labels plus the parent map of the taxonomy (it never trains a model)
and answers:

* **How good is it, hierarchically?** -- Kiritchenko et al. (2005)
  hierarchical precision / recall / F1 over ancestor sets, exact-match
  accuracy and mean tree distance, all with row-bootstrap confidence
  intervals.
* **At which level does it go wrong?** -- accuracy after truncating both
  labels to each depth, with Wilson intervals, and the share of errors whose
  lowest common ancestor sits at each depth (``depth 0`` = the error crosses a
  top-level branch).
* **Are the errors hierarchy-aware?** -- the observed mean tree distance of the
  wrong predictions against an exact null in which each wrong prediction is
  redrawn from the model's own prediction mix (excluding the true class). The
  expected distance is computed exactly and the p-value comes from Monte
  Carlo multinomial draws, so a model whose mistakes are no closer than chance
  is flagged ``errors_not_hierarchy_aware``.
* **Which branches leak?** -- per internal node, recall (true rows under the
  node predicted under it) and precision (predicted rows under it that are
  truly under it) with Wilson intervals, tested against the pooled rate at
  the same depth with BH-corrected two-proportion tests (``weak_branch``).
* **Coarse predictions** -- a classifier may stop at an internal node
  ("abstain to a coarser level"). Those are scored as correct-but-coarse when
  the node is an ancestor of the truth and reported separately
  (``wrong_coarse`` otherwise).

Example
-------
>>> from ml_xray.hierarchy import HierarchyEval
>>> parents = {"cat": "animal", "dog": "animal", "car": "vehicle", "bus": "vehicle"}
>>> report = HierarchyEval().fit(y_true, y_pred, parents)
>>> print(report.summary())
>>> report.levels           # accuracy per depth
>>> report.nodes.query("weak")
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

__all__ = [
    "Hierarchy",
    "HierarchyEval",
    "HierarchyReport",
    "HierarchyFinding",
    "hierarchical_prf",
    "tree_distance",
]

ROOT = "__root__"
_SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}


# --------------------------------------------------------------------------- #
# Tree
# --------------------------------------------------------------------------- #


class Hierarchy:
    """A rooted label tree built from a ``child -> parent`` mapping.

    Labels whose parent is ``None`` (or missing from the mapping as a child,
    i.e. top-level labels) hang off a virtual root ``"__root__"`` at depth 0;
    top-level labels have depth 1. Labels are compared as strings.
    """

    def __init__(self, parents: Mapping[Any, Any]):
        par: dict[str, str] = {}
        for c, p in parents.items():
            if c is None:
                raise ValueError("a child label cannot be None")
            cs = str(c)
            ps = ROOT if p is None or (isinstance(p, float) and math.isnan(p)) else str(p)
            if cs == ps:
                raise ValueError(f"label {cs!r} is its own parent")
            if cs == ROOT:
                raise ValueError(f"{ROOT!r} is reserved")
            par[cs] = ps
        for p in list(par.values()):
            if p != ROOT and p not in par:
                par[p] = ROOT
        # cycle check + ancestor paths
        self._path: dict[str, tuple[str, ...]] = {ROOT: (ROOT,)}

        def path(node: str) -> tuple[str, ...]:
            seen: list[str] = []
            cur = node
            while cur not in self._path:
                if cur in seen:
                    raise ValueError(f"cycle in hierarchy through {cur!r}")
                seen.append(cur)
                cur = par[cur]
            base = self._path[cur]
            for n in reversed(seen):
                base = base + (n,)
                self._path[n] = base
            return self._path[node]

        for n in par:
            path(n)
        self.parent = par
        self.labels = [ROOT] + sorted(par)
        self.index = {lab: i for i, lab in enumerate(self.labels)}
        children: dict[str, list[str]] = {lab: [] for lab in self.labels}
        for c, p in par.items():
            children[p].append(c)
        self.children = children
        self.leaves = [lab for lab in self.labels[1:] if not children[lab]]
        self.depth = np.array([len(self._path[lab]) - 1 for lab in self.labels])
        self.max_depth = int(self.depth.max()) if len(self.labels) > 1 else 0
        self._dist: np.ndarray | None = None
        self._lca_depth: np.ndarray | None = None

    def __contains__(self, label: Any) -> bool:
        return str(label) in self.index

    def ancestors(self, label: Any, include_self: bool = True) -> tuple[str, ...]:
        """Path from the top-level ancestor down to ``label`` (root excluded)."""
        p = self._path[str(label)][1:]
        return p if include_self else p[:-1]

    def at_depth(self, label: Any, d: int) -> str:
        """Ancestor of ``label`` at depth ``d`` (the label itself if shallower)."""
        p = self._path[str(label)]
        return p[min(d, len(p) - 1)]

    def is_leaf(self, label: Any) -> bool:
        return not self.children[str(label)]

    def _matrices(self) -> tuple[np.ndarray, np.ndarray]:
        if self._dist is None:
            n = len(self.labels)
            lca = np.zeros((n, n), dtype=int)
            paths = [self._path[lab] for lab in self.labels]
            for i in range(n):
                pi = paths[i]
                for j in range(i, n):
                    pj = paths[j]
                    k = 0
                    m = min(len(pi), len(pj))
                    while k < m and pi[k] == pj[k]:
                        k += 1
                    lca[i, j] = lca[j, i] = k - 1
            d = self.depth
            self._lca_depth = lca
            self._dist = d[:, None] + d[None, :] - 2 * lca
        assert self._lca_depth is not None
        return self._dist, self._lca_depth

    @property
    def distance_matrix(self) -> np.ndarray:
        """Tree (edge-count) distance between every pair of labels."""
        return self._matrices()[0]

    @property
    def lca_depth_matrix(self) -> np.ndarray:
        """Depth of the lowest common ancestor of every pair (0 = root)."""
        return self._matrices()[1]


def tree_distance(hierarchy: Hierarchy, a: Any, b: Any) -> int:
    """Number of edges between ``a`` and ``b`` in ``hierarchy``."""
    i, j = hierarchy.index[str(a)], hierarchy.index[str(b)]
    return int(hierarchy.distance_matrix[i, j])


def _set_counts(h: Hierarchy, ti: np.ndarray, pi: np.ndarray) -> tuple[np.ndarray, ...]:
    """Per-row |A(true) & A(pred)|, |A(pred)|, |A(true)| (root excluded)."""
    _, lca = h._matrices()
    inter = lca[ti, pi]
    return inter.astype(float), h.depth[pi].astype(float), h.depth[ti].astype(float)


def hierarchical_prf(
    y_true: Any, y_pred: Any, hierarchy: Hierarchy | Mapping[Any, Any]
) -> dict[str, float]:
    """Micro hierarchical precision, recall and F1 (Kiritchenko et al. 2005).

    Each label is replaced by its set of ancestors (itself included, the
    virtual root excluded); ``hP = sum |A_t & A_p| / sum |A_p|`` and
    ``hR = sum |A_t & A_p| / sum |A_t|``.
    """
    h = hierarchy if isinstance(hierarchy, Hierarchy) else Hierarchy(hierarchy)
    ti = np.array([h.index[str(v)] for v in y_true])
    pi = np.array([h.index[str(v)] for v in y_pred])
    inter, np_, nt = _set_counts(h, ti, pi)
    hp = inter.sum() / np_.sum() if np_.sum() else 0.0
    hr = inter.sum() / nt.sum() if nt.sum() else 0.0
    hf = 2 * hp * hr / (hp + hr) if hp + hr else 0.0
    return {"hP": float(hp), "hR": float(hr), "hF": float(hf)}


# --------------------------------------------------------------------------- #
# Stats helpers
# --------------------------------------------------------------------------- #


def _wilson(k: float, n: float, alpha: float) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - hw), min(1.0, c + hw))


def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def _two_prop_p(k1: float, n1: float, k2: float, n2: float) -> float:
    """One-sided p-value that rate 1 is below rate 2 (pooled z test)."""
    if n1 <= 0 or n2 <= 0:
        return float("nan")
    p = (k1 + k2) / (n1 + n2)
    if p <= 0 or p >= 1:
        return 1.0
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = (k1 / n1 - k2 / n2) / se
    return float(norm.cdf(z))


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


@dataclass
class HierarchyFinding:
    severity: str
    code: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "details": _jsonable(self.details),
        }


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        f = float(x)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(x, np.bool_):
        return bool(x)
    return x


@dataclass
class HierarchyReport:
    """Result of :meth:`HierarchyEval.fit`.

    Attributes
    ----------
    metrics : DataFrame
        One row per headline metric (accuracy, hP, hR, hF, mean distance, ...)
        with ``estimate``, ``ci_low``, ``ci_high``.
    levels : DataFrame
        Accuracy per depth after truncating both labels, with Wilson CIs, and
        the share of errors whose LCA sits at that depth.
    error_distance : dict
        Observed vs expected (chance) mean tree distance of wrong predictions,
        their ratio, sibling share and Monte Carlo p-value.
    nodes : DataFrame
        Per internal node: support, recall/precision with CIs, depth-pooled
        rates, BH q-values and a ``weak`` flag.
    pairs : DataFrame
        Most frequent (true, predicted) error pairs with their tree distance
        and LCA.
    findings : list of HierarchyFinding
    """

    n: int
    n_errors: int
    metrics: pd.DataFrame
    levels: pd.DataFrame
    error_distance: dict[str, Any]
    nodes: pd.DataFrame
    pairs: pd.DataFrame
    coarse: dict[str, Any]
    findings: list[HierarchyFinding]
    hierarchy: Hierarchy = field(repr=False)

    @property
    def ok(self) -> bool:
        return not any(f.severity == "error" for f in self.findings)

    def __bool__(self) -> bool:
        return self.ok

    def weak_branches(self) -> pd.DataFrame:
        return self.nodes[self.nodes["weak"]].reset_index(drop=True)

    def summary(self) -> str:
        m = self.metrics.set_index("metric")
        lines = [f"HierarchyEval: {self.n} rows, {self.n_errors} wrong at the leaf"]
        for name in ("accuracy", "hF", "hP", "hR", "mean_distance"):
            if name in m.index:
                r = m.loc[name]
                lines.append(
                    f"  {name:<14} {r['estimate']:.3f}  [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
                )
        ed = self.error_distance
        if ed.get("n_errors"):
            lines.append(
                f"  error distance {ed['observed']:.2f} vs chance {ed['expected']:.2f} "
                f"(ratio {ed['ratio']:.2f}, p={ed['p_value']:.3g}); "
                f"sibling errors {ed['sibling_share']:.0%} vs {ed['expected_sibling_share']:.0%}"
            )
        lines.append("  accuracy by depth:")
        for _, r in self.levels.iterrows():
            lines.append(
                f"    depth {int(r['depth'])}: {r['accuracy']:.3f} "
                f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]  "
                f"errors splitting here {r['error_share']:.0%}"
            )
        if self.findings:
            lines.append("Findings:")
            for f in sorted(self.findings, key=lambda f: _SEVERITY_ORDER[f.severity]):
                lines.append(f"  [{f.severity}] {f.code}: {f.message}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            {
                "n": self.n,
                "n_errors": self.n_errors,
                "metrics": self.metrics.to_dict(orient="records"),
                "levels": self.levels.to_dict(orient="records"),
                "error_distance": self.error_distance,
                "nodes": self.nodes.to_dict(orient="records"),
                "pairs": self.pairs.to_dict(orient="records"),
                "coarse": self.coarse,
                "findings": [f.to_dict() for f in self.findings],
                "ok": self.ok,
            }
        )

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def to_markdown(self) -> str:
        out = ["## Hierarchical classification", ""]
        out.append("| metric | estimate | CI |")
        out.append("| --- | --- | --- |")
        for _, r in self.metrics.iterrows():
            out.append(
                f"| {r['metric']} | {r['estimate']:.3f} | {r['ci_low']:.3f} – {r['ci_high']:.3f} |"
            )
        out += [
            "",
            "| depth | accuracy | CI | errors splitting here |",
            "| --- | --- | --- | --- |",
        ]
        for _, r in self.levels.iterrows():
            out.append(
                f"| {int(r['depth'])} | {r['accuracy']:.3f} | "
                f"{r['ci_low']:.3f} – {r['ci_high']:.3f} | {r['error_share']:.0%} |"
            )
        if self.findings:
            out += ["", "**Findings**", ""]
            for f in sorted(self.findings, key=lambda f: _SEVERITY_ORDER[f.severity]):
                out.append(f"- **{f.severity}** `{f.code}`: {f.message}")
        return "\n".join(out)

    def plot(self, kind: str = "levels", ax: Any = None) -> Any:
        """``kind="levels"``: accuracy by depth; ``"distance"``: error distance
        histogram vs the chance expectation."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4))
        if kind == "levels":
            lv = self.levels
            yerr = np.vstack([lv["accuracy"] - lv["ci_low"], lv["ci_high"] - lv["accuracy"]])
            ax.bar(lv["depth"].astype(str), lv["accuracy"], yerr=yerr, color="#4C72B0")
            ax.set_xlabel("depth")
            ax.set_ylabel("accuracy (labels truncated to depth)")
            ax.set_ylim(0, 1.05)
        elif kind == "distance":
            hist = self.error_distance.get("observed_hist", {})
            exp = self.error_distance.get("expected_hist", {})
            ks = sorted(set(hist) | set(exp), key=int)
            x = np.arange(len(ks))
            ax.bar(x - 0.2, [hist.get(k, 0) for k in ks], 0.4, label="observed")
            ax.bar(x + 0.2, [exp.get(k, 0) for k in ks], 0.4, label="chance")
            ax.set_xticks(x, [str(k) for k in ks])
            ax.set_xlabel("tree distance of wrong prediction")
            ax.set_ylabel("share of errors")
            ax.legend()
        else:
            raise ValueError("kind must be 'levels' or 'distance'")
        return ax


# --------------------------------------------------------------------------- #
# Evaluator
# --------------------------------------------------------------------------- #


class HierarchyEval:
    """Hierarchy-aware evaluation of a classifier's predictions.

    Parameters
    ----------
    n_bootstrap : int
        Row-bootstrap replicates for the metric CIs.
    n_null : int
        Monte Carlo draws for the error-distance null.
    alpha : float
        1 - confidence level; also the significance level for findings.
    min_node_support : int
        Internal nodes with fewer true rows are not tested.
    weak_gap : float
        Minimum shortfall in recall/precision vs the depth-pooled rate for a
        node to be flagged ``weak`` (besides the BH test).
    random_state : int or None
    """

    def __init__(
        self,
        n_bootstrap: int = 500,
        n_null: int = 2000,
        alpha: float = 0.05,
        min_node_support: int = 20,
        weak_gap: float = 0.05,
        random_state: int | None = 0,
    ):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if n_bootstrap < 0 or n_null < 1:
            raise ValueError("n_bootstrap must be >= 0 and n_null >= 1")
        self.n_bootstrap = n_bootstrap
        self.n_null = n_null
        self.alpha = alpha
        self.min_node_support = min_node_support
        self.weak_gap = weak_gap
        self.random_state = random_state

    def fit(
        self,
        y_true: Any,
        y_pred: Any,
        parents: Hierarchy | Mapping[Any, Any],
    ) -> HierarchyReport:
        h = parents if isinstance(parents, Hierarchy) else Hierarchy(parents)
        yt = [str(v) for v in np.asarray(y_true, dtype=object).ravel()]
        yp = [str(v) for v in np.asarray(y_pred, dtype=object).ravel()]
        if len(yt) != len(yp):
            raise ValueError(f"y_true has {len(yt)} rows but y_pred has {len(yp)}")
        if not yt:
            raise ValueError("no rows")
        unknown = sorted({v for v in yt + yp if v not in h.index or v == ROOT})
        if unknown:
            raise ValueError(f"labels not in hierarchy: {unknown[:10]}")
        rng = np.random.default_rng(self.random_state)
        findings: list[HierarchyFinding] = []
        ti = np.array([h.index[v] for v in yt])
        pi = np.array([h.index[v] for v in yp])
        n = len(ti)
        dist, lca = h._matrices()

        nonleaf_true = ~np.array([h.is_leaf(v) for v in yt])
        if nonleaf_true.any():
            findings.append(
                HierarchyFinding(
                    "info",
                    "nonleaf_truth",
                    f"{int(nonleaf_true.sum())} true labels are internal nodes; "
                    "a prediction below them counts as fully correct only at their depth",
                    {"n": int(nonleaf_true.sum())},
                )
            )

        # ------------- per-row quantities ------------------------------------
        inter, npred, ntrue = _set_counts(h, ti, pi)
        exact = ti == pi
        d_row = dist[ti, pi].astype(float)
        # coarse prediction: predicted an internal node that is a proper ancestor
        pred_internal = ~np.array([h.is_leaf(v) for v in yp])
        pred_is_anc = (lca[ti, pi] == h.depth[pi]) & ~exact
        coarse_ok = pred_internal & pred_is_anc
        coarse_bad = pred_internal & ~pred_is_anc & ~exact
        errors = ~exact & ~coarse_ok

        # ------------- metrics with bootstrap --------------------------------
        def stats(idx: np.ndarray | slice) -> np.ndarray:
            it, pp, nt = inter[idx], npred[idx], ntrue[idx]
            hp = it.sum() / pp.sum() if pp.sum() else 0.0
            hr = it.sum() / nt.sum() if nt.sum() else 0.0
            hf = 2 * hp * hr / (hp + hr) if hp + hr else 0.0
            return np.array([exact[idx].mean(), hp, hr, hf, d_row[idx].mean()])

        point = stats(slice(None))
        names = ["accuracy", "hP", "hR", "hF", "mean_distance"]
        if self.n_bootstrap > 0:
            boots = np.array([stats(rng.integers(0, n, n)) for _ in range(self.n_bootstrap)])
            lo = np.quantile(boots, self.alpha / 2, axis=0)
            hi = np.quantile(boots, 1 - self.alpha / 2, axis=0)
        else:
            lo = hi = np.full(len(names), np.nan)
        metrics = pd.DataFrame({"metric": names, "estimate": point, "ci_low": lo, "ci_high": hi})

        # ------------- per-level accuracy -----------------------------------
        err_lca = lca[ti[errors], pi[errors]]
        rows = []
        for d in range(1, h.max_depth + 1):
            eligible = (h.depth[ti] >= d) & (h.depth[pi] >= d)
            ne = int(eligible.sum())
            same = lca[ti[eligible], pi[eligible]] >= d
            k = int(same.sum())
            acc = k / ne if ne else float("nan")
            clo, chi = _wilson(k, ne, self.alpha)
            share = float((err_lca == d - 1).mean()) if len(err_lca) else 0.0
            rows.append(
                {
                    "depth": d,
                    "n": ne,
                    "correct": k,
                    "accuracy": acc,
                    "ci_low": clo,
                    "ci_high": chi,
                    "error_share": share,
                }
            )
        levels = pd.DataFrame(rows)
        if len(err_lca) and h.max_depth > 1:
            top = float((err_lca == 0).mean())
            if top >= 0.5:
                findings.append(
                    HierarchyFinding(
                        "warning",
                        "top_level_errors",
                        f"{top:.0%} of wrong predictions cross a top-level branch "
                        "(LCA is the root)",
                        {"share": top},
                    )
                )

        # ------------- error distance vs chance ------------------------------
        error_distance = self._error_distance(h, ti, pi, errors, dist, lca, rng, findings)

        # ------------- coarse predictions ------------------------------------
        coarse = {
            "n_coarse": int(pred_internal.sum()),
            "coarse_rate": float(pred_internal.mean()),
            "n_coarse_correct": int(coarse_ok.sum()),
            "n_coarse_wrong": int(coarse_bad.sum()),
            "mean_levels_short": (
                float((h.depth[ti[coarse_ok]] - h.depth[pi[coarse_ok]]).mean())
                if coarse_ok.any()
                else 0.0
            ),
        }
        if coarse_bad.any():
            share = coarse_bad.sum() / max(pred_internal.sum(), 1)
            findings.append(
                HierarchyFinding(
                    "warning" if share > 0.2 else "info",
                    "wrong_coarse",
                    f"{int(coarse_bad.sum())} of {int(pred_internal.sum())} coarse (internal-node) "
                    "predictions are not ancestors of the truth",
                    {"n": int(coarse_bad.sum()), "share": float(share)},
                )
            )

        # ------------- per-node recall/precision -----------------------------
        nodes = self._nodes(h, ti, pi, findings)

        # ------------- error pairs -------------------------------------------
        if errors.any():
            ep = pd.DataFrame({"y_true": np.array(yt)[errors], "y_pred": np.array(yp)[errors]})
            pairs = ep.value_counts().rename("count").reset_index().head(20)
            pairs["distance"] = [tree_distance(h, a, b) for a, b in zip(pairs.y_true, pairs.y_pred)]
            pairs["lca"] = [
                (
                    h.labels[0]
                    if lca[h.index[a], h.index[b]] == 0
                    else h.at_depth(a, int(lca[h.index[a], h.index[b]]))
                )
                for a, b in zip(pairs.y_true, pairs.y_pred)
            ]
            pairs["share_of_errors"] = pairs["count"] / int(errors.sum())
        else:
            pairs = pd.DataFrame(
                columns=["y_true", "y_pred", "count", "distance", "lca", "share_of_errors"]
            )

        return HierarchyReport(
            n=n,
            n_errors=int(errors.sum()),
            metrics=metrics,
            levels=levels,
            error_distance=error_distance,
            nodes=nodes,
            pairs=pairs,
            coarse=coarse,
            findings=findings,
            hierarchy=h,
        )

    # ------------------------------------------------------------------ #

    def _error_distance(
        self,
        h: Hierarchy,
        ti: np.ndarray,
        pi: np.ndarray,
        errors: np.ndarray,
        dist: np.ndarray,
        lca: np.ndarray,
        rng: np.random.Generator,
        findings: list[HierarchyFinding],
    ) -> dict[str, Any]:
        """Observed mean distance of wrong predictions vs a prediction-mix null.

        Null: each wrong row keeps its true label ``t`` and redraws its
        prediction from the overall prediction mix ``q`` restricted to labels
        other than ``t`` (and other than ``t``'s ancestors, which would be
        coarse-correct, not errors). Counts per true label are multinomial,
        so the null mean is exact and its distribution is sampled cheaply.
        """
        ne = int(errors.sum())
        out: dict[str, Any] = {"n_errors": ne}
        if ne == 0:
            return out
        L = len(h.labels)
        q = np.bincount(pi, minlength=L).astype(float)
        q[0] = 0.0
        obs_d = dist[ti[errors], pi[errors]]
        observed = float(obs_d.mean())
        sib_obs = float((obs_d == 2).mean())
        exp_sum = 0.0
        exp_sib = 0.0
        exp_hist = np.zeros(int(dist.max()) + 1)
        sims = np.zeros(self.n_null)
        tvals, tcounts = np.unique(ti[errors], return_counts=True)
        for t, c in zip(tvals, tcounts):
            qt = q.copy()
            # exclude t itself and its ancestors (those are not errors)
            qt[lca[t] == h.depth] = 0.0
            if qt.sum() <= 0:
                qt = np.ones(L)
                qt[0] = 0.0
                qt[lca[t] == h.depth] = 0.0
            pt = qt / qt.sum()
            dt = dist[t].astype(float)
            exp_sum += c * float(pt @ dt)
            exp_sib += c * float(pt[dt == 2].sum())
            np.add.at(exp_hist, dist[t].astype(int), c * pt)
            draws = rng.multinomial(int(c), pt, size=self.n_null)
            sims += draws @ dt
        expected = exp_sum / ne
        sims /= ne
        # one-sided: errors are NOT closer than chance -> large p
        p_closer = float((1 + np.sum(sims <= observed)) / (1 + self.n_null))
        hist_obs = np.bincount(obs_d.astype(int), minlength=len(exp_hist)) / ne
        out.update(
            {
                "observed": observed,
                "expected": float(expected),
                "ratio": float(observed / expected) if expected > 0 else float("nan"),
                "null_sd": float(sims.std(ddof=1)) if self.n_null > 1 else float("nan"),
                "p_value": p_closer,
                "sibling_share": sib_obs,
                "expected_sibling_share": float(exp_sib / ne),
                "observed_hist": {
                    int(k): float(v) for k, v in enumerate(hist_obs) if v > 0 and k > 0
                },
                "expected_hist": {
                    int(k): float(v / ne) for k, v in enumerate(exp_hist) if v > 0 and k > 0
                },
            }
        )
        if ne >= 10 and h.max_depth > 1 and p_closer > self.alpha:
            findings.append(
                HierarchyFinding(
                    "warning",
                    "errors_not_hierarchy_aware",
                    f"wrong predictions are no closer in the tree than chance "
                    f"(mean distance {observed:.2f} vs {expected:.2f}, p={p_closer:.3g})",
                    {"observed": observed, "expected": expected, "p_value": p_closer},
                )
            )
        return out

    def _nodes(
        self,
        h: Hierarchy,
        ti: np.ndarray,
        pi: np.ndarray,
        findings: list[HierarchyFinding],
    ) -> pd.DataFrame:
        _, lca = h._matrices()
        internal = [lab for lab in h.labels[1:] if h.children[lab]]
        rows = []
        for lab in internal:
            j = h.index[lab]
            dj = int(h.depth[j])
            true_in = lca[ti, j] == dj
            pred_in = lca[pi, j] == dj
            nt, npd = int(true_in.sum()), int(pred_in.sum())
            tp = int((true_in & pred_in).sum())
            rlo, rhi = _wilson(tp, nt, self.alpha)
            plo, phi = _wilson(tp, npd, self.alpha)
            rows.append(
                {
                    "node": lab,
                    "depth": dj,
                    "n_true": nt,
                    "n_pred": npd,
                    "tp": tp,
                    "recall": tp / nt if nt else float("nan"),
                    "recall_low": rlo,
                    "recall_high": rhi,
                    "precision": tp / npd if npd else float("nan"),
                    "precision_low": plo,
                    "precision_high": phi,
                }
            )
        cols = [
            "node",
            "depth",
            "n_true",
            "n_pred",
            "tp",
            "recall",
            "recall_low",
            "recall_high",
            "precision",
            "precision_low",
            "precision_high",
            "pooled_recall",
            "pooled_precision",
            "recall_q",
            "precision_q",
            "weak",
        ]
        if not rows:
            return pd.DataFrame(columns=cols)
        nd = pd.DataFrame(rows)
        # depth-pooled rates excluding the node itself
        g = nd.groupby("depth")[["tp", "n_true", "n_pred"]].transform("sum")
        rest_tp = g["tp"] - nd["tp"]
        rest_nt = g["n_true"] - nd["n_true"]
        rest_np = g["n_pred"] - nd["n_pred"]
        nd["pooled_recall"] = np.where(rest_nt > 0, rest_tp / rest_nt.where(rest_nt > 0), np.nan)
        nd["pooled_precision"] = np.where(rest_np > 0, rest_tp / rest_np.where(rest_np > 0), np.nan)
        tested = nd["n_true"] >= self.min_node_support
        pr = np.array(
            [
                _two_prop_p(a, b, c, d) if ok else np.nan
                for a, b, c, d, ok in zip(nd.tp, nd.n_true, rest_tp, rest_nt, tested)
            ]
        )
        pp = np.array(
            [
                _two_prop_p(a, b, c, d) if ok and b > 0 else np.nan
                for a, b, c, d, ok in zip(nd.tp, nd.n_pred, rest_tp, rest_np, tested)
            ]
        )
        q = _bh(np.concatenate([pr, pp]))
        nd["recall_q"] = q[: len(nd)]
        nd["precision_q"] = q[len(nd) :]
        weak_r = (nd["recall_q"] < self.alpha) & (
            nd["pooled_recall"] - nd["recall"] >= self.weak_gap
        )
        weak_p = (nd["precision_q"] < self.alpha) & (
            nd["pooled_precision"] - nd["precision"] >= self.weak_gap
        )
        nd["weak"] = (weak_r | weak_p).astype(bool)
        for _, r in nd[nd["weak"]].iterrows():
            what = []
            if r["recall_q"] < self.alpha and r["pooled_recall"] - r["recall"] >= self.weak_gap:
                what.append(f"recall {r['recall']:.2f} vs {r['pooled_recall']:.2f}")
            if (
                r["precision_q"] < self.alpha
                and r["pooled_precision"] - r["precision"] >= self.weak_gap
            ):
                what.append(f"precision {r['precision']:.2f} vs {r['pooled_precision']:.2f}")
            findings.append(
                HierarchyFinding(
                    "warning",
                    "weak_branch",
                    f"branch {r['node']!r} (depth {int(r['depth'])}) leaks: "
                    + ", ".join(what)
                    + " at the same depth",
                    {"node": r["node"], "recall": r["recall"], "precision": r["precision"]},
                )
            )
        return nd[cols].sort_values(["depth", "node"]).reset_index(drop=True)
