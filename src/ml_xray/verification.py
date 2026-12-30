"""``ml_xray.verification`` -- evaluation of 1:1 verification / matching scores.

Face, speaker, fingerprint and signature verification, entity resolution,
duplicate-image and near-duplicate-text matchers all output a *similarity score
for a pair* and are judged at a threshold: how many impostor pairs are accepted
(false match rate, FMR) and how many genuine pairs are rejected (false non-match
rate, FNMR). :class:`VerificationEval` takes pair scores and mated / non-mated
labels (it never trains or fits a model) and answers:

* **How good is it, honestly?** -- EER, AUC, FNMR at fixed FMRs
  (``1e-2, 1e-3, 1e-4`` by default), the NIST-SRE style normalised minimum
  detection cost and the PAV-based ``min_cllr``, all with *subject-cluster*
  bootstrap CIs. Pairs that share a subject are not independent; with
  ``clusters=`` the CIs resample subjects and the report says how much too
  narrow pair-level CIs would have been.
* **Can that operating point even be measured?** -- an FMR of ``1e-4`` needs
  tens of thousands of impostor pairs. Doddington's *rule of 30* (at least 30
  expected errors) flags operating points the data cannot support.
* **Where is the threshold, and how stable is it?** -- the threshold that gives
  the operating FMR, with a bootstrap CI.
* **Does one group pay for the shared threshold?** -- at the global threshold,
  FMR and FNMR per declared group (ISO/IEC 19795-10 style demographic
  differentials) with rate ratios, tests against the rest (Fisher exact, or a
  cluster-robust z test when ``clusters=`` is given), BH correction, the
  per-group EER and the threshold each group would need for itself.
* **Which subjects cause the errors?** -- Doddington's zoo: subjects whose
  genuine pairs fail far more than average (*goats*) and subjects that are
  matched by impostors far more than average (*lambs*), binomial tests + BH.
* **Are the scores calibrated log-likelihood ratios?** -- with ``llr=True``,
  ``cllr`` against ``min_cllr`` (the calibration loss) and actual vs minimum DCF
  at the Bayes threshold.
* **Is the candidate matcher better?** -- paired cluster-bootstrap CIs on the
  EER, FNMR at the operating FMR, min DCF and AUC differences.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binom, fisher_exact, norm, rankdata

__all__ = [
    "VerificationEval",
    "VerificationFinding",
    "VerificationReport",
    "det_curve",
    "equal_error_rate",
    "fnmr_at_fmr",
    "min_cllr",
    "cllr",
]

_SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}
_LN2 = math.log(2.0)
_RULE_OF = 30


# --------------------------------------------------------------------------- #
# Core metrics
# --------------------------------------------------------------------------- #


def _split(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.sort(scores[labels]), np.sort(scores[~labels])


def _curve(gen: np.ndarray, imp: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thresholds (accept if score >= t) with FMR and FNMR; gen/imp sorted ascending."""
    t = np.unique(np.concatenate([gen, imp]))
    t = np.append(t, np.inf)
    fmr = 1.0 - np.searchsorted(imp, t, side="left") / imp.size
    fnmr = np.searchsorted(gen, t, side="left") / gen.size
    return t, fmr, fnmr


def _eer_from_curve(fmr: np.ndarray, fnmr: np.ndarray) -> float:
    d = fnmr - fmr
    i = int(np.argmax(d >= 0))
    if i == 0:
        return float(fmr[0])
    d0, d1 = d[i - 1], d[i]
    w = d0 / (d0 - d1) if d0 != d1 else 0.0
    return float(fmr[i - 1] + w * (fmr[i] - fmr[i - 1]))


def _threshold_at(imp_sorted: np.ndarray, target: float) -> float:
    """Lowest threshold whose FMR does not exceed ``target`` (accept if >= t)."""
    n = imp_sorted.size
    k = int(math.floor(target * n + 1e-9))
    if k >= n:
        return -np.inf
    kth = imp_sorted[n - 1 - k]  # (k+1)-th largest impostor score
    return float(np.nextafter(kth, np.inf))


def _rates_at(gen: np.ndarray, imp: np.ndarray, t: float) -> tuple[float, float]:
    fmr = 1.0 - np.searchsorted(imp, t, side="left") / imp.size
    fnmr = np.searchsorted(gen, t, side="left") / gen.size
    return float(fmr), float(fnmr)


def _auc(gen: np.ndarray, imp: np.ndarray) -> float:
    r = rankdata(np.concatenate([gen, imp]))
    ng, ni = gen.size, imp.size
    return float((r[:ng].sum() - ng * (ng + 1) / 2) / (ng * ni))


def _min_dcf(fmr: np.ndarray, fnmr: np.ndarray, p: float, c_miss: float, c_fa: float) -> float:
    dcf = c_miss * p * fnmr + c_fa * (1 - p) * fmr
    return float(dcf.min() / min(c_miss * p, c_fa * (1 - p)))


def _pav_llr(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Optimally calibrated LLRs (pool-adjacent-violators on tie blocks)."""
    uniq, inv = np.unique(scores, return_inverse=True)
    w = np.bincount(inv).astype(float)
    s = np.bincount(inv, weights=labels.astype(float))
    # PAV on block means s/w with weights w, non-decreasing
    vals: list[float] = []
    wts: list[float] = []
    sizes: list[int] = []
    for si, wi in zip(s, w):
        v, ww, sz = si / wi, wi, 1
        while vals and vals[-1] >= v:
            pv, pw, ps = vals.pop(), wts.pop(), sizes.pop()
            v = (pv * pw + v * ww) / (pw + ww)
            ww += pw
            sz += ps
        vals.append(v)
        wts.append(ww)
        sizes.append(sz)
    post = np.repeat(vals, sizes)[inv]
    prior = labels.mean()
    with np.errstate(divide="ignore"):
        return np.log(post) - np.log1p(-post) - math.log(prior / (1 - prior))


def cllr(llr: Any, labels: Any) -> float:
    """Log-likelihood-ratio cost in bits (0 = perfect, 1 = uninformative)."""
    llr = np.asarray(llr, dtype=float)
    y = np.asarray(labels).astype(bool)
    return float(
        0.5 * (np.mean(np.logaddexp(0, -llr[y])) + np.mean(np.logaddexp(0, llr[~y]))) / _LN2
    )


def min_cllr(scores: Any, labels: Any) -> float:
    """``cllr`` after optimal monotone (PAV) calibration: discrimination only."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels).astype(bool)
    return cllr(_pav_llr(s, y), y)


def equal_error_rate(scores: Any, labels: Any) -> float:
    """EER (FMR = FNMR, linearly interpolated on the empirical curve)."""
    s = np.asarray(scores, dtype=float)
    gen, imp = _split(s, np.asarray(labels).astype(bool))
    _, fmr, fnmr = _curve(gen, imp)
    return _eer_from_curve(fmr, fnmr)


def fnmr_at_fmr(scores: Any, labels: Any, fmr: float) -> tuple[float, float]:
    """``(fnmr, threshold)`` at the lowest threshold with FMR <= ``fmr``."""
    s = np.asarray(scores, dtype=float)
    gen, imp = _split(s, np.asarray(labels).astype(bool))
    t = _threshold_at(imp, fmr)
    return _rates_at(gen, imp, t)[1], t


def det_curve(scores: Any, labels: Any) -> pd.DataFrame:
    """Full empirical DET/ROC curve: ``threshold``, ``fmr``, ``fnmr``."""
    s = np.asarray(scores, dtype=float)
    gen, imp = _split(s, np.asarray(labels).astype(bool))
    t, fmr, fnmr = _curve(gen, imp)
    return pd.DataFrame({"threshold": t, "fmr": fmr, "fnmr": fnmr})


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    m = pv.size
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        f = float(x)
        return None if not math.isfinite(f) else f
    if x is None or isinstance(x, (int, str)):
        return x
    return str(x)


def _wilson(k: float, n: float, alpha: float) -> tuple[float, float]:
    if n <= 0:
        return (math.nan, math.nan)
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


class _ClusterSampler:
    """Resample whole clusters (or single rows) with replacement."""

    def __init__(self, codes: np.ndarray):
        self.order = np.argsort(codes, kind="stable")
        _, self.starts, self.counts = np.unique(
            codes[self.order], return_index=True, return_counts=True
        )
        self.n_clusters = self.starts.size

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        c = rng.integers(0, self.n_clusters, self.n_clusters)
        lens = self.counts[c]
        total = int(lens.sum())
        base = np.repeat(self.starts[c] - (np.cumsum(lens) - lens), lens)
        return self.order[base + np.arange(total)]


def _ratio_var(err: np.ndarray, codes: np.ndarray) -> tuple[float, float, int]:
    """Rate sum(err)/n and its cluster-robust (linearised) variance."""
    n = err.size
    r = err.mean()
    _, inv = np.unique(codes, return_inverse=True)
    e_c = np.bincount(inv, weights=err)
    m_c = np.bincount(inv).astype(float)
    k = e_c.size
    if k < 2:
        return float(r), math.nan, k
    v = np.sum((e_c - r * m_c) ** 2) / n**2 * k / (k - 1)
    return float(r), float(v), k


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


@dataclass
class VerificationFinding:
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


@dataclass
class VerificationReport:
    """Result of :meth:`VerificationEval.fit`.

    Attributes
    ----------
    metrics : DataFrame
        ``eer``, ``auc``, ``min_dcf``, ``min_cllr``, ``fnmr@fmr=<f>`` for every
        target (and ``cllr``, ``cllr_calibration_loss``, ``act_dcf`` with
        ``llr=True``) with cluster-bootstrap CIs and, for the FNMR rows, the
        number of impostor pairs and expected false matches behind them.
    operating_point : dict
        Threshold for ``operating_fmr`` with its bootstrap CI, achieved FMR and
        FNMR (Wilson CIs) and the error counts.
    dependence : dict
        Number of clusters and the cluster vs pair-level EER CI widths.
    det : DataFrame
        Down-sampled DET curve (``threshold``, ``fmr``, ``fnmr``).
    groups : DataFrame
        Per declared group at the global threshold: FMR / FNMR, ratios to the
        overall rate, p/q values against the rest, own EER and own threshold.
    subjects : DataFrame
        Per cluster: genuine / impostor pair counts and errors, goat / lamb
        q-values and flags (empty without ``clusters=``).
    comparison : dict
        Candidate minus baseline differences with paired bootstrap CIs.
    """

    n_genuine: int
    n_impostor: int
    operating_fmr: float
    llr: bool
    metrics: pd.DataFrame
    operating_point: dict[str, Any]
    dependence: dict[str, Any]
    det: pd.DataFrame
    groups: pd.DataFrame
    subjects: pd.DataFrame
    comparison: dict[str, Any]
    findings: list[VerificationFinding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(f.severity == "error" for f in self.findings)

    def __bool__(self) -> bool:
        return self.ok

    def metric(self, name: str) -> float:
        return float(self.metrics.set_index("metric").loc[name, "estimate"])

    def codes(self) -> list[str]:
        return [f.code for f in self.findings]

    def summary(self) -> str:
        op = self.operating_point
        lines = [
            f"VerificationEval: {self.n_genuine} genuine / {self.n_impostor} impostor pairs"
            + (f", {self.dependence['n_clusters']} clusters" if self.dependence else "")
        ]
        for _, r in self.metrics.iterrows():
            lines.append(
                f"  {r['metric']:<22} {r['estimate']:.4f}  [{r['ci_low']:.4f}, {r['ci_high']:.4f}]"
            )
        lines.append(
            f"  operating FMR {self.operating_fmr:g}: threshold {op['threshold']:.4g} "
            f"[{op['threshold_ci_low']:.4g}, {op['threshold_ci_high']:.4g}], "
            f"FMR {op['fmr']:.4g}, FNMR {op['fnmr']:.4g}"
        )
        if self.dependence:
            d = self.dependence
            lines.append(f"  cluster vs pair-level EER CI width ratio {d['ci_width_ratio']:.2f}")
        if len(self.groups):
            lines.append("  by group (global threshold):")
            for _, r in self.groups.iterrows():
                flag = "  <- " + r["flag"] if r["flag"] else ""
                lines.append(
                    f"    {r['group']}: FMR {r['fmr']:.4g} (x{r['fmr_ratio']:.2f}) "
                    f"FNMR {r['fnmr']:.4g} (x{r['fnmr_ratio']:.2f}) EER {r['eer']:.4f}{flag}"
                )
        cmp_ = self.comparison
        if cmp_:
            e = cmp_["eer"]
            lines.append(
                f"  candidate EER diff {e['diff']:+.4f} [{e['ci_low']:+.4f}, {e['ci_high']:+.4f}]"
                f" p={e['p_value']:.3g}"
            )
        if self.findings:
            lines.append("Findings:")
            for f in sorted(self.findings, key=lambda f: _SEVERITY_ORDER[f.severity]):
                lines.append(f"  [{f.severity}] {f.code}: {f.message}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            {
                "n_genuine": self.n_genuine,
                "n_impostor": self.n_impostor,
                "operating_fmr": self.operating_fmr,
                "llr": self.llr,
                "metrics": self.metrics.to_dict(orient="records"),
                "operating_point": self.operating_point,
                "dependence": self.dependence,
                "det": self.det.to_dict(orient="records"),
                "groups": self.groups.to_dict(orient="records"),
                "subjects": self.subjects.to_dict(orient="records"),
                "comparison": self.comparison,
                "findings": [f.to_dict() for f in self.findings],
                "ok": self.ok,
            }
        )

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def to_markdown(self) -> str:
        out = [
            "## Verification scores",
            "",
            f"{self.n_genuine} genuine / {self.n_impostor} impostor pairs",
            "",
            "| metric | estimate | CI |",
            "| --- | --- | --- |",
        ]
        for _, r in self.metrics.iterrows():
            out.append(
                f"| {r['metric']} | {r['estimate']:.4f} | {r['ci_low']:.4f} – {r['ci_high']:.4f} |"
            )
        if len(self.groups):
            out += [
                "",
                f"At the global threshold for FMR {self.operating_fmr:g}:",
                "",
                "| group | genuine | impostor | FMR | FMR ratio | FNMR | FNMR ratio | EER | flag |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
            for _, r in self.groups.iterrows():
                out.append(
                    f"| {r['group']} | {int(r['n_genuine'])} | {int(r['n_impostor'])} | "
                    f"{r['fmr']:.4g} | {r['fmr_ratio']:.2f} | {r['fnmr']:.4g} | "
                    f"{r['fnmr_ratio']:.2f} | {r['eer']:.4f} | {r['flag']} |"
                )
        if self.findings:
            out += ["", "**Findings**", ""]
            for f in sorted(self.findings, key=lambda f: _SEVERITY_ORDER[f.severity]):
                out.append(f"- **{f.severity}** `{f.code}`: {f.message}")
        return "\n".join(out)

    def plot(self, kind: str = "det", ax: Any = None) -> Any:
        """``kind="det"``: DET curve on probit axes; ``"groups"``: FMR / FNMR
        per group at the global threshold."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4))
        if kind == "det":
            d = self.det
            eps = 1e-6
            x = norm.ppf(np.clip(d["fmr"].to_numpy(), eps, 1 - eps))
            y = norm.ppf(np.clip(d["fnmr"].to_numpy(), eps, 1 - eps))
            ax.plot(x, y, color="#4C72B0")
            ticks = np.array([1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5])
            ax.set_xticks(norm.ppf(ticks), [f"{t:g}" for t in ticks])
            ax.set_yticks(norm.ppf(ticks), [f"{t:g}" for t in ticks])
            eer = self.metric("eer")
            ax.plot([norm.ppf(eer)], [norm.ppf(eer)], "o", color="#C44E52", label="EER")
            ax.set_xlabel("false match rate")
            ax.set_ylabel("false non-match rate")
            ax.legend()
        elif kind == "groups":
            g = self.groups
            x = np.arange(len(g))
            ax.bar(x - 0.2, g["fmr_ratio"], 0.4, label="FMR ratio", color="#4C72B0")
            ax.bar(x + 0.2, g["fnmr_ratio"], 0.4, label="FNMR ratio", color="#DD8452")
            ax.axhline(1, color="k", lw=1)
            ax.set_xticks(x, g["group"].astype(str))
            ax.set_ylabel("rate / overall rate")
            ax.legend()
        else:
            raise ValueError("kind must be 'det' or 'groups'")
        return ax


# --------------------------------------------------------------------------- #
# Evaluator
# --------------------------------------------------------------------------- #


class VerificationEval:
    """Threshold-level evaluation of 1:1 matching scores.

    Parameters
    ----------
    alpha : float
        Significance level for flags and ``1 - alpha`` CIs.
    n_bootstrap : int
        Cluster-bootstrap replicates.
    fmr_targets : sequence of float
        FMRs at which FNMR is reported.
    operating_fmr : float
        FMR that sets the global threshold for the group / subject analysis.
    p_target, c_miss, c_fa : float
        Detection-cost parameters (prior of a genuine pair and error costs).
    min_group_size : int
        Groups with fewer genuine (impostor) pairs are not tested on FNMR (FMR).
    min_ratio : float
        A group is flagged only when its rate is at least this many times the
        rest's (and the test is significant after BH).
    min_subject_pairs : int
        Subjects with fewer pairs of a kind are not tested for that kind.
    random_state : int or None
    """

    def __init__(
        self,
        alpha: float = 0.05,
        n_bootstrap: int = 300,
        fmr_targets: tuple[float, ...] = (1e-2, 1e-3, 1e-4),
        operating_fmr: float = 1e-3,
        p_target: float = 0.01,
        c_miss: float = 1.0,
        c_fa: float = 1.0,
        min_group_size: int = 30,
        min_ratio: float = 1.5,
        min_subject_pairs: int = 5,
        random_state: int | None = 0,
    ):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if not 0 < operating_fmr < 1 or any(not 0 < f < 1 for f in fmr_targets):
            raise ValueError("FMR targets must be in (0, 1)")
        if not 0 < p_target < 1:
            raise ValueError("p_target must be in (0, 1)")
        self.alpha = alpha
        self.n_bootstrap = int(n_bootstrap)
        self.fmr_targets = tuple(float(f) for f in fmr_targets)
        self.operating_fmr = float(operating_fmr)
        self.p_target = p_target
        self.c_miss = c_miss
        self.c_fa = c_fa
        self.min_group_size = min_group_size
        self.min_ratio = min_ratio
        self.min_subject_pairs = min_subject_pairs
        self.random_state = random_state

    # ------------------------------------------------------------------ #

    @staticmethod
    def _validate(scores: Any, labels: Any) -> tuple[np.ndarray, np.ndarray]:
        s = np.asarray(scores, dtype=float).ravel()
        y_raw = np.asarray(labels).ravel()
        if s.size != y_raw.size:
            raise ValueError("scores and labels must have the same length")
        if not np.all(np.isfinite(s)):
            raise ValueError("scores must be finite")
        uniq = set(pd.unique(y_raw).tolist())
        if not uniq <= {0, 1}:
            raise ValueError("labels must be 1/True (genuine / mated) or 0/False (impostor)")
        y = y_raw.astype(bool)
        if y.sum() < 2 or (~y).sum() < 2:
            raise ValueError("need at least two genuine and two impostor pairs")
        return s, y

    def _core(self, s: np.ndarray, y: np.ndarray, llr: bool) -> dict[str, float]:
        gen, imp = _split(s, y)
        _, fmr, fnmr = _curve(gen, imp)
        out = {
            "eer": _eer_from_curve(fmr, fnmr),
            "auc": _auc(gen, imp),
            "min_dcf": _min_dcf(fmr, fnmr, self.p_target, self.c_miss, self.c_fa),
            "min_cllr": cllr(_pav_llr(s, y), y),
        }
        for f in self.fmr_targets:
            out[f"fnmr@fmr={f:g}"] = _rates_at(gen, imp, _threshold_at(imp, f))[1]
        if llr:
            c = cllr(s, y)
            out["cllr"] = c
            out["cllr_calibration_loss"] = c - out["min_cllr"]
            eta = math.log(self.c_fa * (1 - self.p_target) / (self.c_miss * self.p_target))
            fm, fn = _rates_at(gen, imp, eta)
            act = self.c_miss * self.p_target * fn + self.c_fa * (1 - self.p_target) * fm
            out["act_dcf"] = act / min(self.c_miss * self.p_target, self.c_fa * (1 - self.p_target))
        t_op = _threshold_at(imp, self.operating_fmr)
        out["_threshold"] = t_op
        out["_fnmr_op"] = _rates_at(gen, imp, t_op)[1]
        return out

    def _boot(self, s, y, sampler, rng, llr, keys) -> dict[str, np.ndarray]:
        res = {k: np.full(self.n_bootstrap, np.nan) for k in keys}
        for b in range(self.n_bootstrap):
            idx = sampler.draw(rng)
            yb = y[idx]
            ng = int(yb.sum())
            if ng < 2 or yb.size - ng < 2:
                continue
            m = self._core(s[idx], yb, llr)
            for k in keys:
                res[k][b] = m[k]
        return res

    def _ci(self, x: np.ndarray) -> tuple[float, float]:
        x = x[np.isfinite(x)]
        if x.size == 0:
            return (math.nan, math.nan)
        lo, hi = np.percentile(x, [100 * self.alpha / 2, 100 * (1 - self.alpha / 2)])
        return float(lo), float(hi)

    # ------------------------------------------------------------------ #

    def fit(
        self,
        scores: Any,
        labels: Any,
        clusters: Any = None,
        groups: Any = None,
        candidate: Any = None,
        llr: bool = False,
    ) -> VerificationReport:
        """Evaluate pair scores.

        Parameters
        ----------
        scores : array-like
            Similarity per pair (higher = more likely the same identity). With
            ``llr=True`` they must be natural-log likelihood ratios.
        labels : array-like
            1 / True for genuine (mated) pairs, 0 / False for impostor pairs.
        clusters : array-like, optional
            Subject (or probe identity) per pair. Bootstrap CIs resample
            clusters, group tests become cluster-robust and the per-subject
            zoo analysis runs.
        groups : array-like, optional
            Demographic or capture-condition group per pair.
        candidate : array-like, optional
            Scores of a second matcher on the same pairs.
        llr : bool
            Treat ``scores`` as calibrated log-likelihood ratios.
        """
        s, y = self._validate(scores, labels)
        n = s.size
        rng = np.random.default_rng(self.random_state)
        if clusters is not None:
            cl = np.asarray(clusters).ravel()
            if cl.size != n:
                raise ValueError("clusters must have one entry per pair")
            codes = pd.factorize(pd.Series(cl).astype(str))[0]
        else:
            cl = None
            codes = np.arange(n)
        sampler = _ClusterSampler(codes)

        base = self._core(s, y, llr)
        keys = list(base)
        boot = self._boot(s, y, sampler, rng, llr, keys)
        gen, imp = _split(s, y)
        ng, ni = gen.size, imp.size

        rows = []
        for k in keys:
            if k.startswith("_"):
                continue
            lo, hi = self._ci(boot[k])
            row = {"metric": k, "estimate": base[k], "ci_low": lo, "ci_high": hi}
            if k.startswith("fnmr@fmr="):
                f = float(k.split("=")[1])
                row["n_impostor"] = ni
                row["expected_false_matches"] = ni * f
                row["supported"] = ni * f >= _RULE_OF
            rows.append(row)
        metrics = pd.DataFrame(rows)

        t = base["_threshold"]
        fm, fn = _rates_at(gen, imp, t)
        k_fm = int(round(fm * ni))
        k_fn = int(round(fn * ng))
        t_lo, t_hi = self._ci(boot["_threshold"])
        operating_point = {
            "target_fmr": self.operating_fmr,
            "threshold": t,
            "threshold_ci_low": t_lo,
            "threshold_ci_high": t_hi,
            "fmr": fm,
            "fmr_ci": _wilson(k_fm, ni, self.alpha),
            "fnmr": fn,
            "fnmr_ci": self._ci(boot["_fnmr_op"]),
            "false_matches": k_fm,
            "false_non_matches": k_fn,
            "supported": ni * self.operating_fmr >= _RULE_OF,
        }

        dependence: dict[str, Any] = {}
        if cl is not None:
            naive = self._boot(s, y, _ClusterSampler(np.arange(n)), rng, False, ["eer"])["eer"]
            lo_c, hi_c = self._ci(boot["eer"])
            lo_n, hi_n = self._ci(naive)
            w_c, w_n = hi_c - lo_c, hi_n - lo_n
            dependence = {
                "n_clusters": sampler.n_clusters,
                "eer_ci_width_cluster": w_c,
                "eer_ci_width_pairs": w_n,
                "ci_width_ratio": w_c / w_n if w_n > 0 else math.nan,
            }

        t_all, fmr_c, fnmr_c = _curve(gen, imp)
        if t_all.size > 400:
            pick = np.unique(np.linspace(0, t_all.size - 1, 400).round().astype(int))
            t_all, fmr_c, fnmr_c = t_all[pick], fmr_c[pick], fnmr_c[pick]
        det = pd.DataFrame({"threshold": t_all, "fmr": fmr_c, "fnmr": fnmr_c})

        err_fm = (~y) & (s >= t)
        err_fn = y & (s < t)
        grp = self._groups(s, y, t, fm, fn, err_fm, err_fn, groups, cl, codes)
        subj = self._subjects(y, err_fm, err_fn, fm, fn, cl, codes)
        comparison = (
            self._compare(s, y, candidate, sampler, rng, llr, base) if candidate is not None else {}
        )

        rep = VerificationReport(
            n_genuine=ng,
            n_impostor=ni,
            operating_fmr=self.operating_fmr,
            llr=llr,
            metrics=metrics,
            operating_point=operating_point,
            dependence=dependence,
            det=det,
            groups=grp,
            subjects=subj,
            comparison=comparison,
        )
        rep.findings = self._findings(rep)
        return rep

    # ------------------------------------------------------------------ #

    def _rate_test(self, err, in_g, side, codes, clustered) -> float:
        a = err[in_g & side]
        b = err[~in_g & side]
        if a.size == 0 or b.size == 0:
            return math.nan
        if not clustered:
            ka, kb = int(a.sum()), int(b.sum())
            return float(fisher_exact([[ka, a.size - ka], [kb, b.size - kb]])[1])
        ra, va, ca = _ratio_var(a.astype(float), codes[in_g & side])
        rb, vb, cb = _ratio_var(b.astype(float), codes[~in_g & side])
        v = va + vb
        if not np.isfinite(v) or v <= 0:
            return 1.0 if ra == rb else math.nan
        return float(2 * norm.sf(abs(ra - rb) / math.sqrt(v)))

    def _groups(self, s, y, t, fm, fn, err_fm, err_fn, groups, cl, codes) -> pd.DataFrame:
        cols = [
            "group",
            "n_genuine",
            "n_impostor",
            "fmr",
            "fmr_ratio",
            "fmr_p_value",
            "fmr_q_value",
            "fnmr",
            "fnmr_ratio",
            "fnmr_p_value",
            "fnmr_q_value",
            "eer",
            "own_threshold",
            "flag",
        ]
        if groups is None:
            return pd.DataFrame(columns=cols)
        g = pd.Series(np.asarray(groups, dtype=object).ravel())
        if g.size != s.size:
            raise ValueError("groups must have one entry per pair")
        g = g.astype(str).to_numpy()
        clustered = cl is not None
        rows = []
        for name in pd.unique(g):
            in_g = g == name
            gy = y[in_g]
            n_g, n_i = int(gy.sum()), int((~gy).sum())
            row: dict[str, Any] = {"group": name, "n_genuine": n_g, "n_impostor": n_i}
            row["fmr"] = float(err_fm[in_g & ~y].mean()) if n_i else math.nan
            row["fnmr"] = float(err_fn[in_g & y].mean()) if n_g else math.nan
            row["fmr_ratio"] = row["fmr"] / fm if fm > 0 else math.nan
            row["fnmr_ratio"] = row["fnmr"] / fn if fn > 0 else math.nan
            row["fmr_p_value"] = (
                self._rate_test(err_fm, in_g, ~y, codes, clustered)
                if n_i >= self.min_group_size
                else math.nan
            )
            row["fnmr_p_value"] = (
                self._rate_test(err_fn, in_g, y, codes, clustered)
                if n_g >= self.min_group_size
                else math.nan
            )
            if n_g >= 2 and n_i >= 2:
                ggen, gimp = _split(s[in_g], gy)
                _, f1, f2 = _curve(ggen, gimp)
                row["eer"] = _eer_from_curve(f1, f2)
                row["own_threshold"] = _threshold_at(gimp, self.operating_fmr)
            else:
                row["eer"] = math.nan
                row["own_threshold"] = math.nan
            rows.append(row)
        out = pd.DataFrame(rows)
        q = _bh(np.concatenate([out["fmr_p_value"], out["fnmr_p_value"]]))
        k = len(out)
        out["fmr_q_value"] = q[:k]
        out["fnmr_q_value"] = q[k:]
        flags = []
        for _, r in out.iterrows():
            f = []
            if r["fmr_q_value"] < self.alpha and r["fmr_ratio"] >= self.min_ratio:
                f.append("high_fmr")
            if r["fnmr_q_value"] < self.alpha and r["fnmr_ratio"] >= self.min_ratio:
                f.append("high_fnmr")
            flags.append(",".join(f))
        out["flag"] = flags
        return out[cols]

    def _subjects(self, y, err_fm, err_fn, fm, fn, cl, codes) -> pd.DataFrame:
        cols = [
            "subject",
            "n_genuine",
            "false_non_matches",
            "fnmr",
            "goat_q_value",
            "n_impostor",
            "false_matches",
            "fmr",
            "lamb_q_value",
            "flag",
        ]
        if cl is None:
            return pd.DataFrame(columns=cols)
        k = int(codes.max()) + 1
        ng = np.bincount(codes, weights=y.astype(float), minlength=k)
        ni = np.bincount(codes, weights=(~y).astype(float), minlength=k)
        efn = np.bincount(codes, weights=err_fn.astype(float), minlength=k)
        efm = np.bincount(codes, weights=err_fm.astype(float), minlength=k)
        names = pd.Series(cl).astype(str).to_numpy()
        first = np.full(k, -1)
        first[codes[::-1]] = np.arange(codes.size)[::-1]
        p_goat = np.where(
            (ng >= self.min_subject_pairs) & (fn > 0),
            binom.sf(efn - 1, ng, max(fn, 1e-300)),
            np.nan,
        )
        p_lamb = np.where(
            (ni >= self.min_subject_pairs) & (fm > 0),
            binom.sf(efm - 1, ni, max(fm, 1e-300)),
            np.nan,
        )
        p_goat = np.where(efn > 0, p_goat, np.where(np.isfinite(p_goat), 1.0, np.nan))
        p_lamb = np.where(efm > 0, p_lamb, np.where(np.isfinite(p_lamb), 1.0, np.nan))
        out = pd.DataFrame(
            {
                "subject": names[first],
                "n_genuine": ng.astype(int),
                "false_non_matches": efn.astype(int),
                "fnmr": np.divide(efn, ng, out=np.full(k, np.nan), where=ng > 0),
                "goat_q_value": _bh(p_goat),
                "n_impostor": ni.astype(int),
                "false_matches": efm.astype(int),
                "fmr": np.divide(efm, ni, out=np.full(k, np.nan), where=ni > 0),
                "lamb_q_value": _bh(p_lamb),
            }
        )
        flag = np.where(out["goat_q_value"] < self.alpha, "goat", "")
        lamb = np.where(out["lamb_q_value"] < self.alpha, "lamb", "")
        out["flag"] = [",".join(x for x in (a, b) if x) for a, b in zip(flag, lamb)]
        key = np.fmin(out["goat_q_value"].fillna(1), out["lamb_q_value"].fillna(1))
        return out.assign(_k=key).sort_values("_k", kind="stable").drop(columns="_k")[cols]

    def _compare(self, s, y, candidate, sampler, rng, llr, base) -> dict[str, Any]:
        c = np.asarray(candidate, dtype=float).ravel()
        if c.size != s.size:
            raise ValueError("candidate must have one score per pair")
        if not np.all(np.isfinite(c)):
            raise ValueError("candidate scores must be finite")
        keys = ["eer", "_fnmr_op", "min_dcf", "auc"]
        cand = self._core(c, y, False)
        diffs = {k: np.full(self.n_bootstrap, np.nan) for k in keys}
        for b in range(self.n_bootstrap):
            idx = sampler.draw(rng)
            yb = y[idx]
            ngb = int(yb.sum())
            if ngb < 2 or yb.size - ngb < 2:
                continue
            mb = self._core(s[idx], yb, False)
            mc = self._core(c[idx], yb, False)
            for k in keys:
                diffs[k][b] = mc[k] - mb[k]
        out: dict[str, Any] = {}
        for k in keys:
            d = diffs[k][np.isfinite(diffs[k])]
            lo, hi = self._ci(d)
            p = (
                min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)) + 1 / (d.size + 1))
                if d.size
                else math.nan
            )
            name = "fnmr_at_operating_fmr" if k == "_fnmr_op" else k
            out[name] = {
                "baseline": base[k],
                "candidate": cand[k],
                "diff": cand[k] - base[k],
                "ci_low": lo,
                "ci_high": hi,
                "p_value": float(p),
            }
        return out

    # ------------------------------------------------------------------ #

    def _findings(self, rep: VerificationReport) -> list[VerificationFinding]:
        f: list[VerificationFinding] = []
        m = rep.metrics.set_index("metric")
        auc = m.loc["auc"]
        if auc["ci_high"] < 0.5:
            f.append(
                VerificationFinding(
                    "error",
                    "inverted_scores",
                    f"AUC {auc['estimate']:.3f} (CI upper {auc['ci_high']:.3f}) is below 0.5: "
                    "impostor pairs score higher than genuine ones -- is the score a distance, "
                    "or are the labels flipped?",
                    {"auc": auc.to_dict()},
                )
            )
        elif auc["ci_low"] <= 0.5:
            f.append(
                VerificationFinding(
                    "error",
                    "no_skill",
                    f"AUC {auc['estimate']:.3f}, CI includes 0.5: scores do not separate "
                    "genuine from impostor pairs",
                    {"auc": auc.to_dict()},
                )
            )
        fn_rows = m[m.index.str.startswith("fnmr@fmr=")]
        unsupported = fn_rows[~fn_rows["supported"].astype(bool)]
        if len(unsupported):
            f.append(
                VerificationFinding(
                    "warning",
                    "unsupported_operating_point",
                    f"{', '.join(unsupported.index)}: fewer than {_RULE_OF} expected false "
                    f"matches among {rep.n_impostor} impostor pairs (rule of 30); the FNMR there "
                    "is not measurable from this data",
                    {
                        "targets": list(unsupported.index),
                        "expected_false_matches": unsupported["expected_false_matches"].tolist(),
                    },
                )
            )
        op = rep.operating_point
        if not op["supported"]:
            f.append(
                VerificationFinding(
                    "warning",
                    "unsupported_threshold",
                    f"the operating threshold for FMR {rep.operating_fmr:g} rests on "
                    f"{op['false_matches']} false matches; group and subject FMR tests are weak",
                    {"false_matches": op["false_matches"], "n_impostor": rep.n_impostor},
                )
            )
        d = rep.dependence
        if d and np.isfinite(d["ci_width_ratio"]) and d["ci_width_ratio"] >= 1.5:
            f.append(
                VerificationFinding(
                    "info",
                    "clustered_pairs",
                    f"pairs share subjects: subject-bootstrap EER CI is {d['ci_width_ratio']:.1f}x "
                    "wider than a pair-level one, so pair-level CIs and tests would be too narrow",
                    d,
                )
            )
        g = rep.groups
        for kind, rate in (("high_fmr", "fmr"), ("high_fnmr", "fnmr")):
            hit = g[g["flag"].str.contains(kind)] if len(g) else g
            if len(hit):
                desc = ", ".join(
                    f"{r['group']} (x{r[rate + '_ratio']:.2f})" for _, r in hit.iterrows()
                )
                f.append(
                    VerificationFinding(
                        "warning",
                        f"group_{kind}",
                        f"at the shared threshold {rate.upper()} is higher for {desc} than "
                        f"overall ({rep.operating_point[rate]:.4g}); BH q < {self.alpha}",
                        {
                            "groups": hit["group"].tolist(),
                            "ratios": hit[rate + "_ratio"].tolist(),
                            "q_values": hit[rate + "_q_value"].tolist(),
                        },
                    )
                )
        if len(g) >= 2 and g["own_threshold"].notna().sum() >= 2:
            th = g["own_threshold"].replace([np.inf, -np.inf], np.nan).dropna()
            if len(th) >= 2:
                lo, hi = op["threshold_ci_low"], op["threshold_ci_high"]
                outside = th[(th < lo) | (th > hi)]
                if len(outside):
                    f.append(
                        VerificationFinding(
                            "info",
                            "group_thresholds_differ",
                            f"{len(outside)} group(s) would need their own threshold outside the "
                            f"global threshold's CI [{lo:.4g}, {hi:.4g}] to reach FMR "
                            f"{rep.operating_fmr:g}",
                            {
                                "groups": g.loc[outside.index, "group"].tolist(),
                                "thresholds": outside.tolist(),
                            },
                        )
                    )
        sj = rep.subjects
        for kind, label in (("goat", "genuine pairs fail"), ("lamb", "impostors are accepted")):
            hit = sj[sj["flag"].str.contains(kind)] if len(sj) else sj
            if len(hit):
                err_col = "false_non_matches" if kind == "goat" else "false_matches"
                share = hit[err_col].sum() / max(sj[err_col].sum(), 1)
                f.append(
                    VerificationFinding(
                        "warning",
                        f"{kind}_subjects",
                        f"{len(hit)} subject(s) whose {label} far more often than average "
                        f"(Doddington {kind}s) cause {share:.0%} of those errors",
                        {"subjects": hit["subject"].head(20).tolist(), "error_share": share},
                    )
                )
        if rep.llr:
            c = m.loc["cllr"]
            loss = m.loc["cllr_calibration_loss"]
            if c["estimate"] > 1:
                f.append(
                    VerificationFinding(
                        "error",
                        "llr_worse_than_prior",
                        f"cllr {c['estimate']:.3f} bits > 1: the LLRs do more harm than "
                        "reporting no evidence (LLR 0) for every pair",
                        {"cllr": c.to_dict()},
                    )
                )
            if loss["ci_low"] > 0.05 or loss["estimate"] > 0.25 * max(c["estimate"], 1e-12):
                ad, md = m.loc["act_dcf", "estimate"], m.loc["min_dcf", "estimate"]
                f.append(
                    VerificationFinding(
                        "warning",
                        "llr_miscalibrated",
                        f"cllr {c['estimate']:.3f} vs min_cllr {m.loc['min_cllr', 'estimate']:.3f} "
                        f"bits (calibration loss {loss['estimate']:.3f}); actual DCF {ad:.3f} "
                        f"vs minimum {md:.3f}: recalibrate the LLRs (e.g. logistic or PAV)",
                        {"calibration_loss": loss.to_dict(), "act_dcf": ad, "min_dcf": md},
                    )
                )
        cmp_ = rep.comparison
        if cmp_:
            e = cmp_["eer"]
            if e["ci_low"] > 0:
                f.append(
                    VerificationFinding(
                        "error",
                        "candidate_worse",
                        f"candidate EER {e['candidate']:.4f} vs {e['baseline']:.4f} "
                        f"(diff CI [{e['ci_low']:+.4f}, {e['ci_high']:+.4f}])",
                        cmp_,
                    )
                )
            elif e["ci_high"] < 0:
                f.append(
                    VerificationFinding(
                        "info",
                        "candidate_better",
                        f"candidate EER {e['candidate']:.4f} vs {e['baseline']:.4f} "
                        f"(diff CI [{e['ci_low']:+.4f}, {e['ci_high']:+.4f}])",
                        cmp_,
                    )
                )
        return f
