"""Is the ensemble worth it? Diversity and member contribution audit.

An ensemble only helps when its members make *different* mistakes. Three
near-copies of one model cost three times as much to serve and score the same
as one of them; a single weak member can drag a soft-voting average down.
:class:`EnsembleAudit` answers, from member predictions already scored on an
evaluation set:

- **Does the ensemble beat its best member?** Ensemble score versus each member
  with paired row-bootstrap CIs, and the gain over the *best* member where the
  best member is re-selected inside every bootstrap replicate (so picking the
  winner on the same rows does not flatter the members).
- **Do the members make different mistakes?** Pairwise diversity: disagreement,
  Yule's Q, double fault and its ratio to the independence expectation,
  correlation of correctness (classification) or of residuals (regression),
  and Cohen's kappa between predicted labels. Non-pairwise: Kohavi-Wolpert
  variance, the entropy measure and the interrater kappa (Kuncheva & Whitaker,
  2003), the oracle score (any member right) and the coincident-failure
  distribution — how often *k* members fail together versus what independent
  members with the same accuracies would do.
- **Which members earn their place?** Leave-one-member-out: the ensemble score
  without each member, with paired bootstrap CI and BH-adjusted p-value.
  Removing a ``harmful`` member significantly improves the ensemble; removing a
  ``redundant`` one changes it by less than ``rel_tolerance`` (CI inside the
  band). Near-duplicate pairs are reported separately.
- **Why does averaging help (squared loss)?** The exact ambiguity
  decomposition (Krogh & Vedelsby, 1995): ensemble error = weighted mean member
  error - ambiguity (spread of members around the ensemble), for MSE in
  regression and the Brier score with probabilities; and the error-covariance
  split of the ensemble MSE into a diagonal (own-error) and a cross-member term.

Members may be class labels, binary positive-class probabilities, ``(n, k)``
probability matrices, or regression predictions. With probabilities the
ensemble is the (weighted) average; with labels it is a (weighted) plurality
vote. The tool never trains anything; it only inspects predictions.

Example
-------
>>> from ml_xray.ensemble import EnsembleAudit
>>> report = EnsembleAudit().fit(y_true, {"gbm": p_gbm, "rf": p_rf, "lr": p_lr})
>>> print(report.summary())
>>> report.members, report.pairwise, report.leave_one_out
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "EnsembleAudit",
    "EnsembleReport",
    "EnsembleFinding",
    "pairwise_oracle_diversity",
    "coincident_failures",
    "ambiguity_decomposition",
]

_EPS = 1e-15
_CLASSIFICATION_METRICS = ("accuracy", "log_loss", "brier")
_REGRESSION_METRICS = ("mse", "mae")


# --------------------------------------------------------------------------- #
# Stateless helpers
# --------------------------------------------------------------------------- #


def pairwise_oracle_diversity(correct_a: Any, correct_b: Any) -> dict[str, float]:
    """Pairwise diversity of two members from their per-row correctness.

    Parameters
    ----------
    correct_a, correct_b : array-like of bool
        Whether each member got each row right.

    Returns
    -------
    dict
        ``disagreement`` (share of rows where exactly one is right), ``q``
        (Yule's Q; 1 = errors always together, 0 = independent, < 0 =
        complementary), ``double_fault`` (share both wrong),
        ``double_fault_ratio`` (double fault over its independence expectation
        ``err_a * err_b``) and ``correlation`` (phi coefficient of correctness).
    """
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("correct_a and correct_b must be 1-D arrays of equal length.")
    n = a.size
    if n == 0:
        raise ValueError("empty correctness arrays")
    n11 = float(np.sum(a & b))
    n00 = float(np.sum(~a & ~b))
    n10 = float(np.sum(a & ~b))
    n01 = float(np.sum(~a & b))
    q_den = n11 * n00 + n01 * n10
    q = (n11 * n00 - n01 * n10) / q_den if q_den > 0 else float("nan")
    phi_den = math.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
    phi = (n11 * n00 - n01 * n10) / phi_den if phi_den > 0 else float("nan")
    err_a = 1.0 - a.mean()
    err_b = 1.0 - b.mean()
    expected_df = err_a * err_b
    df = n00 / n
    return {
        "disagreement": (n01 + n10) / n,
        "q": q,
        "double_fault": df,
        "double_fault_ratio": df / expected_df if expected_df > 0 else float("nan"),
        "correlation": phi,
    }


def _poisson_binomial(p: np.ndarray) -> np.ndarray:
    """Distribution of the number of successes of independent Bernoullis ``p``."""
    dist = np.zeros(p.size + 1)
    dist[0] = 1.0
    for pi in p:
        dist[1:] = dist[1:] * (1 - pi) + dist[:-1] * pi
        dist[0] *= 1 - pi
    return dist


def coincident_failures(correct: Any) -> pd.DataFrame:
    """How many members fail together on a row, observed vs independent.

    Parameters
    ----------
    correct : array-like of bool, shape (n, M)
        Per-row correctness of each member.

    Returns
    -------
    DataFrame
        One row per ``n_wrong`` in ``0..M`` with the observed share of rows,
        the share expected if members failed independently with the same
        error rates (Poisson-binomial), and their ratio. Excess mass at
        ``n_wrong = M`` means the members share blind spots.
    """
    c = np.asarray(correct, dtype=bool)
    if c.ndim != 2 or c.shape[1] < 1:
        raise ValueError("correct must be a 2-D (n, M) array")
    n, m = c.shape
    wrong = m - c.sum(axis=1)
    observed = np.bincount(wrong, minlength=m + 1) / n
    expected = _poisson_binomial(1.0 - c.mean(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(expected > 0, observed / expected, np.nan)
    return pd.DataFrame(
        {"n_wrong": np.arange(m + 1), "observed": observed, "expected": expected, "ratio": ratio}
    )


def ambiguity_decomposition(
    target: Any, members: Any, weights: Any | None = None
) -> dict[str, float]:
    """Krogh-Vedelsby decomposition of an averaging ensemble's squared error.

    ``mean((f_bar - y)^2) = sum_i w_i mean((f_i - y)^2) - sum_i w_i mean((f_i - f_bar)^2)``
    with ``f_bar = sum_i w_i f_i``. Works for regression predictions
    (``members`` of shape ``(n, M)``) and for probability vectors
    (``(n, M, k)`` with a one-hot ``target`` of shape ``(n, k)``; the squared
    error is then the multiclass Brier score summed over classes).

    Returns
    -------
    dict
        ``ensemble_error``, ``mean_member_error`` (weighted), ``ambiguity`` and
        ``ambiguity_share`` (ambiguity / mean member error: the fraction of the
        average member's error removed by averaging).
    """
    f = np.asarray(members, dtype=float)
    y = np.asarray(target, dtype=float)
    if f.ndim == 2:
        f = f[:, :, None]
        y = y.reshape(-1, 1)
    if f.ndim != 3 or y.shape != (f.shape[0], f.shape[2]):
        raise ValueError("members must be (n, M) with target (n,), or (n, M, k) with (n, k)")
    m = f.shape[1]
    w = np.full(m, 1.0 / m) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (m,) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative, one per member")
    w = w / w.sum()
    fbar = np.sum(f * w[None, :, None], axis=1)
    ens = float(np.mean(np.sum((fbar - y) ** 2, axis=1)))
    member_err = np.mean(np.sum((f - y[:, None, :]) ** 2, axis=2), axis=0)
    amb = np.mean(np.sum((f - fbar[:, None, :]) ** 2, axis=2), axis=0)
    mean_err = float(member_err @ w)
    ambiguity = float(amb @ w)
    return {
        "ensemble_error": ens,
        "mean_member_error": mean_err,
        "ambiguity": ambiguity,
        "ambiguity_share": ambiguity / mean_err if mean_err > 0 else float("nan"),
    }


def _renorm(w: np.ndarray, idx: list[int]) -> np.ndarray:
    """Weights of the members ``idx``, renormalised (equal if they are all zero)."""
    ww = w[idx]
    return ww / ww.sum() if ww.sum() > 0 else np.full(len(idx), 1.0 / len(idx))


def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * pv.size / (np.arange(pv.size) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(pv)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def _boot_p(d: np.ndarray) -> float:
    """Two-sided bootstrap p-value that the bootstrap distribution ``d`` is centred on 0."""
    b = d.size
    lo = (np.sum(d <= 0) + 1) / (b + 1)
    hi = (np.sum(d >= 0) + 1) / (b + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_jsonable(v) for v in x.tolist()]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if not math.isfinite(v) else v
    return x


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #


@dataclass
class EnsembleFinding:
    """One actionable observation from the ensemble audit."""

    severity: str  # "info" | "warning" | "error"
    kind: str
    message: str
    members: list[str] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            {
                "severity": self.severity,
                "kind": self.kind,
                "members": list(self.members),
                "message": self.message,
                "detail": self.detail,
            }
        )


@dataclass
class EnsembleReport:
    """Result of :meth:`EnsembleAudit.fit`.

    Attributes
    ----------
    members : DataFrame
        Per member (and ``"<ensemble>"``): the metric with CI, its loss, the
        ensemble's gain over it with CI / p, ``weight``, and for
        classification the accuracy (and log loss / Brier with probabilities).
    gain : dict
        Ensemble versus the best member re-selected per bootstrap replicate:
        ``gain`` (loss reduction; > 0 means the ensemble is better), CI, p,
        ``p_member_best`` (how often some member beats the ensemble).
    pairwise : DataFrame
        One row per member pair: diversity measures (see module docstring).
    diversity : dict
        Non-pairwise measures and the oracle score.
    coincident : DataFrame or None
        Coincident-failure distribution (classification).
    leave_one_out : DataFrame
        Per member: ensemble loss without it, ``delta`` (loss without - loss
        with; < 0 means removing it helps) with CI / p / BH q and a
        ``verdict`` in ``{"helps", "harmful", "redundant", "unclear"}``.
    decomposition : dict or None
        Ambiguity and error-covariance decomposition (squared loss).
    findings : list of EnsembleFinding
    """

    task: str
    metric: str
    combine: str
    members: pd.DataFrame
    gain: dict[str, Any]
    pairwise: pd.DataFrame
    diversity: dict[str, Any]
    coincident: pd.DataFrame | None
    leave_one_out: pd.DataFrame
    decomposition: dict[str, Any] | None
    findings: list[EnsembleFinding]
    n: int
    confidence: float
    n_bootstrap: int

    @property
    def member_names(self) -> list[str]:
        return [m for m in self.members["member"] if m != "<ensemble>"]

    def verdict(self, member: str) -> str:
        """Leave-one-out verdict for ``member``."""
        row = self.leave_one_out[self.leave_one_out["member"] == member]
        if row.empty:
            raise KeyError(member)
        return str(row["verdict"].iloc[0])

    def diversity_matrix(self, measure: str = "q") -> pd.DataFrame:
        """Square member x member matrix of a pairwise ``measure``."""
        if measure not in self.pairwise.columns:
            raise KeyError(f"unknown pairwise measure {measure!r}")
        names = self.member_names
        mat = pd.DataFrame(np.nan, index=names, columns=names)
        for _, r in self.pairwise.iterrows():
            mat.loc[r["a"], r["b"]] = r[measure]
            mat.loc[r["b"], r["a"]] = r[measure]
        return mat

    # ------------------------------------------------------------------ text
    def summary(self) -> str:
        pct = int(round(self.confidence * 100))
        g = self.gain
        lines = [
            f"Ensemble audit ({self.task}, {self.combine}): n={self.n}, "
            f"{len(self.member_names)} members, metric={self.metric}; {pct}% bootstrap CIs "
            f"(B={self.n_bootstrap}).",
            f"Ensemble {self.metric} {g['ensemble']:.4f} vs best member {g['best_member']} "
            f"{g['best_member_score']:.4f}; loss reduction over the best member "
            f"{g['gain']:+.4f} [{g['gain_lo']:+.4f}, {g['gain_hi']:+.4f}], p={g['p_value']:.3g}.",
        ]
        if self.task == "classification":
            d = self.diversity
            lines.append(
                f"Oracle accuracy {d['oracle_accuracy']:.4f}; mean pairwise disagreement "
                f"{d['mean_disagreement']:.3f}, mean Q {d['mean_q']:.2f}, "
                f"interrater kappa {d['interrater_kappa']:.2f}."
            )
        else:
            lines.append(
                f"Mean pairwise residual correlation {self.diversity['mean_residual_corr']:.2f}."
            )
        if self.decomposition is not None:
            dd = self.decomposition
            lines.append(
                f"Ambiguity decomposition ({dd['loss']}): ensemble {dd['ensemble_error']:.4f} = "
                f"mean member {dd['mean_member_error']:.4f} - ambiguity {dd['ambiguity']:.4f} "
                f"({dd['ambiguity_share']:.0%} of the average member's error removed)."
            )
        for _, r in self.leave_one_out.iterrows():
            lines.append(
                f"- without {r['member']}: loss {r['delta']:+.4f} "
                f"[{r['delta_lo']:+.4f}, {r['delta_hi']:+.4f}] -> {r['verdict']}"
            )
        if self.findings:
            lines.append("Findings:")
            for f in self.findings:
                lines.append(f"  [{f.severity}] {f.message}")
        return "\n".join(lines)

    def to_markdown(self, max_rows: int = 12) -> str:
        pct = int(round(self.confidence * 100))
        g = self.gain
        out = ["## Ensemble audit", ""]
        out.append(
            f"{self.task}, {self.combine}; n = {self.n}; metric = {self.metric}; "
            f"{pct}% bootstrap CIs. Gain over the best member ({g['best_member']}): "
            f"{g['gain']:+.4f} [{g['gain_lo']:+.4f}, {g['gain_hi']:+.4f}], p = {g['p_value']:.3g}."
        )
        out += [
            "",
            f"| member | {self.metric} | CI | weight | removal delta | verdict |",
            "|---|---|---|---|---|---|",
        ]
        loo = self.leave_one_out.set_index("member")
        for _, r in self.members.iterrows():
            m = r["member"]
            if m in loo.index:
                delta = f"{loo.loc[m, 'delta']:+.4f}"
                verdict = str(loo.loc[m, "verdict"])
            else:
                delta, verdict = "—", "—"
            weight = "—" if m == "<ensemble>" else f"{r['weight']:.3f}"
            out.append(
                f"| {m} | {r['score']:.4f} | [{r['score_lo']:.4f}, {r['score_hi']:.4f}] | "
                f"{weight} | {delta} | {verdict} |"
            )
        if self.findings:
            out += ["", "### Findings", ""]
            for f in self.findings[:max_rows]:
                out.append(f"- **{f.severity}** `{f.kind}` — {f.message}")
        return "\n".join(out) + "\n"

    def to_dict(self) -> dict[str, Any]:
        def frame(df: pd.DataFrame | None) -> list[dict[str, Any]] | None:
            if df is None:
                return None
            return [_jsonable(r) for r in df.to_dict(orient="records")]

        return _jsonable(
            {
                "task": self.task,
                "metric": self.metric,
                "combine": self.combine,
                "n": self.n,
                "confidence": self.confidence,
                "n_bootstrap": self.n_bootstrap,
                "gain": self.gain,
                "diversity": self.diversity,
                "decomposition": self.decomposition,
                "members": frame(self.members),
                "pairwise": frame(self.pairwise),
                "coincident": frame(self.coincident),
                "leave_one_out": frame(self.leave_one_out),
                "findings": [f.to_dict() for f in self.findings],
            }
        )

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    # ------------------------------------------------------------------ plot
    def plot(self, axes: Any = None, *, measure: str | None = None) -> Any:
        """Diversity heatmap and leave-one-out bars (``matplotlib`` needed)."""
        import matplotlib.pyplot as plt

        if measure is None:
            measure = "q" if self.task == "classification" else "residual_corr"
        if axes is None:
            _, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        ax_h, ax_b = axes
        mat = self.diversity_matrix(measure)
        im = ax_h.imshow(mat.to_numpy(dtype=float), vmin=-1, vmax=1, cmap="RdBu_r")
        names = list(mat.index)
        ax_h.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
        ax_h.set_yticks(range(len(names)), names, fontsize=8)
        ax_h.set_title(f"pairwise {measure}")
        plt.colorbar(im, ax=ax_h, fraction=0.046)
        loo = self.leave_one_out
        y = np.arange(len(loo))
        colors = {"helps": "C2", "harmful": "C3", "redundant": "C7", "unclear": "C0"}
        ax_b.barh(y, loo["delta"], color=[colors.get(v, "C0") for v in loo["verdict"]])
        ax_b.errorbar(
            loo["delta"],
            y,
            xerr=[loo["delta"] - loo["delta_lo"], loo["delta_hi"] - loo["delta"]],
            fmt="none",
            ecolor="0.2",
            lw=1,
        )
        ax_b.axvline(0, color="0.2", lw=1)
        ax_b.set_yticks(y, loo["member"], fontsize=8)
        ax_b.set_xlabel(f"loss change when removed ({self.metric}; > 0 = member helps)")
        ax_b.set_title("leave one member out")
        return axes


# --------------------------------------------------------------------------- #
# Analyzer
# --------------------------------------------------------------------------- #


class EnsembleAudit:
    """Diversity and contribution audit for an ensemble's member predictions.

    Parameters
    ----------
    task : {"auto", "classification", "regression"}
        ``"auto"`` treats float targets with many distinct values as regression.
    metric : str, optional
        Classification: ``"accuracy"`` (default), ``"log_loss"`` or ``"brier"``
        (the last two need every member to give probabilities). Regression:
        ``"mse"`` (default) or ``"mae"``.
    weights : mapping or sequence of float, optional
        Member weights for the combination (normalised). Default equal.
    classes : sequence, optional
        Class order of ``(n, k)`` probability members (default: sorted unique
        labels of ``y_true``). For 1-D probabilities the positive class is
        ``classes[1]``.
    n_bootstrap : int
        Paired row-bootstrap replicates.
    confidence : float
        Confidence level of the intervals.
    alpha : float
        Significance level for findings (leave-one-out p-values BH-adjusted).
    rel_tolerance : float
        A member is ``redundant`` when the ensemble loss without it stays
        within ``rel_tolerance x`` ensemble loss (CI inside the band).
    duplicate_threshold : float
        Classification: pairs whose predicted labels differ on fewer than this
        share of rows are near duplicates. Regression: pairs whose residual
        correlation exceeds ``1 - duplicate_threshold``.
    random_state : int, optional
    """

    def __init__(
        self,
        task: str = "auto",
        *,
        metric: str | None = None,
        weights: Mapping[str, float] | Sequence[float] | None = None,
        classes: Sequence[Any] | None = None,
        n_bootstrap: int = 1000,
        confidence: float = 0.95,
        alpha: float = 0.05,
        rel_tolerance: float = 0.01,
        duplicate_threshold: float = 0.01,
        random_state: int | None = 0,
    ) -> None:
        if task not in ("auto", "classification", "regression"):
            raise ValueError("task must be 'auto', 'classification' or 'regression'")
        if metric is not None and metric not in _CLASSIFICATION_METRICS + _REGRESSION_METRICS:
            raise ValueError(f"unknown metric {metric!r}")
        if n_bootstrap < 50:
            raise ValueError("n_bootstrap must be at least 50")
        if not 0 < confidence < 1:
            raise ValueError("confidence must be in (0, 1)")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if rel_tolerance < 0 or not 0 <= duplicate_threshold < 1:
            raise ValueError("rel_tolerance must be >= 0 and duplicate_threshold in [0, 1)")
        self.task = task
        self.metric = metric
        self.weights = weights
        self.classes = classes
        self.n_bootstrap = int(n_bootstrap)
        self.confidence = float(confidence)
        self.alpha = float(alpha)
        self.rel_tolerance = float(rel_tolerance)
        self.duplicate_threshold = float(duplicate_threshold)
        self.random_state = random_state

    # ----------------------------------------------------------------- input
    @staticmethod
    def _members(members: Any) -> dict[str, np.ndarray]:
        if isinstance(members, pd.DataFrame):
            out = {str(c): members[c].to_numpy() for c in members.columns}
        elif isinstance(members, Mapping):
            out = {str(k): np.asarray(v) for k, v in members.items()}
        elif isinstance(members, np.ndarray) and members.ndim == 2:
            out = {f"m{i}": members[:, i] for i in range(members.shape[1])}
        elif isinstance(members, Sequence) and not isinstance(members, str):
            out = {f"m{i}": np.asarray(v) for i, v in enumerate(members)}
        else:
            raise TypeError("members must be a dict, DataFrame, 2-D array or list of arrays")
        if len(out) < 2:
            raise ValueError("an ensemble audit needs at least two members")
        lengths = {v.shape[0] if v.ndim else -1 for v in out.values()}
        if len(lengths) != 1 or -1 in lengths:
            raise ValueError("all members must have one prediction per row")
        return out

    def _weights(self, names: list[str]) -> np.ndarray:
        if self.weights is None:
            w = np.ones(len(names))
        elif isinstance(self.weights, Mapping):
            missing = set(names) - {str(k) for k in self.weights}
            if missing:
                raise ValueError(f"weights missing for members: {sorted(missing)}")
            w = np.array([float(self.weights[n]) for n in names])
        else:
            w = np.asarray(self.weights, dtype=float)
            if w.shape != (len(names),):
                raise ValueError("weights must have one entry per member")
        if np.any(~np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("weights must be finite, non-negative and not all zero")
        return w / w.sum()

    @staticmethod
    def _is_regression(y: np.ndarray) -> bool:
        if y.dtype.kind not in "fc":
            return False
        finite = y[np.isfinite(y)]
        if finite.size and np.all(finite == np.round(finite)) and np.unique(finite).size <= 20:
            return False
        return True

    # ------------------------------------------------------------------- fit
    def fit(self, y_true: Any, members: Any) -> EnsembleReport:
        """Audit member predictions against ``y_true``.

        Parameters
        ----------
        y_true : array-like, shape (n,)
        members : dict / DataFrame / 2-D array / list
            Member predictions: labels, 1-D positive-class probabilities,
            ``(n, k)`` probability matrices (dict or list only) or regression
            predictions.
        """
        y = np.asarray(y_true)
        if y.ndim != 1 or y.size < 10:
            raise ValueError("y_true must be 1-D with at least 10 rows")
        preds = self._members(members)
        if next(iter(preds.values())).shape[0] != y.size:
            raise ValueError("members and y_true have different lengths")
        task = self.task
        if task == "auto":
            task = "regression" if self._is_regression(y) else "classification"
        names = list(preds)
        w = self._weights(names)
        rng = np.random.default_rng(self.random_state)
        if task == "regression":
            return self._fit_regression(y.astype(float), preds, names, w, rng)
        return self._fit_classification(y, preds, names, w, rng)

    # -------------------------------------------------------- classification
    def _class_inputs(
        self, y: np.ndarray, preds: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray | None]]:
        if pd.isna(pd.Series(y, dtype=object)).any():
            raise ValueError("y_true contains missing values")
        if self.classes is not None:
            classes = np.asarray(list(self.classes), dtype=object)
        else:
            classes = np.asarray(sorted(pd.unique(pd.Series(y, dtype=object))), dtype=object)
        index = {c: i for i, c in enumerate(classes.tolist())}
        k = classes.size

        def encode(v: np.ndarray, what: str) -> np.ndarray:
            try:
                return np.array([index[x] for x in v.tolist()], dtype=int)
            except KeyError as e:
                raise ValueError(f"{what} contains label {e.args[0]!r} not in classes") from None

        yi = encode(y, "y_true")
        labels: dict[str, np.ndarray] = {}
        probas: dict[str, np.ndarray | None] = {}
        for name, p in preds.items():
            if p.ndim == 2:
                if p.shape[1] != k:
                    raise ValueError(f"member {name!r} has {p.shape[1]} columns, expected {k}")
                pr = p.astype(float)
            elif p.dtype.kind == "f" and k == 2 and np.all((p >= 0) & (p <= 1)):
                if np.all(np.isin(p, (0.0, 1.0))) and set(index) == {0, 1}:
                    pr = None  # 0/1 floats: treat as labels
                else:
                    pr = np.column_stack([1 - p, p]).astype(float)
            else:
                pr = None
            if pr is not None:
                if np.any(~np.isfinite(pr)) or np.any(pr < 0):
                    raise ValueError(f"member {name!r} has invalid probabilities")
                s = pr.sum(axis=1, keepdims=True)
                if np.any(np.abs(s - 1) > 1e-3):
                    raise ValueError(f"member {name!r} probabilities do not sum to 1")
                pr = pr / s
                labels[name] = np.argmax(pr, axis=1)
            else:
                labels[name] = encode(p.astype(object) if p.dtype.kind == "f" else p, name)
            probas[name] = pr
        return classes, yi, labels, probas

    def _fit_classification(
        self,
        y: np.ndarray,
        preds: dict[str, np.ndarray],
        names: list[str],
        w: np.ndarray,
        rng: np.random.Generator,
    ) -> EnsembleReport:
        classes, yi, labels, probas = self._class_inputs(y, preds)
        n, m, k = yi.size, len(names), classes.size
        soft = all(p is not None for p in probas.values())
        metric = self.metric or "accuracy"
        if metric not in _CLASSIFICATION_METRICS:
            raise ValueError(f"metric {metric!r} is not a classification metric")
        if metric != "accuracy" and not soft:
            raise ValueError(f"metric {metric!r} needs probabilities from every member")
        onehot = np.eye(k)[yi]

        def combine(idx: list[int]) -> tuple[np.ndarray, np.ndarray | None]:
            ww = _renorm(w, idx)
            if soft:
                pr = sum(ww[j] * probas[names[i]] for j, i in enumerate(idx))
                return np.argmax(pr, axis=1), pr
            votes = np.zeros((n, k))
            for j, i in enumerate(idx):
                votes[np.arange(n), labels[names[i]]] += ww[j]
            # ties go to the lowest class index (np.argmax picks the first maximum)
            return np.argmax(votes, axis=1), None

        def row_loss(lab: np.ndarray, pr: np.ndarray | None) -> np.ndarray:
            if metric == "accuracy":
                return (lab != yi).astype(float)
            if metric == "log_loss":
                return -np.log(np.clip(pr[np.arange(n), yi], _EPS, None))
            return np.sum((pr - onehot) ** 2, axis=1)

        all_idx = list(range(m))
        ens_lab, ens_pr = combine(all_idx)
        member_loss = np.column_stack([row_loss(labels[nm], probas[nm]) for nm in names])  # (n, M)
        ens_loss = row_loss(ens_lab, ens_pr)
        loo_loss = np.column_stack(
            [row_loss(*combine([j for j in all_idx if j != i])) for i in all_idx]
        )
        correct = np.column_stack([labels[nm] == yi for nm in names])

        boot = self._bootstrap(np.column_stack([member_loss, ens_loss, loo_loss]), n, rng)
        report = self._assemble(
            task="classification",
            metric=metric,
            combine=("soft average" if soft else "plurality vote"),
            names=names,
            w=w,
            member_loss=member_loss,
            ens_loss=ens_loss,
            loo_loss=loo_loss,
            boot=boot,
        )
        # extras for classification
        acc = correct.mean(axis=0)
        report.members["accuracy"] = list(acc) + [float((ens_lab == yi).mean())]
        if soft:
            ll = [
                float(np.mean(-np.log(np.clip(probas[nm][np.arange(n), yi], _EPS, None))))
                for nm in names
            ]
            ll.append(float(np.mean(-np.log(np.clip(ens_pr[np.arange(n), yi], _EPS, None)))))
            report.members["log_loss"] = ll
        rows = []
        from sklearn.metrics import cohen_kappa_score

        for i in range(m):
            for j in range(i + 1, m):
                d = pairwise_oracle_diversity(correct[:, i], correct[:, j])
                la, lb = labels[names[i]], labels[names[j]]
                d["label_disagreement"] = float(np.mean(la != lb))
                if np.unique(np.concatenate([la, lb])).size > 1:
                    d["kappa"] = float(cohen_kappa_score(la, lb))
                else:
                    d["kappa"] = float("nan")
                rows.append({"a": names[i], "b": names[j], **d})
        report.pairwise = pd.DataFrame(rows)
        lcount = correct.sum(axis=1)
        pbar = float(acc.mean())
        kw = float(np.mean(lcount * (m - lcount)) / m**2)
        denom = (m - 1) * pbar * (1 - pbar)
        report.diversity = {
            "oracle_accuracy": float(np.mean(lcount > 0)),
            "all_wrong": float(np.mean(lcount == 0)),
            "mean_disagreement": float(report.pairwise["disagreement"].mean()),
            "mean_q": (
                float(np.nanmean(report.pairwise["q"]))
                if report.pairwise["q"].notna().any()
                else float("nan")
            ),
            "mean_double_fault": float(report.pairwise["double_fault"].mean()),
            "kohavi_wolpert_variance": kw,
            "entropy": float(np.mean(np.minimum(lcount, m - lcount)) / (m - math.ceil(m / 2))),
            "interrater_kappa": (
                (1 - np.mean(lcount * (m - lcount)) / (m * denom)) if denom > 0 else float("nan")
            ),
        }
        report.coincident = coincident_failures(correct)
        if soft:
            stack = np.stack([probas[nm] for nm in names], axis=1)
            dec = ambiguity_decomposition(onehot, stack, w)
            report.decomposition = {"loss": "brier", **dec}
        report.findings += self._class_findings(report, m)
        report.findings.sort(key=lambda f: {"error": 0, "warning": 1, "info": 2}[f.severity])
        return report

    def _class_findings(self, report: EnsembleReport, m: int) -> list[EnsembleFinding]:
        out: list[EnsembleFinding] = []
        for _, r in report.pairwise.iterrows():
            if r["label_disagreement"] < self.duplicate_threshold:
                out.append(
                    EnsembleFinding(
                        "warning",
                        "near_duplicate",
                        f"{r['a']} and {r['b']} predict different labels on only "
                        f"{r['label_disagreement']:.2%} of rows — near copies of one model.",
                        [r["a"], r["b"]],
                        {"label_disagreement": r["label_disagreement"], "q": r["q"]},
                    )
                )
        cf = report.coincident
        last = cf.iloc[-1]
        if last["observed"] > 0 and np.isfinite(last["ratio"]) and last["ratio"] > 2:
            out.append(
                EnsembleFinding(
                    "info",
                    "shared_blind_spot",
                    f"All {m} members are wrong together on {last['observed']:.2%} of rows, "
                    f"{last['ratio']:.1f}x what independent members with the same accuracies "
                    f"would give ({last['expected']:.2%}) — their errors are correlated.",
                    detail={"observed": last["observed"], "expected": last["expected"]},
                )
            )
        return out

    # ------------------------------------------------------------ regression
    def _fit_regression(
        self,
        y: np.ndarray,
        preds: dict[str, np.ndarray],
        names: list[str],
        w: np.ndarray,
        rng: np.random.Generator,
    ) -> EnsembleReport:
        metric = self.metric or "mse"
        if metric not in _REGRESSION_METRICS:
            raise ValueError(f"metric {metric!r} is not a regression metric")
        if not np.all(np.isfinite(y)):
            raise ValueError("y_true contains non-finite values")
        f = np.column_stack([np.asarray(preds[nm], dtype=float).ravel() for nm in names])
        if f.shape[0] != y.size:
            raise ValueError("regression members must be 1-D")
        if not np.all(np.isfinite(f)):
            raise ValueError("member predictions contain non-finite values")
        n, m = f.shape

        def loss(pred: np.ndarray) -> np.ndarray:
            r = pred - y
            return r**2 if metric == "mse" else np.abs(r)

        def combine(idx: list[int]) -> np.ndarray:
            ww = _renorm(w, idx)
            return f[:, idx] @ ww

        all_idx = list(range(m))
        ens = combine(all_idx)
        member_loss = np.column_stack([loss(f[:, i]) for i in all_idx])
        ens_loss = loss(ens)
        loo_loss = np.column_stack([loss(combine([j for j in all_idx if j != i])) for i in all_idx])
        boot = self._bootstrap(np.column_stack([member_loss, ens_loss, loo_loss]), n, rng)
        report = self._assemble(
            task="regression",
            metric=metric,
            combine="weighted mean" if self.weights is not None else "mean",
            names=names,
            w=w,
            member_loss=member_loss,
            ens_loss=ens_loss,
            loo_loss=loo_loss,
            boot=boot,
        )
        resid = f - y[:, None]
        report.members["mse"] = list(np.mean(resid**2, axis=0)) + [float(np.mean((ens - y) ** 2))]
        report.members["mae"] = list(np.mean(np.abs(resid), axis=0)) + [
            float(np.mean(np.abs(ens - y)))
        ]
        report.members["bias"] = list(resid.mean(axis=0)) + [float(np.mean(ens - y))]
        rows = []
        sd = resid.std(axis=0)
        for i in range(m):
            for j in range(i + 1, m):
                if sd[i] > 0 and sd[j] > 0:
                    rc = float(np.corrcoef(resid[:, i], resid[:, j])[0, 1])
                else:
                    rc = float("nan")
                rows.append(
                    {
                        "a": names[i],
                        "b": names[j],
                        "residual_corr": rc,
                        "mean_abs_diff": float(np.mean(np.abs(f[:, i] - f[:, j]))),
                        "cross_moment": float(np.mean(resid[:, i] * resid[:, j])),
                    }
                )
        report.pairwise = pd.DataFrame(rows)
        rcs = report.pairwise["residual_corr"]
        report.diversity = {
            "mean_residual_corr": float(np.nanmean(rcs)) if rcs.notna().any() else float("nan"),
            "min_residual_corr": float(np.nanmin(rcs)) if rcs.notna().any() else float("nan"),
            "oracle_mse": float(np.mean(np.min(resid**2, axis=1))),
        }
        dec = ambiguity_decomposition(y, f, w)
        second = resid.T @ resid / n  # (M, M) E[r_i r_j]
        diag = float(np.sum(w**2 * np.diag(second)))
        cross = float(w @ second @ w - diag)
        report.decomposition = {
            "loss": "mse",
            **dec,
            "own_error_term": diag,
            "cross_error_term": cross,
            "cross_share": cross / dec["ensemble_error"] if dec["ensemble_error"] > 0 else None,
        }
        for _, r in report.pairwise.iterrows():
            if (
                np.isfinite(r["residual_corr"])
                and r["residual_corr"] > 1 - self.duplicate_threshold
            ):
                report.findings.append(
                    EnsembleFinding(
                        "warning",
                        "near_duplicate",
                        f"{r['a']} and {r['b']} have residual correlation "
                        f"{r['residual_corr']:.3f} — near copies of one model.",
                        [r["a"], r["b"]],
                        {"residual_corr": r["residual_corr"]},
                    )
                )
        report.findings.sort(key=lambda f: {"error": 0, "warning": 1, "info": 2}[f.severity])
        return report

    # ---------------------------------------------------------------- shared
    def _bootstrap(self, losses: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        """Bootstrap means of each loss column, paired across columns: (B, cols)."""
        out = np.empty((self.n_bootstrap, losses.shape[1]))
        chunk = max(1, min(self.n_bootstrap, int(2e7 // max(n, 1))))
        p = np.full(n, 1.0 / n)
        for s in range(0, self.n_bootstrap, chunk):
            b = min(chunk, self.n_bootstrap - s)
            counts = rng.multinomial(n, p, size=b).astype(float)
            out[s : s + b] = counts @ losses / n
        return out

    def _assemble(
        self,
        *,
        task: str,
        metric: str,
        combine: str,
        names: list[str],
        w: np.ndarray,
        member_loss: np.ndarray,
        ens_loss: np.ndarray,
        loo_loss: np.ndarray,
        boot: np.ndarray,
    ) -> EnsembleReport:
        m = len(names)
        n = ens_loss.size
        a = (1 - self.confidence) / 2
        to_score = (lambda x: 1 - x) if metric == "accuracy" else (lambda x: x)
        bm, be, bl = boot[:, :m], boot[:, m], boot[:, m + 1 :]
        mean_member = member_loss.mean(axis=0)
        mean_ens = float(ens_loss.mean())

        rows = []
        for i, nm in enumerate(names):
            lo, hi = np.quantile(to_score(bm[:, i]), [a, 1 - a])
            d = bm[:, i] - be
            glo, ghi = np.quantile(d, [a, 1 - a])
            rows.append(
                {
                    "member": nm,
                    "weight": float(w[i]),
                    "score": float(to_score(mean_member[i])),
                    "score_lo": float(min(lo, hi)),
                    "score_hi": float(max(lo, hi)),
                    "loss": float(mean_member[i]),
                    "ensemble_gain": float(mean_member[i] - mean_ens),
                    "gain_lo": float(glo),
                    "gain_hi": float(ghi),
                    "gain_p": _boot_p(d),
                }
            )
        lo, hi = np.quantile(to_score(be), [a, 1 - a])
        rows.append(
            {
                "member": "<ensemble>",
                "weight": 1.0,
                "score": float(to_score(mean_ens)),
                "score_lo": float(min(lo, hi)),
                "score_hi": float(max(lo, hi)),
                "loss": mean_ens,
                "ensemble_gain": 0.0,
                "gain_lo": 0.0,
                "gain_hi": 0.0,
                "gain_p": float("nan"),
            }
        )
        members = pd.DataFrame(rows)

        best = int(np.argmin(mean_member))
        d_best = bm.min(axis=1) - be  # best member re-selected per replicate
        glo, ghi = np.quantile(d_best, [a, 1 - a])
        gain = {
            "ensemble": float(to_score(mean_ens)),
            "best_member": names[best],
            "best_member_score": float(to_score(mean_member[best])),
            "gain": float(mean_member[best] - mean_ens),
            "gain_lo": float(glo),
            "gain_hi": float(ghi),
            "p_value": _boot_p(d_best),
            "p_member_best": float(np.mean(d_best < 0)),
        }

        tol = self.rel_tolerance * max(mean_ens, _EPS)
        loo_rows = []
        for i, nm in enumerate(names):
            d = bl[:, i] - be
            dlo, dhi = np.quantile(d, [a, 1 - a])
            loo_rows.append(
                {
                    "member": nm,
                    "loss_without": float(loo_loss[:, i].mean()),
                    "score_without": float(to_score(loo_loss[:, i].mean())),
                    "delta": float(loo_loss[:, i].mean() - mean_ens),
                    "delta_lo": float(dlo),
                    "delta_hi": float(dhi),
                    "p_value": _boot_p(d),
                    "tolerance": tol,
                }
            )
        loo = pd.DataFrame(loo_rows)
        loo["q_value"] = _bh(loo["p_value"].to_numpy())
        verdicts = []
        for _, r in loo.iterrows():
            sig = r["q_value"] <= self.alpha
            if sig and r["delta"] < 0:
                verdicts.append("harmful")
            elif sig and r["delta"] > 0:
                verdicts.append("helps")
            elif r["delta_lo"] >= -tol and r["delta_hi"] <= tol:
                verdicts.append("redundant")
            else:
                verdicts.append("unclear")
        loo["verdict"] = verdicts

        findings: list[EnsembleFinding] = []
        if gain["p_value"] <= self.alpha and gain["gain"] < 0:
            findings.append(
                EnsembleFinding(
                    "error",
                    "worse_than_best",
                    f"The ensemble ({metric} {gain['ensemble']:.4f}) is significantly worse than "
                    f"its best member {names[best]} ({gain['best_member_score']:.4f}); serve "
                    "the member or fix the weights.",
                    [names[best]],
                    {k: gain[k] for k in ("gain", "gain_lo", "gain_hi", "p_value")},
                )
            )
        elif not (gain["p_value"] <= self.alpha and gain["gain"] > 0):
            findings.append(
                EnsembleFinding(
                    "warning",
                    "no_gain",
                    f"The ensemble is not significantly better than its best member "
                    f"{names[best]} (loss reduction {gain['gain']:+.4f} "
                    f"[{gain['gain_lo']:+.4f}, {gain['gain_hi']:+.4f}], p={gain['p_value']:.3g}).",
                    [names[best]],
                    {k: gain[k] for k in ("gain", "gain_lo", "gain_hi", "p_value")},
                )
            )
        for _, r in loo.iterrows():
            if r["verdict"] == "harmful":
                findings.append(
                    EnsembleFinding(
                        "warning",
                        "harmful_member",
                        f"Dropping {r['member']} improves the ensemble: {metric} "
                        f"{to_score(mean_ens):.4f} -> {r['score_without']:.4f} "
                        f"(q={r['q_value']:.3g}).",
                        [r["member"]],
                        {"delta": r["delta"], "q_value": r["q_value"]},
                    )
                )
            elif r["verdict"] == "redundant":
                findings.append(
                    EnsembleFinding(
                        "info",
                        "redundant_member",
                        f"Dropping {r['member']} changes the ensemble loss by {r['delta']:+.4f} "
                        f"[{r['delta_lo']:+.4f}, {r['delta_hi']:+.4f}], inside ±{tol:.4g}; "
                        "it can be removed at no measurable cost.",
                        [r["member"]],
                        {"delta": r["delta"], "tolerance": tol},
                    )
                )
        return EnsembleReport(
            task=task,
            metric=metric,
            combine=combine,
            members=members,
            gain=gain,
            pairwise=pd.DataFrame(),
            diversity={},
            coincident=None,
            leave_one_out=loo,
            decomposition=None,
            findings=findings,
            n=n,
            confidence=self.confidence,
            n_bootstrap=self.n_bootstrap,
        )
