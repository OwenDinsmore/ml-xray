"""Prediction churn between two model versions scored on the same rows.

Retraining or swapping a model changes individual predictions even when the
headline metric barely moves. Downstream users notice those flips: a customer
whose loan was approved yesterday is rejected today, a ticket routed to team A
is now routed to team B. :class:`PredictionChurn` answers, for a classifier
``baseline`` (version A) and ``candidate`` (version B) evaluated on the same
rows:

- **How much churn?** Flip rate (share of rows whose predicted label changed)
  with a Wilson confidence interval.
- **Is the churn good or bad?** With ``y_true``: *fixes* (A wrong, B right),
  *negative flips* (A right, B wrong; the "negative flip rate" of
  positive-congruent training), and *wrong-to-wrong* flips. The accuracy change
  is tested with an exact McNemar test on the discordant pairs, with a
  paired-difference (Newcombe-style Wald) confidence interval.
- **Is it one-directional?** For each unordered pair of classes ``{i, j}``, the
  ``i -> j`` vs ``j -> i`` flip counts are compared with an exact two-sided
  binomial test (Benjamini-Hochberg across pairs). A systematic shift means the
  new model moved a decision boundary, not just noise.
- **Where is it?** With features ``X``, every (binned) feature level is tested
  for a flip rate (and negative-flip rate) above the rest of the data with a
  one-sided Fisher exact test, BH-corrected across all levels tested.
- **Score churn.** With probabilities for both models: mean absolute change in
  the probability of A's predicted class, Spearman rank agreement of the
  positive-class score (binary), and the share of flips that happened near the
  decision boundary for *both* models (low-margin "coin-flip" churn, which is
  expected) vs confident flips (which are not).

The tool never trains anything; it only inspects predictions.

Example
-------
>>> from ml_xray.churn import PredictionChurn
>>> report = PredictionChurn(max_flip_rate=0.05).fit(
...     pred_a, pred_b, y_true=y, X=X_eval, proba_a=pa, proba_b=pb
... )
>>> print(report.summary())
>>> report.slices.head()
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact, norm, spearmanr

from .slices.binning import discretize
from .slices.metrics import benjamini_hochberg

__all__ = ["PredictionChurn", "ChurnReport", "ChurnFinding", "wilson_interval"]


def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion ``k / n``."""
    if n <= 0:
        return (float("nan"), float("nan"))
    z = float(norm.ppf(0.5 + confidence / 2))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return (float(lo), float(hi))


def _bh_qvalues(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, dtype=float)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.minimum(ranked, 1.0)
    return q


@dataclass
class ChurnFinding:
    """One issue surfaced by :class:`PredictionChurn`.

    ``severity`` is ``"error"`` for issues that fail the :attr:`ChurnReport.ok`
    gate and ``"warning"`` for issues worth a look that don't.
    """

    kind: str
    severity: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "message": self.message,
            "details": _jsonable(self.details),
        }


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


@dataclass
class ChurnReport:
    """Result of :meth:`PredictionChurn.fit`.

    Attributes
    ----------
    n : int
        Rows compared.
    n_flips : int
        Rows whose predicted label differs between baseline and candidate.
    flip_rate, flip_rate_ci : float, tuple
        ``n_flips / n`` with its Wilson interval.
    outcomes : dict or None
        With ``y_true``: counts of ``both_right``, ``both_wrong_same``,
        ``fixed``, ``broken`` (negative flips), ``wrong_to_wrong``; plus
        ``accuracy_a``, ``accuracy_b``, ``accuracy_delta`` and its CI,
        ``negative_flip_rate`` (+ CI), ``fix_rate``, ``mcnemar_p`` (exact,
        two-sided) and ``broken_share_of_flips``.
    transitions : pandas.DataFrame
        Baseline-label x candidate-label count matrix.
    directional : pandas.DataFrame
        One row per unordered class pair with any flips: ``class_i``,
        ``class_j``, ``i_to_j``, ``j_to_i``, ``p_value``, ``q_value``,
        ``significant``.
    slices : pandas.DataFrame
        One row per tested feature level (empty without ``X``): ``feature``,
        ``level``, ``n``, ``flips``, ``flip_rate``, ``rest_flip_rate``,
        ``lift``, ``p_value``, ``q_value``, ``significant`` and, with
        ``y_true``, the same for negative flips (``nf_*``).
    score_churn : dict or None
        With both probability matrices: ``mean_abs_change`` (probability of
        baseline's predicted class), ``p90_abs_change``, ``spearman`` (binary
        positive-class scores), ``low_margin_flip_share`` and
        ``confident_flips``.
    findings : list of ChurnFinding
    """

    n: int
    n_flips: int
    flip_rate: float
    flip_rate_ci: tuple[float, float]
    classes: list[Any]
    transitions: pd.DataFrame
    directional: pd.DataFrame
    slices: pd.DataFrame
    outcomes: dict[str, Any] | None = None
    score_churn: dict[str, Any] | None = None
    findings: list[ChurnFinding] = field(default_factory=list)
    flip_mask: np.ndarray | None = field(default=None, repr=False)

    @property
    def ok(self) -> bool:
        """``True`` when no finding has ``severity == "error"``."""
        return not any(f.severity == "error" for f in self.findings)

    def flipped_rows(self) -> np.ndarray:
        """Positional indices of rows whose prediction changed."""
        if self.flip_mask is None:
            return np.zeros(0, dtype=int)
        return np.flatnonzero(self.flip_mask)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            {
                "n": self.n,
                "n_flips": self.n_flips,
                "flip_rate": self.flip_rate,
                "flip_rate_ci": list(self.flip_rate_ci),
                "classes": [str(c) for c in self.classes],
                "outcomes": self.outcomes,
                "score_churn": self.score_churn,
                "transitions": {
                    str(r): {str(c): int(v) for c, v in row.items()}
                    for r, row in self.transitions.iterrows()
                },
                "directional": self.directional.astype(object).to_dict(orient="records"),
                "slices": self.slices.astype(object).to_dict(orient="records"),
                "findings": [f.to_dict() for f in self.findings],
                "ok": self.ok,
            }
        )

    def to_json(self, **kwargs: Any) -> str:
        kwargs.setdefault("indent", 2)
        return json.dumps(self.to_dict(), default=str, **kwargs)

    def summary(self) -> str:
        lo, hi = self.flip_rate_ci
        lines = [
            f"Prediction churn: {self.n_flips}/{self.n} rows flipped "
            f"({self.flip_rate:.2%}, 95% CI {lo:.2%}-{hi:.2%})"
        ]
        o = self.outcomes
        if o is not None:
            dlo, dhi = o["accuracy_delta_ci"]
            lines.append(
                f"  accuracy {o['accuracy_a']:.4f} -> {o['accuracy_b']:.4f} "
                f"(delta {o['accuracy_delta']:+.4f}, CI {dlo:+.4f}..{dhi:+.4f}, "
                f"McNemar p={o['mcnemar_p']:.3g})"
            )
            lines.append(
                f"  fixed {o['fixed']}, broken (negative flips) {o['broken']}, "
                f"wrong->wrong {o['wrong_to_wrong']}; negative flip rate "
                f"{o['negative_flip_rate']:.2%}"
            )
        if self.score_churn is not None:
            s = self.score_churn
            sp = s.get("spearman")
            sp_txt = f", spearman {sp:.4f}" if sp is not None and np.isfinite(sp) else ""
            lines.append(
                f"  score churn: mean |dp| {s['mean_abs_change']:.4f}{sp_txt}; "
                f"{s['low_margin_flip_share']:.0%} of flips near both boundaries, "
                f"{s['confident_flips']} confident flips"
            )
        sig_dir = self.directional[self.directional["significant"].astype(bool)]
        for _, r in sig_dir.iterrows():
            lines.append(
                f"  one-way shift: {r['class_i']}->{r['class_j']} {r['i_to_j']} vs "
                f"{r['class_j']}->{r['class_i']} {r['j_to_i']} (q={r['q_value']:.3g})"
            )
        if len(self.slices):
            hot = self.slices[self.slices["significant"]].head(5)
            for _, r in hot.iterrows():
                lines.append(
                    f"  churn hotspot: {r['feature']}={r['level']} flip rate "
                    f"{r['flip_rate']:.2%} vs {r['rest_flip_rate']:.2%} (n={r['n']}, "
                    f"q={r['q_value']:.3g})"
                )
        if self.findings:
            lines.append("Findings:")
            lines.extend(f"  [{f.severity}] {f.message}" for f in self.findings)
        lines.append("OK" if self.ok else "NOT OK")
        return "\n".join(lines)


def _to_1d(x: Any, name: str) -> np.ndarray:
    arr = np.asarray(x.to_numpy() if hasattr(x, "to_numpy") else x, dtype=object)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    return arr


def _to_proba(p: Any, n: int, k: int, name: str) -> np.ndarray:
    arr = np.asarray(p.to_numpy() if hasattr(p, "to_numpy") else p, dtype=float)
    if arr.ndim == 1:
        if k > 2:
            raise ValueError(f"{name} is 1-D but there are {k} classes; pass an (n, k) matrix")
        arr = np.column_stack([1 - arr, arr])
    if arr.shape[0] != n:
        raise ValueError(f"{name} has {arr.shape[0]} rows, expected {n}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


class PredictionChurn:
    """Compare two classifiers' predictions on the same rows.

    Parameters
    ----------
    max_flip_rate : float, optional
        Flip rate above which churn is an ``error`` finding (``None`` disables).
        The gate uses the lower Wilson bound so a small sample doesn't fail it
        by chance.
    max_negative_flip_rate : float, optional
        Same for the negative flip rate (needs ``y_true``).
    alpha : float
        Significance level / FDR target for every test.
    confidence : float
        Confidence level for intervals.
    margin : float
        A flip is *low-margin* when both models' top-two probability gap is
        below this.
    n_bins, min_slice_size : int
        Numeric feature bins and the minimum rows per tested slice level.
    classes : sequence, optional
        Column order of the probability matrices. Defaults to the sorted union
        of labels seen.
    """

    def __init__(
        self,
        *,
        max_flip_rate: float | None = None,
        max_negative_flip_rate: float | None = None,
        alpha: float = 0.05,
        confidence: float = 0.95,
        margin: float = 0.1,
        n_bins: int = 4,
        min_slice_size: int = 30,
        classes: Sequence[Any] | None = None,
    ) -> None:
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if not 0 < confidence < 1:
            raise ValueError("confidence must be in (0, 1)")
        for nm, v in (
            ("max_flip_rate", max_flip_rate),
            ("max_negative_flip_rate", max_negative_flip_rate),
        ):
            if v is not None and not 0 <= v <= 1:
                raise ValueError(f"{nm} must be in [0, 1]")
        if margin < 0:
            raise ValueError("margin must be non-negative")
        if min_slice_size < 1:
            raise ValueError("min_slice_size must be >= 1")
        self.max_flip_rate = max_flip_rate
        self.max_negative_flip_rate = max_negative_flip_rate
        self.alpha = alpha
        self.confidence = confidence
        self.margin = margin
        self.n_bins = n_bins
        self.min_slice_size = min_slice_size
        self.classes = list(classes) if classes is not None else None

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        pred_a: Any,
        pred_b: Any,
        *,
        y_true: Any | None = None,
        X: pd.DataFrame | None = None,
        proba_a: Any | None = None,
        proba_b: Any | None = None,
    ) -> ChurnReport:
        """Compare baseline ``pred_a`` with candidate ``pred_b``.

        Returns a :class:`ChurnReport`.
        """
        a = _to_1d(pred_a, "pred_a")
        b = _to_1d(pred_b, "pred_b")
        n = a.size
        if b.size != n:
            raise ValueError(f"pred_a has {n} rows but pred_b has {b.size}")
        if n == 0:
            raise ValueError("no rows to compare")
        if pd.isna(a).any() or pd.isna(b).any():
            raise ValueError("predictions contain missing values")
        y = None
        if y_true is not None:
            y = _to_1d(y_true, "y_true")
            if y.size != n:
                raise ValueError(f"y_true has {y.size} rows, expected {n}")
            if pd.isna(y).any():
                raise ValueError("y_true contains missing values")
        if (proba_a is None) != (proba_b is None):
            raise ValueError("pass both proba_a and proba_b, or neither")

        seen = set(a.tolist()) | set(b.tolist()) | (set(y.tolist()) if y is not None else set())
        if self.classes is not None:
            classes = list(self.classes)
            missing = seen - set(classes)
            if missing:
                raise ValueError(f"labels not in classes: {sorted(map(str, missing))}")
        else:
            try:
                classes = sorted(seen)
            except TypeError:
                classes = sorted(seen, key=str)

        flip = a != b
        flip = flip.astype(bool)
        n_flips = int(flip.sum())
        report = ChurnReport(
            n=n,
            n_flips=n_flips,
            flip_rate=n_flips / n,
            flip_rate_ci=wilson_interval(n_flips, n, self.confidence),
            classes=classes,
            transitions=self._transitions(a, b, classes),
            directional=self._directional(a, b, classes),
            slices=pd.DataFrame(),
            flip_mask=flip,
        )
        broken = None
        if y is not None:
            report.outcomes, broken = self._outcomes(a, b, y)
        if X is not None:
            report.slices = self._slices(X, flip, broken)
        if proba_a is not None:
            report.score_churn = self._score_churn(a, b, flip, proba_a, proba_b, classes)
        report.findings = self._findings(report)
        return report

    # ------------------------------------------------------------- pieces
    @staticmethod
    def _transitions(a: np.ndarray, b: np.ndarray, classes: list[Any]) -> pd.DataFrame:
        idx = {c: i for i, c in enumerate(classes)}
        m = np.zeros((len(classes), len(classes)), dtype=int)
        np.add.at(m, ([idx[v] for v in a], [idx[v] for v in b]), 1)
        out = pd.DataFrame(m, index=classes, columns=classes)
        out.index.name = "baseline"
        out.columns.name = "candidate"
        return out

    def _directional(self, a: np.ndarray, b: np.ndarray, classes: list[Any]) -> pd.DataFrame:
        t = self._transitions(a, b, classes).to_numpy()
        rows = []
        for i in range(len(classes)):
            for j in range(i + 1, len(classes)):
                ij, ji = int(t[i, j]), int(t[j, i])
                if ij + ji == 0:
                    continue
                p = float(binomtest(ij, ij + ji, 0.5).pvalue)
                rows.append(
                    {
                        "class_i": classes[i],
                        "class_j": classes[j],
                        "i_to_j": ij,
                        "j_to_i": ji,
                        "p_value": p,
                    }
                )
        cols = ["class_i", "class_j", "i_to_j", "j_to_i", "p_value", "q_value", "significant"]
        if not rows:
            return pd.DataFrame(columns=cols).astype({"significant": bool})
        df = pd.DataFrame(rows)
        df["q_value"] = _bh_qvalues(df["p_value"].to_numpy())
        df["significant"] = benjamini_hochberg(df["p_value"].to_numpy(), self.alpha)
        # Orient each row so class_i -> class_j is the dominant direction.
        swap = df["j_to_i"] > df["i_to_j"]
        df.loc[swap, ["class_i", "class_j"]] = df.loc[swap, ["class_j", "class_i"]].to_numpy()
        df.loc[swap, ["i_to_j", "j_to_i"]] = df.loc[swap, ["j_to_i", "i_to_j"]].to_numpy()
        return df.sort_values(["significant", "p_value"], ascending=[False, True]).reset_index(
            drop=True
        )[cols]

    def _outcomes(
        self, a: np.ndarray, b: np.ndarray, y: np.ndarray
    ) -> tuple[dict[str, Any], np.ndarray]:
        n = y.size
        ra, rb = a == y, b == y
        flip = a != b
        fixed = int((~ra & rb).sum())
        broken_mask = ra & ~rb
        broken = int(broken_mask.sum())
        both_right = int((ra & rb).sum())
        w2w = int((~ra & ~rb & flip).sum())
        both_wrong_same = int((~ra & ~rb & ~flip).sum())
        disc = fixed + broken
        mcnemar_p = float(binomtest(fixed, disc, 0.5).pvalue) if disc else 1.0
        acc_a, acc_b = float(ra.mean()), float(rb.mean())
        delta = acc_b - acc_a
        # Wald interval for a paired difference in proportions.
        var = ((fixed + broken) / n - delta**2) / n
        z = float(norm.ppf(0.5 + self.confidence / 2))
        half = z * np.sqrt(max(var, 0.0))
        out = {
            "both_right": both_right,
            "both_wrong_same": both_wrong_same,
            "fixed": fixed,
            "broken": broken,
            "wrong_to_wrong": w2w,
            "accuracy_a": acc_a,
            "accuracy_b": acc_b,
            "accuracy_delta": delta,
            "accuracy_delta_ci": (delta - half, delta + half),
            "negative_flip_rate": broken / n,
            "negative_flip_rate_ci": wilson_interval(broken, n, self.confidence),
            "fix_rate": fixed / n,
            "mcnemar_p": mcnemar_p,
            "broken_share_of_flips": broken / int(flip.sum()) if flip.any() else float("nan"),
        }
        return out, broken_mask

    def _slices(self, X: pd.DataFrame, flip: np.ndarray, broken: np.ndarray | None) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        if len(X) != flip.size:
            raise ValueError(f"X has {len(X)} rows, expected {flip.size}")
        if X.columns.duplicated().any():
            raise ValueError("X has duplicate column names")
        binned = discretize(
            X.reset_index(drop=True), n_bins=self.n_bins, rare_min_count=self.min_slice_size
        )
        rows = []
        n = flip.size
        tot_f = int(flip.sum())
        tot_b = int(broken.sum()) if broken is not None else 0
        for col in binned.columns:
            vals = binned[col].astype(str).to_numpy()
            for level in pd.unique(vals):
                m = vals == level
                k = int(m.sum())
                if k < self.min_slice_size or k == n:
                    continue
                f_in = int(flip[m].sum())
                f_out = tot_f - f_in
                rest = n - k
                p = float(
                    fisher_exact(
                        [[f_in, k - f_in], [f_out, rest - f_out]], alternative="greater"
                    ).pvalue
                )
                row = {
                    "feature": str(col),
                    "level": level,
                    "n": k,
                    "flips": f_in,
                    "flip_rate": f_in / k,
                    "rest_flip_rate": f_out / rest,
                    "lift": (f_in / k) / (f_out / rest) if f_out else float("inf"),
                    "p_value": p,
                }
                if broken is not None:
                    b_in = int(broken[m].sum())
                    b_out = tot_b - b_in
                    row.update(
                        {
                            "nf": b_in,
                            "nf_rate": b_in / k,
                            "rest_nf_rate": b_out / rest,
                            "nf_p_value": float(
                                fisher_exact(
                                    [[b_in, k - b_in], [b_out, rest - b_out]], alternative="greater"
                                ).pvalue
                            ),
                        }
                    )
                rows.append(row)
        if not rows:
            return pd.DataFrame(
                columns=["feature", "level", "n", "flips", "flip_rate", "rest_flip_rate"]
                + ["lift", "p_value", "q_value", "significant"]
            )
        df = pd.DataFrame(rows)
        if tot_f:
            df["q_value"] = _bh_qvalues(df["p_value"].to_numpy())
            df["significant"] = benjamini_hochberg(df["p_value"].to_numpy(), self.alpha)
        else:
            df["q_value"] = 1.0
            df["significant"] = False
        if broken is not None:
            if tot_b:
                df["nf_q_value"] = _bh_qvalues(df["nf_p_value"].to_numpy())
                df["nf_significant"] = benjamini_hochberg(df["nf_p_value"].to_numpy(), self.alpha)
            else:
                df["nf_q_value"] = 1.0
                df["nf_significant"] = False
        return df.sort_values(["significant", "p_value"], ascending=[False, True]).reset_index(
            drop=True
        )

    def _score_churn(
        self,
        a: np.ndarray,
        b: np.ndarray,
        flip: np.ndarray,
        proba_a: Any,
        proba_b: Any,
        classes: list[Any],
    ) -> dict[str, Any]:
        n, k = a.size, len(classes)
        pa = _to_proba(proba_a, n, k, "proba_a")
        pb = _to_proba(proba_b, n, k, "proba_b")
        if pa.shape[1] != k or pb.shape[1] != k:
            raise ValueError(
                f"probability matrices need {k} columns (classes {classes}); "
                f"got {pa.shape[1]} and {pb.shape[1]} — pass classes= to set the order"
            )
        idx = {c: i for i, c in enumerate(classes)}
        ia = np.array([idx[v] for v in a])
        rows = np.arange(n)
        change = np.abs(pb[rows, ia] - pa[rows, ia])

        def _margin(p: np.ndarray) -> np.ndarray:
            s = np.sort(p, axis=1)
            return s[:, -1] - s[:, -2] if p.shape[1] > 1 else np.ones(n)

        low = (_margin(pa) < self.margin) & (_margin(pb) < self.margin)
        nf = int(flip.sum())
        out: dict[str, Any] = {
            "mean_abs_change": float(change.mean()),
            "p90_abs_change": float(np.quantile(change, 0.9)),
            "max_abs_change": float(change.max()),
            "low_margin_flip_share": float((low & flip).sum() / nf) if nf else float("nan"),
            "confident_flips": int((flip & ~low).sum()),
            "spearman": float("nan"),
        }
        if k == 2:
            sa, sb = pa[:, 1], pb[:, 1]
            if np.ptp(sa) > 0 and np.ptp(sb) > 0:
                out["spearman"] = float(spearmanr(sa, sb).statistic)
        return out

    def _findings(self, r: ChurnReport) -> list[ChurnFinding]:
        f: list[ChurnFinding] = []
        lo = r.flip_rate_ci[0]
        if self.max_flip_rate is not None and lo > self.max_flip_rate:
            f.append(
                ChurnFinding(
                    "flip_rate",
                    "error",
                    f"flip rate {r.flip_rate:.2%} (CI low {lo:.2%}) exceeds "
                    f"max_flip_rate {self.max_flip_rate:.2%}",
                    {"flip_rate": r.flip_rate, "ci": r.flip_rate_ci},
                )
            )
        o = r.outcomes
        if o is not None:
            nlo = o["negative_flip_rate_ci"][0]
            if self.max_negative_flip_rate is not None and nlo > self.max_negative_flip_rate:
                f.append(
                    ChurnFinding(
                        "negative_flip_rate",
                        "error",
                        f"negative flip rate {o['negative_flip_rate']:.2%} (CI low {nlo:.2%}) "
                        f"exceeds max_negative_flip_rate {self.max_negative_flip_rate:.2%}",
                        {"broken": o["broken"], "ci": o["negative_flip_rate_ci"]},
                    )
                )
            if o["mcnemar_p"] < self.alpha and o["accuracy_delta"] < 0:
                f.append(
                    ChurnFinding(
                        "accuracy_regression",
                        "error",
                        f"candidate is less accurate: {o['accuracy_a']:.4f} -> "
                        f"{o['accuracy_b']:.4f} (McNemar p={o['mcnemar_p']:.3g})",
                        {"fixed": o["fixed"], "broken": o["broken"]},
                    )
                )
            elif o["broken"] > 0 and o["accuracy_delta"] >= 0 and o["fixed"] > 0:
                f.append(
                    ChurnFinding(
                        "hidden_regressions",
                        "warning",
                        f"{o['broken']} rows the baseline got right are now wrong, "
                        f"hidden behind {o['fixed']} fixes",
                        {"fixed": o["fixed"], "broken": o["broken"]},
                    )
                )
        if len(r.directional):
            for _, d in r.directional[r.directional["significant"]].iterrows():
                f.append(
                    ChurnFinding(
                        "directional_shift",
                        "warning",
                        f"one-way shift {d['class_i']}->{d['class_j']}: {d['i_to_j']} vs "
                        f"{d['j_to_i']} back (q={d['q_value']:.3g})",
                        {k: d[k] for k in ("class_i", "class_j", "i_to_j", "j_to_i", "q_value")},
                    )
                )
        if len(r.slices):
            for _, s in r.slices[r.slices["significant"]].iterrows():
                f.append(
                    ChurnFinding(
                        "churn_hotspot",
                        "warning",
                        f"{s['feature']}={s['level']}: flip rate {s['flip_rate']:.2%} vs "
                        f"{s['rest_flip_rate']:.2%} elsewhere (n={s['n']}, q={s['q_value']:.3g})",
                        {k: s[k] for k in ("feature", "level", "n", "flips", "q_value")},
                    )
                )
            if "nf_significant" in r.slices:
                for _, s in r.slices[r.slices["nf_significant"]].iterrows():
                    f.append(
                        ChurnFinding(
                            "negative_flip_hotspot",
                            "warning",
                            f"{s['feature']}={s['level']}: negative flip rate "
                            f"{s['nf_rate']:.2%} vs {s['rest_nf_rate']:.2%} elsewhere "
                            f"(n={s['n']}, q={s['nf_q_value']:.3g})",
                            {k: s[k] for k in ("feature", "level", "n", "nf", "nf_q_value")},
                        )
                    )
        sc = r.score_churn
        if sc is not None and r.n_flips and sc["confident_flips"] > 0:
            share = sc["confident_flips"] / r.n_flips
            if share > 0.5:
                f.append(
                    ChurnFinding(
                        "confident_flips",
                        "warning",
                        f"{sc['confident_flips']} of {r.n_flips} flips ({share:.0%}) were "
                        f"confident in at least one model (margin >= {self.margin})",
                        {"confident_flips": sc["confident_flips"]},
                    )
                )
        return f
