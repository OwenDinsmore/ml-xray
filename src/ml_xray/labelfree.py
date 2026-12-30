"""``ml_xray.labelfree`` -- estimate production performance before labels arrive.

Labels in production usually show up weeks late (chargebacks, churn, clinical
outcomes) or never. :class:`LabelFreeEval` takes a *labelled reference* set
(validation or recent labelled traffic) with the model's predicted
probabilities, plus the predicted probabilities on *unlabelled production*
rows, and estimates what the model's metrics on production are. It never fits
or retrains the model; the only thing it fits is a one-dimensional calibration
map on the reference predictions.

Estimators
----------
* **CBPE** (confidence-based performance estimation): recalibrate the scores on
  the reference set with isotonic regression, then compute the *expected*
  confusion matrix on production -- accuracy, precision, recall, F1, positive
  rate and ROC AUC for binary models, accuracy for multiclass (calibrated
  top-label confidence). CIs come from a bootstrap that refits the calibrator
  on resampled reference rows and redraws production labels from the
  calibrated probabilities.
* **ATC** (average thresholded confidence, Garg et al. 2022): learn the
  confidence threshold above which the reference share of rows equals the
  reference accuracy; production accuracy is the share of production rows above
  it. Robust to miscalibration, accuracy only.
* **DoC** (difference of confidences): reference accuracy shifted by the change
  in mean raw confidence.
* **Raw confidence**: the mean top-label probability on production, i.e. what
  the model itself claims. Biased whenever the model is miscalibrated.

All of these assume *covariate shift*: ``P(y | score)`` is the same on
production as on the reference set. They cannot see concept drift. The report
therefore checks what it can -- each estimator is cross-fitted on the reference
set and compared with the realised metrics; production scores outside the
reference support are counted; CBPE and ATC disagreeing is flagged, because the
two only agree when the assumption roughly holds. For class-prior (label)
shift, use :mod:`ml_xray.priorshift` instead.

Monitoring
----------
With ``chunks=`` (a batch / day / week label per production row) every chunk
gets its own CBPE and ATC estimate, and an alert band from the sampling spread
of the metric on reference chunks of the same size (``alert_sigma`` standard
deviations). If production labels are available later, pass ``y_prod=`` to
score the estimators against the realised metrics.

Example
-------
>>> from ml_xray.labelfree import LabelFreeEval
>>> rep = LabelFreeEval().fit(y_val, p_val, p_prod, chunks=prod_week)
>>> print(rep.summary())
>>> rep.estimates.query("method == 'cbpe'")
>>> rep.chunks.query("alert")
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, rankdata
from sklearn.isotonic import IsotonicRegression

__all__ = [
    "LabelFreeEval",
    "LabelFreeReport",
    "LabelFreeFinding",
    "binary_metrics",
    "expected_binary_metrics",
    "atc_threshold",
]

_SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}
BINARY_METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "positive_rate")


# --------------------------------------------------------------------------- #
# Metric primitives
# --------------------------------------------------------------------------- #


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b > 0 else float("nan")


def _auc(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=bool)
    n1 = int(y.sum())
    n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def binary_metrics(y: Any, y_hat: Any, score: Any) -> dict[str, float]:
    """Realised binary metrics from labels ``y``, hard predictions ``y_hat``
    and ranking ``score`` (positive class = 1)."""
    y = np.asarray(y).astype(bool)
    yh = np.asarray(y_hat).astype(bool)
    tp = float(np.sum(y & yh))
    fp = float(np.sum(~y & yh))
    fn = float(np.sum(y & ~yh))
    tn = float(np.sum(~y & ~yh))
    return {
        "accuracy": _safe_div(tp + tn, y.size),
        "precision": _safe_div(tp, tp + fp),
        "recall": _safe_div(tp, tp + fn),
        "f1": _safe_div(2 * tp, 2 * tp + fp + fn),
        "roc_auc": _auc(y, np.asarray(score, dtype=float)),
        "positive_rate": _safe_div(tp + fn, y.size),
    }


def _expected_auc(q: np.ndarray, score: np.ndarray) -> float:
    """Ratio-of-expectations AUC when ``y_i ~ Bernoulli(q_i)`` independently:
    sum_{i != j} q_i (1 - q_j) K(s_i, s_j) / sum_{i != j} q_i (1 - q_j), with
    ``K = 1`` for ``s_i > s_j`` and ``1/2`` for ties."""
    w = 1.0 - q
    uniq, inv = np.unique(score, return_inverse=True)
    w_grp = np.bincount(inv, weights=w, minlength=uniq.size)
    below = np.concatenate([[0.0], np.cumsum(w_grp)[:-1]])
    b = below[inv] + 0.5 * w_grp[inv]
    num = float(np.sum(q * b) - 0.5 * np.sum(q * w))
    den = float(q.sum() * w.sum() - np.sum(q * w))
    return num / den if den > 0 else float("nan")


def expected_binary_metrics(q: Any, y_hat: Any, score: Any) -> dict[str, float]:
    """Expected binary metrics (ratio of expected confusion counts) when the
    labels are ``y_i ~ Bernoulli(q_i)``, ``q`` being *calibrated* probabilities."""
    q = np.clip(np.asarray(q, dtype=float), 0.0, 1.0)
    yh = np.asarray(y_hat).astype(bool)
    tp = float(np.sum(q * yh))
    fp = float(np.sum((1 - q) * yh))
    fn = float(np.sum(q * ~yh))
    tn = float(np.sum((1 - q) * ~yh))
    return {
        "accuracy": _safe_div(tp + tn, q.size),
        "precision": _safe_div(tp, tp + fp),
        "recall": _safe_div(tp, tp + fn),
        "f1": _safe_div(2 * tp, 2 * tp + fp + fn),
        "roc_auc": _expected_auc(q, np.asarray(score, dtype=float)),
        "positive_rate": _safe_div(tp + fn, q.size),
    }


def atc_threshold(confidence: Any, correct: Any) -> float:
    """ATC threshold: the confidence ``t`` with ``mean(confidence > t)`` equal
    to the accuracy ``mean(correct)`` on the (labelled) reference rows."""
    c = np.asarray(confidence, dtype=float)
    acc = float(np.mean(np.asarray(correct, dtype=float)))
    if acc >= 1.0:
        return float(np.min(c) - 1e-12)
    if acc <= 0.0:
        return float(np.max(c))
    return float(np.quantile(c, 1.0 - acc, method="lower"))


def _isotonic(x: np.ndarray, y: np.ndarray) -> IsotonicRegression:
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(x, y.astype(float))
    return iso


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


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


@dataclass
class LabelFreeFinding:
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
class LabelFreeReport:
    """Result of :meth:`LabelFreeEval.fit`.

    Attributes
    ----------
    task : str
        ``"binary"`` or ``"multiclass"``.
    estimates : DataFrame
        One row per ``method`` (``cbpe``, ``atc``, ``doc``, ``raw_confidence``)
        and ``metric``: ``reference`` (realised on the reference labels),
        ``reference_estimate`` (cross-fitted estimate on the reference rows),
        ``estimate`` on production with ``ci_low``/``ci_high``, ``change``
        (estimate - reference) and, when ``y_prod`` is given, ``realised`` and
        ``error`` (estimate - realised).
    chunks : DataFrame
        Per production chunk: rows, CBPE and ATC estimates of
        ``chunk_metric``, the alert band and ``alert``; ``realised`` if labels
        were given.
    support : dict
        Share of production confidences outside the central 99% reference
        range, KS test of production vs reference confidence.
    calibration : dict
        Raw expected calibration error of the reference scores (top label).
    findings : list of LabelFreeFinding
    """

    task: str
    n_reference: int
    n_production: int
    chunk_metric: str
    estimates: pd.DataFrame
    chunks: pd.DataFrame
    support: dict[str, Any]
    calibration: dict[str, Any]
    findings: list[LabelFreeFinding]

    @property
    def ok(self) -> bool:
        return not any(f.severity == "error" for f in self.findings)

    def __bool__(self) -> bool:
        return self.ok

    def codes(self) -> list[str]:
        return [f.code for f in self.findings]

    def estimate(self, metric: str = "accuracy", method: str = "cbpe") -> float:
        e = self.estimates
        row = e[(e["method"] == method) & (e["metric"] == metric)]
        if row.empty:
            raise KeyError(f"no {method} estimate for {metric!r}")
        return float(row["estimate"].iloc[0])

    def summary(self) -> str:
        lines = [
            f"LabelFreeEval ({self.task}): {self.n_reference} reference rows, "
            f"{self.n_production} production rows"
        ]
        for _, r in self.estimates.iterrows():
            extra = ""
            if "realised" in r and pd.notna(r.get("realised")):
                extra = f"  realised {r['realised']:.4f}"
            lines.append(
                f"  {r['method']:<14} {r['metric']:<13} ref {r['reference']:.4f}  "
                f"est {r['estimate']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}]  "
                f"change {r['change']:+.4f}{extra}"
            )
        s = self.support
        lines.append(
            f"  out of reference support {s['out_of_support_share']:.1%}; "
            f"confidence shift KS={s['ks_stat']:.3f} (p={s['ks_p_value']:.3g})"
        )
        if len(self.chunks):
            n_alert = int(self.chunks["alert"].sum())
            lines.append(
                f"  chunks: {len(self.chunks)} ({self.chunk_metric}), {n_alert} outside the band"
            )
        if self.findings:
            lines.append("Findings:")
            for f in sorted(self.findings, key=lambda f: _SEVERITY_ORDER[f.severity]):
                lines.append(f"  [{f.severity}] {f.code}: {f.message}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            {
                "task": self.task,
                "n_reference": self.n_reference,
                "n_production": self.n_production,
                "chunk_metric": self.chunk_metric,
                "estimates": self.estimates.to_dict(orient="records"),
                "chunks": self.chunks.to_dict(orient="records"),
                "support": self.support,
                "calibration": self.calibration,
                "findings": [f.to_dict() for f in self.findings],
                "ok": self.ok,
            }
        )

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def to_markdown(self) -> str:
        out = [
            f"## Label-free performance estimate ({self.task})",
            "",
            "| method | metric | reference | estimate | CI | change |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for _, r in self.estimates.iterrows():
            out.append(
                f"| {r['method']} | {r['metric']} | {r['reference']:.4f} | {r['estimate']:.4f} | "
                f"{r['ci_low']:.4f} – {r['ci_high']:.4f} | {r['change']:+.4f} |"
            )
        if len(self.chunks):
            out += [
                "",
                f"| chunk | rows | CBPE {self.chunk_metric} | ATC | band | alert |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
            for _, r in self.chunks.iterrows():
                atc = "" if pd.isna(r["atc"]) else f"{r['atc']:.4f}"
                out.append(
                    f"| {r['chunk']} | {int(r['n'])} | {r['cbpe']:.4f} | {atc} | "
                    f"{r['band_low']:.4f} – {r['band_high']:.4f} | "
                    f"{'yes' if r['alert'] else ''} |"
                )
        if self.findings:
            out += ["", "**Findings**", ""]
            for f in sorted(self.findings, key=lambda f: _SEVERITY_ORDER[f.severity]):
                out.append(f"- **{f.severity}** `{f.code}`: {f.message}")
        return "\n".join(out)

    def plot(self, kind: str = "chunks", ax: Any = None) -> Any:
        """``kind="chunks"``: per-chunk CBPE/ATC estimates with the alert band;
        ``"estimates"``: production estimate and CI per method for accuracy."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4))
        if kind == "chunks":
            c = self.chunks
            if c.empty:
                raise ValueError("no chunks: pass chunks= to fit()")
            x = np.arange(len(c))
            ax.fill_between(x, c["band_low"], c["band_high"], color="#DDDDDD", label="alert band")
            ax.plot(x, c["cbpe"], "o-", color="#4C72B0", label="CBPE")
            if c["atc"].notna().any():
                ax.plot(x, c["atc"], "s--", color="#55A868", label="ATC")
            if "realised" in c and c["realised"].notna().any():
                ax.plot(x, c["realised"], "k^", label="realised")
            flagged = c["alert"].to_numpy(dtype=bool)
            ax.plot(x[flagged], c["cbpe"].to_numpy()[flagged], "o", color="#C44E52", ms=10)
            ax.set_xticks(x, c["chunk"].astype(str))
            ax.tick_params(axis="x", rotation=45)
            ax.set_ylabel(self.chunk_metric)
            ax.legend()
        elif kind == "estimates":
            e = self.estimates[self.estimates["metric"] == "accuracy"]
            y = np.arange(len(e))
            ax.errorbar(
                e["estimate"],
                y,
                xerr=[e["estimate"] - e["ci_low"], e["ci_high"] - e["estimate"]],
                fmt="o",
            )
            ax.axvline(float(e["reference"].iloc[0]), color="k", ls="--", lw=1, label="reference")
            ax.set_yticks(y, e["method"])
            ax.set_xlabel("estimated production accuracy")
            ax.legend()
        else:
            raise ValueError("kind must be 'chunks' or 'estimates'")
        return ax


# --------------------------------------------------------------------------- #
# Evaluator
# --------------------------------------------------------------------------- #


class LabelFreeEval:
    """Estimate production metrics from unlabelled predicted probabilities.

    Parameters
    ----------
    alpha : float
        ``1 - alpha`` CIs.
    n_bootstrap : int
        Bootstrap replicates (calibrator refit + label redraw) for CIs.
    n_folds : int
        Folds for the cross-fitted reference estimates.
    min_drop : float
        A drop in a CBPE metric is an ``error`` when the whole CI lies more
        than ``min_drop`` below the reference value.
    disagreement_tol : float
        ``methods_disagree`` when CBPE and ATC accuracy differ by more.
    alert_sigma : float
        Width of the per-chunk alert band in sampling standard deviations.
    min_chunk_size : int
        Chunks with fewer rows are reported but never alert.
    random_state : int or None
    """

    def __init__(
        self,
        alpha: float = 0.05,
        n_bootstrap: int = 300,
        n_folds: int = 5,
        min_drop: float = 0.02,
        disagreement_tol: float = 0.05,
        alert_sigma: float = 3.0,
        min_chunk_size: int = 50,
        random_state: int | None = 0,
    ) -> None:
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if n_bootstrap < 20:
            raise ValueError("n_bootstrap must be >= 20")
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        self.alpha = alpha
        self.n_bootstrap = n_bootstrap
        self.n_folds = n_folds
        self.min_drop = min_drop
        self.disagreement_tol = disagreement_tol
        self.alert_sigma = alert_sigma
        self.min_chunk_size = min_chunk_size
        self.random_state = random_state

    # ------------------------------------------------------------------ input

    @staticmethod
    def _proba(p: Any, name: str) -> np.ndarray:
        a = np.asarray(p, dtype=float)
        if a.ndim == 1:
            a = np.column_stack([1.0 - a, a])
        if a.ndim != 2 or a.shape[1] < 2:
            raise ValueError(f"{name} must be 1-D (P(y=1)) or 2-D (n, n_classes)")
        if not np.all(np.isfinite(a)) or a.min() < 0 or a.max() > 1:
            raise ValueError(f"{name} must be finite probabilities in [0, 1]")
        if not np.allclose(a.sum(axis=1), 1.0, atol=1e-3):
            raise ValueError(f"{name} rows must sum to 1")
        return a

    def _labels(self, y: Any, k: int, n: int, name: str) -> np.ndarray:
        y = np.asarray(y)
        if y.shape != (n,):
            raise ValueError(f"{name} must have one label per probability row")
        if y.dtype == bool:
            y = y.astype(int)
        if not np.issubdtype(y.dtype, np.number) or not np.all(np.isfinite(y)):
            raise ValueError(f"{name} must be integer class indices 0..n_classes-1")
        yi = y.astype(int)
        if np.any(yi != y) or yi.min() < 0 or yi.max() >= k:
            raise ValueError(f"{name} must be integer class indices 0..{k - 1}")
        return yi

    # ------------------------------------------------------------------ fit

    def fit(
        self,
        y_ref: Any,
        proba_ref: Any,
        proba_prod: Any,
        *,
        chunks: Any = None,
        y_prod: Any = None,
        threshold: float = 0.5,
        chunk_metric: str = "accuracy",
    ) -> LabelFreeReport:
        """Estimate production metrics.

        Parameters
        ----------
        y_ref : array (n_ref,)
            Reference labels as class indices (0/1 for binary).
        proba_ref, proba_prod : array
            Predicted probabilities: 1-D ``P(y=1)`` for binary, or
            ``(n, n_classes)``.
        chunks : array (n_prod,), optional
            Batch / period label per production row for monitoring.
        y_prod : array (n_prod,), optional
            Production labels, if they have arrived: adds realised metrics.
        threshold : float
            Binary decision threshold on ``P(y=1)``.
        chunk_metric : str
            Metric tracked per chunk (binary: any of ``accuracy, precision,
            recall, f1, roc_auc, positive_rate``; multiclass: ``accuracy``).
        """
        pr = self._proba(proba_ref, "proba_ref")
        pp = self._proba(proba_prod, "proba_prod")
        if pr.shape[1] != pp.shape[1]:
            raise ValueError("proba_ref and proba_prod have different numbers of classes")
        k = pr.shape[1]
        task = "binary" if k == 2 else "multiclass"
        yr = self._labels(y_ref, k, pr.shape[0], "y_ref")
        yp = None if y_prod is None else self._labels(y_prod, k, pp.shape[0], "y_prod")
        if pr.shape[0] < 2 * self.n_folds or np.unique(yr).size < 2:
            raise ValueError("need at least 2*n_folds reference rows and two classes")
        allowed = BINARY_METRICS if task == "binary" else ("accuracy",)
        if chunk_metric not in allowed:
            raise ValueError(f"chunk_metric must be one of {allowed}")
        if chunks is not None:
            chunks = np.asarray(chunks)
            if chunks.shape != (pp.shape[0],):
                raise ValueError("chunks must have one label per production row")

        rng = np.random.default_rng(self.random_state)
        ref = self._prepare(pr, yr, threshold, task)
        prod = self._prepare(pp, yp, threshold, task)

        estimates = self._estimates(ref, prod, task, rng)
        chunk_df = self._chunks(ref, prod, chunks, task, chunk_metric, rng)
        support = self._support(ref["conf"], prod["conf"])
        calibration = self._calibration(ref["conf"], ref["correct"])
        rep = LabelFreeReport(
            task=task,
            n_reference=int(pr.shape[0]),
            n_production=int(pp.shape[0]),
            chunk_metric=chunk_metric,
            estimates=estimates,
            chunks=chunk_df,
            support=support,
            calibration=calibration,
            findings=[],
        )
        rep.findings = self._findings(rep)
        return rep

    # ------------------------------------------------------------------ pieces

    @staticmethod
    def _prepare(p: np.ndarray, y: np.ndarray | None, threshold: float, task: str) -> dict:
        if task == "binary":
            score = p[:, 1]
            pred = (score >= threshold).astype(int)
            conf = np.where(pred == 1, score, 1.0 - score)
        else:
            score = None
            pred = p.argmax(axis=1)
            conf = p.max(axis=1)
        d = {"score": score, "pred": pred, "conf": conf, "y": y, "n": p.shape[0]}
        d["correct"] = None if y is None else (pred == y).astype(float)
        return d

    def _point(self, ref_idx: np.ndarray, ref: dict, target: dict, task: str) -> dict:
        """CBPE metrics on ``target`` with a calibrator fit on ``ref[ref_idx]``."""
        if task == "binary":
            iso = _isotonic(ref["score"][ref_idx], ref["y"][ref_idx])
            q = iso.predict(target["score"])
            return {"q": q, "metrics": expected_binary_metrics(q, target["pred"], target["score"])}
        iso = _isotonic(ref["conf"][ref_idx], ref["correct"][ref_idx])
        q = iso.predict(target["conf"])
        return {"q": q, "metrics": {"accuracy": float(np.mean(q))}}

    def _realised(self, d: dict, task: str, idx: Any = slice(None)) -> dict[str, float]:
        if task == "binary":
            return binary_metrics(d["y"][idx], d["pred"][idx], d["score"][idx])
        return {"accuracy": float(np.mean(d["correct"][idx]))}

    def _sub(self, d: dict, idx: np.ndarray) -> dict:
        out = {
            key: (v[idx] if isinstance(v, np.ndarray) else v) for key, v in d.items() if key != "n"
        }
        out["n"] = int(np.size(idx))
        return out

    def _crossfit(self, ref: dict, task: str, rng: np.random.Generator) -> dict[str, dict]:
        n = ref["n"]
        folds = rng.permutation(n) % self.n_folds
        q = np.empty(n)
        atc_hit = np.empty(n)
        for f in range(self.n_folds):
            tr = np.flatnonzero(folds != f)
            te = np.flatnonzero(folds == f)
            q[te] = self._point(tr, ref, self._sub(ref, te), task)["q"]
            t = atc_threshold(ref["conf"][tr], ref["correct"][tr])
            atc_hit[te] = ref["conf"][te] > t
        if task == "binary":
            cbpe = expected_binary_metrics(q, ref["pred"], ref["score"])
        else:
            cbpe = {"accuracy": float(np.mean(q))}
        return {"cbpe": cbpe, "atc": {"accuracy": float(np.mean(atc_hit))}}

    def _estimates(self, ref: dict, prod: dict, task: str, rng) -> pd.DataFrame:
        all_ref = np.arange(ref["n"])
        realised_ref = self._realised(ref, task)
        cross = self._crossfit(ref, task, rng)
        point = self._point(all_ref, ref, prod, task)["metrics"]
        acc_ref = realised_ref["accuracy"]
        t = atc_threshold(ref["conf"], ref["correct"])
        atc = float(np.mean(prod["conf"] > t))
        doc = acc_ref - (float(np.mean(ref["conf"])) - float(np.mean(prod["conf"])))
        raw = float(np.mean(prod["conf"]))

        names = list(point)
        boots = {m: np.empty(self.n_bootstrap) for m in names}
        b_atc = np.empty(self.n_bootstrap)
        b_doc = np.empty(self.n_bootstrap)
        b_raw = np.empty(self.n_bootstrap)
        n_p = prod["n"]
        for b in range(self.n_bootstrap):
            ri = rng.integers(0, ref["n"], ref["n"])
            if np.unique(ref["y"][ri]).size < 2:
                ri = all_ref
            q = self._point(ri, ref, prod, task)["q"]
            draw = rng.random(n_p) < q
            if task == "binary":
                m = binary_metrics(draw, prod["pred"], prod["score"])
            else:
                m = {"accuracy": float(np.mean(draw))}
            for name in names:
                boots[name][b] = m[name]
            pi = rng.integers(0, n_p, n_p)
            acc_b = float(np.mean(ref["correct"][ri]))
            tb = atc_threshold(ref["conf"][ri], ref["correct"][ri])
            b_atc[b] = float(np.mean(prod["conf"][pi] > tb))
            b_doc[b] = acc_b - (float(np.mean(ref["conf"][ri])) - float(np.mean(prod["conf"][pi])))
            b_raw[b] = float(np.mean(prod["conf"][pi]))

        lo, hi = 100 * self.alpha / 2, 100 * (1 - self.alpha / 2)
        realised_prod = self._realised(prod, task) if prod["y"] is not None else {}

        def row(method, metric, ref_est, est, boot):
            ok = boot[np.isfinite(boot)]
            ci = (np.percentile(ok, lo), np.percentile(ok, hi)) if ok.size else (np.nan, np.nan)
            r = {
                "method": method,
                "metric": metric,
                "reference": realised_ref[metric],
                "reference_estimate": ref_est,
                "estimate": est,
                "ci_low": float(ci[0]),
                "ci_high": float(ci[1]),
                "change": est - realised_ref[metric],
            }
            if realised_prod:
                r["realised"] = realised_prod[metric]
                r["error"] = est - realised_prod[metric]
            return r

        rows = [row("cbpe", m, cross["cbpe"][m], point[m], boots[m]) for m in names]
        rows.append(row("atc", "accuracy", cross["atc"]["accuracy"], atc, b_atc))
        rows.append(row("doc", "accuracy", acc_ref, doc, b_doc))
        rows.append(row("raw_confidence", "accuracy", float(np.mean(ref["conf"])), raw, b_raw))
        return pd.DataFrame(rows)

    def _chunks(self, ref, prod, chunks, task, metric, rng) -> pd.DataFrame:
        cols = ["chunk", "n", "cbpe", "atc", "band_low", "band_high", "alert"]
        if chunks is None:
            return pd.DataFrame(columns=cols)
        if task == "binary":
            iso = _isotonic(ref["score"], ref["y"])
        else:
            iso = _isotonic(ref["conf"], ref["correct"])
        t = atc_threshold(ref["conf"], ref["correct"])
        ref_value = self._realised(ref, task)[metric]

        labels = pd.unique(pd.Series(chunks, dtype=object))
        sizes = [int(np.sum(chunks == c)) for c in labels]
        m0 = max(int(np.median(sizes)), 2)
        # Sampling spread of the realised metric on reference chunks of size m0.
        sims = []
        for _ in range(200):
            idx = rng.integers(0, ref["n"], m0)
            sims.append(self._realised(ref, task, idx)[metric])
        sims = np.asarray(sims)
        sd0 = float(np.nanstd(sims, ddof=1))

        rows = []
        for c, size in zip(labels, sizes):
            idx = np.flatnonzero(chunks == c)
            sub = self._sub(prod, idx)
            if task == "binary":
                q = iso.predict(sub["score"])
                est = expected_binary_metrics(q, sub["pred"], sub["score"])[metric]
            else:
                est = float(np.mean(iso.predict(sub["conf"])))
            atc = float(np.mean(sub["conf"] > t)) if metric == "accuracy" else np.nan
            sd = sd0 * math.sqrt(m0 / size)
            low = ref_value - self.alert_sigma * sd
            high = ref_value + self.alert_sigma * sd
            r = {
                "chunk": c,
                "n": size,
                "cbpe": est,
                "atc": atc,
                "band_low": low,
                "band_high": high,
                "alert": bool(
                    size >= self.min_chunk_size and np.isfinite(est) and not low <= est <= high
                ),
            }
            if prod["y"] is not None:
                r["realised"] = self._realised(prod, task, idx)[metric]
            rows.append(r)
        return pd.DataFrame(rows)

    @staticmethod
    def _support(conf_ref: np.ndarray, conf_prod: np.ndarray) -> dict[str, Any]:
        lo, hi = np.quantile(conf_ref, [0.005, 0.995])
        out = float(np.mean((conf_prod < lo) | (conf_prod > hi)))
        ks = ks_2samp(conf_ref, conf_prod)
        return {
            "reference_range": [float(lo), float(hi)],
            "out_of_support_share": out,
            "expected_share": 0.01,
            "ks_stat": float(ks.statistic),
            "ks_p_value": float(ks.pvalue),
            "mean_confidence_reference": float(np.mean(conf_ref)),
            "mean_confidence_production": float(np.mean(conf_prod)),
        }

    @staticmethod
    def _calibration(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
        edges = np.quantile(conf, np.linspace(0, 1, n_bins + 1))
        bins = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, n_bins - 1)
        ece = 0.0
        for b in np.unique(bins):
            m = bins == b
            ece += m.mean() * abs(float(conf[m].mean()) - float(correct[m].mean()))
        return {
            "ece_raw": float(ece),
            "mean_confidence": float(conf.mean()),
            "accuracy": float(correct.mean()),
        }

    # ------------------------------------------------------------------ findings

    def _findings(self, rep: LabelFreeReport) -> list[LabelFreeFinding]:
        out: list[LabelFreeFinding] = []
        e = rep.estimates
        cb = e[e["method"] == "cbpe"]
        for _, r in cb.iterrows():
            if r["metric"] == "positive_rate" or not np.isfinite(r["ci_high"]):
                continue
            detail = {"metric": r["metric"], "estimate": r["estimate"], "reference": r["reference"]}
            if r["ci_high"] < r["reference"] - self.min_drop:
                out.append(
                    LabelFreeFinding(
                        "error",
                        "performance_drop",
                        f"estimated {r['metric']} {r['estimate']:.3f} "
                        f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}] is below the reference "
                        f"{r['reference']:.3f} by more than {self.min_drop}",
                        detail,
                    )
                )
            elif r["ci_high"] < r["reference"]:
                out.append(
                    LabelFreeFinding(
                        "warning",
                        "possible_drop",
                        f"estimated {r['metric']} {r['estimate']:.3f} is below the reference "
                        f"{r['reference']:.3f} (CI excludes it, gap < {self.min_drop})",
                        detail,
                    )
                )
            elif r["ci_low"] > r["reference"] + self.min_drop:
                out.append(
                    LabelFreeFinding(
                        "info",
                        "performance_gain",
                        f"estimated {r['metric']} {r['estimate']:.3f} is above the reference "
                        f"{r['reference']:.3f} (production looks easier)",
                        detail,
                    )
                )
            gap = abs(r["reference_estimate"] - r["reference"])
            if np.isfinite(gap) and gap > max(self.min_drop, (r["ci_high"] - r["ci_low"]) / 2):
                out.append(
                    LabelFreeFinding(
                        "warning",
                        "estimator_unreliable",
                        f"cross-fitted CBPE {r['metric']} on the reference set "
                        f"({r['reference_estimate']:.3f}) misses the realised value "
                        f"({r['reference']:.3f}); production estimates are suspect",
                        {"metric": r["metric"], "gap": gap},
                    )
                )
        cb_acc = float(cb.loc[cb["metric"] == "accuracy", "estimate"].iloc[0])
        atc_acc = float(e.loc[e["method"] == "atc", "estimate"].iloc[0])
        if abs(cb_acc - atc_acc) > self.disagreement_tol:
            out.append(
                LabelFreeFinding(
                    "warning",
                    "methods_disagree",
                    f"CBPE ({cb_acc:.3f}) and ATC ({atc_acc:.3f}) accuracy differ by more than "
                    f"{self.disagreement_tol}: the covariate-shift assumption is doubtful",
                    {"cbpe": cb_acc, "atc": atc_acc},
                )
            )
        s = rep.support
        if s["out_of_support_share"] > 0.05:
            out.append(
                LabelFreeFinding(
                    "warning",
                    "out_of_support",
                    f"{s['out_of_support_share']:.1%} of production confidences fall outside the "
                    "central 99% of the reference range (estimates extrapolate there)",
                    {"share": s["out_of_support_share"]},
                )
            )
        if s["ks_p_value"] < self.alpha:
            out.append(
                LabelFreeFinding(
                    "info",
                    "confidence_shift",
                    f"production confidence distribution differs from the reference "
                    f"(KS {s['ks_stat']:.3f}, p={s['ks_p_value']:.3g}; mean "
                    f"{s['mean_confidence_reference']:.3f} -> "
                    f"{s['mean_confidence_production']:.3f})",
                    {"ks_stat": s["ks_stat"], "p_value": s["ks_p_value"]},
                )
            )
        if rep.calibration["ece_raw"] > 0.05:
            out.append(
                LabelFreeFinding(
                    "info",
                    "raw_uncalibrated",
                    f"raw top-label ECE on the reference is {rep.calibration['ece_raw']:.3f}: "
                    "raw confidence and DoC are biased; CBPE recalibrates, ATC is unaffected",
                    dict(rep.calibration),
                )
            )
        c = rep.chunks
        if len(c) and c["alert"].any():
            names = [str(x) for x in c.loc[c["alert"], "chunk"]]
            out.append(
                LabelFreeFinding(
                    "warning",
                    "chunk_alert",
                    f"{len(names)} chunk(s) have estimated {rep.chunk_metric} outside the "
                    f"{self.alert_sigma:g}-sigma reference band: {', '.join(names[:10])}",
                    {"chunks": names},
                )
            )
        return out
