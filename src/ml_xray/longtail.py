"""Does the classifier work on the rare classes, or only on the common ones?

Real label distributions are long-tailed: a few "head" classes carry most of the
training rows and a long tail of classes has a handful each. Overall accuracy
is dominated by the head, so a model can score well while being nearly useless
on most classes. :class:`LongTailAudit` measures that from predictions on an
evaluation set plus the training class counts (or training labels):

- **Shot buckets.** Each class is put in a bucket by its *training* count
  (zero-/few-/medium-/many-shot, thresholds configurable). Per bucket: rows,
  classes, pooled accuracy and the class-balanced accuracy (mean recall), with
  class-stratified bootstrap CIs.
- **Accuracy vs balanced accuracy.** The gap between the two says how much the
  headline number is carried by head classes.
- **Frequency-recall trend.** Spearman correlation across classes between
  log training count and recall, so "rare classes are worse" is a tested claim
  and not an eyeballed one.
- **Where the errors go.** Among misclassified rows, the share predicted as a
  head (many-shot) class against the head share of the true labels (exact
  binomial test). A high share means the model falls back to frequent classes
  when unsure. Per class, the prediction ratio (times predicted / times true)
  shows which classes are over- and under-predicted.
- **Would a prior correction help?** With probabilities, the post-hoc logit
  adjustment ``argmax log p - tau log prior`` (Menon et al., 2021) with ``tau``
  picked by cross-fitting on the evaluation folds, so the reported balanced
  accuracy gain is held-out. The paired gain gets a stratified bootstrap CI.
  It needs no retraining; it is a fix you can ship as a threshold change.

The tool never trains a model; it only inspects predictions and outcomes.

Example
-------
>>> from ml_xray.longtail import LongTailAudit
>>> report = LongTailAudit().fit(y_test, proba=proba, classes=clf.classes_,
...                              train_labels=y_train)
>>> print(report.summary())
>>> report.per_class, report.buckets, report.adjustment
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm, spearmanr

__all__ = [
    "LongTailAudit",
    "LongTailReport",
    "LongTailFinding",
    "assign_buckets",
    "balanced_accuracy",
    "logit_adjust",
    "wilson_interval",
]

BUCKET_ORDER = ("zero", "few", "medium", "many")


# --------------------------------------------------------------------------- #
# Closed-form helpers
# --------------------------------------------------------------------------- #


def wilson_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for ``k`` successes in ``n`` trials (NaN if n=0)."""
    if n <= 0:
        return (math.nan, math.nan)
    z = float(norm.ppf(1 - alpha / 2))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def assign_buckets(train_counts: np.ndarray, few: int = 20, many: int = 100) -> np.ndarray:
    """Bucket classes by training count: 0 -> zero, <few -> few, <=many -> medium."""
    c = np.asarray(train_counts, dtype=float)
    out = np.empty(c.shape, dtype=object)
    out[c <= 0] = "zero"
    out[(c > 0) & (c < few)] = "few"
    out[(c >= few) & (c <= many)] = "medium"
    out[c > many] = "many"
    return out


def balanced_accuracy(y: np.ndarray, pred: np.ndarray, n_classes: int) -> float:
    """Mean recall over the classes present in ``y`` (integer-coded labels)."""
    y = np.asarray(y)
    pred = np.asarray(pred)
    support = np.bincount(y, minlength=n_classes)
    hits = np.bincount(y[y == pred], minlength=n_classes)
    present = support > 0
    if not present.any():
        return math.nan
    return float(np.mean(hits[present] / support[present]))


def logit_adjust(proba: np.ndarray, prior: np.ndarray, tau: float) -> np.ndarray:
    """Labels from ``argmax log p - tau log prior`` (post-hoc logit adjustment)."""
    logp = np.log(np.clip(np.asarray(proba, dtype=float), 1e-300, None))
    return np.argmax(logp - tau * np.log(prior)[None, :], axis=1)


def _stratified_folds(y: np.ndarray, n_folds: int, rng: np.random.Generator) -> np.ndarray:
    fold = np.empty(len(y), dtype=int)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        fold[idx] = (np.arange(len(idx)) + rng.integers(n_folds)) % n_folds
    return fold


def _stratified_boot_indices(
    y: np.ndarray, n_boot: int, rng: np.random.Generator
) -> list[np.ndarray]:
    groups = [np.flatnonzero(y == c) for c in np.unique(y)]
    out = []
    for _ in range(n_boot):
        out.append(np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups]))
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


@dataclass
class LongTailFinding:
    """One flagged long-tail problem."""

    kind: str
    severity: str  # "info" | "warning" | "error"
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "message": self.message,
            "details": json.loads(json.dumps(self.details, default=_json_default)),
        }


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if math.isnan(float(o)) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _clean(o: Any) -> Any:
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    return o


@dataclass
class LongTailReport:
    """Result of :meth:`LongTailAudit.fit`."""

    n: int
    n_classes: int
    accuracy: float
    balanced_accuracy: float
    balanced_accuracy_ci: tuple[float, float]
    gap: float  # accuracy - balanced accuracy
    per_class: pd.DataFrame
    buckets: pd.DataFrame
    trend_rho: float
    trend_pvalue: float
    error_sink: dict[str, Any]
    adjustment: dict[str, Any] | None = None
    findings: list[LongTailFinding] = field(default_factory=list)
    verdict: str = ""

    def summary(self) -> str:
        lo, hi = self.balanced_accuracy_ci
        lines = [
            f"LongTailAudit: {self.n} rows, {self.n_classes} classes",
            f"  accuracy {self.accuracy:.3f}, balanced accuracy "
            f"{self.balanced_accuracy:.3f} [{lo:.3f}, {hi:.3f}] (gap {self.gap:+.3f})",
            f"  recall vs log train count: Spearman rho {self.trend_rho:+.2f} "
            f"(p={self.trend_pvalue:.3g})",
        ]
        for _, r in self.buckets.iterrows():
            lines.append(
                f"  {r['bucket']:>6}-shot: {int(r['n_classes'])} classes, {int(r['n_rows'])} rows,"
                f" balanced acc {r['balanced_accuracy']:.3f}"
                f" [{r['ba_ci_low']:.3f}, {r['ba_ci_high']:.3f}]"
            )
        es = self.error_sink
        if es.get("n_tail_errors"):
            lines.append(
                f"  tail-class errors predicted as head classes: {es['head_share_of_errors']:.1%}"
                f" vs {es['expected_share']:.1%} expected (p={es['pvalue']:.3g})"
            )
        if self.adjustment is not None:
            a = self.adjustment
            lines.append(
                f"  logit adjustment (cross-fitted tau, median {a['tau_median']:.2f}):"
                f" balanced acc {a['gain']:+.3f} [{a['gain_ci'][0]:+.3f},"
                f" {a['gain_ci'][1]:+.3f}], accuracy {a['accuracy_change']:+.3f}"
            )
        for f in self.findings:
            lines.append(f"  [{f.severity}] {f.message}")
        lines.append(f"  verdict: {self.verdict}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return _clean(
            json.loads(
                json.dumps(
                    {
                        "n": self.n,
                        "n_classes": self.n_classes,
                        "accuracy": self.accuracy,
                        "balanced_accuracy": self.balanced_accuracy,
                        "balanced_accuracy_ci": list(self.balanced_accuracy_ci),
                        "gap": self.gap,
                        "trend_rho": self.trend_rho,
                        "trend_pvalue": self.trend_pvalue,
                        "error_sink": self.error_sink,
                        "adjustment": self.adjustment,
                        "per_class": self.per_class.to_dict(orient="records"),
                        "buckets": self.buckets.to_dict(orient="records"),
                        "findings": [f.to_dict() for f in self.findings],
                        "verdict": self.verdict,
                    },
                    default=_json_default,
                )
            )
        )


# --------------------------------------------------------------------------- #
# Audit
# --------------------------------------------------------------------------- #


class LongTailAudit:
    """Audit head-vs-tail class performance from predictions.

    Parameters
    ----------
    few, many:
        Training-count thresholds: classes with ``0 < n < few`` are few-shot,
        ``few <= n <= many`` medium-shot, ``n > many`` many-shot (head).
    n_boot:
        Class-stratified bootstrap resamples for the CIs.
    n_folds:
        Folds for cross-fitting the logit-adjustment ``tau``.
    taus:
        Grid of ``tau`` values tried (0 is "no adjustment").
    alpha:
        Significance level (CIs are ``1 - alpha``).
    min_support:
        Classes with fewer evaluation rows are reported but never flagged alone.
    random_state:
        Seed for folds and bootstraps.
    """

    def __init__(
        self,
        few: int = 20,
        many: int = 100,
        n_boot: int = 500,
        n_folds: int = 5,
        taus: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0),
        alpha: float = 0.05,
        min_support: int = 10,
        random_state: int | None = 0,
    ) -> None:
        if not 0 < few <= many:
            raise ValueError("need 0 < few <= many")
        if n_boot < 50:
            raise ValueError("n_boot must be at least 50")
        if n_folds < 2:
            raise ValueError("n_folds must be at least 2")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.few = few
        self.many = many
        self.n_boot = n_boot
        self.n_folds = n_folds
        self.taus = tuple(float(t) for t in taus)
        if 0.0 not in self.taus:
            self.taus = (0.0,) + self.taus
        self.alpha = alpha
        self.min_support = min_support
        self.random_state = random_state

    # ------------------------------------------------------------------ #

    def fit(
        self,
        y_true: Sequence[Any],
        y_pred: Sequence[Any] | None = None,
        *,
        proba: np.ndarray | None = None,
        classes: Sequence[Any] | None = None,
        train_counts: Mapping[Any, int] | None = None,
        train_labels: Sequence[Any] | None = None,
    ) -> LongTailReport:
        """Run the audit.

        Give ``y_pred`` or ``proba`` (columns ordered as ``classes``), and
        either ``train_counts`` (class -> training rows) or ``train_labels``.
        """
        rng = np.random.default_rng(self.random_state)
        y_raw = np.asarray(y_true, dtype=object)
        n = len(y_raw)
        if n == 0:
            raise ValueError("y_true is empty")
        if (train_counts is None) == (train_labels is None):
            raise ValueError("pass exactly one of train_counts or train_labels")
        if train_labels is not None:
            tl = pd.Series(np.asarray(train_labels, dtype=object))
            train_counts = tl.value_counts().to_dict()
        assert train_counts is not None

        if proba is not None:
            proba = np.asarray(proba, dtype=float)
            if proba.ndim != 2 or proba.shape[0] != n:
                raise ValueError("proba must be (n_rows, n_classes)")
            if classes is None:
                raise ValueError("classes is required with proba")
            if len(classes) != proba.shape[1]:
                raise ValueError("classes length must match proba columns")
            if not np.all(np.isfinite(proba)) or (proba < 0).any():
                raise ValueError("proba must be finite and non-negative")
        elif y_pred is None:
            raise ValueError("pass y_pred or proba")

        # Class universe: given classes, else union of all labels seen.
        if classes is not None:
            universe = list(classes)
        else:
            seen = pd.unique(
                np.concatenate(
                    [
                        y_raw,
                        np.asarray(y_pred, dtype=object),
                        np.array(list(train_counts), dtype=object),
                    ]
                )
            )
            universe = sorted(seen, key=lambda v: (str(type(v)), v))
        index = {c: i for i, c in enumerate(universe)}
        unknown = [v for v in pd.unique(y_raw) if v not in index]
        if unknown:
            raise ValueError(f"y_true has labels not in classes: {unknown[:5]}")
        k = len(universe)
        y = np.array([index[v] for v in y_raw], dtype=int)
        if proba is not None:
            pred = np.argmax(proba, axis=1)
            if y_pred is not None:
                yp = np.asarray(y_pred, dtype=object)
                if len(yp) != n:
                    raise ValueError("y_pred and y_true lengths differ")
        else:
            yp = np.asarray(y_pred, dtype=object)
            if len(yp) != n:
                raise ValueError("y_pred and y_true lengths differ")
            bad = [v for v in pd.unique(yp) if v not in index]
            if bad:
                raise ValueError(f"y_pred has labels not in classes: {bad[:5]}")
            pred = np.array([index[v] for v in yp], dtype=int)

        tc = np.array([float(train_counts.get(c, 0)) for c in universe])
        buckets = assign_buckets(tc, self.few, self.many)
        correct = pred == y

        # -------- per class
        support = np.bincount(y, minlength=k)
        hits = np.bincount(y[correct], minlength=k)
        predicted = np.bincount(pred, minlength=k)
        rows = []
        for i, c in enumerate(universe):
            s, h, p = int(support[i]), int(hits[i]), int(predicted[i])
            lo, hi = wilson_interval(h, s, self.alpha)
            rows.append(
                {
                    "class": c,
                    "train_count": int(tc[i]),
                    "bucket": buckets[i],
                    "support": s,
                    "recall": h / s if s else math.nan,
                    "recall_ci_low": lo,
                    "recall_ci_high": hi,
                    "precision": h / p if p else math.nan,
                    "n_predicted": p,
                    "prediction_ratio": p / s if s else math.nan,
                }
            )
        per_class = pd.DataFrame(rows)

        acc = float(correct.mean())
        ba = balanced_accuracy(y, pred, k)
        boots = _stratified_boot_indices(y, self.n_boot, rng)
        ba_boot = np.array([balanced_accuracy(y[b], pred[b], k) for b in boots])
        q = (self.alpha / 2, 1 - self.alpha / 2)
        ba_ci = (float(np.quantile(ba_boot, q[0])), float(np.quantile(ba_boot, q[1])))

        # -------- buckets (class-balanced accuracy within bucket, bootstrap CI)
        bucket_rows = []
        row_bucket = buckets[y]
        for b in BUCKET_ORDER:
            cls = np.flatnonzero((buckets == b) & (support > 0))
            if len(cls) == 0:
                continue
            mask = row_bucket == b
            rec = hits[cls] / support[cls]
            vals = []
            for bi in boots:
                yb, pb = y[bi], pred[bi]
                sb = np.bincount(yb, minlength=k)[cls]
                hb = np.bincount(yb[yb == pb], minlength=k)[cls]
                vals.append(np.mean(hb / np.maximum(sb, 1)))
            bucket_rows.append(
                {
                    "bucket": b,
                    "n_classes": int(len(cls)),
                    "n_rows": int(mask.sum()),
                    "accuracy": float(correct[mask].mean()),
                    "balanced_accuracy": float(rec.mean()),
                    "ba_ci_low": float(np.quantile(vals, q[0])),
                    "ba_ci_high": float(np.quantile(vals, q[1])),
                    "train_share": float(tc[buckets == b].sum() / max(tc.sum(), 1)),
                }
            )
        bucket_df = pd.DataFrame(bucket_rows)

        # -------- frequency-recall trend across classes with support
        ok = support > 0
        if ok.sum() >= 3 and np.ptp(tc[ok]) > 0 and np.ptp(hits[ok] / support[ok]) > 0:
            res = spearmanr(np.log1p(tc[ok]), hits[ok] / support[ok])
            rho, rho_p = float(res.statistic), float(res.pvalue)
        else:
            rho, rho_p = math.nan, math.nan

        # -------- error sink: do errors fall into head classes?
        head = buckets == "many"
        err = ~correct
        n_err = int(err.sum())
        head_share_labels = float(head[y].mean())
        error_sink: dict[str, Any] = {
            "n_errors": n_err,
            "head_share_of_labels": head_share_labels,
        }
        if n_err and head.any() and (~head).any():
            # Only errors on tail (non-head) rows are tested. The null is "a
            # wrong label is drawn like an evaluation label, excluding the
            # row's own class": head share / (1 - share of the true class).
            tail_err = err & ~head[y]
            n_te = int(tail_err.sum())
            to_head = int(head[pred[tail_err]].sum())
            share = to_head / n_te if n_te else math.nan
            label_share = support / n
            null = (
                float(np.mean(head_share_labels / (1 - label_share[y[tail_err]])))
                if n_te
                else math.nan
            )
            p = (
                float(binomtest(to_head, n_te, null, alternative="greater").pvalue)
                if n_te and 0 < null < 1
                else math.nan
            )
            error_sink.update(
                {
                    "n_tail_errors": n_te,
                    "tail_errors_to_head": to_head,
                    "head_share_of_errors": share,
                    "expected_share": null,
                    "pvalue": p,
                }
            )
        else:
            error_sink.update(
                {
                    "n_tail_errors": 0,
                    "tail_errors_to_head": 0,
                    "head_share_of_errors": math.nan,
                    "expected_share": math.nan,
                    "pvalue": math.nan,
                }
            )

        # -------- logit adjustment (cross-fitted tau)
        adjustment = None
        if proba is not None:
            adjustment = self._adjust(y, pred, proba, tc, k, boots, rng)

        report = LongTailReport(
            n=n,
            n_classes=k,
            accuracy=acc,
            balanced_accuracy=ba,
            balanced_accuracy_ci=ba_ci,
            gap=acc - ba,
            per_class=per_class,
            buckets=bucket_df,
            trend_rho=rho,
            trend_pvalue=rho_p,
            error_sink=error_sink,
            adjustment=adjustment,
        )
        self._findings(report)
        return report

    # ------------------------------------------------------------------ #

    def _adjust(self, y, pred, proba, tc, k, boots, rng) -> dict[str, Any]:
        prior = (tc + 0.5) / (tc.sum() + 0.5 * k)
        preds = {t: logit_adjust(proba, prior, t) for t in self.taus}
        folds = _stratified_folds(y, self.n_folds, rng)
        adj = np.empty_like(pred)
        chosen = []
        for f in range(self.n_folds):
            tr, te = folds != f, folds == f
            if not te.any():
                continue
            scores = [balanced_accuracy(y[tr], preds[t][tr], k) for t in self.taus]
            best = self.taus[int(np.nanargmax(scores))]
            chosen.append(best)
            adj[te] = preds[best][te]
        base_ba = balanced_accuracy(y, pred, k)
        adj_ba = balanced_accuracy(y, adj, k)
        gains = np.array(
            [
                balanced_accuracy(y[b], adj[b], k) - balanced_accuracy(y[b], pred[b], k)
                for b in boots
            ]
        )
        q = (self.alpha / 2, 1 - self.alpha / 2)
        full_scores = {t: balanced_accuracy(y, preds[t], k) for t in self.taus}
        return {
            "tau_per_fold": chosen,
            "tau_median": float(np.median(chosen)),
            "balanced_accuracy_before": base_ba,
            "balanced_accuracy_after": adj_ba,
            "gain": adj_ba - base_ba,
            "gain_ci": [float(np.quantile(gains, q[0])), float(np.quantile(gains, q[1]))],
            "accuracy_change": float((adj == y).mean() - (pred == y).mean()),
            "in_sample_by_tau": full_scores,
        }

    def _findings(self, r: LongTailReport) -> None:
        f = r.findings
        b = r.buckets.set_index("bucket") if len(r.buckets) else pd.DataFrame()
        if "many" in b.index:
            head_lo = b.loc["many", "ba_ci_low"]
            for tail in ("few", "zero", "medium"):
                if tail in b.index and b.loc[tail, "ba_ci_high"] < head_lo:
                    f.append(
                        LongTailFinding(
                            "tail_gap",
                            "error" if tail in ("few", "zero") else "warning",
                            f"{tail}-shot classes are worse than head classes: balanced acc"
                            f" {b.loc[tail, 'balanced_accuracy']:.3f} vs"
                            f" {b.loc['many', 'balanced_accuracy']:.3f} (CIs disjoint)",
                            {"bucket": tail},
                        )
                    )
        if r.gap > 0.05 and r.balanced_accuracy_ci[1] < r.accuracy:
            f.append(
                LongTailFinding(
                    "headline_inflated",
                    "warning",
                    f"accuracy {r.accuracy:.3f} overstates per-class performance"
                    f" (balanced {r.balanced_accuracy:.3f})",
                    {"gap": r.gap},
                )
            )
        if not math.isnan(r.trend_pvalue) and r.trend_rho > 0 and r.trend_pvalue < self.alpha:
            f.append(
                LongTailFinding(
                    "frequency_trend",
                    "warning",
                    f"recall rises with training frequency (rho {r.trend_rho:+.2f},"
                    f" p={r.trend_pvalue:.3g})",
                    {"rho": r.trend_rho},
                )
            )
        es = r.error_sink
        if es.get("pvalue") is not None and not math.isnan(es.get("pvalue", math.nan)):
            if es["pvalue"] < self.alpha and es["head_share_of_errors"] > es["expected_share"]:
                f.append(
                    LongTailFinding(
                        "head_sink",
                        "warning",
                        f"{es['head_share_of_errors']:.0%} of tail-class errors are predicted as"
                        f" head classes ({es['expected_share']:.0%} expected)",
                        {k: es[k] for k in ("head_share_of_errors", "expected_share")},
                    )
                )
        pc = r.per_class
        dead = pc[(pc["support"] >= self.min_support) & (pc["recall_ci_high"] < 0.1)]
        if len(dead):
            f.append(
                LongTailFinding(
                    "dead_classes",
                    "error",
                    f"{len(dead)} class(es) with recall CI below 10%: "
                    + ", ".join(map(str, dead["class"].tolist()[:8])),
                    {"classes": dead["class"].tolist()},
                )
            )
        never = pc[(pc["support"] >= self.min_support) & (pc["n_predicted"] == 0)]
        if len(never):
            f.append(
                LongTailFinding(
                    "never_predicted",
                    "warning",
                    f"{len(never)} class(es) never predicted: "
                    + ", ".join(map(str, never["class"].tolist()[:8])),
                    {"classes": never["class"].tolist()},
                )
            )
        a = r.adjustment
        if a is not None and a["gain_ci"][0] > 0:
            f.append(
                LongTailFinding(
                    "adjustment_helps",
                    "info",
                    f"logit adjustment (tau ~{a['tau_median']:.2f}) raises held-out balanced"
                    f" accuracy by {a['gain']:+.3f} [{a['gain_ci'][0]:+.3f},"
                    f" {a['gain_ci'][1]:+.3f}]",
                    {"tau": a["tau_median"], "gain": a["gain"]},
                )
            )
        bad = [x for x in f if x.kind in ("tail_gap", "dead_classes", "head_sink")]
        if not bad:
            r.verdict = "no significant head/tail imbalance in performance"
        elif a is not None and a["gain_ci"][0] > 0:
            r.verdict = "tail classes underserved; a post-hoc prior correction recovers part of it"
        else:
            r.verdict = "tail classes underserved"
