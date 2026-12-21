"""Confusion-structure diagnostics for classifiers.

:class:`ConfusionAnalysis` takes ground-truth labels and a model's predicted
labels (no model, no training) and answers three questions that a bare
confusion matrix leaves to eyeballing:

* **Which classes are weak?** Per-class precision and recall with Wilson
  confidence intervals, each tested against the rest of the classes with a
  one-sided Fisher exact test (Benjamini-Hochberg across classes), so a class
  is only flagged when it is *significantly* worse than the others, not merely
  small and noisy. Classes that occur but are never predicted are reported.
* **Where do the errors go?** For each true class, its errors should spread over
  the wrong classes roughly in proportion to their prevalence (a model that
  guesses wrongly tends to guess common classes). A pair ``true -> pred``
  that soaks up far more of the errors than that (one-sided binomial test,
  BH across pairs, plus a minimum count and lift) is a *systematically
  confused pair* -- usually a labelling-guideline overlap or a missing feature.
* **Is the confusion one-directional?** For a class pair ``{a, b}``, the rate
  at which ``a`` is called ``b`` (per ``a`` row) is compared with the rate at
  which ``b`` is called ``a`` (per ``b`` row). Conditional on the pair's total
  swaps, the split is binomial under equal rates; a significant imbalance
  means the model has a directional bias (e.g. collapsing a minority class
  into its majority neighbour).

Headline numbers (accuracy with CI, balanced accuracy, macro / weighted F1,
Cohen's kappa) are included so one report covers the classifier.

Example
-------
>>> from ml_xray.confusion import ConfusionAnalysis
>>> report = ConfusionAnalysis().fit(y_true, y_pred)  # doctest: +SKIP
>>> print(report.summary())  # doctest: +SKIP
>>> report.ok  # doctest: +SKIP
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["ConfusionAnalysis", "ConfusionReport", "wilson_interval", "bh_qvalues"]


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (``(nan, nan)`` when ``n == 0``)."""
    if n <= 0:
        return (float("nan"), float("nan"))
    z = float(stats.norm.ppf(0.5 + confidence / 2.0))
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bh_qvalues(p_values) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values); NaNs stay NaN and are not counted."""
    p = np.asarray(p_values, dtype=float)
    q = np.full(p.shape, np.nan)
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


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return None if not np.isfinite(v) else v
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _fmt(label: Any) -> str:
    return repr(label) if isinstance(label, str) else str(label)


@dataclass
class ConfusionReport:
    """Result of :meth:`ConfusionAnalysis.fit`.

    Attributes
    ----------
    labels : list
        Class labels in matrix order.
    matrix : pandas.DataFrame
        Counts; rows are true labels, columns predicted labels.
    per_class : pandas.DataFrame
        One row per class: support, predicted count, precision / recall / F1
        with Wilson CIs, one-sided Fisher p / q values against the other
        classes, and ``weak_recall`` / ``weak_precision`` flags.
    pairs : pandas.DataFrame
        One row per off-diagonal ``(true, pred)`` cell of a true class with
        errors: count, share of that class's errors, expected count, lift,
        p / q values and a ``flagged`` column.
    asymmetry : pandas.DataFrame
        One row per unordered class pair with any swaps: both directional
        counts and rates, rate ratio, p / q values and ``flagged``.
    overall : dict
        n, accuracy (+ CI), balanced accuracy, macro / weighted F1, kappa.
    findings : list of str
        Human-readable flagged issues (empty when nothing is significant).
    """

    labels: list
    matrix: pd.DataFrame
    per_class: pd.DataFrame
    pairs: pd.DataFrame
    asymmetry: pd.DataFrame
    overall: dict
    findings: list = field(default_factory=list)
    params: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """``True`` when no class, pair or direction was flagged."""
        return not self.findings

    @property
    def confused_pairs(self) -> pd.DataFrame:
        """Flagged rows of :attr:`pairs`, most over-represented first."""
        return self.pairs[self.pairs["flagged"]].sort_values("lift", ascending=False)

    def normalized(self, axis: str = "true") -> pd.DataFrame:
        """Row- (``"true"``, i.e. recall view) or column- (``"pred"``) normalised matrix."""
        if axis not in ("true", "pred"):
            raise ValueError("axis must be 'true' or 'pred'")
        m = self.matrix.astype(float)
        if axis == "true":
            return m.div(m.sum(axis=1).replace(0, np.nan), axis=0)
        return m.div(m.sum(axis=0).replace(0, np.nan), axis=1)

    def frame(self) -> pd.DataFrame:
        """Alias for :attr:`per_class`."""
        return self.per_class.copy()

    def summary(self) -> str:
        o = self.overall
        lines = [
            f"Confusion analysis: n={o['n']}, {len(self.labels)} classes",
            f"  accuracy {o['accuracy']:.3f} [{o['accuracy_lo']:.3f}, {o['accuracy_hi']:.3f}]"
            f"  balanced {o['balanced_accuracy']:.3f}  macro-F1 {o['macro_f1']:.3f}"
            f"  weighted-F1 {o['weighted_f1']:.3f}  kappa {o['kappa']:.3f}",
        ]
        if self.findings:
            lines.append(f"  {len(self.findings)} finding(s):")
            lines.extend(f"  - {f}" for f in self.findings)
        else:
            lines.append("  no significant confusion structure found")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return _jsonable(
            {
                "labels": list(self.labels),
                "overall": self.overall,
                "ok": self.ok,
                "findings": list(self.findings),
                "matrix": self.matrix.values.tolist(),
                "per_class": self.per_class.reset_index().to_dict(orient="records"),
                "pairs": self.pairs.to_dict(orient="records"),
                "asymmetry": self.asymmetry.to_dict(orient="records"),
                "params": self.params,
            }
        )

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def __repr__(self) -> str:
        return (
            f"ConfusionReport(n={self.overall['n']}, classes={len(self.labels)}, "
            f"findings={len(self.findings)})"
        )


class ConfusionAnalysis:
    """Test a classifier's confusion matrix for weak classes and structured errors.

    Parameters
    ----------
    alpha : float
        False-discovery rate for each Benjamini-Hochberg family (class tests,
        pair tests, asymmetry tests).
    min_count : int
        A confused pair / asymmetric direction needs at least this many
        mistakes to be flagged (keeps tiny-but-significant cells out).
    min_lift : float
        A confused pair must hold at least ``min_lift`` times its expected
        share of the class's errors.
    min_rate_ratio : float
        An asymmetric pair must have one direction's per-row rate at least this
        many times the other's.
    confidence : float
        Level of the Wilson intervals.
    labels : sequence, optional
        Class order. Defaults to the sorted union of observed labels. Values
        outside ``labels`` raise ``ValueError``.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        min_count: int = 5,
        min_lift: float = 2.0,
        min_rate_ratio: float = 2.0,
        confidence: float = 0.95,
        labels=None,
    ) -> None:
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if not 0 < confidence < 1:
            raise ValueError("confidence must be in (0, 1)")
        if min_count < 1:
            raise ValueError("min_count must be >= 1")
        if min_lift < 1 or min_rate_ratio < 1:
            raise ValueError("min_lift and min_rate_ratio must be >= 1")
        self.alpha = alpha
        self.min_count = int(min_count)
        self.min_lift = float(min_lift)
        self.min_rate_ratio = float(min_rate_ratio)
        self.confidence = confidence
        self.labels = None if labels is None else list(labels)

    # ------------------------------------------------------------------ inputs
    def _prepare(self, y_true, y_pred) -> tuple[np.ndarray, np.ndarray, list]:
        yt = pd.Series(np.asarray(y_true, dtype=object).ravel())
        yp = pd.Series(np.asarray(y_pred, dtype=object).ravel())
        if np.ndim(y_pred) == 2 and np.shape(y_pred)[1] > 1:
            raise ValueError("y_pred must be predicted labels, not a probability matrix")
        if len(yt) != len(yp):
            raise ValueError(f"y_true has {len(yt)} rows but y_pred has {len(yp)}")
        if len(yt) == 0:
            raise ValueError("no rows to analyse")
        if yt.isna().any() or yp.isna().any():
            raise ValueError("y_true / y_pred contain missing values; drop or impute them first")
        if self.labels is not None:
            labels = list(self.labels)
            if len(set(labels)) != len(labels):
                raise ValueError("labels contains duplicates")
            unknown = (set(yt) | set(yp)) - set(labels)
            if unknown:
                raise ValueError(f"values not in labels: {sorted(map(str, unknown))[:5]}")
        else:
            seen = list(pd.unique(pd.concat([yt, yp], ignore_index=True)))
            try:
                labels = sorted(seen)
            except TypeError:
                labels = seen
        if len(labels) < 2:
            raise ValueError("need at least two classes")
        index = {lab: i for i, lab in enumerate(labels)}
        return yt.map(index).to_numpy(int), yp.map(index).to_numpy(int), labels

    # -------------------------------------------------------------------- fit
    def fit(self, y_true, y_pred) -> ConfusionReport:
        """Analyse ``y_true`` vs ``y_pred`` (1-D label arrays of equal length)."""
        ti, pi, labels = self._prepare(y_true, y_pred)
        k = len(labels)
        cm = np.zeros((k, k), dtype=np.int64)
        np.add.at(cm, (ti, pi), 1)
        per_class = self._per_class(cm, labels)
        pairs = self._pairs(cm, labels)
        asym = self._asymmetry(cm, labels)
        overall = self._overall(cm, per_class)
        findings = self._findings(per_class, pairs, asym, labels)
        matrix = pd.DataFrame(
            cm,
            index=pd.Index(labels, name="true"),
            columns=pd.Index(labels, name="pred"),
        )
        return ConfusionReport(
            labels=labels,
            matrix=matrix,
            per_class=per_class,
            pairs=pairs,
            asymmetry=asym,
            overall=overall,
            findings=findings,
            params={
                "alpha": self.alpha,
                "min_count": self.min_count,
                "min_lift": self.min_lift,
                "min_rate_ratio": self.min_rate_ratio,
                "confidence": self.confidence,
            },
        )

    def _per_class(self, cm: np.ndarray, labels: list) -> pd.DataFrame:
        tp = np.diag(cm)
        support = cm.sum(axis=1)
        predicted = cm.sum(axis=0)
        n = cm.sum()
        rows = []
        for i, lab in enumerate(labels):
            rec_lo, rec_hi = wilson_interval(tp[i], support[i], self.confidence)
            pre_lo, pre_hi = wilson_interval(tp[i], predicted[i], self.confidence)
            rec = tp[i] / support[i] if support[i] else np.nan
            pre = tp[i] / predicted[i] if predicted[i] else np.nan
            if support[i] == 0:
                f1 = np.nan
            elif predicted[i] == 0 or tp[i] == 0:
                f1 = 0.0
            else:
                f1 = 2 * pre * rec / (pre + rec)
            # recall of this class vs pooled recall of the others (one-sided: worse)
            other_tp, other_n = tp.sum() - tp[i], n - support[i]
            p_rec = np.nan
            if support[i] > 0 and other_n > 0:
                p_rec = stats.fisher_exact(
                    [[tp[i], support[i] - tp[i]], [other_tp, other_n - other_tp]],
                    alternative="less",
                )[1]
            other_pred = n - predicted[i]
            p_pre = np.nan
            if predicted[i] > 0 and other_pred > 0:
                p_pre = stats.fisher_exact(
                    [[tp[i], predicted[i] - tp[i]], [other_tp, other_pred - other_tp]],
                    alternative="less",
                )[1]
            rows.append(
                {
                    "label": lab,
                    "support": int(support[i]),
                    "predicted": int(predicted[i]),
                    "tp": int(tp[i]),
                    "precision": pre,
                    "precision_lo": pre_lo,
                    "precision_hi": pre_hi,
                    "recall": rec,
                    "recall_lo": rec_lo,
                    "recall_hi": rec_hi,
                    "f1": f1,
                    "recall_p": p_rec,
                    "precision_p": p_pre,
                }
            )
        df = pd.DataFrame(rows).set_index("label")
        # one BH family over all 2K class-level tests
        q = bh_qvalues(np.concatenate([df["recall_p"].to_numpy(), df["precision_p"].to_numpy()]))
        k = len(df)
        df["recall_q"] = q[:k]
        df["precision_q"] = q[k:]
        df["weak_recall"] = (df["recall_q"] <= self.alpha).fillna(False).astype(bool)
        df["weak_precision"] = (df["precision_q"] <= self.alpha).fillna(False).astype(bool)
        df["never_predicted"] = (df["support"] > 0) & (df["predicted"] == 0)
        return df

    def _pairs(self, cm: np.ndarray, labels: list) -> pd.DataFrame:
        k = len(labels)
        support = cm.sum(axis=1).astype(float)
        rows = []
        for i in range(k):
            errors = int(cm[i].sum() - cm[i, i])
            if errors == 0:
                continue
            # null: errors land on wrong classes in proportion to their prevalence.
            # Prevalence (not the model's own prediction counts) keeps one "sink"
            # class that absorbs several classes' errors from masking itself.
            weights = support + 0.5
            weights[i] = 0.0
            share = weights / weights.sum()
            for j in range(k):
                if j == i:
                    continue
                count = int(cm[i, j])
                expected = errors * share[j]
                if k > 2:
                    p = stats.binomtest(count, errors, share[j], alternative="greater").pvalue
                else:
                    p = np.nan  # one wrong class: nothing to concentrate on
                rows.append(
                    {
                        "true": labels[i],
                        "pred": labels[j],
                        "count": count,
                        "class_errors": errors,
                        "share_of_errors": count / errors,
                        "expected": expected,
                        "lift": count / expected if expected > 0 else np.nan,
                        "rate": count / cm[i].sum(),
                        "p": p,
                    }
                )
        cols = [
            "true",
            "pred",
            "count",
            "class_errors",
            "share_of_errors",
            "expected",
            "lift",
            "rate",
            "p",
        ]
        df = pd.DataFrame(rows, columns=cols)
        df["q"] = bh_qvalues(df["p"].to_numpy(float)) if len(df) else []
        df["flagged"] = (
            (df["q"] <= self.alpha)
            & (df["count"] >= self.min_count)
            & (df["lift"] >= self.min_lift)
        ).astype(bool)
        return df

    def _asymmetry(self, cm: np.ndarray, labels: list) -> pd.DataFrame:
        k = len(labels)
        support = cm.sum(axis=1)
        rows = []
        for a in range(k):
            for b in range(a + 1, k):
                n_ab, n_ba = int(cm[a, b]), int(cm[b, a])
                m = n_ab + n_ba
                if m == 0 or support[a] == 0 or support[b] == 0:
                    continue
                # equal per-row swap rates => n_ab | m ~ Bin(m, N_a / (N_a + N_b))
                share = support[a] / (support[a] + support[b])
                p = stats.binomtest(n_ab, m, share, alternative="two-sided").pvalue
                rate_ab, rate_ba = n_ab / support[a], n_ba / support[b]
                hi, lo = max(rate_ab, rate_ba), min(rate_ab, rate_ba)
                rows.append(
                    {
                        "a": labels[a],
                        "b": labels[b],
                        "a_as_b": n_ab,
                        "b_as_a": n_ba,
                        "rate_a_as_b": rate_ab,
                        "rate_b_as_a": rate_ba,
                        "rate_ratio": hi / lo if lo > 0 else np.inf,
                        "p": p,
                    }
                )
        cols = ["a", "b", "a_as_b", "b_as_a", "rate_a_as_b", "rate_b_as_a", "rate_ratio", "p"]
        df = pd.DataFrame(rows, columns=cols)
        df["q"] = bh_qvalues(df["p"].to_numpy(float)) if len(df) else []
        dominant = df[["a_as_b", "b_as_a"]].max(axis=1) if len(df) else pd.Series(dtype=float)
        df["flagged"] = (
            (df["q"] <= self.alpha)
            & (dominant >= self.min_count)
            & (df["rate_ratio"] >= self.min_rate_ratio)
        ).astype(bool)
        return df

    def _overall(self, cm: np.ndarray, per_class: pd.DataFrame) -> dict:
        n = int(cm.sum())
        correct = int(np.trace(cm))
        lo, hi = wilson_interval(correct, n, self.confidence)
        support = per_class["support"].to_numpy(float)
        present = support > 0
        f1 = per_class["f1"].to_numpy(float)
        pe = float((cm.sum(axis=1) * cm.sum(axis=0)).sum()) / (n * n)
        acc = correct / n
        kappa = (acc - pe) / (1 - pe) if pe < 1 else np.nan
        return {
            "n": n,
            "accuracy": acc,
            "accuracy_lo": lo,
            "accuracy_hi": hi,
            "balanced_accuracy": float(np.nanmean(per_class["recall"].to_numpy(float)[present])),
            "macro_f1": float(np.mean(f1[present])),
            "weighted_f1": float(np.sum(f1[present] * support[present]) / support.sum()),
            "kappa": kappa,
        }

    def _findings(self, per_class, pairs, asym, labels) -> list:
        out = []
        for lab, row in per_class.iterrows():
            if row["never_predicted"]:
                out.append(f"class {_fmt(lab)}: {row['support']} rows but never predicted")
            elif row["weak_recall"]:
                out.append(
                    f"class {_fmt(lab)}: recall {row['recall']:.2f} "
                    f"[{row['recall_lo']:.2f}, {row['recall_hi']:.2f}] is significantly below "
                    f"the other classes (q={row['recall_q']:.2g})"
                )
            if row["weak_precision"]:
                out.append(
                    f"class {_fmt(lab)}: precision {row['precision']:.2f} "
                    f"[{row['precision_lo']:.2f}, {row['precision_hi']:.2f}] is significantly "
                    f"below the other classes (q={row['precision_q']:.2g})"
                )
        absent = per_class[(per_class["support"] == 0) & (per_class["predicted"] > 0)]
        for lab, row in absent.iterrows():
            out.append(
                f"class {_fmt(lab)}: predicted {row['predicted']} times but absent in y_true"
            )
        for _, r in pairs[pairs["flagged"]].sort_values("lift", ascending=False).iterrows():
            out.append(
                f"{_fmt(r['true'])} -> {_fmt(r['pred'])}: {r['count']} of {r['class_errors']} "
                f"{_fmt(r['true'])} errors ({r['share_of_errors']:.0%}), {r['lift']:.1f}x the "
                f"expected share (q={r['q']:.2g})"
            )
        for _, r in asym[asym["flagged"]].sort_values("q").iterrows():
            if r["rate_a_as_b"] >= r["rate_b_as_a"]:
                src, dst, hi, lo = r["a"], r["b"], r["rate_a_as_b"], r["rate_b_as_a"]
            else:
                src, dst, hi, lo = r["b"], r["a"], r["rate_b_as_a"], r["rate_a_as_b"]
            out.append(
                f"one-directional: {_fmt(src)} is called {_fmt(dst)} in {hi:.1%} of its rows, "
                f"but {_fmt(dst)} is called {_fmt(src)} in only {lo:.1%} (q={r['q']:.2g})"
            )
        return out
