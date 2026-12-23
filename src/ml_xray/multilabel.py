"""Diagnostics for multi-label classifier predictions.

A multi-label model tags each row with *any subset* of ``L`` labels (topics of
an article, findings on an X-ray, attributes of a product). Single accuracy
numbers hide most of what goes wrong: a high micro-F1 can sit on top of rare
labels that are never predicted, a model can systematically emit too few tags
per row, or two related labels can be swapped for each other.
:class:`MultilabelDiagnostics` takes a binary ``(n, L)`` truth matrix and the
model's ``(n, L)`` scores (and/or hard predictions) on held-out rows and
answers:

- **How good is each label?** Per-label support, precision and recall with
  Wilson CIs, F1, ROC-AUC with a Hanley-McNeil CI and a one-sided
  Mann-Whitney test against chance, and a paired exact test of false
  positives vs false negatives (is the label systematically over- or
  under-predicted at this threshold?). Every per-label family is corrected
  with Benjamini-Hochberg.
- **Overall quality.** Micro / macro / samples F1 with row-bootstrap CIs,
  Hamming loss, subset (exact-match) accuracy with a Wilson CI, samples
  Jaccard and macro AUC. A large macro-vs-micro gap is flagged (rare labels
  dragging).
- **Does the model emit the right number of labels per row?** Mean true vs
  predicted label cardinality, a Wilcoxon signed-rank test of the per-row
  difference, and the share of rows that get no prediction despite having
  true labels.
- **Which labels get confused?** For every ordered pair ``i -> j`` among
  rows that truly have ``i`` but not ``j``: is missing ``i`` associated with
  falsely predicting ``j`` (one-sided Fisher exact test, BH)? That is the
  multi-label analogue of a confusion-matrix off-diagonal -- a substitution.
  Pairs whose predictions are coupled beyond what the truth explains
  (spurious co-prediction: predicting one drags the other along) are tested
  with a Cochran-Mantel-Haenszel test stratified on the true pair
  configuration, so plain over-prediction of either label does not count.
- **Rare and untestable labels.** Labels below ``min_support`` positives (or
  with no positives / no negatives at all) are listed so their metrics are
  read with care.

The tool never trains anything; it only inspects predictions.

Example
-------
>>> from ml_xray.multilabel import MultilabelDiagnostics
>>> report = MultilabelDiagnostics(threshold=0.5).fit(Y_test, proba_test,
...                                                    labels=label_names)
>>> print(report.summary())
>>> report.labels        # per-label table
>>> report.confusions    # substituted label pairs
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact, mannwhitneyu, norm, rankdata, wilcoxon

__all__ = [
    "MultilabelDiagnostics",
    "MultilabelReport",
    "MultilabelFinding",
    "wilson_interval",
]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _bh_qvalues(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values); NaNs stay NaN."""
    p = np.asarray(p, dtype=float)
    q = np.full(p.size, np.nan)
    ok = np.isfinite(p)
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


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def wilson_interval(k: float, n: float, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion ``k / n``.

    Returns ``(nan, nan)`` when ``n == 0``.
    """
    if n <= 0:
        return (float("nan"), float("nan"))
    z = float(norm.ppf(1 - alpha / 2))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


def _safe_div(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    out = np.full(np.broadcast(a, b).shape, np.nan)
    np.divide(a, b, out=out, where=b > 0)
    return out


def _f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    return _safe_div(2 * tp, 2 * tp + fp + fn)


def _row_scores(Y: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row F1 and Jaccard (1 when truth and prediction are both empty)."""
    inter = (Y & P).sum(axis=1).astype(float)
    nt = Y.sum(axis=1).astype(float)
    npred = P.sum(axis=1).astype(float)
    union = nt + npred - inter
    f1 = np.where(nt + npred > 0, 2 * inter / np.maximum(nt + npred, 1), 1.0)
    jac = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    return f1, jac


def _auc(score: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """ROC-AUC (ties count half), Hanley-McNeil SE, one-sided p vs 0.5."""
    n1 = int(y.sum())
    n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return (float("nan"), float("nan"), float("nan"))
    r = rankdata(score)
    auc = float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    q1 = auc / (2 - auc)
    q2 = 2 * auc * auc / (1 + auc)
    var = (auc * (1 - auc) + (n1 - 1) * (q1 - auc**2) + (n0 - 1) * (q2 - auc**2)) / (n1 * n0)
    se = float(np.sqrt(max(var, 0.0)))
    if np.ptp(score) == 0:
        p = 1.0
    else:
        p = float(mannwhitneyu(score[y], score[~y], alternative="greater").pvalue)
    return (auc, se, p)


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


@dataclass
class MultilabelFinding:
    """One issue surfaced by :class:`MultilabelDiagnostics`.

    ``severity`` is ``"error"`` for issues that fail the
    :attr:`MultilabelReport.ok` gate and ``"warning"`` for issues worth a look
    that don't.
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

    def __str__(self) -> str:
        return f"[{self.severity}] {self.message}"


@dataclass
class MultilabelReport:
    """Result of :meth:`MultilabelDiagnostics.fit`.

    Attributes
    ----------
    n, n_labels : int
        Rows and labels evaluated.
    has_scores : bool
        Whether continuous scores were given (AUCs are NaN otherwise).
    labels : pandas.DataFrame
        One row per label: ``label``, ``support`` (true positives in the
        data), ``prevalence``, ``predicted`` (predicted positives),
        ``predicted_rate``, ``tp``/``fp``/``fn``/``tn``, ``precision`` with
        ``precision_low``/``precision_high`` (Wilson), ``recall`` with
        ``recall_low``/``recall_high``, ``f1``, ``auc`` with
        ``auc_low``/``auc_high`` (Hanley-McNeil), ``auc_p``/``auc_q``
        (one-sided vs 0.5, BH), ``bias_p``/``bias_q`` (exact two-sided
        test of FP vs FN counts, BH), ``bias`` (``"over"``, ``"under"`` or
        ``""``), ``rare`` and ``weak`` flags.
    overall : dict
        ``micro_precision``, ``micro_recall``, ``micro_f1`` (+ ``_ci``),
        ``macro_f1`` (+ ``_ci``, over labels with support or predictions),
        ``samples_f1`` (+ ``_ci``), ``samples_jaccard``, ``hamming_loss``,
        ``subset_accuracy`` (+ ``_ci``, Wilson), ``macro_auc``,
        ``n_macro_labels``.
    cardinality : dict
        ``mean_true``, ``mean_predicted``, ``mean_difference`` (predicted
        minus true), its ``p_value`` (Wilcoxon signed-rank),
        ``empty_prediction_rate`` (rows with true labels but no prediction)
        and ``label_density``.
    confusions : pandas.DataFrame
        Tested ordered pairs (``true_label`` -> ``predicted_label``):
        ``n_rows`` (rows with the true label but not the predicted one),
        ``substitutions`` (missed true label *and* false predicted label),
        ``missed`` and ``false_alarms`` in those rows, ``odds_ratio``,
        ``p_value``/``q_value`` (one-sided Fisher, BH), ``significant``.
        Sorted by q-value.
    co_predictions : pandas.DataFrame
        Tested unordered pairs: ``label_a``, ``label_b``, ``true_both``,
        ``predicted_both``, ``spurious`` (predicted together, not truly
        together), ``missed_pair`` (truly together, not predicted together),
        ``mh_odds_ratio`` (Mantel-Haenszel odds ratio of the two predictions
        within true-configuration strata), ``p_value``/``q_value`` (one-sided
        CMH, BH), ``significant``.
    findings : list of MultilabelFinding
    """

    n: int
    n_labels: int
    has_scores: bool
    thresholds: np.ndarray
    labels: pd.DataFrame
    overall: dict[str, Any]
    cardinality: dict[str, Any]
    confusions: pd.DataFrame
    co_predictions: pd.DataFrame
    findings: list[MultilabelFinding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """``True`` when no finding has ``severity == "error"``."""
        return not any(f.severity == "error" for f in self.findings)

    @property
    def weak_labels(self) -> list[str]:
        return self.labels.loc[self.labels["weak"], "label"].astype(str).tolist()

    @property
    def rare_labels(self) -> list[str]:
        return self.labels.loc[self.labels["rare"], "label"].astype(str).tolist()

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            {
                "n": self.n,
                "n_labels": self.n_labels,
                "has_scores": self.has_scores,
                "thresholds": self.thresholds,
                "labels": self.labels.astype(object).to_dict(orient="records"),
                "overall": self.overall,
                "cardinality": self.cardinality,
                "confusions": self.confusions.astype(object).to_dict(orient="records"),
                "co_predictions": self.co_predictions.astype(object).to_dict(orient="records"),
                "findings": [f.to_dict() for f in self.findings],
                "ok": self.ok,
            }
        )

    def to_json(self, path: str | None = None, **kwargs: Any) -> str:
        kwargs.setdefault("indent", 2)
        text = json.dumps(self.to_dict(), default=str, **kwargs)
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text

    def summary(self) -> str:
        o = self.overall
        c = self.cardinality

        def ci(key: str) -> str:
            lo, hi = o[f"{key}_ci"]
            return f"{o[key]:.3f} (CI {lo:.3f}..{hi:.3f})"

        lines = [
            f"Multi-label diagnostics: n={self.n}, {self.n_labels} labels, "
            f"density {c['label_density']:.3f}",
            f"  micro F1 {ci('micro_f1')}  macro F1 {ci('macro_f1')}  samples F1 "
            f"{ci('samples_f1')}",
            f"  subset accuracy {ci('subset_accuracy')}  Hamming loss "
            f"{o['hamming_loss']:.4f}  samples Jaccard {o['samples_jaccard']:.3f}",
        ]
        if self.has_scores and np.isfinite(o["macro_auc"]):
            lines.append(f"  macro AUC {o['macro_auc']:.3f}")
        p = c["p_value"]
        lines.append(
            f"  labels/row: true {c['mean_true']:.3f}, predicted {c['mean_predicted']:.3f} "
            f"(diff {c['mean_difference']:+.3f}, p={p:.3g}); empty predictions "
            f"{c['empty_prediction_rate']:.1%} of labelled rows"
        )
        sig = self.confusions[self.confusions["significant"]] if len(self.confusions) else None
        if sig is not None and len(sig):
            pairs = ", ".join(
                f"{a}->{b}" for a, b in zip(sig["true_label"][:5], sig["predicted_label"][:5])
            )
            lines.append(f"  substituted pairs: {pairs}")
        if self.findings:
            lines.append("Findings:")
            lines.extend(f"  {f}" for f in self.findings)
        lines.append("OK" if self.ok else "NOT OK")
        return "\n".join(lines)

    def to_html(self, path: str | None = None) -> str:
        from .report import _document

        html = _document("ml-xray multi-label diagnostics", multilabel_section(self))
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(html)
        return html


def multilabel_section(report: MultilabelReport) -> str:
    """Render a :class:`MultilabelReport` as an HTML section."""
    from .report import _ENV

    template = _ENV.from_string("""<h2>Multi-label classifier</h2>
<p class="subtitle">{{ r.n }} rows &bull; {{ r.n_labels }} labels &bull;
density {{ "%.3f"|format(r.cardinality.label_density) }}</p>
<div class="summary">
  <span class="pill {{ 'ok' if r.ok else 'warn' }}">{{ 'OK' if r.ok else 'NOT OK' }}</span>
  <span class="pill metric">micro F1 {{ "%.3f"|format(r.overall.micro_f1) }}</span>
  <span class="pill metric">macro F1 {{ "%.3f"|format(r.overall.macro_f1) }}</span>
  <span class="pill metric">subset acc. {{ "%.3f"|format(r.overall.subset_accuracy) }}</span>
  <span class="pill metric">Hamming {{ "%.4f"|format(r.overall.hamming_loss) }}</span>
  <span class="pill metric">labels/row {{ "%+.3f"|format(r.cardinality.mean_difference) }}</span>
</div>
{% if r.findings %}<ul>{% for f in r.findings %}<li>{{ f }}</li>{% endfor %}</ul>
{% else %}<p class="empty">Every label looks usable and no substitutions stand out. &#10003;</p>
{% endif %}
<table>
  <thead><tr><th>Label</th><th>Support</th><th>Predicted</th><th>Precision</th><th>Recall</th>
  <th>F1</th><th>AUC</th><th>Bias</th><th>Flags</th></tr></thead>
  <tbody>{% for l in labels %}<tr>
    <td class="col">{{ l.label }}</td><td>{{ l.support }}</td><td>{{ l.predicted }}</td>
    <td>{{ "%.3f"|format(l.precision) }}</td><td>{{ "%.3f"|format(l.recall) }}</td>
    <td>{{ "%.3f"|format(l.f1) }}</td><td>{{ "%.3f"|format(l.auc) }}</td>
    <td>{{ l.bias }}</td>
    <td>{% if l.weak %}<span class="neg">weak</span>{% endif %}
    {% if l.rare %}rare{% endif %}</td></tr>{% endfor %}</tbody>
</table>
{% if conf %}<h2>Substituted label pairs</h2>
<table><thead><tr><th>True</th><th>Predicted instead</th><th>Substitutions</th>
<th>Odds ratio</th><th>q</th></tr></thead>
<tbody>{% for c in conf %}<tr><td class="col">{{ c.true_label }}</td>
<td class="col">{{ c.predicted_label }}</td><td>{{ c.substitutions }}</td>
<td>{{ "%.3g"|format(c.odds_ratio) }}</td><td>{{ "%.3g"|format(c.q_value) }}</td></tr>
{% endfor %}</tbody></table>{% endif %}""")
    conf = report.confusions
    conf = conf[conf["significant"]] if len(conf) else conf
    return template.render(
        r=report,
        labels=report.labels.to_dict(orient="records"),
        conf=conf.head(20).to_dict(orient="records"),
    )


# --------------------------------------------------------------------------
# Analyzer
# --------------------------------------------------------------------------


class MultilabelDiagnostics:
    """Evaluate multi-label classifier predictions on held-out rows.

    Parameters
    ----------
    threshold : float or array-like of shape (L,)
        Score cut-off(s) turning ``y_score`` into predictions (``score >=
        threshold``). Ignored when ``y_pred`` is passed to :meth:`fit`.
    alpha : float
        Significance level (applied to BH q-values) for every test.
    min_support : int
        Labels with fewer true positives than this are flagged ``rare`` and
        are not gated as ``weak``.
    min_pair_count : int
        Minimum substitutions / spurious co-predictions for a pair to be
        tested at all.
    n_bootstrap : int
        Row-bootstrap resamples for micro/macro/samples F1 CIs (0 disables).
    random_state : int or None
    """

    def __init__(
        self,
        threshold: float | Any = 0.5,
        alpha: float = 0.05,
        min_support: int = 10,
        min_pair_count: int = 3,
        n_bootstrap: int = 200,
        random_state: int | None = 0,
    ) -> None:
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if min_support < 1:
            raise ValueError("min_support must be >= 1")
        if min_pair_count < 1:
            raise ValueError("min_pair_count must be >= 1")
        if n_bootstrap < 0:
            raise ValueError("n_bootstrap must be >= 0")
        self.threshold = threshold
        self.alpha = alpha
        self.min_support = int(min_support)
        self.min_pair_count = int(min_pair_count)
        self.n_bootstrap = int(n_bootstrap)
        self.random_state = random_state

    # ------------------------------------------------------------------ input

    @staticmethod
    def _matrix(x: Any, name: str) -> tuple[np.ndarray, list[str] | None]:
        cols = None
        if isinstance(x, pd.DataFrame):
            cols = [str(c) for c in x.columns]
            x = x.to_numpy()
        arr = np.asarray(x)
        if arr.ndim != 2:
            raise ValueError(f"{name} must be 2-D (n_rows, n_labels), got shape {arr.shape}")
        return arr, cols

    @staticmethod
    def _binary(arr: np.ndarray, name: str) -> np.ndarray:
        if arr.dtype == bool:
            return arr
        try:
            f = arr.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be numeric 0/1") from exc
        if not np.isfinite(f).all():
            raise ValueError(f"{name} contains NaN or infinite values")
        if not np.isin(f, (0.0, 1.0)).all():
            raise ValueError(f"{name} must contain only 0/1 values")
        return f.astype(bool)

    # -------------------------------------------------------------------- fit

    def fit(
        self,
        y_true: Any,
        y_score: Any | None = None,
        y_pred: Any | None = None,
        labels: list[str] | None = None,
    ) -> MultilabelReport:
        """Diagnose predictions.

        Parameters
        ----------
        y_true : array-like or DataFrame of shape (n, L)
            Binary truth matrix.
        y_score : array-like of shape (n, L), optional
            Continuous scores / probabilities (enables AUCs).
        y_pred : array-like of shape (n, L), optional
            Hard 0/1 predictions; when omitted they are ``y_score >=
            threshold``. At least one of ``y_score``/``y_pred`` is required.
        labels : list of str, optional
            Label names (defaults to DataFrame columns or ``0..L-1``).
        """
        Y_raw, cols = self._matrix(y_true, "y_true")
        Y = self._binary(Y_raw, "y_true")
        n, L = Y.shape
        if n < 2 or L < 1:
            raise ValueError("need at least 2 rows and 1 label")
        if y_score is None and y_pred is None:
            raise ValueError("pass y_score and/or y_pred")

        S = None
        if y_score is not None:
            S_raw, scols = self._matrix(y_score, "y_score")
            cols = cols or scols
            if S_raw.shape != Y.shape:
                raise ValueError(f"y_score shape {S_raw.shape} != y_true shape {Y.shape}")
            S = S_raw.astype(float)
            if not np.isfinite(S).all():
                raise ValueError("y_score contains NaN or infinite values")

        if y_pred is not None:
            P_raw, pcols = self._matrix(y_pred, "y_pred")
            cols = cols or pcols
            if P_raw.shape != Y.shape:
                raise ValueError(f"y_pred shape {P_raw.shape} != y_true shape {Y.shape}")
            P = self._binary(P_raw, "y_pred")
            thr = np.full(L, np.nan)
        else:
            thr = np.broadcast_to(np.asarray(self.threshold, dtype=float), (L,)).copy()
            P = S >= thr[None, :]

        if labels is not None:
            names = [str(v) for v in labels]
            if len(names) != L:
                raise ValueError(f"labels has {len(names)} names for {L} columns")
        else:
            names = cols if cols is not None else [str(i) for i in range(L)]
        if len(set(names)) != len(names):
            raise ValueError("label names must be unique")

        table = self._labels(Y, P, S, names)
        overall = self._overall(Y, P, table)
        card = self._cardinality(Y, P)
        conf = self._confusions(Y, P, names)
        cop = self._co_predictions(Y, P, names)
        report = MultilabelReport(
            n=n,
            n_labels=L,
            has_scores=S is not None,
            thresholds=thr,
            labels=table,
            overall=overall,
            cardinality=card,
            confusions=conf,
            co_predictions=cop,
        )
        report.findings = self._findings(report)
        return report

    # ------------------------------------------------------------- per label

    def _labels(
        self, Y: np.ndarray, P: np.ndarray, S: np.ndarray | None, names: list[str]
    ) -> pd.DataFrame:
        n, L = Y.shape
        tp = (Y & P).sum(axis=0)
        fp = (~Y & P).sum(axis=0)
        fn = (Y & ~P).sum(axis=0)
        tn = n - tp - fp - fn
        support = tp + fn
        predicted = tp + fp
        rows = []
        for j in range(L):
            plo, phi = wilson_interval(tp[j], predicted[j], self.alpha)
            rlo, rhi = wilson_interval(tp[j], support[j], self.alpha)
            if S is not None:
                auc, se, ap = _auc(S[:, j], Y[:, j])
            else:
                auc = se = ap = float("nan")
            z = float(norm.ppf(1 - self.alpha / 2))
            k = int(fp[j] + fn[j])
            bp = float(binomtest(int(fp[j]), k, 0.5).pvalue) if k > 0 else float("nan")
            rows.append(
                {
                    "label": names[j],
                    "support": int(support[j]),
                    "prevalence": support[j] / n,
                    "predicted": int(predicted[j]),
                    "predicted_rate": predicted[j] / n,
                    "tp": int(tp[j]),
                    "fp": int(fp[j]),
                    "fn": int(fn[j]),
                    "tn": int(tn[j]),
                    "precision": tp[j] / predicted[j] if predicted[j] else np.nan,
                    "precision_low": plo,
                    "precision_high": phi,
                    "recall": tp[j] / support[j] if support[j] else np.nan,
                    "recall_low": rlo,
                    "recall_high": rhi,
                    "auc": auc,
                    "auc_low": max(0.0, auc - z * se) if np.isfinite(se) else np.nan,
                    "auc_high": min(1.0, auc + z * se) if np.isfinite(se) else np.nan,
                    "auc_p": ap,
                    "bias_p": bp,
                }
            )
        t = pd.DataFrame(rows)
        t.insert(t.columns.get_loc("auc"), "f1", _f1(tp, fp, fn))
        t["auc_q"] = _bh_qvalues(t["auc_p"].to_numpy())
        t["bias_q"] = _bh_qvalues(t["bias_p"].to_numpy())
        sig = t["bias_q"] < self.alpha
        t["bias"] = np.where(sig & (t["fp"] > t["fn"]), "over", np.where(sig, "under", ""))
        t["rare"] = (t["support"] < self.min_support).to_numpy()
        testable = (~t["rare"]) & (t["support"] < n)
        never = testable & (t["predicted"] == 0)
        if S is not None:
            chance = testable & ~(t["auc_q"] < self.alpha)
        else:
            chance = pd.Series(False, index=t.index)
        t["weak"] = (never | chance).to_numpy()
        return t

    # ---------------------------------------------------------------- overall

    def _overall(self, Y: np.ndarray, P: np.ndarray, table: pd.DataFrame) -> dict[str, Any]:
        n, L = Y.shape
        TP = (Y & P).astype(np.int64)
        FP = (~Y & P).astype(np.int64)
        FN = (Y & ~P).astype(np.int64)
        row_f1, row_jac = _row_scores(Y, P)
        exact = (Y == P).all(axis=1)

        def stats(w: np.ndarray) -> tuple[float, float, float]:
            tp, fp, fn = w @ TP, w @ FP, w @ FN
            micro = float(_f1(tp.sum(), fp.sum(), fn.sum()))
            used = (tp + fp + fn) > 0
            macro = float(np.mean(_f1(tp[used], fp[used], fn[used]))) if used.any() else np.nan
            samples = float(w @ row_f1 / w.sum())
            return micro, macro, samples

        ones = np.ones(n)
        micro, macro, samples = stats(ones)
        tp_s, fp_s, fn_s = TP.sum(), FP.sum(), FN.sum()
        nan2 = (float("nan"), float("nan"))
        cis = {"micro_f1": nan2, "macro_f1": nan2, "samples_f1": nan2}
        if self.n_bootstrap > 0:
            rng = np.random.default_rng(self.random_state)
            boot = np.empty((self.n_bootstrap, 3))
            for b in range(self.n_bootstrap):
                w = rng.multinomial(n, np.full(n, 1.0 / n)).astype(float)
                boot[b] = stats(w)
            a = self.alpha / 2
            for i, key in enumerate(("micro_f1", "macro_f1", "samples_f1")):
                col = boot[:, i][np.isfinite(boot[:, i])]
                if col.size:
                    cis[key] = (float(np.quantile(col, a)), float(np.quantile(col, 1 - a)))
        auc = table["auc"].to_numpy(dtype=float)
        k_exact = int(exact.sum())
        used = int(((table["tp"] + table["fp"] + table["fn"]) > 0).sum())
        return {
            "micro_precision": float(_safe_div(tp_s, tp_s + fp_s)),
            "micro_recall": float(_safe_div(tp_s, tp_s + fn_s)),
            "micro_f1": micro,
            "micro_f1_ci": cis["micro_f1"],
            "macro_f1": macro,
            "macro_f1_ci": cis["macro_f1"],
            "n_macro_labels": used,
            "samples_f1": samples,
            "samples_f1_ci": cis["samples_f1"],
            "samples_jaccard": float(row_jac.mean()),
            "hamming_loss": float((Y != P).sum() / (n * L)),
            "subset_accuracy": k_exact / n,
            "subset_accuracy_ci": wilson_interval(k_exact, n, self.alpha),
            "macro_auc": float(np.nanmean(auc)) if np.isfinite(auc).any() else float("nan"),
        }

    # ------------------------------------------------------------ cardinality

    @staticmethod
    def _cardinality(Y: np.ndarray, P: np.ndarray) -> dict[str, Any]:
        nt = Y.sum(axis=1).astype(float)
        npred = P.sum(axis=1).astype(float)
        d = npred - nt
        if np.all(d == 0):
            p = 1.0
        else:
            p = float(wilcoxon(npred, nt, zero_method="wilcox").pvalue)
        labelled = nt > 0
        empty = float(((npred == 0) & labelled).sum() / labelled.sum()) if labelled.any() else 0.0
        return {
            "mean_true": float(nt.mean()),
            "mean_predicted": float(npred.mean()),
            "mean_difference": float(d.mean()),
            "p_value": p,
            "empty_prediction_rate": empty,
            "label_density": float(nt.mean() / Y.shape[1]),
        }

    # -------------------------------------------------------------- pairwise

    def _confusions(self, Y: np.ndarray, P: np.ndarray, names: list[str]) -> pd.DataFrame:
        cols = [
            "true_label",
            "predicted_label",
            "n_rows",
            "substitutions",
            "missed",
            "false_alarms",
            "odds_ratio",
            "p_value",
            "q_value",
            "significant",
        ]
        Yf = Y.astype(float)
        notY = 1.0 - Yf
        miss = Yf * (~P)  # true label i missed
        false = notY * P  # label j falsely predicted
        n_pop = Yf.T @ notY  # rows with i and without j
        a = miss.T @ false  # missed i and false j
        missed = miss.T @ notY
        alarms = Yf.T @ false
        np.fill_diagonal(a, 0)
        ii, jj = np.nonzero(a >= self.min_pair_count)
        rows = []
        for i, j in zip(ii, jj):
            av = int(a[i, j])
            b = int(missed[i, j]) - av
            c = int(alarms[i, j]) - av
            d = int(n_pop[i, j]) - av - b - c
            orat, p = fisher_exact([[av, b], [c, d]], alternative="greater")
            rows.append(
                [names[i], names[j], int(n_pop[i, j]), av, av + b, av + c, float(orat), float(p)]
            )
        df = pd.DataFrame(rows, columns=cols[:8])
        df["q_value"] = _bh_qvalues(df["p_value"].to_numpy()) if len(df) else []
        df["significant"] = df["q_value"] < self.alpha
        return df.sort_values(["q_value", "substitutions"], ascending=[True, False]).reset_index(
            drop=True
        )[cols]

    def _co_predictions(self, Y: np.ndarray, P: np.ndarray, names: list[str]) -> pd.DataFrame:
        cols = [
            "label_a",
            "label_b",
            "true_both",
            "predicted_both",
            "spurious",
            "missed_pair",
            "mh_odds_ratio",
            "p_value",
            "q_value",
            "significant",
        ]
        Yf = Y.astype(float)
        Pf = P.astype(float)
        YP = Yf * Pf
        both_true = Yf.T @ Yf
        both_pred = Pf.T @ Pf
        both_all = YP.T @ YP
        spurious = both_pred - both_all
        missed = both_true - both_all
        # Cochran-Mantel-Haenszel: are the two labels' predictions associated
        # *given* the true (a, b) configuration? Conditional independence is
        # what an honest per-label model produces; marginal over-prediction
        # alone does not create an association.
        L = Y.shape[1]
        sum_a = np.zeros((L, L))
        sum_e = np.zeros((L, L))
        sum_v = np.zeros((L, L))
        or_num = np.zeros((L, L))
        or_den = np.zeros((L, L))
        for u in (0.0, 1.0):
            Mu = (Yf == u).astype(float)
            MuP = Mu * Pf
            for v in (0.0, 1.0):
                Mv = (Yf == v).astype(float)
                MvP = Mv * Pf
                nk = Mu.T @ Mv
                a = MuP.T @ MvP
                r1 = MuP.T @ Mv
                c1 = Mu.T @ MvP
                r0, c0 = nk - r1, nk - c1
                b, c = r1 - a, c1 - a
                d = nk - a - b - c
                ok = nk > 1
                with np.errstate(divide="ignore", invalid="ignore"):
                    sum_a += np.where(ok, a, 0)
                    sum_e += np.where(ok, r1 * c1 / nk, 0)
                    sum_v += np.where(ok, r1 * r0 * c1 * c0 / (nk * nk * (nk - 1)), 0)
                    or_num += np.where(ok, a * d / nk, 0)
                    or_den += np.where(ok, b * c / nk, 0)
        iu, ju = np.triu_indices(L, k=1)
        keep = spurious[iu, ju] >= self.min_pair_count
        rows = []
        for i, j in zip(iu[keep], ju[keep]):
            var = sum_v[i, j]
            if var > 0:
                z = (sum_a[i, j] - sum_e[i, j] - 0.5) / np.sqrt(var)
                p = float(norm.sf(z))
            else:
                p = float("nan")
            orat = or_num[i, j] / or_den[i, j] if or_den[i, j] > 0 else float("inf")
            rows.append(
                [
                    names[i],
                    names[j],
                    int(both_true[i, j]),
                    int(both_pred[i, j]),
                    int(spurious[i, j]),
                    int(missed[i, j]),
                    float(orat),
                    p,
                ]
            )
        df = pd.DataFrame(rows, columns=cols[:8])
        df["q_value"] = _bh_qvalues(df["p_value"].to_numpy()) if len(df) else []
        df["significant"] = df["q_value"] < self.alpha
        return df.sort_values(["q_value", "spurious"], ascending=[True, False]).reset_index(
            drop=True
        )[cols]

    # --------------------------------------------------------------- findings

    def _findings(self, r: MultilabelReport) -> list[MultilabelFinding]:
        out: list[MultilabelFinding] = []
        t = r.labels
        n = r.n

        never = t[t["weak"] & (t["predicted"] == 0)]
        if len(never):
            out.append(
                MultilabelFinding(
                    "never_predicted",
                    "error",
                    f"{len(never)} label(s) with >= {self.min_support} positives are never "
                    f"predicted: {', '.join(never['label'].astype(str)[:10])}",
                    {"labels": never["label"].tolist(), "support": never["support"].tolist()},
                )
            )
        chance = t[t["weak"] & (t["predicted"] > 0)]
        if len(chance):
            out.append(
                MultilabelFinding(
                    "chance_ranking",
                    "error",
                    f"{len(chance)} label(s) rank no better than chance (AUC not > 0.5 at "
                    f"q<{self.alpha}): {', '.join(chance['label'].astype(str)[:10])}",
                    {"labels": chance["label"].tolist(), "auc": chance["auc"].tolist()},
                )
            )
        for side in ("over", "under"):
            sub = t[t["bias"] == side]
            if len(sub):
                word = "more" if side == "over" else "fewer"
                out.append(
                    MultilabelFinding(
                        f"{side}_predicted",
                        "warning",
                        f"{len(sub)} label(s) predicted significantly {word} often than they "
                        f"occur (FP vs FN, BH q<{self.alpha}): "
                        f"{', '.join(sub['label'].astype(str)[:10])}",
                        {
                            "labels": sub["label"].tolist(),
                            "prevalence": sub["prevalence"].tolist(),
                            "predicted_rate": sub["predicted_rate"].tolist(),
                        },
                    )
                )

        c = r.cardinality
        if c["p_value"] < self.alpha and abs(c["mean_difference"]) >= 0.1:
            word = "too many" if c["mean_difference"] > 0 else "too few"
            out.append(
                MultilabelFinding(
                    "cardinality_bias",
                    "warning",
                    f"The model emits {word} labels per row: {c['mean_predicted']:.2f} predicted "
                    f"vs {c['mean_true']:.2f} true (p={c['p_value']:.3g})",
                    dict(c),
                )
            )
        if c["empty_prediction_rate"] >= 0.1:
            out.append(
                MultilabelFinding(
                    "empty_predictions",
                    "warning",
                    f"{c['empty_prediction_rate']:.0%} of rows with true labels get no "
                    "predicted label at all (threshold too high?)",
                    {"empty_prediction_rate": c["empty_prediction_rate"]},
                )
            )

        sig = r.confusions[r.confusions["significant"]] if len(r.confusions) else r.confusions
        if len(sig):
            pairs = [f"{a}->{b}" for a, b in zip(sig["true_label"], sig["predicted_label"])]
            out.append(
                MultilabelFinding(
                    "label_substitution",
                    "warning",
                    f"{len(sig)} label pair(s) get substituted (missing the true label goes "
                    f"with predicting the other): {', '.join(pairs[:8])}",
                    {"pairs": pairs, "substitutions": sig["substitutions"].tolist()},
                )
            )
        sp = (
            r.co_predictions[r.co_predictions["significant"]]
            if len(r.co_predictions)
            else r.co_predictions
        )
        if len(sp):
            pairs = [f"{a}+{b}" for a, b in zip(sp["label_a"], sp["label_b"])]
            out.append(
                MultilabelFinding(
                    "spurious_co_prediction",
                    "warning",
                    f"{len(sp)} label pair(s) are predicted together more often than they "
                    f"truly co-occur: {', '.join(pairs[:8])}",
                    {"pairs": pairs, "spurious": sp["spurious"].tolist()},
                )
            )

        empty = t[(t["support"] == 0) | (t["support"] == n)]
        if len(empty):
            out.append(
                MultilabelFinding(
                    "untestable_labels",
                    "warning",
                    f"{len(empty)} label(s) have no positives or no negatives in this data "
                    f"(recall/AUC undefined): {', '.join(empty['label'].astype(str)[:10])}",
                    {"labels": empty["label"].tolist()},
                )
            )
        rare = t[t["rare"] & (t["support"] > 0)]
        if len(rare):
            out.append(
                MultilabelFinding(
                    "rare_labels",
                    "warning",
                    f"{len(rare)} label(s) have fewer than {self.min_support} positives; "
                    f"their metrics are noisy: {', '.join(rare['label'].astype(str)[:10])}",
                    {"labels": rare["label"].tolist(), "support": rare["support"].tolist()},
                )
            )
        o = r.overall
        if np.isfinite(o["macro_f1"]) and o["micro_f1"] - o["macro_f1"] >= 0.15:
            out.append(
                MultilabelFinding(
                    "macro_gap",
                    "warning",
                    f"Macro F1 {o['macro_f1']:.3f} trails micro F1 {o['micro_f1']:.3f}: a few "
                    "frequent labels carry the score while many labels do poorly",
                    {"micro_f1": o["micro_f1"], "macro_f1": o["macro_f1"]},
                )
            )
        return out
