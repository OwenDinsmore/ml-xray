"""Inter-annotator agreement QA for multi-rater labels.

Before a model is trained on human labels -- content moderation, medical
image grades, sentiment, relevance judgements, ranking of search results --
the labels themselves deserve an audit: do annotators agree more than chance,
which annotators drift from the panel, which classes are ambiguous, and which
items should be re-labelled or adjudicated? This module answers those
questions from the raw ratings alone. It never trains a model.

Input is either a *long* table (one row per ``item, annotator, label``) or a
*wide* matrix (rows are items, columns annotators, missing ratings as
``NaN``/``None``). Items may be rated by different numbers of annotators.

:class:`AnnotatorAgreement` reports

- **Krippendorff's alpha** at the chosen measurement level (``nominal``,
  ``ordinal``, ``interval`` or ``ratio``), which handles missing ratings and
  any number of annotators, with an item-bootstrap 95% CI; alongside it the
  observed vs expected pairable disagreement, Fleiss' kappa (generalised to
  a varying number of raters per item) and raw pairwise percent agreement;
- **per-annotator table**: items rated, agreement with the leave-one-out
  plurality of the other annotators (Wilson CI) tested against the pooled
  rate of everyone else (Fisher exact, Benjamini-Hochberg across
  annotators; comparisons share items, so treat it as a screen); a paired
  *label-use bias* test per class -- does this annotator use a class more or
  less often than the others **on the same items** (so a hard batch of items
  does not count as bias)?; and for ordered levels a *severity* (mean signed
  deviation from the others' mean on the same items, paired t-test). Bias
  and severity use a sequential screen: the most extreme significant
  annotator is flagged and dropped from the reference before the rest are
  re-tested, so one biased rater does not make the whole panel look biased;
- **per-class table**: how often each class is used, the one-vs-rest alpha
  (is this category reliably recognised?) and the specific agreement
  ``o_kk / n_k`` against its chance level;
- **confused class pairs**: off-diagonal cells of the coincidence matrix with
  their observed / expected-by-chance ratio;
- **per-item table**: number of ratings, plurality label and share, whether
  there is a strict majority, and the label entropy -- the items to send to
  adjudication;
- **pairwise Cohen's kappa** between every pair of annotators that share
  enough items.

Thresholds in the findings follow Krippendorff's guidance (``alpha >= 0.8``
reliable, ``0.667 <= alpha < 0.8`` tentative conclusions only).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .slices.metrics import benjamini_hochberg

__all__ = [
    "AnnotatorAgreement",
    "AgreementReport",
    "AnnotatorStats",
    "ClassAgreement",
    "krippendorff_alpha",
    "fleiss_kappa",
    "cohen_kappa",
]

_LEVELS = ("nominal", "ordinal", "interval", "ratio")


# --------------------------------------------------------------------------
# Core helpers
# --------------------------------------------------------------------------


def _is_missing(v: Any) -> bool:
    if v is None:
        return True
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def _pair_entries(
    item: np.ndarray, code: np.ndarray, n_items: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sparse per-item coincidence contributions.

    Returns ``(item_of_entry, c, k, weight)``: item ``u`` with ``m_u >= 2``
    ratings contributes ``count_c * (count_k - [c == k]) / (m_u - 1)`` to cell
    ``(c, k)`` of the coincidence matrix.
    """
    order = np.lexsort((code, item))
    item, code = item[order], code[order]
    m = np.bincount(item, minlength=n_items)
    # unique (item, code) with counts
    key_change = np.ones(item.size, dtype=bool)
    key_change[1:] = (item[1:] != item[:-1]) | (code[1:] != code[:-1])
    starts = np.flatnonzero(key_change)
    cnt = np.diff(np.append(starts, item.size))
    u_item = item[starts]
    u_code = code[starts]
    keep = m[u_item] >= 2
    u_item, u_code, cnt = u_item[keep], u_code[keep], cnt[keep]
    if u_item.size == 0:
        e = np.zeros(0, dtype=int)
        return e, e, e, np.zeros(0)
    # all pairs of distinct codes within an item (including c == k)
    grp_start = np.flatnonzero(np.r_[True, u_item[1:] != u_item[:-1]])
    grp_len = np.diff(np.append(grp_start, u_item.size))
    out_i, out_c, out_k, out_w = [], [], [], []
    for g0, gl in zip(grp_start, grp_len):
        sl = slice(g0, g0 + gl)
        cs, ns = u_code[sl], cnt[sl].astype(float)
        mu = ns.sum()
        w = ns[:, None] * (ns[None, :] - np.eye(gl)) / (mu - 1.0)
        cc, kk = np.meshgrid(cs, cs, indexing="ij")
        nz = w > 0
        out_i.append(np.full(int(nz.sum()), u_item[g0]))
        out_c.append(cc[nz])
        out_k.append(kk[nz])
        out_w.append(w[nz])
    return (
        np.concatenate(out_i),
        np.concatenate(out_c),
        np.concatenate(out_k),
        np.concatenate(out_w),
    )


def _delta2(level: str, values: np.ndarray, n_c: np.ndarray) -> np.ndarray:
    """Squared distance metric between category values."""
    k = values.size
    if level == "nominal":
        return 1.0 - np.eye(k)
    if level == "interval":
        v = values.astype(float)
        return (v[:, None] - v[None, :]) ** 2
    if level == "ratio":
        v = values.astype(float)
        s = v[:, None] + v[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.where(s == 0, 0.0, (v[:, None] - v[None, :]) / s)
        return d**2
    # ordinal: ranks by marginal counts (categories already in order)
    cum = np.concatenate([[0.0], np.cumsum(n_c)])
    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    between = cum[hi + 1] - cum[lo]
    return (between - (n_c[i] + n_c[j]) / 2.0) ** 2


def _alpha_from_coincidence(o: np.ndarray, level: str, values: np.ndarray) -> tuple:
    n_c = o.sum(axis=1)
    n = n_c.sum()
    if n <= 1:
        return math.nan, math.nan, math.nan
    d2 = _delta2(level, values, n_c)
    d_o = float((o * d2).sum() / n)
    d_e = float((np.outer(n_c, n_c) * d2).sum() / (n * (n - 1)))
    if d_e <= 0:
        return math.nan, d_o, d_e
    return 1.0 - d_o / d_e, d_o, d_e


def _coincidence(c, k, w, n_cat, item_weights=None, item_of=None) -> np.ndarray:
    ww = w if item_weights is None else w * item_weights[item_of]
    return np.bincount(c * n_cat + k, weights=ww, minlength=n_cat * n_cat).reshape(n_cat, n_cat)


def _encode_long(item, annotator, label, *, classes=None, level="nominal"):
    """Factorise long-format ratings; returns codes and category values."""
    item = np.asarray(item, dtype=object)
    annotator = np.asarray(annotator, dtype=object)
    label = np.asarray(label, dtype=object)
    if not (item.size == annotator.size == label.size):
        raise ValueError("item, annotator and label must have the same length")
    keep = np.array([not _is_missing(v) for v in label], dtype=bool)
    item, annotator, label = item[keep], annotator[keep], label[keep]
    if classes is not None:
        cats = list(classes)
        mapping = {c: i for i, c in enumerate(cats)}
        bad = [v for v in pd.unique(label) if v not in mapping]
        if bad:
            raise ValueError(f"labels not in classes: {bad[:5]}")
        code = np.array([mapping[v] for v in label], dtype=int)
    else:
        uniq = pd.unique(label)
        if level in ("interval", "ratio") or all(
            isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
            for v in uniq
        ):
            try:
                cats = sorted(uniq.tolist())
            except TypeError:
                cats = sorted(uniq.tolist(), key=str)
        else:
            cats = sorted(uniq.tolist(), key=str)
        mapping = {c: i for i, c in enumerate(cats)}
        code = np.array([mapping[v] for v in label], dtype=int)
    if level in ("interval", "ratio"):
        try:
            values = np.array([float(c) for c in cats])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{level} level needs numeric labels") from exc
        if level == "ratio" and (values < 0).any():
            raise ValueError("ratio level needs non-negative labels")
    else:
        values = np.arange(len(cats), dtype=float)
    item_codes, item_labels = pd.factorize(pd.Series(item, dtype=object), sort=False)
    ann_codes, ann_labels = pd.factorize(pd.Series(annotator, dtype=object), sort=False)
    return (
        np.asarray(item_codes, dtype=int),
        list(item_labels),
        np.asarray(ann_codes, dtype=int),
        list(ann_labels),
        code,
        cats,
        values,
    )


def _wide_to_long(data: Any) -> tuple[list, list, list]:
    if isinstance(data, pd.DataFrame):
        frame = data
    else:
        arr = np.asarray(data, dtype=object)
        if arr.ndim != 2:
            raise ValueError("wide ratings must be 2-D (items x annotators)")
        frame = pd.DataFrame(arr)
    items, anns, labels = [], [], []
    for col in frame.columns:
        vals = frame[col].tolist()
        for idx, v in zip(frame.index, vals):
            if not _is_missing(v):
                items.append(idx)
                anns.append(col)
                labels.append(v)
    return items, anns, labels


def krippendorff_alpha(data: Any, level: str = "nominal", *, classes: Any = None) -> float:
    """Krippendorff's alpha for a wide ``items x annotators`` ratings matrix.

    Missing ratings are ``NaN``/``None``. ``classes`` gives the category order
    for the ordinal level (defaults to sorted labels).
    """
    if level not in _LEVELS:
        raise ValueError(f"level must be one of {_LEVELS}")
    items, anns, labels = _wide_to_long(data)
    if not labels:
        return math.nan
    it, _, _, _, code, cats, values = _encode_long(
        items, anns, labels, classes=classes, level=level
    )
    _, c, k, w = _pair_entries(it, code, int(it.max()) + 1)
    o = _coincidence(c, k, w, len(cats))
    return _alpha_from_coincidence(o, level, values)[0]


def fleiss_kappa(counts: Any) -> float:
    """Fleiss' kappa from an ``(items, categories)`` matrix of rating counts.

    Items may have different numbers of raters (each needs at least two);
    with a constant number of raters this is Fleiss (1971) exactly.
    """
    n_ij = np.asarray(counts, dtype=float)
    if n_ij.ndim != 2:
        raise ValueError("counts must be 2-D (items x categories)")
    n_i = n_ij.sum(axis=1)
    n_ij = n_ij[n_i >= 2]
    n_i = n_i[n_i >= 2]
    if n_ij.shape[0] == 0:
        return math.nan
    p_i = (n_ij * (n_ij - 1)).sum(axis=1) / (n_i * (n_i - 1))
    p_bar = p_i.mean()
    p_j = n_ij.sum(axis=0) / n_i.sum()
    p_e = float((p_j**2).sum())
    if p_e >= 1:
        return math.nan
    return float((p_bar - p_e) / (1 - p_e))


def cohen_kappa(a: Any, b: Any) -> float:
    """Unweighted Cohen's kappa between two aligned label arrays."""
    a = np.asarray(a, dtype=object)
    b = np.asarray(b, dtype=object)
    if a.shape != b.shape:
        raise ValueError("a and b must have the same shape")
    if a.size == 0:
        return math.nan
    cats = {v: i for i, v in enumerate(pd.unique(np.concatenate([a, b])))}
    ia = np.array([cats[v] for v in a])
    ib = np.array([cats[v] for v in b])
    k = len(cats)
    cm = np.bincount(ia * k + ib, minlength=k * k).reshape(k, k) / a.size
    p_o = np.trace(cm)
    p_e = float(cm.sum(1) @ cm.sum(0))
    if p_e >= 1:
        return math.nan
    return float((p_o - p_e) / (1 - p_e))


def _wilson(k: float, n: float, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _two_prop(k1: float, n1: float, k2: float, n2: float) -> float:
    """Two-sided Fisher exact p-value that two agreement rates differ."""
    if n1 <= 0 or n2 <= 0:
        return math.nan
    table = [[int(round(k1)), int(round(n1 - k1))], [int(round(k2)), int(round(n2 - k2))]]
    return float(stats.fisher_exact(table)[1])


def _ttest1(d: np.ndarray) -> tuple[float, float]:
    """Mean and two-sided one-sample t-test p-value against 0."""
    d = d[np.isfinite(d)]
    if d.size < 2:
        return (float(d.mean()) if d.size else math.nan), math.nan
    sd = d.std(ddof=1)
    mean = float(d.mean())
    if sd == 0:
        return mean, (1.0 if mean == 0 else 0.0)
    t = mean / (sd / math.sqrt(d.size))
    return mean, float(2 * stats.t.sf(abs(t), d.size - 1))


def _num(x: Any) -> Any:
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.generic):
        return x.item()
    return x


def _label(x: Any) -> Any:
    return x.item() if isinstance(x, np.generic) else x


# --------------------------------------------------------------------------
# Report objects
# --------------------------------------------------------------------------


@dataclass
class AnnotatorStats:
    """Per-annotator row of the agreement report."""

    annotator: Any
    n_ratings: int
    n_comparable: int
    agreement: float
    agreement_ci_low: float
    agreement_ci_high: float
    others_agreement: float
    agreement_p_value: float
    low_agreement: bool
    bias_class: Any
    bias: float
    bias_p_value: float
    biased: bool
    severity: float = math.nan
    severity_p_value: float = math.nan
    severe: bool = False

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["annotator"] = _label(self.annotator)
        d["bias_class"] = _label(self.bias_class)
        return d


@dataclass
class ClassAgreement:
    """Per-class reliability (one category vs the rest)."""

    label: Any
    n_values: float
    share: float
    alpha: float
    specific_agreement: float
    chance_agreement: float

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["label"] = _label(self.label)
        return d


@dataclass
class AgreementReport:
    """Result of :class:`AnnotatorAgreement`.

    Headline numbers are attributes; :attr:`annotators`, :attr:`classes`,
    :attr:`confused_pairs` and :attr:`items` (a DataFrame) hold the tables;
    :attr:`pairwise_kappa` is an annotator x annotator DataFrame and
    :attr:`findings` lists human-readable problems.
    """

    level: str
    n_items: int
    n_annotators: int
    n_ratings: int
    n_pairable_items: int
    n_single_rated: int
    n_duplicates: int
    labels: list
    fdr: float
    min_alpha: float
    alpha: float
    alpha_ci: tuple[float, float]
    observed_disagreement: float
    expected_disagreement: float
    fleiss_kappa: float
    percent_agreement: float
    no_majority_rate: float
    annotators: list[AnnotatorStats]
    classes: list[ClassAgreement]
    confused_pairs: list[dict]
    items: pd.DataFrame = field(repr=False)
    pairwise_kappa: pd.DataFrame = field(repr=False)
    findings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """``True`` when no finding was raised."""
        return not self.findings

    def __bool__(self) -> bool:
        return self.ok

    @property
    def reliability(self) -> str:
        """Krippendorff's verbal grade for :attr:`alpha`."""
        if not math.isfinite(self.alpha):
            return "undefined"
        if self.alpha >= 0.8:
            return "reliable"
        if self.alpha >= 0.667:
            return "tentative"
        return "unreliable"

    def flagged_annotators(self) -> list[AnnotatorStats]:
        """Annotators with low agreement, label-use bias or severity, worst first."""
        out = [a for a in self.annotators if a.low_agreement or a.biased or a.severe]
        return sorted(out, key=lambda a: a.agreement)

    def hard_items(self, n: int | None = 20) -> pd.DataFrame:
        """Items most in need of adjudication (lowest plurality share first)."""
        df = self.items[self.items["n_ratings"] >= 2]
        df = df.sort_values(["plurality_share", "entropy"], ascending=[True, False])
        return df if n is None else df.head(n)

    def consensus(self) -> pd.Series:
        """Plurality label per item (``None`` on ties), indexed by item."""
        return self.items["consensus"]

    def annotators_frame(self) -> pd.DataFrame:
        cols = list(AnnotatorStats.__dataclass_fields__)
        return pd.DataFrame([a.to_dict() for a in self.annotators], columns=cols)

    def classes_frame(self) -> pd.DataFrame:
        cols = list(ClassAgreement.__dataclass_fields__)
        return pd.DataFrame([c.to_dict() for c in self.classes], columns=cols)

    def to_frame(self) -> pd.DataFrame:
        """Per-annotator table."""
        return self.annotators_frame()

    def to_dict(self) -> dict:
        out: dict[str, Any] = {}
        for key, value in self.__dict__.items():
            if key in ("annotators", "classes", "items", "pairwise_kappa", "confused_pairs"):
                continue
            if isinstance(value, (tuple, list)):
                value = [_num(_label(v)) for v in value]
            else:
                value = _num(value)
            out[key] = value
        out["reliability"] = self.reliability
        out["annotators"] = [{k: _num(v) for k, v in a.to_dict().items()} for a in self.annotators]
        out["classes"] = [{k: _num(v) for k, v in c.to_dict().items()} for c in self.classes]
        out["confused_pairs"] = [
            {k: _num(_label(v)) for k, v in p.items()} for p in self.confused_pairs
        ]
        out["hard_items"] = [
            {k: _num(_label(v)) for k, v in row.items()}
            for row in self.hard_items(20).reset_index().to_dict(orient="records")
        ]
        return out

    def to_json(self, path: str | None = None, **kwargs) -> str:
        text = json.dumps(self.to_dict(), indent=2, default=str, **kwargs)
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text

    def summary(self) -> str:
        lo, hi = self.alpha_ci
        lines = [
            f"Annotator agreement ({self.level}): {self.n_items} items, "
            f"{self.n_annotators} annotators, {self.n_ratings} ratings; "
            f"{self.n_single_rated} items rated once (not comparable)"
            + (f", {self.n_duplicates} duplicate ratings dropped" if self.n_duplicates else ""),
            f"  Krippendorff alpha {self.alpha:.3f} (95% CI {lo:.3f}..{hi:.3f}) -> "
            f"{self.reliability}; D_o {self.observed_disagreement:.4g} vs D_e "
            f"{self.expected_disagreement:.4g}",
            f"  Fleiss kappa {self.fleiss_kappa:.3f}, pairwise agreement "
            f"{self.percent_agreement:.1%}, no strict majority on {self.no_majority_rate:.1%} "
            "of comparable items",
            "  annotator       n   agree  95% CI         others  bias (class)        severity",
        ]
        for a in self.annotators:
            flag = " *" if (a.low_agreement or a.biased or a.severe) else ""
            sev = "" if not math.isfinite(a.severity) else f"{a.severity:+.3f}"
            lines.append(
                f"  {str(a.annotator):<12} {a.n_ratings:5d}  {a.agreement:6.3f}  "
                f"{a.agreement_ci_low:.3f}-{a.agreement_ci_high:.3f}  {a.others_agreement:6.3f}  "
                f"{a.bias:+.3f} ({str(a.bias_class)[:10]:<10})  {sev}{flag}"
            )
        lines.append("  class          share   alpha   specific  chance")
        for c in self.classes:
            lines.append(
                f"  {str(c.label):<12} {c.share:6.3f}  {c.alpha:6.3f}  "
                f"{c.specific_agreement:8.3f}  {c.chance_agreement:.3f}"
            )
        if self.confused_pairs:
            desc = ", ".join(
                f"{p['a']}<->{p['b']} x{p['ratio']:.2f}" for p in self.confused_pairs[:3]
            )
            lines.append(f"  most confused pairs (observed/chance): {desc}")
        if self.findings:
            lines.append("Findings:")
            lines.extend(f"  - {f}" for f in self.findings)
        else:
            lines.append("No problems found.")
        return "\n".join(lines)

    def to_html(self, path: str | None = None) -> str:
        from .report import _document

        html = _document("ml-xray annotator agreement", agreement_section(self))
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(html)
        return html


def agreement_section(report: AgreementReport) -> str:
    """Render an :class:`AgreementReport` as an HTML section."""
    from .report import _ENV

    template = _ENV.from_string("""<h2>Annotator agreement</h2>
<p class="subtitle">{{ r.n_items }} items &bull; {{ r.n_annotators }} annotators &bull;
{{ r.n_ratings }} ratings &bull; {{ r.level }} level</p>
<div class="summary">
  <span class="pill {{ 'ok' if r.ok else 'warn' }}">alpha {{ "%.3f"|format(r.alpha) }}
  ({{ r.reliability }})</span>
  <span class="pill metric">Fleiss kappa {{ "%.3f"|format(r.fleiss_kappa) }}</span>
  <span class="pill metric">agreement {{ "%.1f"|format(r.percent_agreement * 100) }}%</span>
  <span class="pill metric">no majority {{ "%.1f"|format(r.no_majority_rate * 100) }}%</span>
</div>
{% if r.findings %}<ul>{% for f in r.findings %}<li>{{ f }}</li>{% endfor %}</ul>
{% else %}<p class="empty">Annotators agree reliably. &#10003;</p>{% endif %}
<table>
  <thead><tr><th>Annotator</th><th>n</th><th>Agreement</th><th>95% CI</th><th>Others</th>
  <th>Bias</th><th>Severity</th></tr></thead>
  <tbody>{% for a in r.annotators %}<tr>
    <td>{{ a.annotator }}</td><td>{{ a.n_ratings }}</td><td>{{ "%.3f"|format(a.agreement) }}</td>
    <td>{{ "%.3f"|format(a.agreement_ci_low) }}&ndash;{{ "%.3f"|format(a.agreement_ci_high) }}</td>
    <td>{{ "%.3f"|format(a.others_agreement) }}</td>
    <td>{{ "%+.3f"|format(a.bias) }} ({{ a.bias_class }})</td>
    <td>{{ "%+.3f"|format(a.severity) if a.severity == a.severity else "" }}</td></tr>
  {% endfor %}</tbody>
</table>
<table>
  <thead><tr><th>Class</th><th>Share</th><th>Alpha (vs rest)</th><th>Specific</th>
  <th>Chance</th></tr></thead>
  <tbody>{% for c in r.classes %}<tr><td>{{ c.label }}</td>
    <td>{{ "%.3f"|format(c.share) }}</td><td>{{ "%.3f"|format(c.alpha) }}</td>
    <td>{{ "%.3f"|format(c.specific_agreement) }}</td>
    <td>{{ "%.3f"|format(c.chance_agreement) }}</td></tr>{% endfor %}</tbody>
</table>""")
    return template.render(r=report)


# --------------------------------------------------------------------------
# Analyzer
# --------------------------------------------------------------------------


class AnnotatorAgreement:
    """Audit multi-annotator labels.

    Parameters
    ----------
    level : {"nominal", "ordinal", "interval", "ratio"}
        Measurement level for Krippendorff's alpha. ``ordinal`` uses the order
        of ``classes`` (or sorted labels); ``interval``/``ratio`` need numeric
        labels. Severity (signed deviation) is reported for every level except
        ``nominal``.
    classes : sequence, optional
        Category order (lowest first). Required for ordinal string labels
        whose order is not alphabetical; also restricts the allowed labels.
    fdr : float
        Significance level; per-annotator agreement, label-use bias and
        severity tests are Benjamini-Hochberg controlled at this rate.
    min_alpha : float
        Alpha (overall and per class) below which a finding is raised.
        Default 0.667, Krippendorff's lowest acceptable value.
    max_no_majority_rate : float
        Share of comparable items without a strict-majority label above which
        a finding is raised.
    max_single_rated_rate : float
        Share of items with a single rating above which a finding is raised.
    min_overlap : int
        Minimum shared items for a pairwise Cohen's kappa entry.
    n_boot : int
        Item-bootstrap resamples for the alpha CI (0 disables it).
    random_state : int or None
        Seed for the bootstrap.
    """

    def __init__(
        self,
        level: str = "nominal",
        *,
        classes: Any = None,
        fdr: float = 0.05,
        min_alpha: float = 0.667,
        max_no_majority_rate: float = 0.1,
        max_single_rated_rate: float = 0.2,
        min_overlap: int = 10,
        n_boot: int = 1000,
        random_state: int | None = 0,
    ) -> None:
        if level not in _LEVELS:
            raise ValueError(f"level must be one of {_LEVELS}")
        if not 0 < fdr < 1:
            raise ValueError("fdr must be in (0, 1)")
        if n_boot < 0:
            raise ValueError("n_boot must be >= 0")
        self.level = level
        self.classes = None if classes is None else list(classes)
        if self.classes is not None and len(set(self.classes)) != len(self.classes):
            raise ValueError("classes must be unique")
        self.fdr = fdr
        self.min_alpha = min_alpha
        self.max_no_majority_rate = max_no_majority_rate
        self.max_single_rated_rate = max_single_rated_rate
        self.min_overlap = int(min_overlap)
        self.n_boot = int(n_boot)
        self.random_state = random_state

    # ------------------------------------------------------------------
    def fit(
        self,
        data: Any,
        *,
        item: str | None = None,
        annotator: str | None = None,
        label: str | None = None,
    ) -> AgreementReport:
        """Analyse ratings.

        ``data`` is a long DataFrame when ``item``, ``annotator`` and
        ``label`` column names are given, otherwise a wide ``items x
        annotators`` DataFrame / 2-D array with missing ratings as NaN/None.
        """
        if item is not None or annotator is not None or label is not None:
            if item is None or annotator is None or label is None:
                raise ValueError("give all of item=, annotator= and label= for long data")
            if not isinstance(data, pd.DataFrame):
                raise ValueError("long-format data must be a DataFrame")
            missing = [c for c in (item, annotator, label) if c not in data.columns]
            if missing:
                raise ValueError(f"columns not found: {missing}")
            items_raw = data[item].tolist()
            anns_raw = data[annotator].tolist()
            labels_raw = data[label].tolist()
        else:
            items_raw, anns_raw, labels_raw = _wide_to_long(data)
        if not labels_raw:
            raise ValueError("no non-missing ratings")

        it, item_labels, an, ann_labels, code, cats, values = _encode_long(
            items_raw, anns_raw, labels_raw, classes=self.classes, level=self.level
        )
        # one rating per (item, annotator): keep the last
        key = it.astype(np.int64) * (len(ann_labels) + 1) + an
        _, last_idx = np.unique(key[::-1], return_index=True)
        keep = np.sort(it.size - 1 - last_idx)
        n_dup = int(it.size - keep.size)
        it, an, code = it[keep], an[keep], code[keep]

        n_items, n_ann, n_cat = len(item_labels), len(ann_labels), len(cats)
        if n_cat < 2:
            raise ValueError("need at least two distinct labels")
        m = np.bincount(it, minlength=n_items)
        counts = np.zeros((n_items, n_cat))
        np.add.at(counts, (it, code), 1.0)

        # ---------------- alpha + bootstrap
        ent_item, c, k, w = _pair_entries(it, code, n_items)
        o = _coincidence(c, k, w, n_cat)
        alpha, d_o, d_e = _alpha_from_coincidence(o, self.level, values)
        alpha_ci = (math.nan, math.nan)
        pairable = np.flatnonzero(m >= 2)
        if self.n_boot and pairable.size >= 2:
            rng = np.random.default_rng(self.random_state)
            boots = []
            for _ in range(self.n_boot):
                draw = rng.choice(pairable, size=pairable.size, replace=True)
                wts = np.bincount(draw, minlength=n_items).astype(float)
                ob = _coincidence(c, k, w, n_cat, wts, ent_item)
                a_b = _alpha_from_coincidence(ob, self.level, values)[0]
                if math.isfinite(a_b):
                    boots.append(a_b)
            if boots:
                alpha_ci = (
                    float(np.percentile(boots, 2.5)),
                    float(np.percentile(boots, 97.5)),
                )

        fk = fleiss_kappa(counts)
        pc = counts[m >= 2]
        mm = m[m >= 2].astype(float)
        if pc.size:
            agree_pairs = (pc * (pc - 1)).sum(axis=1) / 2
            tot_pairs = mm * (mm - 1) / 2
            pct = float(agree_pairs.sum() / tot_pairs.sum())
        else:
            pct = math.nan

        # ---------------- items
        top = counts.max(axis=1)
        n_top = (counts == top[:, None]).sum(axis=1)
        plural_code = counts.argmax(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(m > 0, top / np.maximum(m, 1), math.nan)
            p = counts / np.maximum(m, 1)[:, None]
            ent = -(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0.0)).sum(axis=1)
        has_majority = top > m / 2.0
        consensus = [cats[plural_code[i]] if n_top[i] == 1 else None for i in range(n_items)]
        items_df = pd.DataFrame(
            {
                "n_ratings": m,
                "plurality_share": share,
                "majority": has_majority,
                "tie": n_top > 1,
                "entropy": ent,
            },
            index=pd.Index(item_labels, name="item"),
        )
        items_df.insert(1, "consensus", pd.Series(consensus, index=items_df.index, dtype=object))
        no_maj = float((~has_majority[m >= 2]).mean()) if (m >= 2).any() else math.nan

        # ---------------- per class
        n_c = o.sum(axis=1)
        n_tot = n_c.sum()
        classes_out = []
        for j in range(n_cat):
            if n_tot > 1 and 0 < n_c[j] < n_tot:
                a_j = 1 - (n_tot - 1) * (n_c[j] - o[j, j]) / (n_c[j] * (n_tot - n_c[j]))
            else:
                a_j = math.nan
            classes_out.append(
                ClassAgreement(
                    label=cats[j],
                    n_values=float(n_c[j]),
                    share=float(n_c[j] / n_tot) if n_tot else math.nan,
                    alpha=float(a_j),
                    specific_agreement=float(o[j, j] / n_c[j]) if n_c[j] else math.nan,
                    chance_agreement=(
                        float((n_c[j] - 1) / (n_tot - 1)) if n_c[j] and n_tot > 1 else math.nan
                    ),
                )
            )
        confused = []
        if n_tot > 1:
            for a_i in range(n_cat):
                for b_i in range(a_i + 1, n_cat):
                    obs = float(o[a_i, b_i] + o[b_i, a_i])
                    if obs <= 0:
                        continue
                    exp = 2 * n_c[a_i] * n_c[b_i] / (n_tot - 1)
                    confused.append(
                        {
                            "a": cats[a_i],
                            "b": cats[b_i],
                            "observed": obs,
                            "expected": float(exp),
                            "ratio": float(obs / exp) if exp > 0 else math.nan,
                        }
                    )
            confused.sort(key=lambda d: -d["observed"])

        # ---------------- per annotator
        annotators = self._annotators(it, an, code, counts, m, values, cats, ann_labels)

        # ---------------- pairwise kappa
        wide = np.full((n_items, n_ann), -1, dtype=int)
        wide[it, an] = code
        pk = np.full((n_ann, n_ann), np.nan)
        for i in range(n_ann):
            pk[i, i] = 1.0
            for j in range(i + 1, n_ann):
                both = (wide[:, i] >= 0) & (wide[:, j] >= 0)
                if both.sum() >= self.min_overlap:
                    pk[i, j] = pk[j, i] = cohen_kappa(wide[both, i], wide[both, j])
        pk_df = pd.DataFrame(pk, index=ann_labels, columns=ann_labels)

        report = AgreementReport(
            level=self.level,
            n_items=n_items,
            n_annotators=n_ann,
            n_ratings=int(it.size),
            n_pairable_items=int((m >= 2).sum()),
            n_single_rated=int((m == 1).sum()),
            n_duplicates=n_dup,
            labels=list(cats),
            fdr=self.fdr,
            min_alpha=self.min_alpha,
            alpha=float(alpha),
            alpha_ci=alpha_ci,
            observed_disagreement=float(d_o),
            expected_disagreement=float(d_e),
            fleiss_kappa=float(fk),
            percent_agreement=pct,
            no_majority_rate=no_maj,
            annotators=annotators,
            classes=classes_out,
            confused_pairs=confused,
            items=items_df,
            pairwise_kappa=pk_df,
        )
        report.findings = self._findings(report)
        return report

    # ------------------------------------------------------------------
    def _annotators(self, it, an, code, counts, m, values, cats, ann_labels):
        n_ann, n_cat = len(ann_labels), len(cats)
        # leave-one-out plurality agreement
        others = counts[it].copy()
        others[np.arange(it.size), code] -= 1
        m_oth = m[it] - 1
        top = others.max(axis=1)
        n_top = (others == top[:, None]).sum(axis=1)
        comparable = (m_oth >= 1) & (n_top == 1)
        match = comparable & (others.argmax(axis=1) == code)
        k_a = np.bincount(an, weights=match.astype(float), minlength=n_ann)
        n_a = np.bincount(an, weights=comparable.astype(float), minlength=n_ann)
        k_all, n_all = k_a.sum(), n_a.sum()

        ordered = self.level != "nominal"
        own = np.eye(n_cat)[code]
        own_v = values[code]

        def bh(ps):
            ps = np.asarray(ps, dtype=float)
            ok = np.isfinite(ps)
            out = np.zeros(ps.shape, dtype=bool)
            if ok.any():
                out[ok] = benjamini_hochberg(ps[ok], self.fdr)
            return out

        def paired(excluded: set) -> tuple:
            """Per-row label-use and value deviations vs the non-excluded others."""
            ref = counts.copy()
            ex = np.isin(an, sorted(excluded))
            if ex.any():
                np.add.at(ref, (it[ex], code[ex]), -1.0)
            oth = ref[it] - own  # valid for rows of non-excluded annotators
            m_ref = oth.sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                diff = own - oth / np.maximum(m_ref, 1)[:, None]
                sev = own_v - (oth @ values) / np.maximum(m_ref, 1) if ordered else None
            return diff, sev, m_ref >= 1

        # Sequential screening: a single biased annotator shifts the "others"
        # reference of everyone else, so flag the most extreme significant
        # annotator, drop them from the reference and re-test the rest.
        bias_res: dict[int, tuple] = {}
        sev_res: dict[int, tuple] = {}
        biased: set = set()
        severe: set = set()
        while True:
            excluded = biased | severe
            active = [a for a in range(n_ann) if a not in excluded]
            if len(active) < 2:
                break
            diff, sev, ok = paired(excluded)
            tb, ts = [], []
            for a in active:
                sel = (an == a) & ok
                best = (math.nan, math.nan, None, -1)
                for j in range(n_cat):
                    mean_j, p_j = _ttest1(diff[sel, j])
                    tb.append((a, j, mean_j, p_j))
                    if math.isfinite(mean_j) and (
                        not math.isfinite(best[0]) or abs(mean_j) > abs(best[0])
                    ):
                        best = (mean_j, p_j, cats[j], j)
                bias_res[a] = best
                if ordered:
                    mean_s, p_s = _ttest1(sev[sel])
                    ts.append((a, mean_s, p_s))
                    sev_res[a] = (mean_s, p_s)
            new_flag = False
            sig = bh([t[3] for t in tb])
            hits = [t for t, s_ in zip(tb, sig) if s_]
            if hits:
                a, j, mean_j, p_j = max(hits, key=lambda t: abs(t[2]))
                bias_res[a] = (mean_j, p_j, cats[j], j)
                biased.add(a)
                new_flag = True
            if ordered:
                sig_s = bh([t[2] for t in ts])
                hits_s = [t for t, s_ in zip(ts, sig_s) if s_]
                if hits_s:
                    a, mean_s, p_s = max(hits_s, key=lambda t: abs(t[1]))
                    sev_res[a] = (mean_s, p_s)
                    severe.add(a)
                    new_flag = True
            if not new_flag:
                break

        rows = []
        p_agree = []
        for a in range(n_ann):
            ka, na = float(k_a[a]), float(n_a[a])
            ko, no = k_all - ka, n_all - na
            pa = _two_prop(ka, na, ko, no) if na and no else math.nan
            lo, hi = _wilson(ka, na)
            p_agree.append(pa)
            bm, bp, bc, _ = bias_res.get(a, (math.nan, math.nan, None, -1))
            sm, sp = sev_res.get(a, (math.nan, math.nan))
            rows.append(
                AnnotatorStats(
                    annotator=ann_labels[a],
                    n_ratings=int((an == a).sum()),
                    n_comparable=int(na),
                    agreement=ka / na if na else math.nan,
                    agreement_ci_low=lo,
                    agreement_ci_high=hi,
                    others_agreement=ko / no if no else math.nan,
                    agreement_p_value=pa,
                    low_agreement=False,
                    bias_class=bc,
                    bias=float(bm),
                    bias_p_value=float(bp),
                    biased=a in biased,
                    severity=float(sm),
                    severity_p_value=float(sp),
                    severe=a in severe,
                )
            )
        sig_a = bh(p_agree)
        for a, r in enumerate(rows):
            r.low_agreement = bool(sig_a[a] and r.agreement < r.others_agreement)
        return rows

    # ------------------------------------------------------------------
    def _findings(self, r: AgreementReport) -> list[str]:
        out: list[str] = []
        lo, hi = r.alpha_ci
        if math.isfinite(r.alpha):
            if math.isfinite(lo) and not lo > 0:
                out.append(
                    f"annotators agree no better than chance: alpha {r.alpha:.3f} "
                    f"(95% CI {lo:.3f}..{hi:.3f})"
                )
            elif r.alpha < self.min_alpha:
                out.append(
                    f"labels are unreliable: Krippendorff alpha {r.alpha:.3f} is below "
                    f"{self.min_alpha:.3f} (95% CI {lo:.3f}..{hi:.3f})"
                )
        low = [a for a in r.annotators if a.low_agreement]
        if low:
            desc = ", ".join(
                f"{a.annotator} {a.agreement:.1%} vs {a.others_agreement:.1%}"
                for a in sorted(low, key=lambda a: a.agreement)[:4]
            )
            out.append(
                f"{len(low)} annotator(s) agree with the others' plurality significantly less "
                f"often than the rest of the panel: {desc}"
            )
        biased = [a for a in r.annotators if a.biased]
        if biased:
            desc = ", ".join(
                f"{a.annotator} uses '{a.bias_class}' {a.bias:+.1%}"
                for a in sorted(biased, key=lambda a: -abs(a.bias))[:4]
            )
            out.append(
                f"{len(biased)} annotator(s) use a label more/less often than the others on "
                f"the same items: {desc}"
            )
        severe = [a for a in r.annotators if a.severe]
        if severe:
            desc = ", ".join(
                f"{a.annotator} {a.severity:+.3f}"
                for a in sorted(severe, key=lambda a: -abs(a.severity))[:4]
            )
            out.append(
                f"{len(severe)} annotator(s) rate systematically higher/lower than the others "
                f"on the same items: {desc}"
            )
        weak = [
            c
            for c in r.classes
            if math.isfinite(c.alpha) and c.alpha < self.min_alpha and c.n_values > 0
        ]
        if weak and r.level == "nominal":
            desc = ", ".join(
                f"'{c.label}' {c.alpha:.3f}" for c in sorted(weak, key=lambda c: c.alpha)
            )
            out.append(
                f"{len(weak)} class(es) are not reliably recognised (one-vs-rest alpha): {desc}"
            )
        if math.isfinite(r.no_majority_rate) and r.no_majority_rate > self.max_no_majority_rate:
            out.append(
                f"{r.no_majority_rate:.1%} of comparable items have no strict-majority label; "
                "adjudicate them (see hard_items()) before training"
            )
        if r.n_items and r.n_single_rated / r.n_items > self.max_single_rated_rate:
            out.append(
                f"{r.n_single_rated} of {r.n_items} items ({r.n_single_rated / r.n_items:.1%}) "
                "have a single rating, so their labels cannot be checked"
            )
        if r.n_duplicates:
            out.append(
                f"{r.n_duplicates} duplicate (item, annotator) rating(s) found; kept the last one"
            )
        return out
