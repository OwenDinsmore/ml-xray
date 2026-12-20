"""Group fairness audit for binary classifiers.

Slice discovery (:mod:`ml_xray.slices`) searches *every* feature for weak spots.
This module answers a narrower, declared question: given the attributes you
care about (sex, age band, region, ...), does the model treat those groups
differently, by how much, and is the gap more than noise?

For each attribute and each group it reports, with Wilson 95% intervals:

- ``selection_rate`` P(pred = 1) — demographic parity
- ``tpr`` P(pred = 1 | y = 1) — equal opportunity
- ``fpr`` P(pred = 1 | y = 0) — with TPR, equalized odds
- ``ppv`` P(y = 1 | pred = 1) — predictive parity
- ``accuracy`` and the group's ``base_rate`` P(y = 1)
- with ``y_proba``: ``mean_proba`` (vs ``base_rate``: calibration in the large)
  and per-group ROC ``auc``

Disparities are measured against a reference group (the largest by default)
as differences and ratios, and summarised per attribute as the usual
max-minus-min gaps (demographic parity difference/ratio, equal opportunity
difference, equalized odds difference). Every rate gets a test of
"same rate in all groups" (Fisher's exact test for two groups, chi-square
otherwise), with Benjamini–Hochberg correction across all tests in the audit.
A gap is only flagged when it is both large (ratio below ``ratio_threshold``,
default the four-fifths rule, or difference above ``diff_threshold``) and
significant, so small groups don't raise alarms on noise.

The audit also says when groups' base rates differ significantly: then a
classifier that is better than chance cannot satisfy demographic parity and
equalized odds at the same time, so the choice of criterion is a policy call,
not something to fix in the model.

Groups smaller than ``min_support`` are listed but left out of the
disparity summaries and tests.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .slices.metrics import benjamini_hochberg

__all__ = [
    "FairnessAudit",
    "FairnessReport",
    "GroupStats",
    "Disparity",
    "audit",
    "fairness_section",
]

RATES = ("selection_rate", "tpr", "fpr", "ppv", "accuracy")
# rate -> (rows the rate is computed on, the event counted)
_RATE_DOC = {
    "selection_rate": "P(pred=1)",
    "tpr": "P(pred=1 | y=1)",
    "fpr": "P(pred=1 | y=0)",
    "ppv": "P(y=1 | pred=1)",
    "accuracy": "P(pred=y)",
}
# For these rates a *lower* value is the favourable one when comparing groups.
_LOWER_IS_BETTER = {"fpr"}


def _wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _safe_div(a: float, b: float) -> float:
    return a / b if b else math.nan


def _clean(x):
    """JSON-safe scalar: NaN/inf -> None, numpy -> python."""
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else None
    return x


@dataclass
class GroupStats:
    """Confusion counts and rates for one group of one attribute."""

    attribute: str
    group: str
    n: int
    n_pos: int
    n_pred_pos: int
    tp: int
    fp: int
    tn: int
    fn: int
    base_rate: float
    selection_rate: float
    tpr: float
    fpr: float
    ppv: float
    accuracy: float
    ci: dict[str, tuple[float, float]] = field(default_factory=dict)
    mean_proba: float = math.nan
    auc: float = math.nan
    tested: bool = True

    def counts_for(self, rate: str) -> tuple[int, int]:
        """(events, trials) behind ``rate``."""
        return {
            "selection_rate": (self.n_pred_pos, self.n),
            "tpr": (self.tp, self.n_pos),
            "fpr": (self.fp, self.n - self.n_pos),
            "ppv": (self.tp, self.n_pred_pos),
            "accuracy": (self.tp + self.tn, self.n),
        }[rate]


@dataclass
class Disparity:
    """One rate compared across the groups of one attribute."""

    attribute: str
    rate: str
    reference: str
    max_group: str
    min_group: str
    difference: float  # max - min over tested groups
    ratio: float  # min / max
    p_value: float
    significant: bool = False
    flagged: bool = False


@dataclass
class FairnessReport:
    """Result of :meth:`FairnessAudit.fit`."""

    groups: list[GroupStats]
    disparities: list[Disparity]
    findings: list[dict]
    reference: dict[str, str]
    summary_metrics: dict[str, dict[str, float]]
    base_rate_p: dict[str, float]
    n: int
    pos_label: object
    params: dict

    # -- views --------------------------------------------------------------

    def to_frame(self) -> pd.DataFrame:
        """One row per (attribute, group) with rates, CIs and differences to the reference."""
        rows = []
        ref_lookup = {
            (g.attribute, g.group): g for g in self.groups if g.group == self.reference[g.attribute]
        }
        for g in self.groups:
            ref = ref_lookup.get((g.attribute, self.reference[g.attribute]))
            row = {
                "attribute": g.attribute,
                "group": g.group,
                "n": g.n,
                "base_rate": g.base_rate,
                "tested": g.tested,
            }
            for r in RATES:
                row[r] = getattr(g, r)
                lo, hi = g.ci.get(r, (math.nan, math.nan))
                row[f"{r}_ci_low"] = lo
                row[f"{r}_ci_high"] = hi
                row[f"{r}_diff"] = getattr(g, r) - getattr(ref, r) if ref else math.nan
            row["selection_rate_ratio"] = (
                _safe_div(g.selection_rate, ref.selection_rate) if ref else math.nan
            )
            if "mean_proba" in self.params.get("extras", ()):
                row["mean_proba"] = g.mean_proba
                row["auc"] = g.auc
            rows.append(row)
        return pd.DataFrame(rows)

    def disparity_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(d) for d in self.disparities])

    def to_dict(self) -> dict:
        def clean_tree(obj):
            if isinstance(obj, dict):
                return {str(k): clean_tree(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [clean_tree(v) for v in obj]
            return _clean(obj)

        return clean_tree(
            {
                "n": self.n,
                "pos_label": self.pos_label,
                "reference": self.reference,
                "params": self.params,
                "summary_metrics": self.summary_metrics,
                "base_rate_p": self.base_rate_p,
                "groups": [asdict(g) for g in self.groups],
                "disparities": [asdict(d) for d in self.disparities],
                "findings": self.findings,
            }
        )

    @property
    def flagged(self) -> list[Disparity]:
        return [d for d in self.disparities if d.flagged]

    def __bool__(self) -> bool:
        """``False`` when any disparity is flagged (large and significant)."""
        return not self.flagged

    def summary(self) -> str:
        lines = [f"Fairness audit: {self.n} rows, positive label {self.pos_label!r}"]
        for attr, m in self.summary_metrics.items():
            lines.append(
                f"  {attr} (reference {self.reference[attr]!r}): "
                f"DP diff {m['demographic_parity_difference']:.3f}, "
                f"DP ratio {m['demographic_parity_ratio']:.3f}, "
                f"EO diff {m['equal_opportunity_difference']:.3f}, "
                f"EOdds diff {m['equalized_odds_difference']:.3f}"
            )
        if self.findings:
            lines.append("Findings:")
            lines.extend(f"  [{f['severity']}] {f['message']}" for f in self.findings)
        else:
            lines.append("No group disparities found.")
        return "\n".join(lines)

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.summary()

    def to_html(self, path: str | None = None) -> str:
        from .report import _document

        html = _document("ml-xray fairness audit", fairness_section(self))
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(html)
        return html


def fairness_section(report: FairnessReport) -> str:
    """Render a :class:`FairnessReport` as an HTML section (for ``render_report``)."""
    from .report import _ENV

    template = _ENV.from_string("""<h2>Fairness audit</h2>
<p class="subtitle">{{ r.n }} rows &bull; positive label <code>{{ r.pos_label }}</code>
  &bull; flagged when ratio &lt; {{ r.params.ratio_threshold }} or difference &gt;
  {{ r.params.diff_threshold }} and BH-significant at {{ r.params.alpha }}</p>
<div class="summary">
  {% if r.flagged %}<span class="pill warn">{{ r.flagged|length }} flagged
    disparit{{ 'y' if r.flagged|length == 1 else 'ies' }}</span>
  {% else %}<span class="pill ok">no flagged disparities</span>{% endif %}
  {% for attr, m in r.summary_metrics.items() %}
  <span class="pill metric">{{ attr }}: DP ratio {{ "%.3f"|format(m.demographic_parity_ratio) }},
    EOdds diff {{ "%.3f"|format(m.equalized_odds_difference) }}</span>
  {% endfor %}
</div>
{% if r.findings %}<ul>{% for f in r.findings %}
  <li><span class="sev {{ f.severity }}">{{ f.severity }}</span> {{ f.message }}</li>
{% endfor %}</ul>{% endif %}
<table>
  <thead><tr><th>Attribute</th><th>Group</th><th>n</th><th>Base rate</th>
  <th>Selection</th><th>TPR</th><th>FPR</th><th>PPV</th><th>Accuracy</th></tr></thead>
  <tbody>
  {% for g in r.groups %}
    <tr>
      <td class="col">{{ g.attribute }}</td>
      <td class="col">{{ g.group }}{% if g.group == r.reference[g.attribute] %} (ref){% endif %}
        {% if not g.tested %}<div class="detail">below min support</div>{% endif %}</td>
      <td>{{ g.n }}</td>
      <td>{{ fmt(g.base_rate) }}</td>
      {% for rate in rates %}
      <td class="{{ 'neg' if (g.attribute, rate, g.group) in worst else '' }}">{{ fmt(g[rate]) }}
        <div class="detail">{{ fmt(g.ci[rate][0]) }}&ndash;{{ fmt(g.ci[rate][1]) }}</div></td>
      {% endfor %}
    </tr>
  {% endfor %}
  </tbody>
</table>
""")

    def fmt(x):
        return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"

    worst = set()
    for d in report.flagged:
        bad = d.max_group if d.rate in _LOWER_IS_BETTER else d.min_group
        worst.add((d.attribute, d.rate, bad))
    groups = [asdict(g) for g in report.groups]
    return template.render(r=_ReportView(report, groups), rates=RATES, fmt=fmt, worst=worst)


class _ReportView:
    """Template-friendly view (groups as dicts so ``g[rate]`` works)."""

    def __init__(self, report: FairnessReport, groups: list[dict]):
        self.n = report.n
        self.pos_label = report.pos_label
        self.params = report.params
        self.flagged = report.flagged
        self.summary_metrics = report.summary_metrics
        self.findings = report.findings
        self.reference = report.reference
        self.groups = [_GroupView(g) for g in groups]


class _GroupView(dict):
    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as exc:  # pragma: no cover
            raise AttributeError(item) from exc


class FairnessAudit:
    """Compare a binary classifier's error and selection rates across groups.

    Parameters
    ----------
    reference : {"largest", "best"} or mapping attribute -> group
        Group each attribute's differences/ratios are taken against.
        ``"largest"`` (default) is the most populous group; ``"best"`` is the
        group with the highest selection rate (the four-fifths rule's
        comparator).
    min_support : int
        Groups with fewer rows are listed but not tested or summarised.
    alpha : float
        Benjamini–Hochberg false-discovery rate across every test in the audit.
    ratio_threshold : float
        Flag ``selection_rate`` / ``tpr`` / ``ppv`` / ``accuracy`` when
        min/max is below this (0.8 = four-fifths rule) and significant.
    diff_threshold : float
        Flag any rate when max - min exceeds this and is significant.
    intersectional : bool
        With several attributes, also audit their combination
        (``"sex & age_band"``).
    pos_label : optional
        Positive class. Defaults to ``1`` / ``True`` if present, otherwise the
        larger of the two labels.
    """

    def __init__(
        self,
        reference: str | dict = "largest",
        min_support: int = 30,
        alpha: float = 0.05,
        ratio_threshold: float = 0.8,
        diff_threshold: float = 0.1,
        intersectional: bool = False,
        pos_label=None,
    ):
        if not (isinstance(reference, dict) or reference in ("largest", "best")):
            raise ValueError("reference must be 'largest', 'best' or a mapping attribute -> group")
        if min_support < 1:
            raise ValueError("min_support must be >= 1")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if not 0 < ratio_threshold <= 1:
            raise ValueError("ratio_threshold must be in (0, 1]")
        if not 0 <= diff_threshold < 1:
            raise ValueError("diff_threshold must be in [0, 1)")
        self.reference = reference
        self.min_support = int(min_support)
        self.alpha = float(alpha)
        self.ratio_threshold = float(ratio_threshold)
        self.diff_threshold = float(diff_threshold)
        self.intersectional = bool(intersectional)
        self.pos_label = pos_label

    # -- input handling -------------------------------------------------------

    @staticmethod
    def _sensitive_frame(sensitive, n: int) -> pd.DataFrame:
        if isinstance(sensitive, pd.DataFrame):
            frame = sensitive.reset_index(drop=True)
        elif isinstance(sensitive, pd.Series):
            frame = sensitive.reset_index(drop=True).to_frame(sensitive.name or "group")
        elif isinstance(sensitive, dict):
            frame = pd.DataFrame({k: list(v) for k, v in sensitive.items()})
        else:
            arr = np.asarray(sensitive, dtype=object)
            if arr.ndim == 1:
                frame = pd.DataFrame({"group": arr})
            elif arr.ndim == 2:
                frame = pd.DataFrame(arr, columns=[f"attr_{i}" for i in range(arr.shape[1])])
            else:
                raise ValueError("sensitive must be 1-D or 2-D")
        if frame.shape[1] == 0:
            raise ValueError("sensitive has no columns")
        if len(frame) != n:
            raise ValueError(f"sensitive has {len(frame)} rows, y_true has {n}")
        frame.columns = [str(c) for c in frame.columns]
        if len(set(frame.columns)) != frame.shape[1]:
            raise ValueError("sensitive attribute names must be unique")
        # Missing attribute values become their own visible group.
        return frame.astype(object).where(frame.notna(), "<missing>").astype(str)

    def _resolve_pos_label(self, y_true: np.ndarray, y_pred: np.ndarray):
        labels = pd.unique(np.concatenate([y_true, y_pred]))
        if len(labels) > 2:
            raise ValueError(
                f"FairnessAudit is for binary classifiers; got labels {sorted(map(str, labels))}"
            )
        if self.pos_label is not None:
            if self.pos_label not in set(labels.tolist()) and len(labels) == 2:
                raise ValueError(f"pos_label {self.pos_label!r} not among labels {list(labels)}")
            return self.pos_label
        for cand in (1, True):
            if cand in set(labels.tolist()):
                return cand
        try:
            return max(labels)
        except TypeError:
            raise ValueError(
                "cannot infer pos_label from mixed-type labels; pass pos_label="
            ) from None

    # -- fitting ---------------------------------------------------------------

    def fit(self, y_true, y_pred, sensitive, y_proba=None) -> FairnessReport:
        """Audit ``y_pred`` against ``y_true`` across the groups in ``sensitive``.

        ``sensitive`` is a Series / 1-D array (one attribute), or a DataFrame /
        dict of columns (several attributes). ``y_proba`` (probability of the
        positive class) is optional and adds calibration-in-the-large and
        per-group AUC.
        """
        yt = np.asarray(y_true, dtype=object).ravel()
        yp = np.asarray(y_pred, dtype=object).ravel()
        n = len(yt)
        if n == 0:
            raise ValueError("empty input")
        if len(yp) != n:
            raise ValueError(f"y_pred has {len(yp)} rows, y_true has {n}")
        if pd.isna(yt).any() or pd.isna(yp).any():
            raise ValueError("y_true / y_pred contain missing values")
        pos = self._resolve_pos_label(yt, yp)
        t = yt == pos
        p = yp == pos
        proba = None
        if y_proba is not None:
            proba = np.asarray(y_proba, dtype=float)
            if proba.ndim == 2 and proba.shape[1] == 2:
                proba = proba[:, 1]
            proba = proba.ravel()
            if len(proba) != n:
                raise ValueError(f"y_proba has {len(proba)} rows, y_true has {n}")
            if not np.isfinite(proba).all() or (proba < 0).any() or (proba > 1).any():
                raise ValueError("y_proba must be finite probabilities in [0, 1]")

        frame = self._sensitive_frame(sensitive, n)
        attrs = list(frame.columns)
        if self.intersectional and len(attrs) > 1:
            name = " & ".join(attrs)
            frame[name] = frame[attrs].agg(" & ".join, axis=1)
            attrs.append(name)

        groups: list[GroupStats] = []
        reference: dict[str, str] = {}
        for attr in attrs:
            col = frame[attr].to_numpy()
            levels = sorted(pd.unique(col), key=lambda v: (-int((col == v).sum()), v))
            attr_groups = []
            for lvl in levels:
                m = col == lvl
                attr_groups.append(
                    self._group_stats(attr, lvl, t[m], p[m], None if proba is None else proba[m])
                )
            tested = [g for g in attr_groups if g.tested]
            reference[attr] = self._pick_reference(attr, attr_groups, tested)
            groups.extend(attr_groups)

        disparities, base_rate_p, raw_p = self._disparities(groups, attrs, reference)
        # BH across every rate test and the base-rate tests together.
        all_p = np.array(raw_p + list(base_rate_p.values()), dtype=float)
        finite = np.isfinite(all_p)
        sig = np.zeros(len(all_p), dtype=bool)
        if finite.any():
            sig[finite] = benjamini_hochberg(all_p[finite], self.alpha)
        for d, s in zip(disparities, sig[: len(disparities)]):
            d.significant = bool(s)
            big_diff = d.difference > self.diff_threshold
            big_ratio = d.rate not in _LOWER_IS_BETTER and d.ratio < self.ratio_threshold
            d.flagged = bool(s and (big_diff or big_ratio))
        base_sig = dict(zip(base_rate_p, sig[len(disparities) :]))

        summary = {}
        for attr in attrs:
            by_rate = {d.rate: d for d in disparities if d.attribute == attr}
            if not by_rate:
                summary[attr] = {
                    k: math.nan
                    for k in (
                        "demographic_parity_difference",
                        "demographic_parity_ratio",
                        "equal_opportunity_difference",
                        "equalized_odds_difference",
                        "predictive_parity_difference",
                        "accuracy_difference",
                    )
                }
                continue
            summary[attr] = {
                "demographic_parity_difference": by_rate["selection_rate"].difference,
                "demographic_parity_ratio": by_rate["selection_rate"].ratio,
                "equal_opportunity_difference": by_rate["tpr"].difference,
                "equalized_odds_difference": float(
                    np.nanmax([by_rate["tpr"].difference, by_rate["fpr"].difference])
                ),
                "predictive_parity_difference": by_rate["ppv"].difference,
                "accuracy_difference": by_rate["accuracy"].difference,
            }

        findings = self._findings(
            groups, disparities, attrs, base_sig, base_rate_p, proba is not None
        )
        params = {
            "reference": (
                self.reference if isinstance(self.reference, str) else dict(self.reference)
            ),
            "min_support": self.min_support,
            "alpha": self.alpha,
            "ratio_threshold": self.ratio_threshold,
            "diff_threshold": self.diff_threshold,
            "intersectional": self.intersectional,
            "extras": ["mean_proba", "auc"] if proba is not None else [],
        }
        return FairnessReport(
            groups=groups,
            disparities=disparities,
            findings=findings,
            reference=reference,
            summary_metrics=summary,
            base_rate_p=base_rate_p,
            n=n,
            pos_label=_clean(pos) if not isinstance(pos, (bool, np.bool_)) else bool(pos),
            params=params,
        )

    def _group_stats(self, attr, level, t, p, proba) -> GroupStats:
        n = len(t)
        tp = int((t & p).sum())
        fp = int((~t & p).sum())
        fn = int((t & ~p).sum())
        tn = int((~t & ~p).sum())
        n_pos = tp + fn
        n_pp = tp + fp
        g = GroupStats(
            attribute=attr,
            group=str(level),
            n=n,
            n_pos=n_pos,
            n_pred_pos=n_pp,
            tp=tp,
            fp=fp,
            tn=tn,
            fn=fn,
            base_rate=_safe_div(n_pos, n),
            selection_rate=_safe_div(n_pp, n),
            tpr=_safe_div(tp, n_pos),
            fpr=_safe_div(fp, n - n_pos),
            ppv=_safe_div(tp, n_pp),
            accuracy=_safe_div(tp + tn, n),
            tested=n >= self.min_support,
        )
        g.ci = {r: _wilson(*g.counts_for(r)) for r in RATES}
        if proba is not None:
            g.mean_proba = float(proba.mean())
            if 0 < n_pos < n:
                from sklearn.metrics import roc_auc_score

                g.auc = float(roc_auc_score(t, proba))
        return g

    def _pick_reference(self, attr, attr_groups, tested) -> str:
        if isinstance(self.reference, dict):
            if attr not in self.reference:
                pool = tested or attr_groups
                return pool[0].group
            ref = str(self.reference[attr])
            if ref not in {g.group for g in attr_groups}:
                raise ValueError(f"reference group {ref!r} not found in attribute {attr!r}")
            return ref
        pool = tested or attr_groups
        if self.reference == "best":
            return max(pool, key=lambda g: (np.nan_to_num(g.selection_rate, nan=-1), g.n)).group
        return pool[0].group  # sorted by size, largest first

    @staticmethod
    def _rate_test(counts: list[tuple[int, int]]) -> float:
        """p-value for 'same rate in every group' from (events, trials) pairs."""
        counts = [(k, n) for k, n in counts if n > 0]
        if len(counts) < 2:
            return math.nan
        table = np.array([[k, n - k] for k, n in counts], dtype=float)
        if (table.sum(axis=0) == 0).any():
            return 1.0  # every group at 0% or 100%: identical rates
        if len(counts) == 2:
            return float(stats.fisher_exact(table.astype(int))[1])
        return float(stats.chi2_contingency(table, correction=False)[1])

    def _disparities(self, groups, attrs, reference):
        disparities: list[Disparity] = []
        raw_p: list[float] = []
        base_rate_p: dict[str, float] = {}
        for attr in attrs:
            tested = [g for g in groups if g.attribute == attr and g.tested]
            if len(tested) < 2:
                continue
            for rate in RATES:
                vals = [(g, getattr(g, rate)) for g in tested if not math.isnan(getattr(g, rate))]
                if len(vals) < 2:
                    continue
                gmax = max(vals, key=lambda x: x[1])
                gmin = min(vals, key=lambda x: x[1])
                pval = self._rate_test([g.counts_for(rate) for g, _ in vals])
                disparities.append(
                    Disparity(
                        attribute=attr,
                        rate=rate,
                        reference=reference[attr],
                        max_group=gmax[0].group,
                        min_group=gmin[0].group,
                        difference=gmax[1] - gmin[1],
                        ratio=_safe_div(gmin[1], gmax[1]) if gmax[1] > 0 else 1.0,
                        p_value=pval,
                    )
                )
                raw_p.append(pval)
            base_rate_p[attr] = self._rate_test([(g.n_pos, g.n) for g in tested])
        return disparities, base_rate_p, raw_p

    def _findings(self, groups, disparities, attrs, base_sig, base_rate_p, has_proba) -> list[dict]:
        out: list[dict] = []
        by_key = {(g.attribute, g.group): g for g in groups}
        for d in disparities:
            if not d.flagged:
                continue
            hi, lo = by_key[(d.attribute, d.max_group)], by_key[(d.attribute, d.min_group)]
            label = _RATE_DOC[d.rate]
            msg = (
                f"{d.attribute}: {d.rate} {label} is {getattr(lo, d.rate):.3f} for "
                f"{d.min_group!r} (n={lo.n}) vs {getattr(hi, d.rate):.3f} for "
                f"{d.max_group!r} (n={hi.n}); difference {d.difference:.3f}"
            )
            if d.rate not in _LOWER_IS_BETTER:
                msg += f", ratio {d.ratio:.3f}"
            msg += f" (p={d.p_value:.2g})"
            out.append(
                {
                    "severity": "WARN",
                    "attribute": d.attribute,
                    "rate": d.rate,
                    "message": msg,
                }
            )
        for attr in attrs:
            if base_sig.get(attr):
                dp = next(
                    (d for d in disparities if d.attribute == attr and d.rate == "selection_rate"),
                    None,
                )
                rates = ", ".join(
                    f"{g.group}={g.base_rate:.3f}"
                    for g in groups
                    if g.attribute == attr and g.tested
                )
                out.append(
                    {
                        "severity": "INFO",
                        "attribute": attr,
                        "rate": "base_rate",
                        "message": (
                            f"{attr}: base rates differ ({rates}; p={base_rate_p[attr]:.2g}). "
                            "With unequal base rates a better-than-chance classifier cannot "
                            "meet demographic parity and equalized odds together; pick the "
                            "criterion that matches the decision"
                            + (f" (current DP ratio {dp.ratio:.3f})." if dp is not None else ".")
                        ),
                    }
                )
            small = [g for g in groups if g.attribute == attr and not g.tested]
            if small:
                out.append(
                    {
                        "severity": "INFO",
                        "attribute": attr,
                        "rate": None,
                        "message": (
                            f"{attr}: {len(small)} group(s) below min_support={self.min_support} "
                            f"not tested: "
                            + ", ".join(f"{g.group!r} (n={g.n})" for g in small[:10])
                        ),
                    }
                )
        if has_proba:
            for g in groups:
                if not g.tested or g.n_pos == 0 or g.n_pos == g.n:
                    continue
                lo, hi = _wilson(g.n_pos, g.n)
                if (
                    not lo <= g.mean_proba <= hi
                    and abs(g.mean_proba - g.base_rate) > self.diff_threshold / 2
                ):
                    out.append(
                        {
                            "severity": "WARN",
                            "attribute": g.attribute,
                            "rate": "calibration",
                            "message": (
                                f"{g.attribute}={g.group!r}: mean predicted probability "
                                f"{g.mean_proba:.3f} vs observed rate {g.base_rate:.3f} "
                                f"(95% CI {lo:.3f}-{hi:.3f}, n={g.n}); scores are "
                                f"mis-calibrated for this group"
                            ),
                        }
                    )
        order = {"WARN": 0, "INFO": 1}
        out.sort(key=lambda f: order[f["severity"]])
        return out


def audit(
    y_true,
    y_pred,
    sensitive,
    y_proba=None,
    **kwargs,
) -> FairnessReport:
    """Shortcut for ``FairnessAudit(**kwargs).fit(y_true, y_pred, sensitive, y_proba)``."""
    return FairnessAudit(**kwargs).fit(y_true, y_pred, sensitive, y_proba)
