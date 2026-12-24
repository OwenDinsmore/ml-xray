"""Anomaly-detection evaluation: does the detector find the incidents?

Anomaly detectors (fraud scores, monitoring alerts, sensor fault detectors,
intrusion detection) are usually judged with metrics that flatter them:
ROC-AUC on a 0.1%-positive dataset, or a *point-adjusted* F1 where one alert
anywhere inside a long incident counts every point of it as caught. This
module evaluates a detector from its scores and the ground-truth labels
only -- it never trains a model -- and answers the questions an on-call team
actually asks:

- **Is the ranking better than chance at this prevalence?** ROC-AUC and
  average precision (AP) with bootstrap 95% CIs; AP is compared against its
  chance level (the prevalence), so ``AP lift`` reads "how many times better
  than random alerting". When ``series`` is given (several machines,
  accounts, sensors) the bootstrap resamples whole series, so autocorrelated
  rows inside a series do not shrink the interval.
- **What happens at a realistic alert budget?** ``budget_table`` gives
  precision / recall at the top ``k`` scores for several budgets, with Wilson
  CIs, lift over prevalence and a hypergeometric p-value (could random alerts
  of the same size have hit as many anomalies?). Ties at the cut-off are
  credited at their expected value under random tie-breaking.
- **Event level** (time-ordered data): contiguous runs of positive labels
  within a series are *events*. At the operating threshold, an event is
  detected if any alert falls in ``[start - early, end + tolerance]`` (in
  steps). The report gives event recall against the exact chance level of a
  random detector with the same alert rate (Poisson-binomial tail), the
  detection delay (steps, and time units when ``time`` is given), alert
  *episodes* (runs of consecutive alerts) that hit no event -- the false
  pages on-call sees -- per 1,000 points, and recall by event length.
- **Is the point-adjusted score inflated?** Point-adjusted F1 is reported
  next to raw point F1, event F1 (event recall x episode precision) and the
  expected point-adjusted F1 of *random* alerts at the same rate. When random
  alerting already scores well point-adjusted, the metric is not telling you
  anything.
- **Which series are the problem?** Per-series events missed and false
  episode rate, with a conditional binomial test (BH-controlled) for series
  that page far more than the rest.

The operating threshold is ``threshold`` if given, otherwise the score that
alerts on the top ``budget`` rows (a fraction in (0, 1) or a count), and by
default the number of positive rows (R-precision cut).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from .slices.metrics import benjamini_hochberg

__all__ = [
    "AnomalyEvaluation",
    "AnomalyReport",
    "find_events",
    "point_adjust",
    "precision_at_k",
]

_DEFAULT_BUDGETS = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1)


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def _wilson(x: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = x / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive ``(start, end)`` index pairs of runs of True in a 1-D mask."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0:
        return []
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def find_events(labels: Any) -> list[tuple[int, int]]:
    """Contiguous runs of positive labels as inclusive ``(start, end)`` pairs."""
    return _runs(np.asarray(labels).astype(bool))


def point_adjust(labels: Any, alerts: Any) -> np.ndarray:
    """Point-adjusted predictions: an event with any alert counts as fully alerted.

    This is the (optimistic) protocol common in time-series anomaly
    detection papers; it is reported for comparison, not recommended.
    """
    y = np.asarray(labels).astype(bool)
    a = np.asarray(alerts).astype(bool).copy()
    for s, e in _runs(y):
        if a[s : e + 1].any():
            a[s : e + 1] = True
    return a


def precision_at_k(labels: Any, scores: Any, k: int) -> tuple[float, int]:
    """Tie-aware precision at the top ``k`` scores.

    Returns ``(expected_hits / k, n_alerted_ge_threshold)``; rows tied at the
    cut-off score are credited with the positive share of the tie, i.e. the
    expected hits under random tie-breaking.
    """
    y = np.asarray(labels).astype(bool)
    s = np.asarray(scores, dtype=float)
    n = s.size
    k = int(min(max(k, 1), n))
    thr = np.partition(s, n - k)[n - k]
    above = s > thr
    tied = s == thr
    n_above = int(above.sum())
    hits = y[above].sum() + (k - n_above) * (y[tied].mean() if tied.any() else 0.0)
    return float(hits / k), int((s >= thr).sum())


def _f1(p: float, r: float) -> float:
    if not (p > 0 and r > 0):
        return 0.0
    return 2 * p * r / (p + r)


def _poisson_binomial_sf(probs: np.ndarray, k: int) -> float:
    """P(X >= k) for X a sum of independent Bernoulli(probs) (exact DP)."""
    probs = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    if k <= 0:
        return 1.0
    if k > probs.size:
        return 0.0
    dist = np.zeros(probs.size + 1)
    dist[0] = 1.0
    for i, p in enumerate(probs, start=1):
        dist[1 : i + 1] = dist[1 : i + 1] * (1 - p) + dist[0:i] * p
        dist[0] *= 1 - p
    return float(min(1.0, dist[k:].sum()))


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


@dataclass
class AnomalyReport:
    """Result of :meth:`AnomalyEvaluation.fit`."""

    n: int
    n_positive: int
    prevalence: float
    auroc: float
    auroc_ci: tuple[float, float]
    auroc_pvalue: float
    average_precision: float
    ap_ci: tuple[float, float]
    ap_lift: float
    threshold: float
    n_alerts: int
    point: dict[str, float]
    budget_table: pd.DataFrame
    events: pd.DataFrame
    event_summary: dict[str, Any]
    by_length: pd.DataFrame
    series_table: pd.DataFrame
    findings: list[dict[str, str]] = field(default_factory=list)
    bootstrap_unit: str = "row"

    # -- accessors ---------------------------------------------------------

    def missed_events(self) -> pd.DataFrame:
        """Events with no alert in their detection window, longest first."""
        if self.events.empty:
            return self.events
        m = self.events[~self.events["detected"]]
        return m.sort_values("length", ascending=False).reset_index(drop=True)

    def flagged_series(self) -> pd.DataFrame:
        """Series that page significantly more than the rest."""
        if self.series_table.empty:
            return self.series_table
        return self.series_table[self.series_table["noisy"]].reset_index(drop=True)

    # -- exports -----------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        def _clean(v: Any) -> Any:
            if isinstance(v, dict):
                return {str(k): _clean(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [_clean(x) for x in v]
            if isinstance(v, (np.integer,)):
                return int(v)
            if isinstance(v, (np.floating, float)):
                f = float(v)
                return None if not math.isfinite(f) else f
            if isinstance(v, np.bool_):
                return bool(v)
            if isinstance(v, pd.DataFrame):
                return [_clean(r) for r in v.to_dict(orient="records")]
            return v

        return _clean(
            {
                "n": self.n,
                "n_positive": self.n_positive,
                "prevalence": self.prevalence,
                "auroc": self.auroc,
                "auroc_ci": self.auroc_ci,
                "auroc_pvalue": self.auroc_pvalue,
                "average_precision": self.average_precision,
                "ap_ci": self.ap_ci,
                "ap_lift": self.ap_lift,
                "bootstrap_unit": self.bootstrap_unit,
                "threshold": self.threshold,
                "n_alerts": self.n_alerts,
                "point": self.point,
                "event_summary": self.event_summary,
                "budget_table": self.budget_table,
                "by_length": self.by_length,
                "series_table": self.series_table,
                "findings": self.findings,
            }
        )

    def to_json(self, path: str | None = None, **kwargs: Any) -> str:
        text = json.dumps(self.to_dict(), indent=2, default=str, **kwargs)
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text

    def summary(self) -> str:
        es = self.event_summary
        lines = [
            f"Anomaly evaluation: {self.n} rows, {self.n_positive} anomalous "
            f"(prevalence {self.prevalence:.4f})",
            f"  ROC-AUC {self.auroc:.3f} [{self.auroc_ci[0]:.3f}, {self.auroc_ci[1]:.3f}]  "
            f"AP {self.average_precision:.3f} [{self.ap_ci[0]:.3f}, {self.ap_ci[1]:.3f}]  "
            f"lift {self.ap_lift:.1f}x  (bootstrap by {self.bootstrap_unit})",
            f"  operating threshold {self.threshold:.6g}: {self.n_alerts} alerts, "
            f"point precision {self.point['precision']:.3f} recall {self.point['recall']:.3f} "
            f"F1 {self.point['f1']:.3f}",
        ]
        if es.get("n_events", 0):
            lines.append(
                f"  events: {es['n_detected']}/{es['n_events']} detected "
                f"(recall {es['event_recall']:.3f}, chance {es['chance_event_recall']:.3f}, "
                f"p={es['event_recall_pvalue']:.3g}); median delay "
                f"{es['median_delay_steps']} steps; "
                f"{es['false_episodes']} false alert episodes "
                f"({es['false_episodes_per_1k']:.2f} per 1k points)"
            )
            lines.append(
                f"  point-adjusted F1 {self.point['pa_f1']:.3f} vs random-alert PA-F1 "
                f"{self.point['random_pa_f1']:.3f}; event F1 {es['event_f1']:.3f}"
            )
        lines.append("")
        lines.append("Budget table:")
        lines.append(self.budget_table.to_string(index=False))
        if self.findings:
            lines.append("")
            lines.append("Findings:")
            for f in self.findings:
                lines.append(f"  [{f['severity']}] {f['code']}: {f['message']}")
        return "\n".join(lines)

    def to_markdown(self) -> str:
        es = self.event_summary
        out = [
            "## Anomaly detection evaluation",
            "",
            f"- rows **{self.n}**, anomalous **{self.n_positive}** "
            f"(prevalence {self.prevalence:.4f})",
            f"- ROC-AUC **{self.auroc:.3f}** [{self.auroc_ci[0]:.3f}, {self.auroc_ci[1]:.3f}]",
            f"- AP **{self.average_precision:.3f}** [{self.ap_ci[0]:.3f}, "
            f"{self.ap_ci[1]:.3f}] — {self.ap_lift:.1f}x chance",
        ]
        if es.get("n_events", 0):
            out.append(
                f"- events detected **{es['n_detected']}/{es['n_events']}** "
                f"(chance {es['chance_event_recall']:.3f}); false alert episodes "
                f"{es['false_episodes']}"
            )
        out += ["", "| severity | finding | message |", "|---|---|---|"]
        for f in self.findings:
            out.append(f"| {f['severity']} | {f['code']} | {f['message']} |")
        return "\n".join(out)

    def to_html(self, path: str | None = None) -> str:
        from .report import _document

        def _tbl(df: pd.DataFrame) -> str:
            if df.empty:
                return '<p class="empty">none</p>'
            return df.to_html(index=False, float_format=lambda v: f"{v:.4g}", border=0)

        import html as _html

        body = (
            f"<pre>{_html.escape(self.summary())}</pre>"
            f"<h2>Budget table</h2>{_tbl(self.budget_table)}"
            f"<h2>Recall by event length</h2>{_tbl(self.by_length)}"
            f"<h2>Missed events</h2>{_tbl(self.missed_events().head(50))}"
            f"<h2>Series</h2>{_tbl(self.series_table)}"
        )
        doc = _document("ml-xray anomaly evaluation", body)
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(doc)
        return doc


# --------------------------------------------------------------------------
# Evaluator
# --------------------------------------------------------------------------


class AnomalyEvaluation:
    """Evaluate anomaly scores against binary ground truth.

    Parameters
    ----------
    threshold : float, optional
        Alert when ``score >= threshold``. Overrides ``budget``.
    budget : float or int, optional
        Operating point as a fraction of rows (``0 < budget < 1``) or a count
        of alerts. Default: the number of positive rows.
    budgets : sequence, optional
        Budgets (fractions or counts) for ``budget_table``.
    tolerance : int
        Alerts up to this many steps after an event ends still detect it.
    early : int
        Alerts up to this many steps before an event starts still detect it
        (negative delay).
    n_boot : int
        Bootstrap replicates for the AUROC / AP intervals (0 disables).
    alpha : float
        Significance level for findings and the BH screen.
    seed : int
        Random seed for the bootstrap.
    """

    def __init__(
        self,
        *,
        threshold: float | None = None,
        budget: float | int | None = None,
        budgets: tuple[float | int, ...] | list[float | int] = _DEFAULT_BUDGETS,
        tolerance: int = 0,
        early: int = 0,
        n_boot: int = 300,
        alpha: float = 0.05,
        seed: int = 0,
    ) -> None:
        if tolerance < 0 or early < 0:
            raise ValueError("tolerance and early must be >= 0")
        if budget is not None and budget <= 0:
            raise ValueError("budget must be positive")
        self.threshold = threshold
        self.budget = budget
        self.budgets = tuple(budgets)
        self.tolerance = int(tolerance)
        self.early = int(early)
        self.n_boot = int(n_boot)
        self.alpha = float(alpha)
        self.seed = seed

    # -- input -------------------------------------------------------------

    @staticmethod
    def _prepare(scores, labels, time, series) -> pd.DataFrame:
        s = np.asarray(scores, dtype=float).ravel()
        y_raw = np.asarray(labels).ravel()
        if s.size != y_raw.size:
            raise ValueError(f"scores ({s.size}) and labels ({y_raw.size}) differ in length")
        if s.size == 0:
            raise ValueError("no rows to evaluate")
        if not np.isfinite(s).all():
            raise ValueError("scores contain NaN or infinite values")
        if pd.isna(pd.Series(y_raw)).any():
            raise ValueError("labels contain missing values")
        uniq = set(pd.unique(y_raw).tolist())
        if not uniq <= {0, 1}:
            raise ValueError(f"labels must be binary 0/1 or bool, got {sorted(map(str, uniq))}")
        y = y_raw.astype(bool)
        df = pd.DataFrame({"score": s, "label": y, "_row": np.arange(s.size)})
        if series is not None:
            ser = np.asarray(series).ravel()
            if ser.size != s.size:
                raise ValueError("series must have one entry per row")
            df["series"] = ser
        else:
            df["series"] = "all"
        if time is not None:
            t = pd.Series(np.asarray(time).ravel())
            if t.size != s.size:
                raise ValueError("time must have one entry per row")
            if t.isna().any():
                raise ValueError("time contains missing values")
            df["time"] = t.to_numpy()
            df = df.sort_values(["series", "time", "_row"], kind="mergesort")
        else:
            df = df.sort_values(["series", "_row"], kind="mergesort")
        return df.reset_index(drop=True)

    def _budget_k(self, b: float | int, n: int) -> int:
        if 0 < b < 1:
            return max(1, int(round(b * n)))
        return int(min(max(int(b), 1), n))

    # -- main --------------------------------------------------------------

    def fit(self, scores, labels, *, time=None, series=None) -> AnomalyReport:
        """Evaluate ``scores`` (higher = more anomalous) against ``labels``.

        ``time`` orders rows within each series (row order otherwise);
        ``series`` splits rows into independent sequences (machines,
        accounts) for event detection and the cluster bootstrap.
        """
        df = self._prepare(scores, labels, time, series)
        s = df["score"].to_numpy()
        y = df["label"].to_numpy()
        n, n_pos = y.size, int(y.sum())
        prev = n_pos / n
        has_time = "time" in df.columns
        findings: list[dict[str, str]] = []

        both = 0 < n_pos < n
        if both:
            auroc = float(roc_auc_score(y, s))
            ap = float(average_precision_score(y, s))
            auroc_p = float(stats.mannwhitneyu(s[y], s[~y], alternative="greater").pvalue)
        else:
            auroc = ap = auroc_p = float("nan")
            findings.append(
                {
                    "severity": "ERROR",
                    "code": "single_class",
                    "message": "labels contain only one class; ranking metrics are undefined",
                }
            )

        auroc_ci, ap_ci, unit = self._bootstrap(df) if both else ((np.nan,) * 2, (np.nan,) * 2, "-")
        ap_lift = ap / prev if prev > 0 else float("nan")

        # -- budget table ------------------------------------------------
        rows = []
        for b in self.budgets:
            k = self._budget_k(b, n)
            prec, n_ge = precision_at_k(y, s, k)
            hits = prec * k
            lo, hi = _wilson(hits, k)
            pval = float(stats.hypergeom.sf(math.ceil(hits - 1e-9) - 1, n, n_pos, k))
            rows.append(
                {
                    "budget": b,
                    "k": k,
                    "hits": hits,
                    "precision": prec,
                    "precision_lo": lo,
                    "precision_hi": hi,
                    "recall": hits / n_pos if n_pos else float("nan"),
                    "lift": prec / prev if prev > 0 else float("nan"),
                    "pvalue": pval,
                    "tied_extra": n_ge - k,
                }
            )
        budget_table = pd.DataFrame(rows).drop_duplicates("k").reset_index(drop=True)

        # -- operating threshold ----------------------------------------
        if self.threshold is not None:
            thr = float(self.threshold)
        else:
            k = self._budget_k(self.budget, n) if self.budget is not None else max(n_pos, 1)
            thr = float(np.partition(s, n - k)[n - k])
        alerts = s >= thr
        df["alert"] = alerts
        tp = int((alerts & y).sum())
        n_alerts = int(alerts.sum())
        p_prec = tp / n_alerts if n_alerts else 0.0
        p_rec = tp / n_pos if n_pos else float("nan")

        # -- events -----------------------------------------------------
        events, episodes_false, episodes_total, pa_alerts = self._events(df)
        pa = np.zeros(n, dtype=bool)
        pa[df.index.to_numpy()] = pa_alerts
        pa_tp = int((pa & y).sum())
        pa_prec = pa_tp / pa.sum() if pa.sum() else 0.0
        pa_rec = pa_tp / n_pos if n_pos else float("nan")

        # chance: random alerts at the same per-series rate
        n_ev = len(events)
        if n_ev:
            ev = events
            p_chance = ev["chance_detect"].to_numpy()
            n_det = int(ev["detected"].sum())
            ev_rec = n_det / n_ev
            chance_rec = float(p_chance.mean())
            ev_p = _poisson_binomial_sf(p_chance, n_det)
            # random alerting expected point-adjusted recall / precision
            lens = ev["length"].to_numpy(dtype=float)
            r_all = n_alerts / n
            exp_pa_tp = float((lens * p_chance).sum())
            exp_pa_alerts = r_all * n + float((lens * p_chance * (1 - r_all)).sum())
            rand_pa_rec = exp_pa_tp / n_pos
            rand_pa_prec = exp_pa_tp / exp_pa_alerts if exp_pa_alerts > 0 else 0.0
            ep_prec = (episodes_total - episodes_false) / episodes_total if episodes_total else 0.0
            delays = ev.loc[ev["detected"], "delay_steps"]
            summary = {
                "n_events": n_ev,
                "n_detected": n_det,
                "event_recall": ev_rec,
                "event_recall_ci": _wilson(n_det, n_ev),
                "chance_event_recall": chance_rec,
                "event_recall_pvalue": ev_p,
                "alert_episodes": episodes_total,
                "false_episodes": episodes_false,
                "episode_precision": ep_prec,
                "false_episodes_per_1k": 1000.0 * episodes_false / n,
                "event_f1": _f1(ep_prec, ev_rec),
                "median_delay_steps": float(delays.median()) if len(delays) else float("nan"),
                "p90_delay_steps": float(delays.quantile(0.9)) if len(delays) else float("nan"),
                "mean_delay_steps": float(delays.mean()) if len(delays) else float("nan"),
            }
            if has_time and len(delays):
                dt = ev.loc[ev["detected"], "delay_time"]
                summary["median_delay_time"] = dt.median()
        else:
            rand_pa_rec = rand_pa_prec = 0.0
            summary = {"n_events": 0}

        point = {
            "tp": tp,
            "precision": p_prec,
            "recall": p_rec,
            "f1": _f1(p_prec, p_rec),
            "pa_precision": pa_prec,
            "pa_recall": pa_rec,
            "pa_f1": _f1(pa_prec, pa_rec),
            "random_pa_f1": _f1(rand_pa_prec, rand_pa_rec),
        }

        by_length = self._by_length(events)
        series_table = self._series_table(df, events)

        report = AnomalyReport(
            n=n,
            n_positive=n_pos,
            prevalence=prev,
            auroc=auroc,
            auroc_ci=tuple(float(v) for v in auroc_ci),
            auroc_pvalue=auroc_p,
            average_precision=ap,
            ap_ci=tuple(float(v) for v in ap_ci),
            ap_lift=ap_lift,
            threshold=thr,
            n_alerts=n_alerts,
            point=point,
            budget_table=budget_table,
            events=events,
            event_summary=summary,
            by_length=by_length,
            series_table=series_table,
            findings=findings,
            bootstrap_unit=unit,
        )
        if both:
            self._findings(report)
        return report

    # -- pieces ------------------------------------------------------------

    def _bootstrap(self, df: pd.DataFrame):
        s = df["score"].to_numpy()
        y = df["label"].to_numpy()
        if self.n_boot <= 0:
            return (np.nan, np.nan), (np.nan, np.nan), "-"
        rng = np.random.default_rng(self.seed)
        codes, uniq = pd.factorize(df["series"])
        unit = "series" if uniq.size >= 5 else "row"
        aurocs, aps = [], []
        if unit == "series":
            groups = [np.flatnonzero(codes == g) for g in range(uniq.size)]
            for _ in range(self.n_boot):
                pick = rng.integers(0, uniq.size, uniq.size)
                idx = np.concatenate([groups[g] for g in pick])
                yb = y[idx]
                if yb.all() or not yb.any():
                    continue
                aurocs.append(roc_auc_score(yb, s[idx]))
                aps.append(average_precision_score(yb, s[idx]))
        else:
            pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
            for _ in range(self.n_boot):
                idx = np.concatenate(
                    [
                        rng.choice(pos, pos.size, replace=True),
                        rng.choice(neg, neg.size, replace=True),
                    ]
                )
                aurocs.append(roc_auc_score(y[idx], s[idx]))
                aps.append(average_precision_score(y[idx], s[idx]))
        if len(aurocs) < 10:
            return (np.nan, np.nan), (np.nan, np.nan), unit
        q = [2.5, 97.5]
        return tuple(np.percentile(aurocs, q)), tuple(np.percentile(aps, q)), unit

    def _events(self, df: pd.DataFrame):
        rows = []
        false_eps = total_eps = 0
        pa_alerts = df["alert"].to_numpy().copy()
        has_time = "time" in df.columns
        for key, g in df.groupby("series", sort=False):
            idx = g.index.to_numpy()
            yl = g["label"].to_numpy()
            al = g["alert"].to_numpy()
            m = yl.size
            rate = al.mean() if m else 0.0
            evs = _runs(yl)
            covered = np.zeros(m, dtype=bool)
            for st, en in evs:
                covered[max(0, st - self.early) : min(m, en + self.tolerance + 1)] = True
            for st, en in evs:
                w0, w1 = max(0, st - self.early), min(m - 1, en + self.tolerance)
                win = al[w0 : w1 + 1]
                det = bool(win.any())
                first = w0 + int(np.argmax(win)) if det else None
                if det:
                    pa_alerts[idx[st : en + 1]] = True
                rec = {
                    "series": key,
                    "start": int(st),
                    "end": int(en),
                    "length": int(en - st + 1),
                    "detected": det,
                    "delay_steps": (first - st) if det else np.nan,
                    "alerted_share": float(al[st : en + 1].mean()),
                    "max_score": float(g["score"].to_numpy()[st : en + 1].max()),
                    "chance_detect": 1.0 - (1.0 - rate) ** (w1 - w0 + 1),
                }
                if has_time:
                    tt = g["time"].to_numpy()
                    rec["start_time"] = tt[st]
                    rec["delay_time"] = (tt[first] - tt[st]) if det else None
                rows.append(rec)
            for a0, a1 in _runs(al):
                total_eps += 1
                if not covered[a0 : a1 + 1].any():
                    false_eps += 1
        events = pd.DataFrame(rows)
        if events.empty:
            events = pd.DataFrame(
                columns=["series", "start", "end", "length", "detected", "delay_steps"]
            )
        return events, false_eps, total_eps, pa_alerts

    @staticmethod
    def _by_length(events: pd.DataFrame) -> pd.DataFrame:
        if events.empty:
            return pd.DataFrame(columns=["length", "n_events", "detected", "recall", "chance"])
        bins = [0, 1, 3, 10, 30, 100, np.inf]
        labels = ["1", "2-3", "4-10", "11-30", "31-100", ">100"]
        cut = pd.cut(events["length"], bins=bins, labels=labels)
        out = (
            events.assign(bucket=cut)
            .groupby("bucket", observed=True)
            .agg(
                n_events=("detected", "size"),
                detected=("detected", "sum"),
                chance=("chance_detect", "mean"),
            )
            .reset_index()
            .rename(columns={"bucket": "length"})
        )
        out["recall"] = out["detected"] / out["n_events"]
        return out[["length", "n_events", "detected", "recall", "chance"]]

    def _series_table(self, df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for key, g in df.groupby("series", sort=False):
            al = g["alert"].to_numpy()
            yl = g["label"].to_numpy()
            m = yl.size
            covered = np.zeros(m, dtype=bool)
            for st, en in _runs(yl):
                covered[max(0, st - self.early) : min(m, en + self.tolerance + 1)] = True
            fe = sum(1 for a0, a1 in _runs(al) if not covered[a0 : a1 + 1].any())
            ev = events[events["series"] == key] if not events.empty else events
            rows.append(
                {
                    "series": key,
                    "n": m,
                    "n_events": len(ev),
                    "missed_events": int((~ev["detected"].astype(bool)).sum()) if len(ev) else 0,
                    "false_episodes": fe,
                    "false_per_1k": 1000.0 * fe / m,
                }
            )
        tab = pd.DataFrame(rows)
        if len(tab) < 2:
            tab["pvalue"] = np.nan
            tab["noisy"] = False
            return tab
        tot_fe, tot_n = tab["false_episodes"].sum(), tab["n"].sum()
        pv = []
        for fe, m in zip(tab["false_episodes"], tab["n"]):
            if fe == 0 or tot_fe == 0:
                pv.append(1.0)
                continue
            pv.append(float(stats.binomtest(int(fe), int(tot_fe), m / tot_n, "greater").pvalue))
        tab["pvalue"] = pv
        tab["noisy"] = benjamini_hochberg(np.asarray(pv), self.alpha) & (
            tab["false_per_1k"] > 1000.0 * tot_fe / tot_n
        )
        return tab.sort_values(["noisy", "false_per_1k"], ascending=False).reset_index(drop=True)

    def _findings(self, r: AnomalyReport) -> None:
        f = r.findings
        a = self.alpha
        if not (r.auroc_pvalue < a):
            f.append(
                {
                    "severity": "ERROR",
                    "code": "no_signal",
                    "message": f"scores do not rank anomalies above normal rows "
                    f"(ROC-AUC {r.auroc:.3f}, p={r.auroc_pvalue:.3g})",
                }
            )
        if r.prevalence < 0.05 and r.auroc >= 0.9 and r.average_precision < 0.3:
            f.append(
                {
                    "severity": "WARN",
                    "code": "auroc_flatters",
                    "message": f"ROC-AUC {r.auroc:.3f} looks strong but AP is only "
                    f"{r.average_precision:.3f} at prevalence {r.prevalence:.4f}: most alerts "
                    "at any useful budget would be false",
                }
            )
        bt = r.budget_table
        weak = bt[(bt["pvalue"] >= a) & (bt["k"] < r.n)]
        if len(weak):
            ks = ", ".join(str(int(k)) for k in weak["k"])
            f.append(
                {
                    "severity": "WARN",
                    "code": "budget_no_better_than_random",
                    "message": f"at alert budgets k={ks} the hits are not significantly "
                    "above random alerting",
                }
            )
        es = r.event_summary
        if es.get("n_events", 0):
            if es["event_recall_pvalue"] >= a:
                f.append(
                    {
                        "severity": "ERROR",
                        "code": "events_at_chance",
                        "message": f"event recall {es['event_recall']:.3f} is not above a "
                        f"random detector with the same alert rate "
                        f"({es['chance_event_recall']:.3f}, p={es['event_recall_pvalue']:.3g})",
                    }
                )
            if r.point["random_pa_f1"] >= 0.5 or (
                r.point["pa_f1"] - r.point["f1"] >= 0.3
                and r.point["random_pa_f1"] >= 0.5 * r.point["pa_f1"]
            ):
                f.append(
                    {
                        "severity": "WARN",
                        "code": "point_adjust_inflated",
                        "message": f"point-adjusted F1 {r.point['pa_f1']:.3f} vs raw F1 "
                        f"{r.point['f1']:.3f}; random alerts at the same rate would score "
                        f"PA-F1 {r.point['random_pa_f1']:.3f}. Report event F1 "
                        f"({es['event_f1']:.3f}) instead",
                    }
                )
            if es["alert_episodes"] and es["episode_precision"] < 0.5:
                f.append(
                    {
                        "severity": "WARN",
                        "code": "false_pages",
                        "message": f"{es['false_episodes']} of {es['alert_episodes']} alert "
                        f"episodes hit no event ({es['false_episodes_per_1k']:.2f} per 1k points)",
                    }
                )
            bl = r.by_length
            short = bl[bl["length"].astype(str) == "1"]
            longer = bl[bl["length"].astype(str) != "1"]
            if len(short) and len(longer) and short["n_events"].iloc[0] >= 10:
                rs = float(short["recall"].iloc[0])
                rl = float(longer["detected"].sum() / longer["n_events"].sum())
                if rl - rs >= 0.3:
                    f.append(
                        {
                            "severity": "INFO",
                            "code": "misses_short_events",
                            "message": f"single-point events detected {rs:.2f} vs "
                            f"{rl:.2f} for longer ones",
                        }
                    )
        noisy = r.flagged_series()
        if len(noisy):
            names = ", ".join(str(v) for v in noisy["series"].head(5))
            f.append(
                {
                    "severity": "WARN",
                    "code": "noisy_series",
                    "message": f"{len(noisy)} series page significantly more than the rest: "
                    f"{names}",
                }
            )
