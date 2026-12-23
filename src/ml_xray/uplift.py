"""Diagnostics for uplift (treatment-effect) model predictions.

An uplift model scores each row with a predicted *treatment effect* -- how much
the outcome would change if this customer got the coupon, this patient the
drug, this user the new flow -- and is used to decide *whom to treat*. Its
quality cannot be read off a per-row error, because nobody is observed both
treated and untreated. It can only be judged on a randomised (or known-
propensity) experiment, by checking that rows ranked high really respond more.
:class:`UpliftDiagnostics` answers, for ``treatment`` (0/1), ``outcome`` and a
predicted ``uplift`` score on held-out experiment rows:

- **Does the ranking find responders?** Uplift (cumulative-gain) and Qini
  curves, the area under the uplift curve (AUUC) and the Qini coefficient
  relative to random targeting, with stratified bootstrap CIs and a
  permutation test of the score against a random ordering (one-sided both
  ways: *better than random* and *inverted*).
- **Per-bin observed uplift.** Rows are cut into score quantile bins (ties kept
  together); each bin reports treated-vs-control observed uplift with a Welch
  CI, and bins whose observed effect is significantly *negative*
  ("sleeping dogs") are flagged with a Benjamini-Hochberg correction.
  Top-minus-bottom bin uplift is tested one-sided.
- **Calibration** (when the score is in outcome units): chi-square of observed
  vs predicted uplift across bins, a weighted calibration slope/intercept, and
  mean predicted uplift vs the measured average treatment effect.
- **Is the experiment valid for this evaluation?** In a randomised test the
  score (a function of pre-treatment features) must be independent of
  treatment: the score-vs-treatment AUC is tested (Mann-Whitney). The treated
  share is checked against a stated propensity, extreme per-row propensities
  are flagged, and with ``X`` every covariate's standardised mean difference
  between arms is reported.
- **Whom should we treat?** Given a per-treated ``cost`` in outcome units, the
  in-sample net gain of treating the top fraction of scores and its best
  fraction vs treating everyone or no one.

Per-row ``propensity`` (known assignment probabilities, e.g. from an adaptive
or stratified design) switches every estimate to inverse-propensity weighting.

The tool never trains anything; it only inspects predictions.

Example
-------
>>> from ml_xray.uplift import UpliftDiagnostics
>>> report = UpliftDiagnostics(n_bins=10, cost=0.02).fit(
...     treatment, outcome, predicted_uplift, X=X_eval
... )
>>> print(report.summary())
>>> report.bins
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2, mannwhitneyu, norm

__all__ = ["UpliftDiagnostics", "UpliftReport", "UpliftFinding", "uplift_curve"]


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


def _weighted_mean_se(y: np.ndarray, w: np.ndarray) -> tuple[float, float, float]:
    """Weighted mean, its sandwich standard error and the sum of weights.

    With equal weights the SE reduces to ``s / sqrt(n)`` (sample s.d.).
    """
    n = y.size
    sw = float(w.sum())
    if n == 0 or sw <= 0:
        return (float("nan"), float("nan"), 0.0)
    mu = float((w * y).sum() / sw)
    if n < 2:
        return (mu, float("nan"), sw)
    var = float((w * w * (y - mu) ** 2).sum() / sw**2) * n / (n - 1)
    return (mu, float(np.sqrt(var)), sw)


def _arm_diff(
    y: np.ndarray, t: np.ndarray, w: np.ndarray
) -> tuple[float, float, int, int, float, float]:
    """Treated-minus-control (weighted) mean difference with a Welch SE."""
    tm = t == 1
    mt, set_, _ = _weighted_mean_se(y[tm], w[tm])
    mc, sec, _ = _weighted_mean_se(y[~tm], w[~tm])
    d = mt - mc
    se = float(np.sqrt(set_**2 + sec**2)) if np.isfinite(set_) and np.isfinite(sec) else np.nan
    return (float(d), se, int(tm.sum()), int((~tm).sum()), mt, mc)


def uplift_curve(
    treatment: Any,
    outcome: Any,
    score: Any,
    weights: Any = None,
) -> pd.DataFrame:
    """Uplift (cumulative gain) and Qini curves, evaluated at tie-block ends.

    Rows are sorted by ``score`` descending; tied scores form one block, so
    the curve has a point only where the score changes (and is linear in
    between). At each point with the top ``k`` rows targeted:

    - ``uplift`` = treated mean - control mean among the targeted rows
      (weighted by ``weights`` when given; 0 while an arm is still empty),
    - ``gain`` = ``fraction * uplift`` -- incremental outcome per population
      member when only the targeted rows are treated (the "uplift curve"),
    - ``qini`` = ``treated_fraction * uplift`` -- Radcliffe's Qini curve
      divided by the total treated count.

    Both curves start at 0 and end at the average treatment effect (ATE); a
    random ordering is, in expectation, the straight line ``fraction * ATE``.
    """
    t = np.asarray(treatment, dtype=int)
    y = np.asarray(outcome, dtype=float)
    s = np.asarray(score, dtype=float)
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=float)
    return _curve(s, t, y, w)


def _curve(s: np.ndarray, t: np.ndarray, y: np.ndarray, w: np.ndarray) -> pd.DataFrame:
    order = np.argsort(-s, kind="stable")
    s, t, y, w = s[order], t[order], y[order], w[order]
    n = s.size
    wt = w * t
    wc = w * (1 - t)
    cwt, cwc = np.cumsum(wt), np.cumsum(wc)
    cyt, cyc = np.cumsum(wt * y), np.cumsum(wc * y)
    cnt = np.cumsum(t)
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    a, b = cwt[ends], cwc[ends]
    with np.errstate(invalid="ignore", divide="ignore"):
        up = np.where((a > 0) & (b > 0), cyt[ends] / a - cyc[ends] / b, 0.0)
    k = ends + 1
    frac = k / n
    tfrac = a / cwt[-1] if cwt[-1] > 0 else np.zeros_like(a)
    return pd.DataFrame(
        {
            "fraction": np.r_[0.0, frac],
            "n_targeted": np.r_[0, k],
            "n_treated": np.r_[0, cnt[ends]],
            "n_control": np.r_[0, k - cnt[ends]],
            "threshold": np.r_[np.inf, s[ends]],
            "uplift": np.r_[0.0, up],
            "gain": np.r_[0.0, frac * up],
            "qini": np.r_[0.0, tfrac * up],
        }
    )


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    """Trapezoid rule (``np.trapezoid`` needs NumPy 2, the package supports 1.23+)."""
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2))


def _areas(curve: pd.DataFrame, top_fraction: float) -> dict[str, float]:
    x = curve["fraction"].to_numpy()
    ate = float(curve["uplift"].iloc[-1])
    auuc = _trapz(curve["gain"].to_numpy(), x)
    qarea = _trapz(curve["qini"].to_numpy(), x)
    idx = int(np.searchsorted(x, top_fraction - 1e-12))
    idx = min(max(idx, 1), len(x) - 1)
    return {
        "ate": ate,
        "auuc": auuc,
        "auuc_excess": auuc - ate / 2,
        "qini_coefficient": qarea - ate / 2,
        "top_uplift": float(curve["uplift"].iloc[idx]),
    }


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


@dataclass
class UpliftFinding:
    """One issue surfaced by :class:`UpliftDiagnostics`.

    ``severity`` is ``"error"`` for issues that fail the :attr:`UpliftReport.ok`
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

    def __str__(self) -> str:
        return f"[{self.severity}] {self.message}"


@dataclass
class UpliftReport:
    """Result of :meth:`UpliftDiagnostics.fit`.

    Attributes
    ----------
    n, n_treated, n_control : int
        Rows evaluated and per-arm counts.
    ate, ate_se, ate_ci, ate_p_value : float, float, tuple, float
        Average treatment effect (weighted difference in means), Welch SE,
        bootstrap CI and two-sided normal p-value vs 0.
    curve : pandas.DataFrame
        :func:`uplift_curve` output (``fraction``, ``uplift``, ``gain``,
        ``qini`` ...).
    auuc, auuc_random, auuc_excess, auuc_excess_ci : float, float, float, tuple
        Area under the uplift (gain) curve, its random-targeting expectation
        (``ate / 2``), the difference and its bootstrap CI.
    qini_coefficient, qini_ci : float, tuple
        Area between the Qini curve and the random line, with bootstrap CI.
    top_fraction, top_uplift, top_uplift_ci : float, float, tuple
        Observed uplift among the top ``top_fraction`` of scores.
    permutation_p_value, inverted_p_value : float
        One-sided permutation p-values of ``auuc_excess`` against random
        orderings of the score (better than random / worse than random).
    bins : pandas.DataFrame
        One row per score bin (bin 1 = highest scores): ``n``, ``n_treated``,
        ``n_control``, ``treated_share``, ``score_min``/``score_max``,
        ``mean_predicted``, ``treated_mean``, ``control_mean``,
        ``observed_uplift``, ``se``, ``ci_low``, ``ci_high``, ``p_value``
        (two-sided vs 0), ``negative_p``/``negative_q`` (one-sided < 0, BH)
        and ``negative`` (significant harm).
    ranking : dict
        ``top_minus_bottom`` with SE and one-sided p, ``bin_rank_corr``
        (Spearman between bin mean prediction and observed uplift).
    calibration : dict or None
        Only for ``score_scale="outcome"``: ``chi2``, ``dof``, ``p_value``,
        ``slope``/``slope_se``/``slope_ci``, ``intercept``,
        ``mean_predicted``, ``ate``, ``mean_gap`` and its ``mean_gap_p``.
    balance : dict
        ``score_treatment_auc`` and its ``p_value`` (``None`` with per-row
        propensities), ``treated_share``, ``propensity`` checks and, with
        ``X``, ``smd`` -- a DataFrame of ``feature``, ``level``, ``smd``.
    policy : dict
        ``cost``, ``best_fraction``, ``best_threshold``, ``best_net_gain``,
        ``treat_all_net_gain``, ``treat_none_net_gain`` (0), all per
        population member in outcome units (in-sample, so optimistic).
    findings : list of UpliftFinding
    """

    n: int
    n_treated: int
    n_control: int
    weighted: bool
    ate: float
    ate_se: float
    ate_ci: tuple[float, float]
    ate_p_value: float
    curve: pd.DataFrame
    auuc: float
    auuc_random: float
    auuc_excess: float
    auuc_excess_ci: tuple[float, float]
    qini_coefficient: float
    qini_ci: tuple[float, float]
    top_fraction: float
    top_uplift: float
    top_uplift_ci: tuple[float, float]
    permutation_p_value: float
    inverted_p_value: float
    bins: pd.DataFrame
    ranking: dict[str, Any]
    calibration: dict[str, Any] | None
    balance: dict[str, Any]
    policy: dict[str, Any]
    findings: list[UpliftFinding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """``True`` when no finding has ``severity == "error"``."""
        return not any(f.severity == "error" for f in self.findings)

    def to_dict(self) -> dict[str, Any]:
        bal = dict(self.balance)
        smd = bal.get("smd")
        if isinstance(smd, pd.DataFrame):
            bal["smd"] = smd.astype(object).to_dict(orient="records")
        return _jsonable(
            {
                "n": self.n,
                "n_treated": self.n_treated,
                "n_control": self.n_control,
                "weighted": self.weighted,
                "ate": self.ate,
                "ate_se": self.ate_se,
                "ate_ci": list(self.ate_ci),
                "ate_p_value": self.ate_p_value,
                "auuc": self.auuc,
                "auuc_random": self.auuc_random,
                "auuc_excess": self.auuc_excess,
                "auuc_excess_ci": list(self.auuc_excess_ci),
                "qini_coefficient": self.qini_coefficient,
                "qini_ci": list(self.qini_ci),
                "top_fraction": self.top_fraction,
                "top_uplift": self.top_uplift,
                "top_uplift_ci": list(self.top_uplift_ci),
                "permutation_p_value": self.permutation_p_value,
                "inverted_p_value": self.inverted_p_value,
                "bins": self.bins.astype(object).to_dict(orient="records"),
                "curve": self.curve.replace([np.inf], np.nan)
                .astype(object)
                .to_dict(orient="records"),
                "ranking": self.ranking,
                "calibration": self.calibration,
                "balance": bal,
                "policy": self.policy,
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
        lo, hi = self.ate_ci
        elo, ehi = self.auuc_excess_ci
        tlo, thi = self.top_uplift_ci
        lines = [
            f"Uplift diagnostics: n={self.n} ({self.n_treated} treated, "
            f"{self.n_control} control{', IPW-weighted' if self.weighted else ''})",
            f"  ATE {self.ate:+.4g} (CI {lo:+.4g}..{hi:+.4g}, p={self.ate_p_value:.3g})",
            f"  AUUC {self.auuc:.4g} vs random {self.auuc_random:.4g}: excess "
            f"{self.auuc_excess:+.4g} (CI {elo:+.4g}..{ehi:+.4g}, permutation "
            f"p={self.permutation_p_value:.3g}); Qini coefficient "
            f"{self.qini_coefficient:+.4g}",
            f"  top {self.top_fraction:.0%} observed uplift {self.top_uplift:+.4g} "
            f"(CI {tlo:+.4g}..{thi:+.4g})",
        ]
        tb = self.ranking.get("top_minus_bottom")
        if tb is not None and np.isfinite(tb):
            lines.append(
                f"  top-minus-bottom bin uplift {tb:+.4g} "
                f"(p={self.ranking['top_minus_bottom_p']:.3g})"
            )
        c = self.calibration
        if c is not None and c.get("p_value") is not None and np.isfinite(c["p_value"]):
            lines.append(
                f"  calibration chi2={c['chi2']:.3g} (dof {c['dof']}, p={c['p_value']:.3g}), "
                f"slope {c['slope']:.3g}, mean predicted {c['mean_predicted']:+.4g} vs "
                f"ATE {c['ate']:+.4g}"
            )
        auc = self.balance.get("score_treatment_auc")
        if auc is not None and np.isfinite(auc):
            lines.append(
                f"  score-vs-treatment AUC {auc:.3f} "
                f"(p={self.balance['score_treatment_p']:.3g}; 0.5 under randomisation)"
            )
        p = self.policy
        lines.append(
            f"  policy (cost {p['cost']:.4g}/treated): treat top {p['best_fraction']:.0%} -> net "
            f"{p['best_net_gain']:+.4g}/row vs treat-all {p['treat_all_net_gain']:+.4g}"
        )
        if self.findings:
            lines.append("Findings:")
            lines.extend(f"  {f}" for f in self.findings)
        lines.append("OK" if self.ok else "NOT OK")
        return "\n".join(lines)

    def to_html(self, path: str | None = None) -> str:
        from .report import _document

        html = _document("ml-xray uplift diagnostics", uplift_section(self))
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(html)
        return html


def _svg_points(curve: pd.DataFrame, col: str, lo: float, hi: float) -> str:
    span = hi - lo if hi > lo else 1.0
    xs = curve["fraction"].to_numpy() * 300
    ys = 150 - (curve[col].to_numpy() - lo) / span * 150
    if len(xs) > 400:
        keep = np.unique(np.linspace(0, len(xs) - 1, 400).astype(int))
        xs, ys = xs[keep], ys[keep]
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys, strict=True))


def uplift_section(report: UpliftReport) -> str:
    """Render an :class:`UpliftReport` as an HTML section."""
    from .report import _ENV

    g = report.curve["gain"].to_numpy()
    lo, hi = float(min(g.min(), 0.0, report.ate)), float(max(g.max(), 0.0, report.ate))
    gain_pts = _svg_points(report.curve, "gain", lo, hi)
    rand = pd.DataFrame({"fraction": [0.0, 1.0], "r": [0.0, report.ate]})
    rand_pts = _svg_points(rand, "r", lo, hi)
    template = _ENV.from_string("""<h2>Uplift model</h2>
<p class="subtitle">{{ r.n }} rows &bull; {{ r.n_treated }} treated / {{ r.n_control }} control
{% if r.weighted %}&bull; IPW-weighted{% endif %}</p>
<div class="summary">
  <span class="pill {{ 'ok' if r.ok else 'warn' }}">{{ 'OK' if r.ok else 'NOT OK' }}</span>
  <span class="pill metric">ATE {{ "%+.4g"|format(r.ate) }}</span>
  <span class="pill metric">AUUC excess {{ "%+.4g"|format(r.auuc_excess) }}</span>
  <span class="pill metric">Qini {{ "%+.4g"|format(r.qini_coefficient) }}</span>
  <span class="pill metric">perm. p {{ "%.3g"|format(r.permutation_p_value) }}</span>
</div>
{% if r.findings %}<ul>{% for f in r.findings %}<li>{{ f }}</li>{% endfor %}</ul>
{% else %}<p class="empty">The uplift ranking looks informative and valid. &#10003;</p>{% endif %}
<svg viewBox="-5 -5 310 160" width="420" role="img" aria-label="Uplift curve">
  <polyline fill="none" stroke="#999" stroke-dasharray="4 3" points="{{ rand_pts }}"/>
  <polyline fill="none" stroke="#1f77b4" stroke-width="2" points="{{ gain_pts }}"/>
</svg>
<table>
  <thead><tr><th>Bin</th><th>n</th><th>Treated</th><th>Predicted</th><th>Observed</th>
  <th>95% CI</th><th>p</th></tr></thead>
  <tbody>{% for b in bins %}<tr{% if b.negative %} class="warn"{% endif %}>
    <td>{{ b.bin }}</td><td>{{ b.n }}</td><td>{{ "%.2f"|format(b.treated_share) }}</td>
    <td>{{ "%+.4g"|format(b.mean_predicted) }}</td>
    <td>{{ "%+.4g"|format(b.observed_uplift) }}</td>
    <td>{{ "%+.4g"|format(b.ci_low) }}&ndash;{{ "%+.4g"|format(b.ci_high) }}</td>
    <td>{{ "%.3g"|format(b.p_value) }}</td></tr>{% endfor %}</tbody>
</table>""")
    return template.render(
        r=report,
        bins=report.bins.to_dict(orient="records"),
        gain_pts=gain_pts,
        rand_pts=rand_pts,
    )


# --------------------------------------------------------------------------
# Analyzer
# --------------------------------------------------------------------------


class UpliftDiagnostics:
    """Evaluate uplift (treatment-effect) predictions on experiment data.

    Parameters
    ----------
    n_bins : int
        Score quantile bins for the per-bin table (ties stay in one bin, so
        fewer bins may result).
    n_bootstrap : int
        Arm-stratified bootstrap resamples for CIs (0 disables; CIs are NaN).
    n_permutations : int
        Random score orderings for the permutation test (0 disables).
    alpha : float
        Significance level for findings.
    confidence : float
        Confidence level for intervals.
    top_fraction : float
        Targeted share for ``top_uplift``.
    score_scale : {"outcome", "rank"}
        ``"outcome"`` when the score is a predicted effect in outcome units
        (enables calibration checks); ``"rank"`` for a pure ranking score.
    cost : float
        Cost per treated row, in outcome units, for the targeting policy.
    min_arm : int
        Bins with fewer treated or control rows than this get a power warning.
    smd_threshold : float
        Absolute standardised mean difference above which a covariate is
        reported as imbalanced.
    seed : int
        Seed for bootstrap and permutations.
    """

    def __init__(
        self,
        *,
        n_bins: int = 10,
        n_bootstrap: int = 200,
        n_permutations: int = 200,
        alpha: float = 0.05,
        confidence: float = 0.95,
        top_fraction: float = 0.2,
        score_scale: str = "outcome",
        cost: float = 0.0,
        min_arm: int = 30,
        smd_threshold: float = 0.1,
        seed: int = 0,
    ) -> None:
        if n_bins < 1:
            raise ValueError("n_bins must be >= 1")
        if not 0 < alpha < 1 or not 0 < confidence < 1:
            raise ValueError("alpha and confidence must be in (0, 1)")
        if not 0 < top_fraction <= 1:
            raise ValueError("top_fraction must be in (0, 1]")
        if score_scale not in ("outcome", "rank"):
            raise ValueError("score_scale must be 'outcome' or 'rank'")
        if n_bootstrap < 0 or n_permutations < 0:
            raise ValueError("n_bootstrap and n_permutations must be >= 0")
        self.n_bins = int(n_bins)
        self.n_bootstrap = int(n_bootstrap)
        self.n_permutations = int(n_permutations)
        self.alpha = float(alpha)
        self.confidence = float(confidence)
        self.top_fraction = float(top_fraction)
        self.score_scale = score_scale
        self.cost = float(cost)
        self.min_arm = int(min_arm)
        self.smd_threshold = float(smd_threshold)
        self.seed = int(seed)

    # -- input -------------------------------------------------------------

    @staticmethod
    def _arr(x: Any, name: str) -> np.ndarray:
        arr = np.asarray(x.to_numpy() if hasattr(x, "to_numpy") else x)
        if arr.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
        return arr

    def _validate(
        self, treatment: Any, outcome: Any, uplift: Any, propensity: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, float | None]:
        t_raw = self._arr(treatment, "treatment")
        y = self._arr(outcome, "outcome").astype(float)
        s = self._arr(uplift, "uplift").astype(float)
        n = t_raw.size
        if y.size != n or s.size != n:
            raise ValueError(f"length mismatch: treatment {n}, outcome {y.size}, uplift {s.size}")
        if n == 0:
            raise ValueError("no rows to evaluate")
        if t_raw.dtype == bool:
            t = t_raw.astype(int)
        else:
            vals = set(pd.unique(t_raw).tolist())
            if not vals <= {0, 1}:
                raise ValueError(f"treatment must be binary 0/1, got values {sorted(vals)[:5]}")
            t = t_raw.astype(int)
        if not np.isfinite(y).all():
            raise ValueError("outcome contains NaN or infinite values")
        if not np.isfinite(s).all():
            raise ValueError("uplift contains NaN or infinite values")
        if t.sum() == 0 or t.sum() == n:
            raise ValueError("both treated and control rows are required")
        if propensity is None:
            return t, y, s, None, None
        if np.ndim(propensity) == 0:
            e = float(propensity)
            if not 0 < e < 1:
                raise ValueError("propensity must be in (0, 1)")
            return t, y, s, None, e
        e_arr = self._arr(propensity, "propensity").astype(float)
        if e_arr.size != n:
            raise ValueError(f"propensity has {e_arr.size} rows, expected {n}")
        if not np.isfinite(e_arr).all() or (e_arr <= 0).any() or (e_arr >= 1).any():
            raise ValueError("per-row propensity must be finite and strictly in (0, 1)")
        if np.ptp(e_arr) == 0:
            return t, y, s, None, float(e_arr[0])
        return t, y, s, e_arr, None

    # -- main --------------------------------------------------------------

    def fit(
        self,
        treatment: Any,
        outcome: Any,
        uplift: Any,
        *,
        propensity: Any = None,
        X: pd.DataFrame | None = None,
    ) -> UpliftReport:
        """Score uplift predictions.

        Parameters
        ----------
        treatment : array-like of 0/1
            Treatment assignment from the experiment.
        outcome : array-like of float
            Observed outcome (binary conversions or continuous).
        uplift : array-like of float
            Predicted treatment effect (or ranking score) per row.
        propensity : float or array-like, optional
            Known probability of treatment. A scalar is checked against the
            observed treated share; per-row values switch to IPW estimates.
        X : pandas.DataFrame, optional
            Pre-treatment covariates for the arm balance check.
        """
        t, y, s, e_row, e_const = self._validate(treatment, outcome, uplift, propensity)
        n = t.size
        weighted = e_row is not None
        w = np.where(t == 1, 1 / e_row, 1 / (1 - e_row)) if weighted else np.ones(n)
        rng = np.random.default_rng(self.seed)

        curve = _curve(s, t, y, w)
        obs = _areas(curve, self.top_fraction)
        ate, ate_se, n_t, n_c, _, _ = _arm_diff(y, t, w)
        ate_p = float(2 * norm.sf(abs(ate / ate_se))) if ate_se > 0 else float("nan")

        boot = self._bootstrap(s, t, y, w, rng)
        perm_hi, perm_lo = self._permutation(s, t, y, w, obs["auuc_excess"], rng)

        bins = self._bins(s, t, y, w)
        ranking = self._ranking(bins)
        calibration = (
            self._calibration(bins, s, ate, ate_se) if self.score_scale == "outcome" else None
        )
        balance = self._balance(s, t, e_row, e_const, X, w)
        policy = self._policy(curve, ate)

        report = UpliftReport(
            n=n,
            n_treated=n_t,
            n_control=n_c,
            weighted=weighted,
            ate=ate,
            ate_se=ate_se,
            ate_ci=boot["ate"],
            ate_p_value=ate_p,
            curve=curve,
            auuc=obs["auuc"],
            auuc_random=ate / 2,
            auuc_excess=obs["auuc_excess"],
            auuc_excess_ci=boot["auuc_excess"],
            qini_coefficient=obs["qini_coefficient"],
            qini_ci=boot["qini_coefficient"],
            top_fraction=self.top_fraction,
            top_uplift=obs["top_uplift"],
            top_uplift_ci=boot["top_uplift"],
            permutation_p_value=perm_hi,
            inverted_p_value=perm_lo,
            bins=bins,
            ranking=ranking,
            calibration=calibration,
            balance=balance,
            policy=policy,
        )
        report.findings = self._findings(report)
        return report

    # -- pieces ------------------------------------------------------------

    def _bootstrap(
        self,
        s: np.ndarray,
        t: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        rng: np.random.Generator,
    ) -> dict[str, tuple[float, float]]:
        keys = ("ate", "auuc_excess", "qini_coefficient", "top_uplift")
        nan = (float("nan"), float("nan"))
        if self.n_bootstrap == 0:
            return {k: nan for k in keys}
        ti, ci = np.flatnonzero(t == 1), np.flatnonzero(t == 0)
        draws: dict[str, list[float]] = {k: [] for k in keys}
        for _ in range(self.n_bootstrap):
            idx = np.r_[rng.choice(ti, ti.size), rng.choice(ci, ci.size)]
            a = _areas(_curve(s[idx], t[idx], y[idx], w[idx]), self.top_fraction)
            for k in keys:
                draws[k].append(a[k])
        q = [(1 - self.confidence) / 2 * 100, (1 + self.confidence) / 2 * 100]
        out = {}
        for k in keys:
            lo, hi = np.percentile(draws[k], q)
            out[k] = (float(lo), float(hi))
        return out

    def _permutation(
        self,
        s: np.ndarray,
        t: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        observed: float,
        rng: np.random.Generator,
    ) -> tuple[float, float]:
        if self.n_permutations == 0:
            return (float("nan"), float("nan"))
        null = np.empty(self.n_permutations)
        for i in range(self.n_permutations):
            null[i] = _areas(_curve(rng.permutation(s), t, y, w), self.top_fraction)["auuc_excess"]
        tol = 1e-12 * max(1.0, abs(observed))
        hi = (1 + np.sum(null >= observed - tol)) / (self.n_permutations + 1)
        lo = (1 + np.sum(null <= observed + tol)) / (self.n_permutations + 1)
        return (float(hi), float(lo))

    def _bins(self, s: np.ndarray, t: np.ndarray, y: np.ndarray, w: np.ndarray) -> pd.DataFrame:
        if np.ptp(s) == 0:
            codes = np.zeros(s.size, dtype=int)
        else:
            codes = pd.qcut(-s, q=min(self.n_bins, s.size), labels=False, duplicates="drop")
            codes = np.asarray(codes, dtype=int)
        z = float(norm.ppf(0.5 + self.confidence / 2))
        rows = []
        for b in np.unique(codes):
            m = codes == b
            d, se, nt, nc, mt, mc = _arm_diff(y[m], t[m], w[m])
            if nt == 0 or nc == 0:
                d = float("nan")
            ok = np.isfinite(se) and se > 0 and np.isfinite(d)
            zz = d / se if ok else float("nan")
            rows.append(
                {
                    "bin": int(b) + 1,
                    "n": int(m.sum()),
                    "n_treated": nt,
                    "n_control": nc,
                    "treated_share": nt / m.sum(),
                    "score_min": float(s[m].min()),
                    "score_max": float(s[m].max()),
                    "mean_predicted": float(s[m].mean()),
                    "treated_mean": mt,
                    "control_mean": mc,
                    "observed_uplift": d,
                    "se": se,
                    "ci_low": d - z * se if ok else float("nan"),
                    "ci_high": d + z * se if ok else float("nan"),
                    "p_value": float(2 * norm.sf(abs(zz))) if ok else float("nan"),
                    "negative_p": float(norm.cdf(zz)) if ok else float("nan"),
                }
            )
        df = pd.DataFrame(rows)
        df["negative_q"] = _bh_qvalues(df["negative_p"].to_numpy())
        df["negative"] = (df["negative_q"] < self.alpha).fillna(False).astype(bool)
        return df

    @staticmethod
    def _ranking(bins: pd.DataFrame) -> dict[str, Any]:
        valid = bins[np.isfinite(bins["observed_uplift"])]
        out: dict[str, Any] = {
            "top_minus_bottom": float("nan"),
            "top_minus_bottom_se": float("nan"),
            "top_minus_bottom_p": float("nan"),
            "bin_rank_corr": float("nan"),
        }
        if len(valid) >= 2:
            top, bot = valid.iloc[0], valid.iloc[-1]
            d = float(top["observed_uplift"] - bot["observed_uplift"])
            se = float(np.hypot(top["se"], bot["se"]))
            out["top_minus_bottom"] = d
            out["top_minus_bottom_se"] = se
            if np.isfinite(se) and se > 0:
                out["top_minus_bottom_p"] = float(norm.sf(d / se))
        if len(valid) >= 3:
            a = valid["mean_predicted"].rank()
            b = valid["observed_uplift"].rank()
            out["bin_rank_corr"] = float(a.corr(b))
        return out

    def _calibration(
        self, bins: pd.DataFrame, s: np.ndarray, ate: float, ate_se: float
    ) -> dict[str, Any]:
        v = bins[np.isfinite(bins["se"]) & (bins["se"] > 0) & np.isfinite(bins["observed_uplift"])]
        out: dict[str, Any] = {
            "chi2": float("nan"),
            "dof": int(len(v)),
            "p_value": float("nan"),
            "slope": float("nan"),
            "slope_se": float("nan"),
            "slope_ci": (float("nan"), float("nan")),
            "intercept": float("nan"),
            "mean_predicted": float(s.mean()),
            "ate": ate,
            "mean_gap": float(ate - s.mean()),
            "mean_gap_p": (
                float(2 * norm.sf(abs((ate - s.mean()) / ate_se))) if ate_se > 0 else float("nan")
            ),
        }
        if len(v) == 0:
            return out
        obs, pred, se = (
            v[c].to_numpy(dtype=float) for c in ("observed_uplift", "mean_predicted", "se")
        )
        stat = float((((obs - pred) / se) ** 2).sum())
        out["chi2"] = stat
        out["p_value"] = float(chi2.sf(stat, len(v)))
        if len(v) >= 3 and np.ptp(pred) > 0:
            wt = 1 / se**2
            A = np.column_stack([np.ones_like(pred), pred])
            AtW = A.T * wt
            cov = np.linalg.inv(AtW @ A)
            coef = cov @ (AtW @ obs)
            resid = obs - A @ coef
            # scale by the reduced chi-square when residuals are over-dispersed
            phi = max(1.0, float((wt * resid**2).sum()) / (len(v) - 2))
            sse = float(np.sqrt(cov[1, 1] * phi))
            z = float(norm.ppf(0.5 + self.confidence / 2))
            out.update(
                slope=float(coef[1]),
                slope_se=sse,
                slope_ci=(float(coef[1] - z * sse), float(coef[1] + z * sse)),
                intercept=float(coef[0]),
            )
        return out

    def _balance(
        self,
        s: np.ndarray,
        t: np.ndarray,
        e_row: np.ndarray | None,
        e_const: float | None,
        X: pd.DataFrame | None,
        w: np.ndarray,
    ) -> dict[str, Any]:
        n = t.size
        out: dict[str, Any] = {
            "treated_share": float(t.mean()),
            "score_treatment_auc": None,
            "score_treatment_p": None,
            "propensity": None,
            "propensity_p": None,
            "propensity_min": None,
            "propensity_max": None,
            "effective_n": None,
            "smd": None,
        }
        if e_row is None:
            st, sc = s[t == 1], s[t == 0]
            if np.ptp(s) > 0:
                u = mannwhitneyu(st, sc, alternative="two-sided")
                out["score_treatment_auc"] = float(u.statistic / (st.size * sc.size))
                out["score_treatment_p"] = float(u.pvalue)
            else:
                out["score_treatment_auc"] = 0.5
                out["score_treatment_p"] = 1.0
        else:
            out["propensity_min"] = float(e_row.min())
            out["propensity_max"] = float(e_row.max())
            out["effective_n"] = float(w.sum() ** 2 / (w**2).sum())
        if e_const is not None:
            out["propensity"] = e_const
            out["propensity_p"] = float(binomtest(int(t.sum()), n, e_const).pvalue)
        if X is not None:
            out["smd"] = self._smd(X, t, w)
        return out

    @staticmethod
    def _smd(X: pd.DataFrame, t: np.ndarray, w: np.ndarray) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        if len(X) != t.size:
            raise ValueError(f"X has {len(X)} rows, expected {t.size}")
        tm = t == 1

        def smd(v: np.ndarray) -> float:
            ok = np.isfinite(v)
            a, b = ok & tm, ok & ~tm
            if a.sum() < 2 or b.sum() < 2:
                return float("nan")
            ma = np.average(v[a], weights=w[a])
            mb = np.average(v[b], weights=w[b])
            va = np.average((v[a] - ma) ** 2, weights=w[a])
            vb = np.average((v[b] - mb) ** 2, weights=w[b])
            pooled = np.sqrt((va + vb) / 2)
            if pooled == 0:
                return 0.0 if ma == mb else float("inf")
            return float((ma - mb) / pooled)

        rows = []
        for col in X.columns:
            x = X[col]
            if pd.api.types.is_bool_dtype(x) or not pd.api.types.is_numeric_dtype(x):
                levels = x.astype(object).where(x.notna(), "<missing>")
                best = (None, float("nan"))
                for lv in pd.unique(levels):
                    val = smd((levels == lv).to_numpy(dtype=float))
                    if np.isnan(best[1]) or abs(val) > abs(best[1]):
                        best = (lv, val)
                rows.append({"feature": str(col), "level": best[0], "smd": best[1]})
            else:
                rows.append(
                    {"feature": str(col), "level": None, "smd": smd(x.to_numpy(dtype=float))}
                )
        df = pd.DataFrame(rows, columns=["feature", "level", "smd"])
        return df.reindex(df["smd"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    def _policy(self, curve: pd.DataFrame, ate: float) -> dict[str, Any]:
        x = curve["fraction"].to_numpy()
        net = curve["gain"].to_numpy() - self.cost * x
        i = int(np.argmax(net))
        return {
            "cost": self.cost,
            "best_fraction": float(x[i]),
            "best_threshold": float(curve["threshold"].iloc[i]) if i > 0 else None,
            "best_net_gain": float(net[i]),
            "treat_all_net_gain": float(ate - self.cost),
            "treat_none_net_gain": 0.0,
        }

    # -- findings ----------------------------------------------------------

    def _findings(self, r: UpliftReport) -> list[UpliftFinding]:
        f: list[UpliftFinding] = []
        a = self.alpha
        bal = r.balance
        auc_p = bal.get("score_treatment_p")
        if auc_p is not None and auc_p < a:
            f.append(
                UpliftFinding(
                    "treatment_dependence",
                    "error",
                    f"score differs between arms (AUC {bal['score_treatment_auc']:.3f}, "
                    f"p={auc_p:.3g}): assignment was not random w.r.t. the score, or the "
                    "score uses post-treatment information; pass propensity= or fix the "
                    "evaluation set",
                    {"auc": bal["score_treatment_auc"], "p_value": auc_p},
                )
            )
        pp = bal.get("propensity_p")
        if pp is not None and pp < a:
            f.append(
                UpliftFinding(
                    "propensity_mismatch",
                    "warning",
                    f"treated share {bal['treated_share']:.3f} differs from the stated "
                    f"propensity {bal['propensity']:.3f} (p={pp:.3g})",
                    {"treated_share": bal["treated_share"], "propensity": bal["propensity"]},
                )
            )
        if bal.get("propensity_min") is not None and (
            bal["propensity_min"] < 0.01 or bal["propensity_max"] > 0.99
        ):
            f.append(
                UpliftFinding(
                    "extreme_propensity",
                    "warning",
                    f"propensities span {bal['propensity_min']:.3g}-{bal['propensity_max']:.3g}; "
                    f"IPW weights are unstable (effective n {bal['effective_n']:.0f} of {r.n})",
                    {"effective_n": bal["effective_n"]},
                )
            )
        smd = bal.get("smd")
        if isinstance(smd, pd.DataFrame) and len(smd):
            bad = smd[smd["smd"].abs() > self.smd_threshold]
            if len(bad):
                names = ", ".join(
                    f"{row.feature}{'=' + str(row.level) if row.level is not None else ''}"
                    f" ({row.smd:+.2f})"
                    for row in bad.head(5).itertuples()
                )
                f.append(
                    UpliftFinding(
                        "covariate_imbalance",
                        "warning",
                        f"{len(bad)} covariate(s) imbalanced between arms "
                        f"(|SMD| > {self.smd_threshold:g}): {names}",
                        {"features": bad["feature"].tolist()},
                    )
                )
        if np.isfinite(r.inverted_p_value) and r.inverted_p_value < a:
            f.append(
                UpliftFinding(
                    "inverted",
                    "error",
                    f"ranking is worse than random (AUUC excess {r.auuc_excess:+.4g}, "
                    f"permutation p={r.inverted_p_value:.3g}): high scores respond less -- "
                    "check the sign convention of the uplift score",
                    {"auuc_excess": r.auuc_excess},
                )
            )
        elif np.isfinite(r.permutation_p_value) and r.permutation_p_value >= a:
            f.append(
                UpliftFinding(
                    "uninformative",
                    "error",
                    f"ranking is not better than random targeting (AUUC excess "
                    f"{r.auuc_excess:+.4g}, permutation p={r.permutation_p_value:.3g})",
                    {"auuc_excess": r.auuc_excess, "p_value": r.permutation_p_value},
                )
            )
        c = r.calibration
        if c is not None and np.isfinite(c["p_value"]) and c["p_value"] < a:
            f.append(
                UpliftFinding(
                    "miscalibrated",
                    "error",
                    f"predicted uplift doesn't match observed uplift per bin "
                    f"(chi2={c['chi2']:.3g}, dof {c['dof']}, p={c['p_value']:.3g})",
                    {"chi2": c["chi2"], "p_value": c["p_value"]},
                )
            )
        if c is not None and np.isfinite(c["slope"]):
            lo, hi = c["slope_ci"]
            if 0 < lo and hi < 1:
                f.append(
                    UpliftFinding(
                        "overconfident",
                        "warning",
                        f"calibration slope {c['slope']:.3g} (CI {lo:.3g}..{hi:.3g}) < 1: "
                        "predicted effects are too spread out; shrink them toward the ATE",
                        {"slope": c["slope"]},
                    )
                )
            elif lo > 1:
                f.append(
                    UpliftFinding(
                        "underconfident",
                        "warning",
                        f"calibration slope {c['slope']:.3g} (CI {lo:.3g}..{hi:.3g}) > 1: "
                        "predicted effects are too compressed",
                        {"slope": c["slope"]},
                    )
                )
        neg = r.bins[r.bins["negative"]]
        if len(neg):
            share = float(neg["n"].sum() / r.n)
            f.append(
                UpliftFinding(
                    "negative_segment",
                    "warning",
                    f"{len(neg)} score bin(s) ({share:.0%} of rows) show significantly negative "
                    f"observed uplift: treating them hurts (bins {neg['bin'].tolist()})",
                    {"bins": neg["bin"].tolist(), "share": share},
                )
            )
        thin = r.bins[(r.bins["n_treated"] < self.min_arm) | (r.bins["n_control"] < self.min_arm)]
        if len(thin):
            f.append(
                UpliftFinding(
                    "low_power",
                    "warning",
                    f"{len(thin)} bin(s) have fewer than {self.min_arm} treated or control rows; "
                    "per-bin uplift is noisy",
                    {"bins": thin["bin"].tolist()},
                )
            )
        return f
