"""Label-shift diagnostics from unlabelled deployment predictions.

:class:`PriorShift` takes a labelled *source* set (validation labels plus the
model's predicted probabilities) and the model's predicted probabilities on an
*unlabelled target* set (production traffic, a new region, a later month). It
never needs the model and never needs target labels, and answers:

* **Did the class mix change?** Target class priors are estimated three ways
  and bootstrapped (source and target rows resampled together):

  - ``bbse`` -- black-box shift estimation (Lipton et al., 2018): solve
    ``C w = mu`` where ``C`` is the source joint confusion matrix
    ``P(yhat = i, y = j)`` and ``mu`` the target predicted-label distribution.
    Needs no calibration but is noisy when ``C`` is ill-conditioned.
  - ``mlls`` -- maximum-likelihood label shift via EM (Saerens et al., 2002):
    re-weight the posteriors by ``q / p`` until the mean posterior equals ``q``.
    Lowest variance, but biased when the model is not calibrated.
  - ``signature`` -- maximum likelihood on the distribution of
    ``(predicted class, confidence bin)`` cells, whose per-class distribution
    is learned on the source. Like BBSE it needs no calibration, it always
    returns a valid prior, and its extra cells give the assumption test below.

  A shift is flagged only when the predicted-label distribution differs
  between source and target (chi-square, ``alpha``) **and** the estimated
  prior moved by at least ``min_shift`` in total variation distance.

* **Is it really label shift?** Under pure label shift ``p(x | y)`` is fixed,
  so every class's distribution over the signature cells is the same in
  source and target and the target cells must be a mixture of the source
  class profiles. The G statistic of the fitted mixture is compared with a
  parametric bootstrap that also resamples the source profiles, so a small
  validation set does not cause false alarms. A rejection means covariate or
  concept shift: the prior estimates and every correction below are then not
  trustworthy.

* **Is the model calibrated enough for EM?** EM run on the *source*
  posteriors should give back the source label frequencies. If it lands far
  away the model is miscalibrated-in-the-large, MLLS is biased and the
  ``signature`` estimate is recommended instead.

* **What does the shift do to performance?** Under label shift the
  class-conditional confusion ``P(yhat | y)`` is unchanged, so target accuracy
  and per-class precision follow exactly from the source confusion and the
  estimated prior. Importance-weighting source rows by ``q_y / p_y`` also
  scores the *prior-corrected* classifier (posteriors times ``q / p``), so the
  report shows the expected accuracy and log-loss gain of applying the
  correction, with bootstrap intervals. :meth:`PriorShiftReport.adjust` applies
  it and :meth:`PriorShiftReport.source_weights` returns the weights for
  re-weighted evaluation elsewhere.

Example
-------
>>> from ml_xray.priorshift import PriorShift
>>> report = PriorShift().fit(y_val, proba_val, proba_prod)  # doctest: +SKIP
>>> print(report.summary())  # doctest: +SKIP
>>> proba_prod_fixed = report.adjust(proba_prod)  # doctest: +SKIP
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "PriorShift",
    "PriorShiftReport",
    "bbse_prior",
    "em_prior",
    "adjust_proba",
]

_EPS = 1e-12
_METHODS = ("bbse", "mlls", "signature")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return None if not np.isfinite(v) else v
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _fmt(label: Any) -> str:
    return repr(label) if isinstance(label, str) else str(label)


def _clean_proba(proba: np.ndarray, name: str) -> np.ndarray:
    p = np.asarray(proba, dtype=float)
    if p.ndim != 2:
        raise ValueError(f"{name} must be 2-D (rows x classes), got shape {p.shape}")
    if not np.all(np.isfinite(p)):
        raise ValueError(f"{name} contains non-finite values")
    if (p < -1e-9).any():
        raise ValueError(f"{name} contains negative probabilities")
    p = np.clip(p, 0.0, None)
    s = p.sum(axis=1, keepdims=True)
    if (s <= 0).any():
        raise ValueError(f"{name} has rows that sum to zero")
    return p / s


def adjust_proba(proba, source_prior, target_prior) -> np.ndarray:
    """Prior-correct posteriors: ``p(y|x) * q_y / p_y``, renormalised per row."""
    p = _clean_proba(proba, "proba")
    ratio = np.asarray(target_prior, dtype=float) / np.maximum(
        np.asarray(source_prior, dtype=float), _EPS
    )
    out = p * ratio[None, :]
    s = out.sum(axis=1, keepdims=True)
    # rows whose mass sits entirely on classes with q=0 fall back to the input
    bad = s[:, 0] <= _EPS
    out[~bad] /= s[~bad]
    out[bad] = p[bad]
    return out


def em_prior(
    proba, source_prior, max_iter: int = 1000, tol: float = 1e-8
) -> tuple[np.ndarray, int]:
    """Saerens-Latinne-Decaestecker EM estimate of the prior behind ``proba``.

    Returns ``(prior, n_iter)``. ``proba`` are posteriors from a model whose
    training/validation prior is ``source_prior``.
    """
    p = _clean_proba(proba, "proba")
    ps = np.maximum(np.asarray(source_prior, dtype=float), _EPS)
    q = ps.copy()
    for it in range(1, max_iter + 1):
        post = p * (q / ps)[None, :]
        post /= np.maximum(post.sum(axis=1, keepdims=True), _EPS)
        q_new = post.mean(axis=0)
        if np.abs(q_new - q).max() < tol:
            return q_new, it
        q = q_new
    return q, max_iter


def bbse_prior(joint_confusion, target_pred_dist) -> tuple[np.ndarray, np.ndarray]:
    """Black-box shift estimate.

    ``joint_confusion[i, j] = P_source(yhat=i, y=j)`` and
    ``target_pred_dist[i] = P_target(yhat=i)``. Returns ``(prior, raw_weights)``;
    the prior is the weights times the source prior, clipped at zero and
    renormalised.
    """
    c = np.asarray(joint_confusion, dtype=float)
    mu = np.asarray(target_pred_dist, dtype=float)
    w, *_ = np.linalg.lstsq(c, mu, rcond=None)
    ps = c.sum(axis=0)
    q = np.clip(w * ps, 0.0, None)
    total = q.sum()
    q = q / total if total > 0 else ps.copy()
    return q, w


def _mixture_em(counts: np.ndarray, profiles: np.ndarray, q0: np.ndarray, max_iter, tol):
    """MLE of mixture weights ``q`` for cell ``counts`` with known ``profiles[c, y]``."""
    n = counts.sum()
    q = q0.copy()
    for _ in range(max_iter):
        mix = profiles @ q
        resp = profiles * q[None, :] / np.maximum(mix, _EPS)[:, None]
        q_new = (counts[:, None] * resp).sum(axis=0) / max(n, _EPS)
        if np.abs(q_new - q).max() < tol:
            return q_new
        q = q_new
    return q


def _g_stat(counts: np.ndarray, expected: np.ndarray) -> float:
    m = counts > 0
    return float(2.0 * np.sum(counts[m] * np.log(counts[m] / np.maximum(expected[m], _EPS))))


@dataclass
class PriorShiftReport:
    """Result of :meth:`PriorShift.fit`.

    Attributes
    ----------
    labels : list
        Class labels in probability-column order.
    priors : pandas.DataFrame
        One row per class: source prior, each estimator's target prior with a
        bootstrap CI, the recommended estimate and the ratio ``q / p``.
    shift : dict
        Predicted-label chi-square test, total variation distance of the
        recommended estimate, and ``detected``.
    assumption : dict
        Label-shift goodness-of-fit test on the signature cells
        (``g_stat``, ``p_value``, ``rejected``; ``p_value`` is NaN when there
        are too few cells to test).
    calibration : dict
        EM self-recovery on the source: recovered prior and its max gap.
    performance : dict
        Source accuracy, estimated target accuracy of the model as is and after
        prior correction (with CIs), and the log-loss change of the correction.
    per_class : pandas.DataFrame
        Recall (unchanged under label shift), source and estimated target
        precision per class.
    recommended : str
        Estimator used for ``priors['target']`` and :meth:`adjust`.
    findings : list of str
        Human-readable issues; empty when nothing needs attention.
    """

    labels: list
    priors: pd.DataFrame
    shift: dict
    assumption: dict
    calibration: dict
    performance: dict
    per_class: pd.DataFrame
    recommended: str
    diagnostics: dict
    findings: list = field(default_factory=list)
    params: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """``True`` when no shift was detected and no warning was raised."""
        return not self.findings

    @property
    def target_prior(self) -> np.ndarray:
        """Recommended target prior estimate in label order."""
        return self.priors["target"].to_numpy(dtype=float)

    @property
    def source_prior(self) -> np.ndarray:
        return self.priors["source"].to_numpy(dtype=float)

    def estimate(self, method: str) -> np.ndarray:
        """Target prior from one estimator (``bbse``, ``mlls`` or ``signature``)."""
        if method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
        return self.priors[method].to_numpy(dtype=float)

    def adjust(self, proba, method: str | None = None) -> np.ndarray:
        """Prior-correct target posteriors with the recommended (or given) estimate."""
        q = self.target_prior if method is None else self.estimate(method)
        p = np.asarray(proba, dtype=float)
        if p.ndim != 2 or p.shape[1] != len(self.labels):
            raise ValueError(f"proba must have {len(self.labels)} columns, got shape {p.shape}")
        return adjust_proba(p, self.source_prior, q)

    def source_weights(self, y_source, method: str | None = None) -> np.ndarray:
        """Importance weights ``q_y / p_y`` for labelled source rows.

        Weighted metrics on the source then estimate target metrics (exact
        under label shift).
        """
        q = self.target_prior if method is None else self.estimate(method)
        ratio = q / np.maximum(self.source_prior, _EPS)
        index = {lab: i for i, lab in enumerate(self.labels)}
        y = np.asarray(y_source, dtype=object)
        try:
            codes = np.array([index[v] for v in y], dtype=int)
        except KeyError as exc:
            raise ValueError(f"unknown label in y_source: {exc.args[0]!r}") from None
        return ratio[codes]

    def frame(self) -> pd.DataFrame:
        return self.priors.copy()

    def summary(self) -> str:
        sh, perf = self.shift, self.performance
        lines = [
            f"PriorShift: n_source={self.diagnostics['n_source']} "
            f"n_target={self.diagnostics['n_target']} classes={len(self.labels)}",
            f"  shift {'DETECTED' if sh['detected'] else 'not detected'}: "
            f"TVD={sh['tvd']:.3f} (predicted-label chi2 p={sh['p_value']:.3g}), "
            f"estimator={self.recommended}",
        ]
        for lab, row in self.priors.iterrows():
            lines.append(
                f"  class {_fmt(lab)}: source {row['source']:.3f} -> target "
                f"{row['target']:.3f} [{row['target_lo']:.3f}, {row['target_hi']:.3f}]"
            )
        a = self.assumption
        if np.isfinite(a["p_value"]):
            lines.append(
                f"  label-shift assumption: G={a['g_stat']:.1f}, p={a['p_value']:.3g}"
                + (" (REJECTED)" if a["rejected"] else "")
            )
        lines.append(
            f"  accuracy: source {perf['source_accuracy']:.3f}, target est. "
            f"{perf['target_accuracy']:.3f}, corrected {perf['corrected_accuracy']:.3f} "
            f"(gain {perf['correction_gain']:+.3f} "
            f"[{perf['correction_gain_lo']:+.3f}, {perf['correction_gain_hi']:+.3f}])"
        )
        if self.findings:
            lines.append("findings:")
            lines += [f"  - {f}" for f in self.findings]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return _jsonable(
            {
                "labels": self.labels,
                "recommended": self.recommended,
                "priors": self.priors.reset_index().to_dict(orient="records"),
                "shift": self.shift,
                "assumption": self.assumption,
                "calibration": self.calibration,
                "performance": self.performance,
                "per_class": self.per_class.reset_index().to_dict(orient="records"),
                "diagnostics": self.diagnostics,
                "findings": self.findings,
                "params": self.params,
                "ok": self.ok,
            }
        )

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def __repr__(self) -> str:
        return (
            f"PriorShiftReport(classes={len(self.labels)}, shift={self.shift['detected']}, "
            f"tvd={self.shift['tvd']:.3f}, findings={len(self.findings)})"
        )


class PriorShift:
    """Estimate and test label (prior) shift from unlabelled target predictions.

    Parameters
    ----------
    confidence : float
        Bootstrap interval level.
    n_bootstrap : int
        Resamples for the prior/performance intervals and for the
        label-shift assumption test. ``0`` disables both (intervals are NaN).
    n_conf_bins : int
        Confidence bins per predicted class for the signature cells (bin edges
        are source quantiles of the top probability). ``1`` reduces the
        signature estimator to MLE-BBSE and disables the assumption test.
    alpha : float
        Significance level of the shift and assumption tests.
    min_shift : float
        Minimum total variation distance between source and estimated target
        prior for a shift to be reported.
    calibration_tol : float
        Max EM self-recovery gap before the model is treated as miscalibrated
        (the gap must also exceed 3 bootstrap standard errors)
        and ``signature`` is recommended over ``mlls``.
    max_condition : float
        Condition number of ``P(yhat | y)`` above which the classes are treated
        as not identifiable from predictions.
    random_state : int
        Seed for all resampling.
    """

    def __init__(
        self,
        confidence: float = 0.95,
        n_bootstrap: int = 200,
        n_conf_bins: int = 5,
        alpha: float = 0.01,
        min_shift: float = 0.05,
        calibration_tol: float = 0.03,
        max_condition: float = 50.0,
        random_state: int = 0,
        max_iter: int = 1000,
        tol: float = 1e-8,
    ) -> None:
        if not 0 < confidence < 1:
            raise ValueError("confidence must be in (0, 1)")
        if n_bootstrap < 0:
            raise ValueError("n_bootstrap must be >= 0")
        if n_conf_bins < 1:
            raise ValueError("n_conf_bins must be >= 1")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if not 0 <= min_shift <= 1:
            raise ValueError("min_shift must be in [0, 1]")
        if calibration_tol <= 0:
            raise ValueError("calibration_tol must be > 0")
        if max_condition <= 1:
            raise ValueError("max_condition must be > 1")
        self.confidence = confidence
        self.n_bootstrap = int(n_bootstrap)
        self.n_conf_bins = int(n_conf_bins)
        self.alpha = alpha
        self.min_shift = min_shift
        self.calibration_tol = calibration_tol
        self.max_condition = max_condition
        self.random_state = random_state
        self.max_iter = max_iter
        self.tol = tol

    # ------------------------------------------------------------------ input
    def _prepare(self, y_source, proba_source, proba_target, labels):
        if labels is None and isinstance(proba_source, pd.DataFrame):
            labels = list(proba_source.columns)
        ps = _clean_proba(proba_source, "proba_source")
        pt = _clean_proba(proba_target, "proba_target")
        y = np.asarray(y_source, dtype=object).ravel()
        if len(y) != ps.shape[0]:
            raise ValueError(f"y_source has {len(y)} rows but proba_source has {ps.shape[0]}")
        if ps.shape[1] != pt.shape[1]:
            raise ValueError(
                f"proba_source has {ps.shape[1]} columns but proba_target has {pt.shape[1]}"
            )
        if pd.isna(pd.Series(y)).any():
            raise ValueError("y_source contains missing labels")
        if labels is None:
            labels = sorted(pd.unique(pd.Series(y)).tolist())
        labels = [v.item() if isinstance(v, np.generic) else v for v in labels]
        if len(labels) != ps.shape[1]:
            raise ValueError(
                f"{len(labels)} labels but probabilities have {ps.shape[1]} columns; "
                "pass labels= in column order"
            )
        if len(set(labels)) != len(labels):
            raise ValueError("labels must be unique")
        if len(labels) < 2:
            raise ValueError("need at least two classes")
        index = {lab: i for i, lab in enumerate(labels)}
        try:
            codes = np.array([index[v.item() if isinstance(v, np.generic) else v] for v in y])
        except KeyError as exc:
            raise ValueError(f"y_source label {exc.args[0]!r} not in labels") from None
        if len(pt) == 0:
            raise ValueError("proba_target is empty")
        return codes.astype(int), ps, pt, labels

    # -------------------------------------------------------------- estimators
    def _cells(self, proba: np.ndarray, edges: np.ndarray) -> np.ndarray:
        pred = proba.argmax(axis=1)
        if len(edges) == 0:
            return pred.astype(int)
        b = np.searchsorted(edges, proba.max(axis=1), side="right")
        return (pred * (len(edges) + 1) + b).astype(int)

    def _estimate(self, y, ps, pt, edges):
        """All point estimates for one (possibly resampled) source/target pair."""
        k = ps.shape[1]
        n_s = len(y)
        src = np.bincount(y, minlength=k) / n_s
        yhat_s = ps.argmax(axis=1)
        yhat_t = pt.argmax(axis=1)
        joint = np.zeros((k, k))
        np.add.at(joint, (yhat_s, y), 1.0)
        joint /= n_s
        mu = np.bincount(yhat_t, minlength=k) / len(yhat_t)
        q_bbse, _ = bbse_prior(joint, mu)
        q_mlls, _ = em_prior(pt, src, self.max_iter, self.tol)

        n_cells = k * (len(edges) + 1)
        cs = self._cells(ps, edges)
        ct = self._cells(pt, edges)
        prof = np.zeros((n_cells, k))
        np.add.at(prof, (cs, y), 1.0)
        prof = (prof + 0.5 / n_cells) / (prof.sum(axis=0, keepdims=True) + 0.5)
        counts_t = np.bincount(ct, minlength=n_cells).astype(float)
        q_sig = _mixture_em(counts_t, prof, src.copy(), self.max_iter, self.tol)
        return {
            "src": src,
            "bbse": q_bbse,
            "mlls": q_mlls,
            "signature": q_sig,
            "joint": joint,
            "mu": mu,
            "profiles": prof,
            "counts_t": counts_t,
            "cells_s": cs,
        }

    def _performance(self, y, ps, src, q):
        """Source accuracy, target accuracy as-is / corrected (importance-weighted)."""
        w = (q / np.maximum(src, _EPS))[y]
        sw = w.sum()
        if sw <= 0:
            return np.nan, np.nan, np.nan, np.nan, np.nan
        correct = ps.argmax(axis=1) == y
        adj = adjust_proba(ps, src, q)
        correct_adj = adj.argmax(axis=1) == y
        ll = -np.log(np.maximum(ps[np.arange(len(y)), y], 1e-15))
        ll_adj = -np.log(np.maximum(adj[np.arange(len(y)), y], 1e-15))
        return (
            float(correct.mean()),
            float((w * correct).sum() / sw),
            float((w * correct_adj).sum() / sw),
            float((w * ll).sum() / sw),
            float((w * ll_adj).sum() / sw),
        )

    # -------------------------------------------------------------------- fit
    def fit(self, y_source, proba_source, proba_target, labels=None) -> PriorShiftReport:
        """Analyse label shift between a labelled source and unlabelled target set.

        Parameters
        ----------
        y_source : array-like of shape (n_source,)
            True labels of the source (validation) rows.
        proba_source, proba_target : array-like of shape (n, n_classes)
            Predicted class probabilities, columns in ``labels`` order.
        labels : list, optional
            Class labels in column order. Defaults to the DataFrame columns of
            ``proba_source`` or the sorted unique ``y_source`` values.
        """
        y, ps, pt, labels = self._prepare(y_source, proba_source, proba_target, labels)
        k = len(labels)
        n_s, n_t = len(y), len(pt)
        rng = np.random.default_rng(self.random_state)

        conf_s = ps.max(axis=1)
        if self.n_conf_bins > 1:
            qs = np.linspace(0, 1, self.n_conf_bins + 1)[1:-1]
            edges = np.unique(np.quantile(conf_s, qs))
        else:
            edges = np.array([])
        est = self._estimate(y, ps, pt, edges)
        src = est["src"]

        # identifiability: conditional confusion P(yhat | y)
        cond = est["joint"] / np.maximum(src[None, :], _EPS)
        missing_classes = [labels[j] for j in range(k) if src[j] == 0]
        present = src > 0
        sub = cond[np.ix_(present, present)]
        try:
            cond_number = float(np.linalg.cond(sub))
        except np.linalg.LinAlgError:  # pragma: no cover - defensive
            cond_number = float("inf")
        if not np.isfinite(cond_number):
            cond_number = float("inf")
        # sampling noise keeps an uninformative confusion matrix well-conditioned,
        # so also require predicted labels to depend on true labels at all
        ctab = (est["joint"] * n_s).round()
        ctab = ctab[ctab.sum(axis=1) > 0][:, ctab.sum(axis=0) > 0]
        if ctab.shape[0] >= 2 and ctab.shape[1] >= 2:
            p_informative = float(stats.chi2_contingency(ctab, correction=False)[1])
        else:
            p_informative = 1.0

        # calibration-in-the-large: EM on the source should recover its own prior
        q_self, _ = em_prior(ps, src, self.max_iter, self.tol)
        cal_gap = float(np.abs(q_self - src).max())
        mean_proba_gap = float(np.abs(ps.mean(axis=0) - src).max())

        # shift test on predicted labels (two-sample chi-square)
        yhat_s = np.bincount(ps.argmax(axis=1), minlength=k)
        yhat_t = np.bincount(pt.argmax(axis=1), minlength=k)
        table = np.vstack([yhat_s, yhat_t])
        table = table[:, table.sum(axis=0) > 0]
        if table.shape[1] >= 2:
            chi2, p_shift, _, _ = stats.chi2_contingency(table, correction=False)
        else:
            chi2, p_shift = 0.0, 1.0
        # assumption test: target cells = mixture of source class profiles?
        prof, counts_t = est["profiles"], est["counts_t"]
        q_sig = est["signature"]
        expected = n_t * (prof @ q_sig)
        g_obs = _g_stat(counts_t, expected)
        n_cells_used = int(((prof @ src) * n_t > 0).sum())
        dof = n_cells_used - 1 - (k - 1)

        # bootstrap: priors, performance, and the null of the G statistic
        level = (1 - self.confidence) / 2
        boot = {m: [] for m in _METHODS}
        boot_perf = []
        boot_self = []
        g_null = []
        boot_estimates = []
        if self.n_bootstrap > 0:
            class_counts = np.bincount(y, minlength=k)
            cells_by_class = [est["cells_s"][y == j] for j in range(k)]
            n_cells = prof.shape[0]
            for _ in range(self.n_bootstrap):
                i_s = rng.integers(0, n_s, n_s)
                i_t = rng.integers(0, n_t, n_t)
                e = self._estimate(y[i_s], ps[i_s], pt[i_t], edges)
                for m in _METHODS:
                    boot[m].append(e[m])
                boot_estimates.append((i_s, e))
                q_self_b, _ = em_prior(ps[i_s], e["src"], self.max_iter, self.tol)
                boot_self.append(q_self_b - e["src"])
                if dof > 0:
                    # parametric null: label shift holds with profiles/prior as fitted
                    raw = np.zeros((n_cells, k))
                    for j in range(k):
                        if class_counts[j] == 0:
                            continue
                        emp = np.bincount(cells_by_class[j], minlength=n_cells) / class_counts[j]
                        raw[:, j] = rng.multinomial(class_counts[j], emp)
                    prof_b = (raw + 0.5 / n_cells) / (raw.sum(axis=0, keepdims=True) + 0.5)
                    mix = prof @ q_sig
                    ct_b = rng.multinomial(n_t, mix / mix.sum()).astype(float)
                    q_b_sig = _mixture_em(ct_b, prof_b, src.copy(), self.max_iter, self.tol)
                    g_null.append(_g_stat(ct_b, n_t * (prof_b @ q_b_sig)))

        # miscalibration: the EM self-recovery gap must be large *and* beyond its
        # own resampling noise (a perfectly calibrated model still misses by chance)
        if boot_self:
            sd = np.asarray(boot_self).std(axis=0, ddof=1)
            z_self = float(np.max(np.abs(q_self - src) / np.maximum(sd, _EPS)))
        else:
            z_self = float("inf")
        miscalibrated = bool(cal_gap > self.calibration_tol and z_self > 3.0)
        recommended = "signature" if miscalibrated else "mlls"
        q_rec = est[recommended]
        tvd = float(0.5 * np.abs(q_rec - src).sum())
        for i_s, e in boot_estimates:
            _, t_acc, c_acc, ll0, ll1 = self._performance(y[i_s], ps[i_s], e["src"], e[recommended])
            boot_perf.append((t_acc, c_acc, c_acc - t_acc, ll1 - ll0))
        boot_estimates.clear()

        def ci(samples, j=None):
            if not samples:
                return (float("nan"), float("nan"))
            arr = np.asarray(samples, dtype=float)
            if j is not None:
                arr = arr[:, j]
            arr = arr[np.isfinite(arr)]
            if len(arr) == 0:
                return (float("nan"), float("nan"))
            return (float(np.quantile(arr, level)), float(np.quantile(arr, 1 - level)))

        rows = []
        for j, lab in enumerate(labels):
            row = {"label": lab, "source": float(src[j])}
            for m in _METHODS:
                row[m] = float(est[m][j])
                row[f"{m}_lo"], row[f"{m}_hi"] = ci(boot[m], j)
            row["target"] = row[recommended]
            row["target_lo"] = row[f"{recommended}_lo"]
            row["target_hi"] = row[f"{recommended}_hi"]
            row["ratio"] = row["target"] / row["source"] if row["source"] > 0 else float("nan")
            rows.append(row)
        priors = pd.DataFrame(rows).set_index("label")

        if dof > 0 and g_null:
            p_assume = float((1 + np.sum(np.asarray(g_null) >= g_obs)) / (1 + len(g_null)))
        elif dof > 0:
            p_assume = float(stats.chi2.sf(g_obs, dof))
        else:
            p_assume = float("nan")
        assumption = {
            "g_stat": g_obs,
            "dof": int(max(dof, 0)),
            "n_cells": int(prof.shape[0]),
            "p_value": p_assume,
            "method": "parametric bootstrap" if g_null else "chi-square",
            "min_p_value": float(1.0 / (1 + len(g_null))) if g_null else 0.0,
            "rejected": bool(np.isfinite(p_assume) and p_assume < self.alpha),
        }

        src_acc, t_acc, c_acc, ll0, ll1 = self._performance(y, ps, src, q_rec)
        gain_lo, gain_hi = ci(boot_perf, 2)
        t_lo, t_hi = ci(boot_perf, 0)
        c_lo, c_hi = ci(boot_perf, 1)
        ll_lo, ll_hi = ci(boot_perf, 3)
        performance = {
            "source_accuracy": src_acc,
            "target_accuracy": t_acc,
            "target_accuracy_lo": t_lo,
            "target_accuracy_hi": t_hi,
            "corrected_accuracy": c_acc,
            "corrected_accuracy_lo": c_lo,
            "corrected_accuracy_hi": c_hi,
            "correction_gain": c_acc - t_acc,
            "correction_gain_lo": gain_lo,
            "correction_gain_hi": gain_hi,
            "target_log_loss": ll0,
            "corrected_log_loss": ll1,
            "log_loss_change": ll1 - ll0,
            "log_loss_change_lo": ll_lo,
            "log_loss_change_hi": ll_hi,
        }

        # per-class precision under the estimated target prior (recall is invariant)
        recall = np.diag(cond)
        pc_rows = []
        for j, lab in enumerate(labels):
            denom_s = float(cond[j] @ src)
            denom_t = float(cond[j] @ q_rec)
            pc_rows.append(
                {
                    "label": lab,
                    "recall": float(recall[j]) if src[j] > 0 else float("nan"),
                    "source_precision": (
                        float(cond[j, j] * src[j] / denom_s) if denom_s > 0 else float("nan")
                    ),
                    "target_precision": (
                        float(cond[j, j] * q_rec[j] / denom_t) if denom_t > 0 else float("nan")
                    ),
                }
            )
        per_class = pd.DataFrame(pc_rows).set_index("label")
        per_class["precision_change"] = (
            per_class["target_precision"] - per_class["source_precision"]
        )

        detected = bool(p_shift < self.alpha and tvd >= self.min_shift)
        shift = {
            "detected": detected,
            "tvd": tvd,
            "chi2": float(chi2),
            "p_value": float(p_shift),
            "source_pred_dist": (yhat_s / n_s).tolist(),
            "target_pred_dist": (yhat_t / n_t).tolist(),
        }
        calibration = {
            "em_self_prior": q_self.tolist(),
            "em_self_gap": cal_gap,
            "em_self_z": z_self,
            "mean_proba_gap": mean_proba_gap,
            "miscalibrated": bool(miscalibrated),
        }
        spread = {
            m: float(0.5 * np.abs(est[m] - q_rec).sum()) for m in _METHODS if m != recommended
        }
        diagnostics = {
            "n_source": int(n_s),
            "n_target": int(n_t),
            "condition_number": cond_number,
            "informative_p_value": p_informative,
            "identifiable": bool(cond_number <= self.max_condition and p_informative < self.alpha),
            "estimator_tvd_vs_recommended": spread,
            "missing_source_classes": missing_classes,
            "confidence_edges": edges.tolist(),
        }

        findings = []
        if detected:
            moves = sorted(range(k), key=lambda j: -abs(q_rec[j] - src[j]))[: min(3, k)]
            desc = ", ".join(f"{_fmt(labels[j])} {src[j]:.3f}->{q_rec[j]:.3f}" for j in moves)
            findings.append(
                f"label shift: estimated target prior differs from source (TVD {tvd:.3f}, "
                f"p={p_shift:.2g}); largest moves {desc}"
            )
        if assumption["rejected"]:
            findings.append(
                f"label-shift assumption rejected (G={g_obs:.1f}, p={p_assume:.2g}): "
                "the target is not a re-weighting of the source classes (covariate or "
                "concept shift); prior estimates and corrections are unreliable"
            )
        if miscalibrated:
            findings.append(
                f"model miscalibrated in the large: EM on the source recovers a prior "
                f"{cal_gap:.3f} away from the true one; MLLS is biased, using 'signature'"
            )
        if not diagnostics["identifiable"]:
            findings.append(
                f"predicted labels barely separate the classes (condition number "
                f"{cond_number:.3g}, dependence p={p_informative:.2g}); prior estimates "
                "are unstable"
            )
        if missing_classes:
            findings.append(
                "classes absent from y_source (their prior cannot be estimated): "
                + ", ".join(_fmt(c) for c in missing_classes)
            )
        if detected and np.isfinite(gain_lo) and gain_lo > 0 and not assumption["rejected"]:
            findings.append(
                f"prior correction expected to raise target accuracy "
                f"{t_acc:.3f} -> {c_acc:.3f} (gain CI [{gain_lo:+.3f}, {gain_hi:+.3f}])"
            )
        for lab, row in per_class.iterrows():
            ch = row["precision_change"]
            if detected and np.isfinite(ch) and ch <= -0.1:
                findings.append(
                    f"class {_fmt(lab)}: precision expected to drop "
                    f"{row['source_precision']:.2f} -> {row['target_precision']:.2f}"
                )

        params = {
            "confidence": self.confidence,
            "n_bootstrap": self.n_bootstrap,
            "n_conf_bins": self.n_conf_bins,
            "alpha": self.alpha,
            "min_shift": self.min_shift,
            "calibration_tol": self.calibration_tol,
            "max_condition": self.max_condition,
            "random_state": self.random_state,
        }
        return PriorShiftReport(
            labels=list(labels),
            priors=priors,
            shift=shift,
            assumption=assumption,
            calibration=calibration,
            performance=performance,
            per_class=per_class,
            recommended=recommended,
            diagnostics=diagnostics,
            findings=findings,
            params=params,
        )
