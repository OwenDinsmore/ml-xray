"""Prediction-stability audit: does the prediction survive tiny input changes?

:class:`RobustnessEval` takes a fitted model's ``predict`` (and optionally
``predict_proba``) callable plus an evaluation frame and perturbs the inputs in
small, seeded, *plausible* ways:

* **noise** -- Gaussian noise on every numeric feature at once, scaled by each
  feature's standard deviation, at several amplitudes (a sweep). Each amplitude
  reports the prediction flip rate and, when labels are given, the metric on
  clean vs perturbed inputs with a paired row-bootstrap CI.
* **per-feature sensitivity** -- one feature at a time: small noise for numeric
  features, a swap to another frequent level for categorical ones (the
  adjacent level for ordered categoricals, the other value for booleans). The
  mean flip rate (or relative shift for regression) gets a row-bootstrap CI.
* **missing values** -- each feature set to missing for every row; reports the
  flip rate, or that the model raises.
* **monotonicity** -- user-declared ``{feature: +1 | -1}`` constraints are
  checked by stepping the feature up by 0.1, 0.5 and 1 standard deviation.

Rows whose prediction flips under the primary noise are split into
``near_boundary`` (small clean top-1 vs top-2 probability margin -- expected)
and ``confident_flip`` (large margin yet flips -- a sign of a jagged decision
surface). The model is never trained: everything is prediction only.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from pandas.api import types as pdt
from scipy import stats

from ..lint.base import Finding, Severity

__all__ = ["RobustnessEval", "RobustnessReport"]

_MONO_STEPS = (0.1, 0.5, 1.0)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _boot_mean_ci(
    values: np.ndarray, n_boot: int, rng: np.random.Generator, alpha: float = 0.05
) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    if v.size == 1 or np.all(v == v[0]) or n_boot <= 0:
        return float(v.mean()), float(v.mean())
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def _wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def _is_numeric(s: pd.Series) -> bool:
    return pdt.is_numeric_dtype(s) and not pdt.is_bool_dtype(s)


def _df_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {k: (v.item() if isinstance(v, np.generic) else v) for k, v in r.items()}
        for r in df.astype(object).where(df.notna(), None).to_dict("records")
    ]


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
@dataclass
class RobustnessReport:
    """Result of :meth:`RobustnessEval.fit`.

    Attributes
    ----------
    task : str
        ``"classification"`` or ``"regression"``.
    metric : str
        ``"accuracy"`` (classification) or ``"mae"`` (regression); only
        evaluated when labels are passed.
    n_rows : int
        Rows audited (after the optional ``max_rows`` subsample).
    noise_scale : float
        Primary noise amplitude (in feature standard deviations) used for the
        row-level and per-feature analysis.
    sweep : pandas.DataFrame
        One row per noise amplitude: ``scale``, ``flip_rate``,
        ``mean_shift``, ``metric_clean``, ``metric_perturbed``, ``delta``
        (perturbed - clean), ``ci_low``, ``ci_high``, ``p_value``.
    features : pandas.DataFrame
        One row per feature: ``feature``, ``kind`` (numeric/categorical/
        boolean/ordered), ``perturbation``, ``sensitivity`` (mean flip rate,
        or mean relative shift for regression) with ``ci_low``/``ci_high``,
        ``mean_shift``, ``missing_flip_rate``, ``missing_status``
        (``ok``/``raises``/``skipped``), ``status``. Sorted most sensitive first.
    rows : pandas.DataFrame
        Rows whose prediction ever changed under the primary noise: ``row``
        (positional index into the input), ``prediction``, ``flip_rate``,
        ``mean_shift``, ``margin`` (clean top-1 minus top-2 probability) and
        ``status`` (``near_boundary``/``confident_flip``/``flips``/
        ``unstable``/``minor``).
    monotonicity : pandas.DataFrame
        One row per declared constraint: ``feature``, ``direction``,
        ``n_rows``, ``violations``, ``violation_rate`` with Wilson CI,
        ``worst_drop`` and ``worst_rows``; ``status`` says if it was skipped.
    findings : list of Finding
    """

    task: str
    metric: str
    n_rows: int
    noise_scale: float
    flip_rate: float
    sweep: pd.DataFrame
    features: pd.DataFrame
    rows: pd.DataFrame
    monotonicity: pd.DataFrame
    findings: list[Finding] = field(default_factory=list)

    @property
    def unstable_rows(self) -> list[int]:
        """Positional rows flagged ``confident_flip`` or ``unstable``."""
        if self.rows.empty:
            return []
        m = self.rows["status"].isin(["confident_flip", "unstable"])
        return [int(r) for r in self.rows.loc[m, "row"]]

    def summary(self) -> str:
        what = "flip rate" if self.task == "classification" else "rows shifting"
        s = (
            f"{self.task}: {what} {self.flip_rate:.2%} at noise {self.noise_scale:g} sd "
            f"over {self.n_rows} rows"
        )
        prim = self.sweep[np.isclose(self.sweep["scale"], self.noise_scale)]
        if len(prim) and np.isfinite(prim["metric_clean"].iloc[0]):
            r = prim.iloc[0]
            s += (
                f"; {self.metric} {r.metric_clean:.4g} -> {r.metric_perturbed:.4g} "
                f"(delta {r.delta:+.4g}, 95% CI [{r.ci_low:+.4g}, {r.ci_high:+.4g}])"
            )
        if len(self.features):
            top = self.features.iloc[0]
            s += f"; most sensitive feature {top.feature} ({top.sensitivity:.3g})"
        return s

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "metric": self.metric,
            "n_rows": self.n_rows,
            "noise_scale": self.noise_scale,
            "flip_rate": self.flip_rate,
            "sweep": _df_records(self.sweep),
            "features": _df_records(self.features),
            "rows": _df_records(self.rows),
            "monotonicity": _df_records(self.monotonicity),
            "findings": [
                {"check": f.check, "severity": f.severity.name, "message": f.message}
                for f in self.findings
            ],
        }

    def to_markdown(self, max_rows: int = 10) -> str:
        lines = ["## Prediction robustness", "", self.summary(), ""]
        lines += [
            "| noise (sd) | flip rate | clean | perturbed | delta | 95% CI |",
            "|---:|---:|---:|---:|---:|---|",
        ]
        for r in self.sweep.itertuples():
            lines.append(
                f"| {r.scale:g} | {r.flip_rate:.2%} | {r.metric_clean:.4g} | "
                f"{r.metric_perturbed:.4g} | {r.delta:+.4g} | "
                f"[{r.ci_low:+.4g}, {r.ci_high:+.4g}] |"
            )
        if len(self.features):
            lines += [
                "",
                "| feature | perturbation | sensitivity | 95% CI | missing |",
                "|---|---|---:|---|---|",
            ]
            for r in self.features.head(max_rows).itertuples():
                miss = (
                    "raises"
                    if r.missing_status == "raises"
                    else (f"{r.missing_flip_rate:.2%}" if np.isfinite(r.missing_flip_rate) else "-")
                )
                lines.append(
                    f"| {r.feature} | {r.perturbation} | {r.sensitivity:.3g} | "
                    f"[{r.ci_low:.3g}, {r.ci_high:.3g}] | {miss} |"
                )
        if len(self.rows):
            lines += ["", "| row | prediction | flip rate | margin | status |"]
            lines += ["|---:|---|---:|---:|---|"]
            for r in self.rows.head(max_rows).itertuples():
                lines.append(
                    f"| {r.row} | {r.prediction} | {r.flip_rate:.2f} | "
                    f"{r.margin:.3f} | {r.status} |"
                )
        if len(self.monotonicity):
            lines += ["", "| constraint | rows | violation rate | worst drop | status |"]
            lines += ["|---|---:|---:|---:|---|"]
            for r in self.monotonicity.itertuples():
                sign = "+" if r.direction > 0 else "-"
                lines.append(
                    f"| {r.feature} ({sign}) | {r.n_rows} | {r.violation_rate:.2%} | "
                    f"{r.worst_drop:.4g} | {r.status} |"
                )
        if self.findings:
            lines += ["", "**Findings**", ""]
            lines += [f"- [{f.severity.name}] {f.message}" for f in self.findings]
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# evaluator
# --------------------------------------------------------------------------- #
class RobustnessEval:
    """Audit how stable a model's predictions are under small input changes.

    Parameters
    ----------
    task : {"auto", "classification", "regression"}
        ``"auto"`` picks classification when ``predict_proba`` is given or the
        predictions are non-float / have at most 20 distinct values.
    noise_scale : float
        Primary Gaussian noise amplitude, in feature standard deviations, for
        the row-level and per-feature analysis.
    sweep : sequence of float
        Noise amplitudes for the clean-vs-perturbed metric curve
        (``noise_scale`` is always included).
    n_repeats : int
        Noise draws per amplitude (joint perturbation).
    feature_repeats : int
        Draws per feature for the one-at-a-time sensitivity.
    flip_threshold : float
        Rows whose flip rate under the primary noise reaches this are flagged.
    boundary_margin : float
        Clean top-1 minus top-2 probability below which a flipping row counts
        as ``near_boundary`` rather than ``confident_flip``.
    regression_tol : float
        For regression, a "flip" is a change larger than this many standard
        deviations of the clean predictions.
    sensitivity_threshold : float
        Features with sensitivity CI lower bound above this get a finding
        (WARN for numeric noise, INFO for level swaps / boolean flips).
    min_effect : float
        Smallest metric change under the primary noise worth a WARN (accuracy
        points; for MAE, a fraction of the label sd).
    monotone : dict, optional
        ``{feature: +1 or -1}`` -- the score must not fall (``+1``) or rise
        (``-1``) as the feature increases.
    monotone_class : int
        Column of ``predict_proba`` used as the score for monotonicity
        (default: the last, i.e. the positive class for binary models).
    monotone_tol : float
        Allowed score decrease before a step counts as a violation (relative
        to the prediction sd for regression).
    max_levels : int
        Categorical swaps draw from the ``max_levels`` most frequent levels.
    max_rows : int, optional
        Audit a seeded random subsample of at most this many rows.
    n_boot : int
        Bootstrap resamples for the CIs.
    random_state : int
        Seed for every perturbation and bootstrap.
    """

    def __init__(
        self,
        task: str = "auto",
        noise_scale: float = 0.05,
        sweep: Sequence[float] = (0.01, 0.05, 0.1, 0.25),
        n_repeats: int = 10,
        feature_repeats: int = 3,
        flip_threshold: float = 0.2,
        boundary_margin: float = 0.1,
        regression_tol: float = 0.1,
        sensitivity_threshold: float = 0.05,
        min_effect: float = 0.01,
        monotone: dict[str, int] | None = None,
        monotone_class: int = -1,
        monotone_tol: float = 1e-3,
        max_levels: int = 20,
        max_rows: int | None = 5000,
        n_boot: int = 500,
        random_state: int = 0,
    ) -> None:
        if task not in {"auto", "classification", "regression"}:
            raise ValueError(f"unknown task {task!r}")
        if noise_scale <= 0:
            raise ValueError("noise_scale must be positive")
        if n_repeats < 1 or feature_repeats < 1:
            raise ValueError("n_repeats and feature_repeats must be >= 1")
        for k, d in (monotone or {}).items():
            if d not in (1, -1):
                raise ValueError(f"monotone direction for {k!r} must be +1 or -1, got {d!r}")
        self.task = task
        self.noise_scale = float(noise_scale)
        self.sweep = tuple(sorted({float(s) for s in sweep} | {self.noise_scale}))
        self.n_repeats = int(n_repeats)
        self.feature_repeats = int(feature_repeats)
        self.flip_threshold = float(flip_threshold)
        self.boundary_margin = float(boundary_margin)
        self.regression_tol = float(regression_tol)
        self.sensitivity_threshold = float(sensitivity_threshold)
        self.min_effect = float(min_effect)
        self.monotone = dict(monotone or {})
        self.monotone_class = int(monotone_class)
        self.monotone_tol = float(monotone_tol)
        self.max_levels = int(max_levels)
        self.max_rows = max_rows
        self.n_boot = int(n_boot)
        self.random_state = int(random_state)
        self._report: RobustnessReport | None = None

    # ------------------------------------------------------------------ io
    def _call(self, fn: Callable, X: pd.DataFrame) -> np.ndarray:
        arg = X.to_numpy() if self._as_array else X
        return np.asarray(fn(arg))

    def _predict_many(self, frames: list[pd.DataFrame]) -> tuple[list[np.ndarray], list]:
        """Predict a list of same-length frames in one call; split the output."""
        n = len(frames[0])
        big = pd.concat(frames, ignore_index=True)
        pred = self._call(self._predict, big)
        proba = self._call(self._proba, big) if self._proba is not None else None
        preds = [pred[i * n : (i + 1) * n] for i in range(len(frames))]
        probs = (
            [proba[i * n : (i + 1) * n] for i in range(len(frames))]
            if proba is not None
            else [None] * len(frames)
        )
        return preds, probs

    # ------------------------------------------------------------ change
    def _change(self, pred: np.ndarray, proba: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """Per-row (flip indicator, shift) of a perturbed prediction vs clean."""
        if self._task_ == "classification":
            flip = pred != self._pred0
            if proba is not None and self._proba0 is not None:
                rows = np.arange(len(pred))
                shift = np.abs(proba[rows, self._top0] - self._proba0[rows, self._top0])
            else:
                shift = flip.astype(float)
            return flip.astype(float), shift.astype(float)
        shift = np.abs(pred.astype(float) - self._pred0.astype(float)) / self._pred_sd
        return (shift > self.regression_tol).astype(float), shift

    def _row_loss(self, pred: np.ndarray, y: np.ndarray) -> np.ndarray:
        if self._task_ == "classification":
            return (pred == y).astype(float)
        return np.abs(pred.astype(float) - y.astype(float))

    # -------------------------------------------------------- perturbers
    def _noise(self, X: pd.DataFrame, cols: list[str], scale: float, rng) -> pd.DataFrame:
        Xp = X.copy()
        n = len(X)
        for c in cols:
            sd = self._sd[c]
            v = X[c].to_numpy(dtype=float, na_value=np.nan)
            out = v + rng.standard_normal(n) * sd * scale
            if pdt.is_integer_dtype(X[c]):
                out = np.round(out)
                if not np.isnan(out).any():
                    Xp[c] = out.astype(X[c].dtype)
                    continue
            Xp[c] = out
        return Xp

    def _swap(self, X: pd.DataFrame, c: str, rng) -> pd.DataFrame:
        Xp = X.copy()
        s = X[c]
        if pdt.is_bool_dtype(s):
            Xp[c] = ~s.astype(bool)
            return Xp
        if isinstance(s.dtype, pd.CategoricalDtype) and s.cat.ordered:
            codes = s.cat.codes.to_numpy().copy()
            k = len(s.cat.categories)
            step = rng.choice([-1, 1], size=len(s))
            new = codes + step
            new = np.where(new < 0, codes + 1, new)
            new = np.where(new >= k, codes - 1, new)
            new = np.where((codes < 0) | (k < 2), codes, np.clip(new, 0, k - 1))
            Xp[c] = pd.Categorical.from_codes(new, dtype=s.dtype)
            return Xp
        vc = s.value_counts(dropna=True).head(self.max_levels)
        levels = vc.index.to_numpy(dtype=object)
        if len(levels) < 2:
            return Xp
        p = vc.to_numpy(dtype=float)
        cur = s.to_numpy(dtype=object)
        out = np.empty(len(s), dtype=object)
        for i, lev in enumerate(levels):
            mask = np.array([x == lev for x in cur]) if len(cur) else np.zeros(0, bool)
            if not mask.any():
                continue
            q = p.copy()
            q[i] = 0.0
            out[mask] = levels[rng.choice(len(levels), size=int(mask.sum()), p=q / q.sum())]
        rest = np.array([o is None for o in out])
        if rest.any():  # current value missing or rare: draw any frequent level
            out[rest] = levels[rng.choice(len(levels), size=int(rest.sum()), p=p / p.sum())]
        if isinstance(s.dtype, pd.CategoricalDtype):
            Xp[c] = pd.Categorical(out, categories=s.cat.categories)
        else:
            Xp[c] = pd.Series(out, index=X.index).astype(s.dtype)
        return Xp

    @staticmethod
    def _missing(X: pd.DataFrame, c: str) -> pd.DataFrame:
        Xp = X.copy()
        s = X[c]
        if isinstance(s.dtype, pd.CategoricalDtype):
            Xp[c] = pd.Categorical([np.nan] * len(s), categories=s.cat.categories)
        elif _is_numeric(s):
            Xp[c] = np.full(len(s), np.nan)
        else:
            Xp[c] = pd.Series([None] * len(s), index=X.index, dtype=object)
        return Xp

    # ---------------------------------------------------------------- fit
    def fit(
        self,
        predict: Callable,
        X: Any,
        y: Any = None,
        predict_proba: Callable | None = None,
    ) -> RobustnessReport:
        """Run the audit.

        Parameters
        ----------
        predict : callable
            ``predict(X) -> array`` of labels (classification) or values
            (regression). Called with a DataFrame when ``X`` is a DataFrame,
            else with a 2-D array.
        X : DataFrame or 2-D array
            Evaluation inputs (not training data).
        y : array-like, optional
            Labels; enables the clean-vs-perturbed metric comparison.
        predict_proba : callable, optional
            ``predict_proba(X) -> (n, k)`` probabilities; enables probability
            shifts, decision margins and classification monotonicity.
        """
        self._as_array = not isinstance(X, pd.DataFrame)
        if self._as_array:
            arr = np.asarray(X)
            if arr.ndim != 2:
                raise ValueError("X must be 2-D")
            X = pd.DataFrame(arr, columns=[f"x{i}" for i in range(arr.shape[1])])
        X = X.reset_index(drop=True)
        if X.columns.duplicated().any():
            raise ValueError("X has duplicate column names")
        unknown = set(self.monotone) - set(X.columns)
        if unknown:
            raise ValueError(f"monotone features not in X: {sorted(unknown)}")
        if y is not None:
            y = np.asarray(y)
            if len(y) != len(X):
                raise ValueError(f"y has {len(y)} rows but X has {len(X)}")
        if len(X) == 0:
            raise ValueError("X is empty")

        rng = np.random.default_rng(self.random_state)
        positions = np.arange(len(X))
        if self.max_rows is not None and len(X) > self.max_rows:
            positions = np.sort(rng.choice(len(X), size=int(self.max_rows), replace=False))
            X = X.iloc[positions].reset_index(drop=True)
            y = y[positions] if y is not None else None
        n = len(X)

        self._predict, self._proba = predict, predict_proba
        self._pred0 = self._call(predict, X).ravel()
        self._proba0 = self._call(predict_proba, X) if predict_proba is not None else None
        if self._proba0 is not None and (self._proba0.ndim != 2 or len(self._proba0) != n):
            raise ValueError("predict_proba must return an (n, k) array")
        task = self.task
        if task == "auto":
            if predict_proba is not None:
                task = "classification"
            elif pdt.is_float_dtype(self._pred0) and len(np.unique(self._pred0)) > 20:
                task = "regression"
            else:
                task = "classification"
        self._task_ = task
        if task == "classification":
            if self._proba0 is not None:
                self._top0 = np.argmax(self._proba0, axis=1)
                srt = np.sort(self._proba0, axis=1)
                margin = srt[:, -1] - (srt[:, -2] if srt.shape[1] > 1 else 0.0)
            else:
                margin = np.full(n, np.nan)
            self._pred_sd = 1.0
        else:
            sd = float(np.nanstd(self._pred0.astype(float)))
            self._pred_sd = sd if sd > 0 else 1.0
            margin = np.full(n, np.nan)

        self._sd = {}
        numeric, other = [], []
        for c in X.columns:
            if _is_numeric(X[c]):
                sd = float(np.nanstd(X[c].to_numpy(dtype=float, na_value=np.nan)))
                self._sd[c] = sd
                if np.isfinite(sd) and sd > 0:
                    numeric.append(c)
            else:
                other.append(c)

        self._metric_scale = 1.0
        if y is not None and task == "regression":
            ysd = float(np.nanstd(y.astype(float)))
            self._metric_scale = ysd if ysd > 0 else 1.0
        sweep, flip_rows, shift_rows = self._run_sweep(X, y, numeric, rng)
        features = self._features(X, numeric, other, rng)
        rows = self._rows(flip_rows, shift_rows, margin, positions)
        mono = self._monotonicity(X, positions)
        flip_rate = float(flip_rows.mean()) if n else float("nan")

        rep = RobustnessReport(
            task=task,
            metric="accuracy" if task == "classification" else "mae",
            n_rows=n,
            noise_scale=self.noise_scale,
            flip_rate=flip_rate,
            sweep=sweep,
            features=features,
            rows=rows,
            monotonicity=mono,
        )
        rep.findings = self._findings(rep)
        self._report = rep
        return rep

    def report(self) -> RobustnessReport:
        if self._report is None:
            raise RuntimeError("call fit() first")
        return self._report

    # ----------------------------------------------------------- pieces
    def _run_sweep(self, X, y, numeric, rng):
        n = len(X)
        recs = []
        flip_rows = np.zeros(n)
        shift_rows = np.zeros(n)
        clean_loss = self._row_loss(self._pred0, y) if y is not None else None
        for scale in self.sweep:
            if not numeric:
                recs.append(dict(scale=scale, flip_rate=0.0, mean_shift=0.0))
                continue
            frames = [self._noise(X, numeric, scale, rng) for _ in range(self.n_repeats)]
            preds, probs = self._predict_many(frames)
            flips = np.zeros(n)
            shifts = np.zeros(n)
            losses = np.zeros(n)
            for p, pr in zip(preds, probs):
                f, s = self._change(p.ravel(), pr)
                flips += f
                shifts += s
                if y is not None:
                    losses += self._row_loss(p.ravel(), y)
            flips /= self.n_repeats
            shifts /= self.n_repeats
            rec = dict(scale=scale, flip_rate=float(flips.mean()), mean_shift=float(shifts.mean()))
            if y is not None:
                losses /= self.n_repeats
                d = losses - clean_loss
                lo, hi = _boot_mean_ci(d, self.n_boot, rng)
                pv = float(stats.ttest_1samp(d, 0.0).pvalue) if np.std(d) > 0 else 1.0
                rec.update(
                    metric_clean=float(clean_loss.mean()),
                    metric_perturbed=float(losses.mean()),
                    delta=float(d.mean()),
                    ci_low=lo,
                    ci_high=hi,
                    p_value=pv if np.isfinite(pv) else 1.0,
                )
            recs.append(rec)
            if np.isclose(scale, self.noise_scale):
                flip_rows, shift_rows = flips, shifts
        cols = [
            "scale",
            "flip_rate",
            "mean_shift",
            "metric_clean",
            "metric_perturbed",
            "delta",
            "ci_low",
            "ci_high",
            "p_value",
        ]
        df = pd.DataFrame(recs).reindex(columns=cols)
        if y is not None and not numeric:
            m = float(clean_loss.mean())
            df[["metric_clean", "metric_perturbed"]] = m
            df[["delta", "ci_low", "ci_high"]] = 0.0
            df["p_value"] = 1.0
        return df.astype({c: float for c in cols}), flip_rows, shift_rows

    def _kind(self, s: pd.Series) -> str:
        if _is_numeric(s):
            return "numeric"
        if pdt.is_bool_dtype(s):
            return "boolean"
        if isinstance(s.dtype, pd.CategoricalDtype) and s.cat.ordered:
            return "ordered"
        return "categorical"

    def _features(self, X, numeric, other, rng) -> pd.DataFrame:
        n = len(X)
        recs = []
        for c in X.columns:
            kind = self._kind(X[c])
            rec: dict[str, Any] = dict(feature=c, kind=kind)
            if kind == "numeric":
                rec["perturbation"] = f"noise {self.noise_scale:g} sd"
                if c not in numeric:
                    rec.update(status="constant")
                    frames = None
                else:
                    frames = [
                        self._noise(X, [c], self.noise_scale, rng)
                        for _ in range(self.feature_repeats)
                    ]
            else:
                rec["perturbation"] = {
                    "boolean": "flip",
                    "ordered": "adjacent level",
                    "categorical": "swap level",
                }[kind]
                if X[c].nunique(dropna=True) < 2:
                    rec.update(status="constant")
                    frames = None
                else:
                    reps = 1 if kind == "boolean" else self.feature_repeats
                    frames = [self._swap(X, c, rng) for _ in range(reps)]
            if frames is not None:
                try:
                    preds, probs = self._predict_many(frames)
                except Exception as e:  # model rejects perturbed value
                    rec.update(status=f"raises ({type(e).__name__})")
                else:
                    flips = np.zeros(n)
                    shifts = np.zeros(n)
                    for p, pr in zip(preds, probs):
                        f, s = self._change(p.ravel(), pr)
                        flips += f
                        shifts += s
                    flips /= len(frames)
                    shifts /= len(frames)
                    v = flips if self._task_ == "classification" else shifts
                    lo, hi = _boot_mean_ci(v, self.n_boot, rng)
                    rec.update(
                        sensitivity=float(v.mean()),
                        ci_low=lo,
                        ci_high=hi,
                        mean_shift=float(shifts.mean()),
                        status="ok",
                    )
            # missing-value injection
            try:
                (pm,), (prm,) = self._predict_many([self._missing(X, c)])
            except Exception as e:
                rec.update(missing_status="raises", missing_error=type(e).__name__)
            else:
                f, _ = self._change(pm.ravel(), prm)
                rec.update(missing_status="ok", missing_flip_rate=float(f.mean()))
            recs.append(rec)
        cols = [
            "feature",
            "kind",
            "perturbation",
            "sensitivity",
            "ci_low",
            "ci_high",
            "mean_shift",
            "missing_flip_rate",
            "missing_status",
            "missing_error",
            "status",
        ]
        df = pd.DataFrame(recs).reindex(columns=cols)
        for c in ("sensitivity", "ci_low", "ci_high", "mean_shift", "missing_flip_rate"):
            df[c] = df[c].astype(float)
        return df.sort_values(
            "sensitivity", ascending=False, na_position="last", kind="stable"
        ).reset_index(drop=True)

    def _rows(self, flips, shifts, margin, positions) -> pd.DataFrame:
        hit = flips > 0
        df = pd.DataFrame(
            {
                "row": positions[hit].astype(int),
                "prediction": self._pred0[hit],
                "flip_rate": flips[hit],
                "mean_shift": shifts[hit],
                "margin": margin[hit].astype(float),
            }
        )
        status = np.full(len(df), "minor", dtype=object)
        big = df["flip_rate"].to_numpy() >= self.flip_threshold
        if self._task_ == "regression":
            status[big] = "unstable"
        elif np.isfinite(df["margin"]).all() and len(df):
            near = df["margin"].to_numpy() < self.boundary_margin
            status[big & near] = "near_boundary"
            status[big & ~near] = "confident_flip"
        else:
            status[big] = "flips"
        df["status"] = status
        order = {"confident_flip": 0, "unstable": 0, "flips": 1, "near_boundary": 2, "minor": 3}
        df["_o"] = df["status"].map(order)
        df = df.sort_values(["_o", "flip_rate"], ascending=[True, False], kind="stable")
        return df.drop(columns="_o").reset_index(drop=True)

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        if self._task_ == "regression":
            return self._call(self._predict, X).ravel().astype(float) / self._pred_sd
        return self._call(self._proba, X)[:, self.monotone_class].astype(float)

    def _monotonicity(self, X, positions) -> pd.DataFrame:
        recs = []
        for c, d in self.monotone.items():
            rec: dict[str, Any] = dict(feature=c, direction=int(d), n_rows=len(X))
            if not _is_numeric(X[c]):
                rec["status"] = "skipped (not numeric)"
            elif self._task_ == "classification" and self._proba is None:
                rec["status"] = "skipped (needs predict_proba)"
            elif not (np.isfinite(self._sd.get(c, np.nan)) and self._sd[c] > 0):
                rec["status"] = "skipped (constant)"
            else:
                sd = self._sd[c]
                base = X[c].to_numpy(dtype=float, na_value=np.nan)
                ok = np.isfinite(base)
                Xs = X.loc[ok].reset_index(drop=True)
                frames = [Xs]
                for st in _MONO_STEPS:
                    f = Xs.copy()
                    f[c] = Xs[c].to_numpy(dtype=float) + st * sd
                    frames.append(f)
                big = pd.concat(frames, ignore_index=True)
                sc = self._score(big).reshape(len(frames), len(Xs))
                drops = -d * np.diff(sc, axis=0)  # positive = moved the wrong way
                worst = drops.max(axis=0) if len(Xs) else np.zeros(0)
                viol = worst > self.monotone_tol
                k = int(viol.sum())
                lo, hi = _wilson(k, len(Xs))
                top = np.argsort(-worst)[: min(5, k)]
                rec.update(
                    n_rows=int(len(Xs)),
                    violations=k,
                    violation_rate=k / len(Xs) if len(Xs) else float("nan"),
                    ci_low=lo,
                    ci_high=hi,
                    worst_drop=float(worst.max()) if len(Xs) else float("nan"),
                    worst_rows=[int(r) for r in positions[np.flatnonzero(ok)][top]],
                    status="ok",
                )
            recs.append(rec)
        cols = [
            "feature",
            "direction",
            "n_rows",
            "violations",
            "violation_rate",
            "ci_low",
            "ci_high",
            "worst_drop",
            "worst_rows",
            "status",
        ]
        df = pd.DataFrame(recs).reindex(columns=cols)
        for c in ("violation_rate", "ci_low", "ci_high", "worst_drop"):
            df[c] = df[c].astype(float)
        return df

    # ---------------------------------------------------------- findings
    def _findings(self, rep: RobustnessReport) -> list[Finding]:
        out: list[Finding] = []
        task = rep.task
        prim = rep.sweep[np.isclose(rep.sweep["scale"], rep.noise_scale)].iloc[0]
        if np.isfinite(prim["delta"]):
            worse = prim["ci_high"] < 0 if task == "classification" else prim["ci_low"] > 0
            if worse and abs(prim["delta"]) >= self.min_effect * self._metric_scale:
                out.append(
                    Finding(
                        check="robustness.noise",
                        severity=Severity.WARN,
                        message=(
                            f"{rep.metric} changes from {prim['metric_clean']:.4g} to "
                            f"{prim['metric_perturbed']:.4g} under {rep.noise_scale:g}-sd noise "
                            f"(95% CI [{prim['ci_low']:+.4g}, {prim['ci_high']:+.4g}])"
                        ),
                        detail={k: float(prim[k]) for k in ("delta", "ci_low", "ci_high")},
                    )
                )
        sev = Severity.WARN if rep.flip_rate >= 0.05 else Severity.INFO
        what = "change label" if task == "classification" else "shift beyond tolerance"
        out.append(
            Finding(
                check="robustness.flips",
                severity=sev,
                message=(
                    f"{rep.flip_rate:.2%} of predictions {what} under {rep.noise_scale:g}-sd "
                    "noise on all numeric features"
                ),
                detail={"flip_rate": rep.flip_rate},
            )
        )
        bad = rep.unstable_rows
        if bad:
            label = "confident_flip" if task == "classification" else "unstable"
            out.append(
                Finding(
                    check="robustness.unstable_rows",
                    severity=Severity.WARN,
                    message=(
                        f"{len(bad)} row(s) flip in >= {self.flip_threshold:.0%} of noise draws "
                        + (
                            f"despite a clean margin >= {self.boundary_margin:g} ({label})"
                            if task == "classification"
                            else f"by more than {self.regression_tol:g} prediction sd"
                        )
                    ),
                    rows=bad[:100],
                    detail={"n_rows": len(bad)},
                )
            )
        for r in rep.features.itertuples():
            if np.isfinite(r.ci_low) and r.ci_low > self.sensitivity_threshold:
                # a level swap / boolean flip is not a "tiny" change, so only
                # numeric noise sensitivity is a warning
                out.append(
                    Finding(
                        check="robustness.sensitive_feature",
                        severity=Severity.WARN if r.kind == "numeric" else Severity.INFO,
                        message=(
                            f"{r.feature}: {r.perturbation} changes {r.sensitivity:.2%} of "
                            f"predictions (95% CI [{r.ci_low:.2%}, {r.ci_high:.2%}])"
                            if task == "classification"
                            else f"{r.feature}: {r.perturbation} shifts predictions by "
                            f"{r.sensitivity:.3g} sd on average"
                        ),
                        column=r.feature,
                        detail={"sensitivity": r.sensitivity, "ci_low": r.ci_low},
                    )
                )
            if isinstance(r.status, str) and r.status.startswith("raises"):
                out.append(
                    Finding(
                        check="robustness.perturbation_raises",
                        severity=Severity.WARN,
                        message=f"{r.feature}: model raises on a {r.perturbation} input",
                        column=r.feature,
                    )
                )
        raises = rep.features.loc[rep.features["missing_status"] == "raises", "feature"].tolist()
        if raises:
            out.append(
                Finding(
                    check="robustness.missing_raises",
                    severity=Severity.WARN,
                    message=(
                        f"model raises when {len(raises)} feature(s) are missing: "
                        + ", ".join(map(str, raises[:10]))
                    ),
                    detail={"features": raises},
                )
            )
        for r in rep.monotonicity.itertuples():
            if r.status != "ok" or not r.violations:
                continue
            sev = Severity.ERROR if r.violation_rate >= 0.1 else Severity.WARN
            word = "rise" if r.direction > 0 else "fall"
            out.append(
                Finding(
                    check="robustness.monotonicity",
                    severity=sev,
                    message=(
                        f"{r.feature}: score should {word} as it increases but moves the "
                        f"other way for "
                        f"{r.violations}/{r.n_rows} rows ({r.violation_rate:.2%}, worst "
                        f"{r.worst_drop:.3g})"
                    ),
                    column=r.feature,
                    rows=list(r.worst_rows),
                    detail={"violation_rate": r.violation_rate, "worst_drop": r.worst_drop},
                )
            )
        return out
