"""Forecast diagnostics: does a time-series forecast beat the obvious baselines?

A forecast's MAE means little on its own: on a slow-moving series a
"tomorrow = today" guess may already be hard to beat, and on a seasonal one
"same as last week" often is. :class:`ForecastDiagnostics` grades held-out
forecasts against those baselines and reports *where* and *when* the skill is
(or is not) there:

- **skill vs baselines**: the relative loss ``L(model) / L(baseline)`` and the
  skill ``1 - relative`` against the **naive** (last value known at the
  forecast origin), the **seasonal naive** (same point one season earlier,
  when ``season > 1``) and an optional user-supplied ``baseline`` forecast
  (e.g. the incumbent model). Each comparison uses only rows where the
  baseline exists, and carries a **Diebold–Mariano** test (Harvey–Leybourne–
  Newbold small-sample correction, autocorrelation-robust variance) so a
  0.5% "win" on 40 points is not mistaken for skill;
- **MASE** (Hyndman & Koehler 2006): absolute errors scaled by each series'
  in-sample seasonal-naive MAE (from ``y_train`` when given, else from the
  evaluation actuals), comparable across series of different scale;
- **error by horizon** (when ``horizon`` is given): MAE / RMSE / bias and
  naive skill per forecast step, with per-horizon DM tests (BH q-values) — a
  model can beat naive at step 1 and lose to it at step 12;
- **per-series skill** (when ``series`` is given): which series the model
  loses to naive on;
- **bias**: mean error ``y_true - y_pred`` with an autocorrelation-robust
  t-test (positive = under-forecasting);
- **stability over time**: MAE / bias / naive skill in ``n_windows``
  consecutive windows of the evaluation period, plus a test of whether the
  skill vs naive *decays* from the first half to the second (model staleness)
  and whether errors grow.

Losses are tested on the per-time-point average across series, so many series
evaluated over few dates are not treated as independent evidence.

Assumptions: ``time`` lies on a regular grid shared by all series (each
distinct value is one step; naive look-backs are counted in steps of that
grid), and each ``(series, time)`` has one actual value. Inputs are arrays
only; no model object is needed.
"""

from __future__ import annotations

import html
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "ForecastDiagnostics",
    "ForecastReport",
    "ForecastFinding",
    "BaselineComparison",
    "diebold_mariano",
    "newey_west_variance",
]

_LOSSES = ("absolute", "squared")


# --------------------------------------------------------------------------
# Statistical helpers (public: usable on their own)
# --------------------------------------------------------------------------


def _bh_qvalues(p_values: Any) -> np.ndarray:
    p = np.asarray(p_values, dtype=float).reshape(-1)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.clip(ranked, 0.0, 1.0)
    q[ok] = adj
    return q


def _autocov(x: np.ndarray, lag: int) -> float:
    xc = x - x.mean()
    n = xc.size
    if lag >= n:
        return 0.0
    return float(np.dot(xc[lag:], xc[: n - lag]) / n)


def newey_west_variance(x: Any, lags: int | None = None) -> float:
    """Long-run variance of ``x`` with Bartlett (Newey–West) weights.

    ``lags`` defaults to ``floor(4 * (n / 100) ** (2 / 9))``. Divide by ``n``
    for the variance of the sample mean.
    """
    v = np.asarray(x, dtype=float).reshape(-1)
    n = v.size
    if n < 2:
        return float("nan")
    if lags is None:
        lags = int(math.floor(4 * (n / 100) ** (2 / 9)))
    lags = max(0, min(int(lags), n - 1))
    lrv = _autocov(v, 0)
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * _autocov(v, k)
    return float(max(lrv, 0.0))


def diebold_mariano(d: Any, h: int = 1) -> dict[str, float]:
    """Diebold–Mariano test on a loss differential ``d = L(model) - L(other)``.

    Uses the rectangular (``h - 1`` lag) long-run variance of the original
    test for ``h``-step forecasts, falling back to Bartlett weights when that
    estimate is not positive, and the Harvey–Leybourne–Newbold (1997)
    small-sample correction with a Student-t reference (``n - 1`` df).

    Returns ``mean_diff``, ``stat`` (negative = model has lower loss),
    ``p_value`` (two-sided), ``p_better`` (one-sided, model better) and
    ``p_worse`` (one-sided, model worse).
    """
    v = np.asarray(d, dtype=float).reshape(-1)
    v = v[np.isfinite(v)]
    n = v.size
    h = max(1, int(h))
    out = {
        "n": float(n),
        "mean_diff": float(v.mean()) if n else float("nan"),
        "stat": float("nan"),
        "p_value": float("nan"),
        "p_better": float("nan"),
        "p_worse": float("nan"),
    }
    if n < 3:
        return out
    lags = min(h - 1, n - 2)
    lrv = _autocov(v, 0) + 2 * sum(_autocov(v, k) for k in range(1, lags + 1))
    if not lrv > 0:
        lrv = newey_west_variance(v, lags=max(lags, 1))
    mean = float(v.mean())
    if not lrv > 0:
        if mean == 0:
            out.update(stat=0.0, p_value=1.0, p_better=0.5, p_worse=0.5)
        else:  # constant non-zero differential: as decisive as it gets
            stat = -math.inf if mean < 0 else math.inf
            out.update(
                stat=stat,
                p_value=0.0,
                p_better=0.0 if mean < 0 else 1.0,
                p_worse=0.0 if mean > 0 else 1.0,
            )
        return out
    dm = mean / math.sqrt(lrv / n)
    corr = (n + 1 - 2 * h + h * (h - 1) / n) / n
    stat = dm * math.sqrt(corr) if corr > 0 else dm
    df = n - 1
    out.update(
        stat=float(stat),
        p_value=float(2 * stats.t.sf(abs(stat), df)),
        p_better=float(stats.t.cdf(stat, df)),
        p_worse=float(stats.t.sf(stat, df)),
    )
    return out


def _hac_mean_test(x: np.ndarray) -> tuple[float, float, float]:
    """Mean, HAC t-statistic and two-sided p-value (t with n-1 df)."""
    x = x[np.isfinite(x)]
    n = x.size
    if n < 3:
        return (float(x.mean()) if n else float("nan")), float("nan"), float("nan")
    mean = float(x.mean())
    lrv = newey_west_variance(x)
    if not lrv > 0:
        return mean, float("nan"), (1.0 if mean == 0 else 0.0)
    t = mean / math.sqrt(lrv / n)
    return mean, float(t), float(2 * stats.t.sf(abs(t), n - 1))


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, np.datetime64):
        return str(obj)
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _frame_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return _json_safe(df.astype(object).to_dict(orient="records"))


# --------------------------------------------------------------------------
# Result containers
# --------------------------------------------------------------------------


@dataclass
class ForecastFinding:
    """One flagged issue: what it is, how big, and what to do about it."""

    check: str
    severity: str  # "warning" | "info"
    message: str
    suggestion: str
    effect: float = float("nan")
    p_value: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(asdict(self))


@dataclass
class BaselineComparison:
    """Model vs one baseline on the rows where the baseline exists."""

    baseline: str
    n: int
    model_loss: float
    baseline_loss: float
    relative_loss: float  # model / baseline (< 1 = model better)
    skill: float  # 1 - relative_loss
    dm_stat: float
    p_value: float
    p_better: float
    p_worse: float

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(asdict(self))


@dataclass
class ForecastReport:
    """Result of :meth:`ForecastDiagnostics.run`."""

    n: int
    n_series: int
    n_times: int
    loss: str
    mae: float
    rmse: float
    mase: float
    bias: dict[str, float]
    comparisons: list[BaselineComparison]
    by_horizon: pd.DataFrame
    by_series: pd.DataFrame
    by_window: pd.DataFrame
    stability: dict[str, float]
    findings: list[ForecastFinding] = field(default_factory=list)
    alpha: float = 0.05

    @property
    def ok(self) -> bool:
        """True when no warning-level finding was raised."""
        return not any(f.severity == "warning" for f in self.findings)

    def __bool__(self) -> bool:  # pragma: no cover - convenience
        return self.ok

    def comparison(self, name: str) -> BaselineComparison | None:
        """The comparison against baseline ``name`` (``"naive"`` ...), if run."""
        for c in self.comparisons:
            if c.baseline == name:
                return c
        return None

    def comparison_frame(self) -> pd.DataFrame:
        cols = list(BaselineComparison.__dataclass_fields__)
        return pd.DataFrame([asdict(c) for c in self.comparisons], columns=cols)

    def findings_frame(self) -> pd.DataFrame:
        cols = list(ForecastFinding.__dataclass_fields__)
        return pd.DataFrame([asdict(f) for f in self.findings], columns=cols)

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "n": self.n,
                "n_series": self.n_series,
                "n_times": self.n_times,
                "ok": self.ok,
                "loss": self.loss,
                "mae": self.mae,
                "rmse": self.rmse,
                "mase": self.mase,
                "bias": self.bias,
                "comparisons": [c.to_dict() for c in self.comparisons],
                "by_horizon": _frame_records(self.by_horizon),
                "by_series": _frame_records(self.by_series),
                "by_window": _frame_records(self.by_window),
                "stability": self.stability,
                "findings": [f.to_dict() for f in self.findings],
            }
        )

    def to_json(self, **kwargs: Any) -> str:
        kwargs.setdefault("indent", 2)
        return json.dumps(self.to_dict(), **kwargs)

    def summary(self) -> str:
        lines = [
            f"Forecast diagnostics: n={self.n} ({self.n_series} series x {self.n_times} times), "
            f"MAE={self.mae:.4g}, RMSE={self.rmse:.4g}, MASE={self.mase:.3g}",
            f"  bias: mean error {self.bias['mean']:+.4g} (p={self.bias['p_value']:.3g})",
        ]
        for c in self.comparisons:
            lines.append(
                f"  vs {c.baseline}: relative {self.loss} loss {c.relative_loss:.3f} "
                f"(skill {100 * c.skill:+.1f}%, DM p={c.p_value:.3g}, n={c.n})"
            )
        st = self.stability
        if math.isfinite(st.get("early_skill", float("nan"))):
            lines.append(
                f"  stability: naive skill {100 * st['early_skill']:+.1f}% (first half) -> "
                f"{100 * st['late_skill']:+.1f}% (second half), p={st['skill_decay_p_value']:.3g}"
            )
        if self.findings:
            lines.append("Findings:")
            for f in self.findings:
                lines.append(f"  [{f.severity}] {f.check}: {f.message}")
                lines.append(f"      -> {f.suggestion}")
        else:
            lines.append("No forecast issues found.")
        return "\n".join(lines)

    def to_html(self) -> str:
        """Self-contained HTML section (no external assets)."""
        esc = html.escape
        rows = "".join(
            f"<tr><td>{esc(f.severity)}</td><td>{esc(f.check)}</td>"
            f"<td>{esc(f.message)}</td><td>{esc(f.suggestion)}</td></tr>"
            for f in self.findings
        )
        if not rows:
            rows = '<tr><td colspan="4">No forecast issues found.</td></tr>'
        comp = "".join(
            f"<tr><td>{esc(c.baseline)}</td><td>{c.n}</td><td>{c.relative_loss:.3f}</td>"
            f"<td>{100 * c.skill:+.1f}%</td><td>{c.p_value:.3g}</td></tr>"
            for c in self.comparisons
        )
        return (
            '<section class="ml-xray-forecast"><h2>Forecast diagnostics</h2>'
            f"<p>n={self.n}, MAE={self.mae:.4g}, RMSE={self.rmse:.4g}, "
            f"MASE={self.mase:.3g}, mean error {self.bias['mean']:+.4g}</p>"
            "<table><thead><tr><th>Baseline</th><th>n</th><th>Relative loss</th>"
            f"<th>Skill</th><th>DM p</th></tr></thead><tbody>{comp}</tbody></table>"
            "<table><thead><tr><th>Severity</th><th>Check</th><th>Finding</th>"
            f"<th>Suggestion</th></tr></thead><tbody>{rows}</tbody></table></section>"
        )


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------


class ForecastDiagnostics:
    """Grade held-out time-series forecasts against naive baselines.

    Parameters
    ----------
    y_true, y_pred : array-like
        Actuals and forecasts, one row per (series, target time, horizon).
    time : array-like
        Target time of each row (datetimes or numbers on a regular grid).
    series : array-like, optional
        Series identifier per row (for panels of many series).
    horizon : array-like of int, optional
        Steps ahead of the forecast origin (1 = one step ahead). Without it
        every row is treated as a one-step-ahead forecast.
    season : int
        Season length in grid steps (e.g. 7 for daily data with a weekly
        cycle, 12 for monthly). ``1`` disables the seasonal-naive baseline.
    baseline : array-like, optional
        A competing forecast for the same rows (e.g. the incumbent model).
    baseline_name : str
        Label for ``baseline`` in the report.
    y_train : array-like or dict, optional
        Actuals immediately preceding the evaluation period on the same grid
        (one array for a single series, or ``{series: array}``). Used for the
        naive baselines at the first evaluation points and for the MASE
        scale; without it, both come from the evaluation actuals.
    loss : {"absolute", "squared"}
        Loss used for the baseline comparisons and DM tests.
    alpha : float
        Significance level (and BH FDR level across horizons).
    min_skill : float
        Skill vs naive below this is reported as "no meaningful skill".
    min_bias : float
        Minimum ``|mean error| / error std`` for a significant bias to be
        flagged.
    n_windows : int
        Consecutive time windows in the stability table.
    min_rows : int
        Minimum rows (or time points) needed to run a comparison or test.
    """

    def __init__(
        self,
        y_true: Any,
        y_pred: Any,
        *,
        time: Any,
        series: Any = None,
        horizon: Any = None,
        season: int = 1,
        baseline: Any = None,
        baseline_name: str = "baseline",
        y_train: Any = None,
        loss: str = "absolute",
        alpha: float = 0.05,
        min_skill: float = 0.02,
        min_bias: float = 0.1,
        n_windows: int = 4,
        min_rows: int = 8,
    ) -> None:
        yt = np.asarray(y_true, dtype=float).reshape(-1)
        yp = np.asarray(y_pred, dtype=float).reshape(-1)
        n = yt.size
        if yp.size != n:
            raise ValueError(f"y_true has {n} rows but y_pred has {yp.size}")
        if n == 0:
            raise ValueError("no rows to evaluate")
        if not (np.isfinite(yt).all() and np.isfinite(yp).all()):
            raise ValueError("y_true / y_pred contain NaN or infinite values; drop them first")
        t = pd.Index(time)
        if len(t) != n:
            raise ValueError(f"time has {len(t)} rows, expected {n}")
        if t.hasnans:
            raise ValueError("time contains missing values")
        if series is None:
            s = np.zeros(n, dtype=object)
        else:
            s = np.asarray(series, dtype=object).reshape(-1)
            if s.size != n:
                raise ValueError(f"series has {s.size} rows, expected {n}")
            if pd.isna(s).any():
                raise ValueError("series contains missing values")
        if horizon is None:
            h = np.ones(n, dtype=int)
        else:
            hr = np.asarray(horizon, dtype=float).reshape(-1)
            if hr.size != n:
                raise ValueError(f"horizon has {hr.size} rows, expected {n}")
            if not np.isfinite(hr).all() or (hr < 1).any() or (hr != np.round(hr)).any():
                raise ValueError("horizon must be positive integers (1 = one step ahead)")
            h = hr.astype(int)
        if int(season) != season or season < 1:
            raise ValueError("season must be a positive integer")
        if loss not in _LOSSES:
            raise ValueError(f"loss must be one of {_LOSSES}, got {loss!r}")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if n_windows < 2:
            raise ValueError("n_windows must be at least 2")
        b = None
        if baseline is not None:
            b = np.asarray(baseline, dtype=float).reshape(-1)
            if b.size != n:
                raise ValueError(f"baseline has {b.size} rows, expected {n}")

        self.y_true, self.y_pred, self.h, self.series = yt, yp, h, s
        self.time = t
        self.season = int(season)
        self.baseline = b
        self.baseline_name = str(baseline_name)
        self.loss = loss
        self.alpha = float(alpha)
        self.min_skill = float(min_skill)
        self.min_bias = float(min_bias)
        self.n_windows = int(n_windows)
        self.min_rows = int(min_rows)
        self.has_series = series is not None
        self.has_horizon = horizon is not None

        # Regular grid: each distinct target time is one step.
        self.grid = t.unique().sort_values()
        self.pos = self.grid.get_indexer(t)
        self._actuals = self._build_actuals(y_train)

    # -- construction --------------------------------------------------------

    def _build_actuals(self, y_train: Any) -> pd.Series:
        df = pd.DataFrame({"series": self.series, "pos": self.pos, "y": self.y_true})
        spread = df.groupby(["series", "pos"], sort=False)["y"].agg(["min", "max"])
        tol = 1e-9 * np.maximum(1.0, spread["max"].abs())
        bad = spread[(spread["max"] - spread["min"]) > tol]
        if len(bad):
            key = bad.index[0]
            raise ValueError(
                f"conflicting y_true values for series={key[0]!r} at time "
                f"{self.grid[key[1]]!r}: one actual per (series, time) expected"
            )
        actuals = df.groupby(["series", "pos"], sort=False)["y"].first()
        if y_train is None:
            return actuals.sort_index()
        if isinstance(y_train, dict):
            hist = y_train
        else:
            if self.has_series and len(pd.unique(self.series)) > 1:
                raise ValueError("pass y_train as {series: array} when evaluating several series")
            hist = {self.series[0]: y_train}
        parts = [actuals]
        for key, vals in hist.items():
            v = np.asarray(vals, dtype=float).reshape(-1)
            if v.size == 0:
                continue
            idx = pd.MultiIndex.from_arrays(
                [np.full(v.size, key, dtype=object), np.arange(-v.size, 0)],
                names=["series", "pos"],
            )
            parts.append(pd.Series(v, index=idx, name="y"))
        return pd.concat(parts).sort_index()

    def _lookup(self, lag: np.ndarray) -> np.ndarray:
        idx = pd.MultiIndex.from_arrays([self.series, self.pos - lag], names=["series", "pos"])
        return self._actuals.reindex(idx).to_numpy(dtype=float)

    def _loss(self, err: np.ndarray) -> np.ndarray:
        return np.abs(err) if self.loss == "absolute" else err**2

    def _by_time(self, values: np.ndarray, mask: np.ndarray | None = None) -> pd.Series:
        """Average a per-row quantity across series/horizons at each target time."""
        if mask is None:
            mask = np.isfinite(values)
        return pd.Series(values[mask]).groupby(self.pos[mask]).mean().sort_index()

    # -- pieces --------------------------------------------------------------

    def _baselines(self) -> dict[str, np.ndarray]:
        out = {"naive": self._lookup(self.h)}
        if self.season > 1:
            lag = self.season * np.ceil(self.h / self.season).astype(int)
            out["seasonal_naive"] = self._lookup(lag)
        if self.baseline is not None:
            out[self.baseline_name] = self.baseline
        return out

    def _compare(self, name: str, base: np.ndarray, rows: np.ndarray) -> BaselineComparison:
        ok = rows & np.isfinite(base)
        lm = self._loss(self.y_true - self.y_pred)
        lb = self._loss(self.y_true - base)
        n = int(ok.sum())
        if n == 0:
            nan = float("nan")
            return BaselineComparison(name, 0, nan, nan, nan, nan, nan, nan, nan, nan)
        m_loss, b_loss = float(lm[ok].mean()), float(lb[ok].mean())
        rel = m_loss / b_loss if b_loss > 0 else (1.0 if m_loss == 0 else math.inf)
        dm = {"stat": float("nan"), "p_value": float("nan")}
        dm.update(p_better=float("nan"), p_worse=float("nan"))
        if n >= self.min_rows:
            d = self._by_time(lm - lb, ok)
            if len(d) >= 3:
                dm = diebold_mariano(d.to_numpy(), h=int(self.h[ok].max()))
        return BaselineComparison(
            baseline=name,
            n=n,
            model_loss=m_loss,
            baseline_loss=b_loss,
            relative_loss=float(rel),
            skill=float(1 - rel),
            dm_stat=dm["stat"],
            p_value=dm["p_value"],
            p_better=dm["p_better"],
            p_worse=dm["p_worse"],
        )

    def _mase_scales(self) -> pd.Series:
        """Per-series in-sample seasonal-naive MAE (training actuals if given)."""
        a = self._actuals
        has_hist = (a.index.get_level_values("pos") < 0).any()
        if has_hist:
            a = a[a.index.get_level_values("pos") < 0]
        scales = {}
        m = self.season
        for key, grp in a.groupby(level="series", sort=False):
            p = grp.index.get_level_values("pos").to_numpy()
            v = grp.to_numpy()
            lagged = pd.Series(v, index=p).reindex(p - m).to_numpy()
            diffs = np.abs(v - lagged)
            diffs = diffs[np.isfinite(diffs)]
            scales[key] = float(diffs.mean()) if diffs.size else float("nan")
        return pd.Series(scales, dtype=float)

    def _horizon_frame(self, naive: np.ndarray) -> pd.DataFrame:
        cols = ["horizon", "n", "mae", "rmse", "bias", "naive_n", "naive_skill", "dm_p_worse"]
        cols += ["dm_q_worse", "dm_p_better"]
        if not self.has_horizon:
            return pd.DataFrame(columns=cols)
        e = self.y_true - self.y_pred
        rows = []
        for hv in np.unique(self.h):
            sel = self.h == hv
            c = self._compare("naive", naive, sel)
            rows.append(
                {
                    "horizon": int(hv),
                    "n": int(sel.sum()),
                    "mae": float(np.abs(e[sel]).mean()),
                    "rmse": float(np.sqrt((e[sel] ** 2).mean())),
                    "bias": float(e[sel].mean()),
                    "naive_n": c.n,
                    "naive_skill": c.skill,
                    "dm_p_worse": c.p_worse,
                    "dm_p_better": c.p_better,
                }
            )
        df = pd.DataFrame(rows)
        df["dm_q_worse"] = _bh_qvalues(df["dm_p_worse"].to_numpy())
        return df[cols]

    def _series_frame(self, naive: np.ndarray, scales: pd.Series) -> pd.DataFrame:
        cols = ["series", "n", "mae", "bias", "naive_n", "relative_loss", "naive_skill"]
        cols += ["dm_p_worse", "dm_q_worse", "mase"]
        if not self.has_series:
            return pd.DataFrame(columns=cols)
        e = self.y_true - self.y_pred
        rows = []
        for key in pd.unique(self.series):
            sel = self.series == key
            c = self._compare("naive", naive, sel)
            sc = float(scales.get(key, float("nan")))
            mae = float(np.abs(e[sel]).mean())
            rows.append(
                {
                    "series": key,
                    "n": int(sel.sum()),
                    "mae": mae,
                    "bias": float(e[sel].mean()),
                    "naive_n": c.n,
                    "relative_loss": c.relative_loss,
                    "naive_skill": c.skill,
                    "dm_p_worse": c.p_worse,
                    "mase": mae / sc if sc > 0 else float("nan"),
                }
            )
        df = pd.DataFrame(rows)
        df["dm_q_worse"] = _bh_qvalues(df["dm_p_worse"].to_numpy())
        return (
            df[cols]
            .sort_values("relative_loss", ascending=False, na_position="last")
            .reset_index(drop=True)
        )

    def _window_frame(self, naive: np.ndarray) -> pd.DataFrame:
        e = self.y_true - self.y_pred
        lm, lb = self._loss(e), self._loss(self.y_true - naive)
        n_t = len(self.grid)
        k = min(self.n_windows, n_t)
        edges = np.linspace(0, n_t, k + 1).round().astype(int)
        rows = []
        for i in range(k):
            sel = (self.pos >= edges[i]) & (self.pos < edges[i + 1])
            if not sel.any():
                continue
            ok = sel & np.isfinite(naive)
            bl = float(lb[ok].mean()) if ok.any() else float("nan")
            rel = float(lm[ok].mean()) / bl if bl > 0 else float("nan")
            rows.append(
                {
                    "window": i + 1,
                    "start": self.grid[edges[i]],
                    "end": self.grid[edges[i + 1] - 1],
                    "n": int(sel.sum()),
                    "mae": float(np.abs(e[sel]).mean()),
                    "rmse": float(np.sqrt((e[sel] ** 2).mean())),
                    "bias": float(e[sel].mean()),
                    "naive_skill": 1 - rel,
                }
            )
        return pd.DataFrame(rows)

    def _stability(self, naive: np.ndarray) -> dict[str, float]:
        nan = float("nan")
        out = {
            "early_mae": nan,
            "late_mae": nan,
            "error_growth": nan,
            "error_growth_p_value": nan,
            "early_skill": nan,
            "late_skill": nan,
            "skill_decay_p_value": nan,
        }
        e = self.y_true - self.y_pred
        lm, lb = self._loss(e), self._loss(self.y_true - naive)
        n_t = len(self.grid)
        if n_t < 2 * self.min_rows:
            return out
        half = n_t // 2
        early, late = self.pos < half, self.pos >= half
        out["early_mae"] = float(np.abs(e[early]).mean())
        out["late_mae"] = float(np.abs(e[late]).mean())
        if out["early_mae"] > 0:
            out["error_growth"] = out["late_mae"] / out["early_mae"]
        a = self._by_time(np.abs(e))
        out["error_growth_p_value"] = _two_sample_hac(
            a[a.index < half].to_numpy(), a[a.index >= half].to_numpy()
        )
        ok = np.isfinite(naive)
        for part, sel in (("early", early), ("late", late)):
            s = sel & ok
            bl = float(lb[s].mean()) if s.any() else nan
            if bl > 0:
                out[f"{part}_skill"] = 1 - float(lm[s].mean()) / bl
        # Skill decay: is the model-minus-naive loss differential larger late?
        # Normalise by each half's naive loss so a volatility change alone
        # (both losses scaling up together) does not count as decay.
        d = self._by_time(lm - lb, ok)
        nb = self._by_time(lb, ok)
        e_mask, l_mask = d.index < half, d.index >= half
        if e_mask.sum() >= self.min_rows and l_mask.sum() >= self.min_rows:
            ne, nl = float(nb[e_mask].mean()), float(nb[l_mask].mean())
            if ne > 0 and nl > 0:
                p = _two_sample_hac(
                    d[e_mask].to_numpy() / ne, d[l_mask].to_numpy() / nl, one_sided=True
                )
                out["skill_decay_p_value"] = p
        return out

    # -- run -----------------------------------------------------------------

    def run(self) -> ForecastReport:
        e = self.y_true - self.y_pred
        all_rows = np.ones(e.size, dtype=bool)
        bases = self._baselines()
        comps = [self._compare(name, b, all_rows) for name, b in bases.items()]
        naive = bases["naive"]

        scales = self._mase_scales()
        sc = scales.reindex(pd.Index(self.series, dtype=object)).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            scaled = np.abs(e) / sc
        scaled = scaled[np.isfinite(scaled)]
        mase = float(scaled.mean()) if scaled.size else float("nan")

        et = self._by_time(e)
        mean, tstat, p = _hac_mean_test(et.to_numpy())
        sd = float(e.std(ddof=1)) if e.size > 1 else float("nan")
        bias = {
            "mean": float(e.mean()),
            "t_stat": tstat,
            "p_value": p,
            "effect": abs(float(e.mean())) / sd if sd > 0 else float("nan"),
        }

        rep = ForecastReport(
            n=int(e.size),
            n_series=int(len(pd.unique(self.series))),
            n_times=int(len(self.grid)),
            loss=self.loss,
            mae=float(np.abs(e).mean()),
            rmse=float(np.sqrt((e**2).mean())),
            mase=mase,
            bias=bias,
            comparisons=comps,
            by_horizon=self._horizon_frame(naive),
            by_series=self._series_frame(naive, scales),
            by_window=self._window_frame(naive),
            stability=self._stability(naive),
            alpha=self.alpha,
        )
        rep.findings = self._findings(rep)
        return rep

    def _findings(self, rep: ForecastReport) -> list[ForecastFinding]:
        a = self.alpha
        out: list[ForecastFinding] = []
        for c in rep.comparisons:
            if c.n < self.min_rows:
                out.append(
                    ForecastFinding(
                        "baseline_coverage",
                        "info",
                        f"only {c.n} rows have a {c.baseline} forecast; comparison not tested",
                        "pass y_train (actuals before the evaluation period) or evaluate a "
                        "longer period",
                    )
                )
                continue
            if c.p_worse < a:
                out.append(
                    ForecastFinding(
                        "worse_than_baseline",
                        "warning",
                        f"model loses to the {c.baseline} forecast: relative {rep.loss} loss "
                        f"{c.relative_loss:.3f} (DM p={c.p_worse:.3g}, n={c.n})",
                        f"ship the {c.baseline} forecast instead, or find out what it captures "
                        "that the model misses (recent level, seasonality)",
                        effect=c.skill,
                        p_value=c.p_worse,
                    )
                )
            elif c.baseline in ("naive", "seasonal_naive") and (
                c.skill < self.min_skill or not c.p_better < a
            ):
                out.append(
                    ForecastFinding(
                        "no_skill",
                        "warning" if c.skill <= 0 else "info",
                        f"no clear skill over the {c.baseline} forecast: skill "
                        f"{100 * c.skill:+.1f}% (DM p={c.p_better:.3g}, n={c.n})",
                        "a model that cannot reliably beat 'repeat the last value' is not yet "
                        "earning its complexity; check features and the training window",
                        effect=c.skill,
                        p_value=c.p_better,
                    )
                )

        bh = rep.by_horizon
        if len(bh) > 1:
            lost = bh[bh["dm_q_worse"] < a]
            if len(lost):
                hs = ", ".join(str(int(x)) for x in lost["horizon"])
                out.append(
                    ForecastFinding(
                        "horizon_worse_than_naive",
                        "warning",
                        f"model loses to naive at horizon(s) {hs} (BH q<{a})",
                        "cap the forecast horizon, or fall back to naive / a damped forecast "
                        "at those steps",
                        effect=float(lost["naive_skill"].min()),
                        p_value=float(lost["dm_q_worse"].min()),
                    )
                )
            elif (bh["naive_skill"] <= 0).any():
                hs = ", ".join(str(int(x)) for x in bh.loc[bh["naive_skill"] <= 0, "horizon"])
                out.append(
                    ForecastFinding(
                        "horizon_no_skill",
                        "info",
                        f"no skill over naive at horizon(s) {hs} (not significant)",
                        "watch these horizons as more data comes in",
                    )
                )

        bs = rep.by_series
        if len(bs) > 1:
            tested = bs[bs["naive_n"] >= self.min_rows]
            sig = tested[tested["dm_q_worse"] < a]
            losers = tested[tested["relative_loss"] > 1]
            flagged = sig if len(sig) else losers
            if len(flagged):
                names = ", ".join(str(x) for x in flagged["series"].head(5))
                what = (
                    f"significantly worse than naive (BH q<{a})"
                    if len(sig)
                    else "higher loss than naive (not significant)"
                )
                out.append(
                    ForecastFinding(
                        "series_worse_than_naive",
                        "warning" if len(sig) else "info",
                        f"{len(flagged)}/{len(tested)} series have {what}; worst: {names}",
                        "inspect those series (level shifts, intermittent demand, scale) or "
                        "route them to a simpler forecaster",
                        effect=float(len(flagged) / len(tested)),
                        p_value=float(flagged["dm_q_worse"].min()),
                    )
                )

        b = rep.bias
        if b["p_value"] < a and b["effect"] >= self.min_bias:
            direction = "under" if b["mean"] > 0 else "over"
            out.append(
                ForecastFinding(
                    "bias",
                    "warning",
                    f"forecasts systematically {direction}-predict: mean error {b['mean']:+.4g} "
                    f"({b['effect']:.2f} error sd, p={b['p_value']:.3g})",
                    "check for a level shift after training or a trend the model damps; a "
                    "bias correction is a cheap fix",
                    effect=b["effect"],
                    p_value=b["p_value"],
                )
            )

        st = rep.stability
        if (
            st["skill_decay_p_value"] < a
            and math.isfinite(st["early_skill"])
            and st["late_skill"] < st["early_skill"]
        ):
            out.append(
                ForecastFinding(
                    "skill_decay",
                    "warning",
                    f"skill vs naive fell from {100 * st['early_skill']:+.1f}% to "
                    f"{100 * st['late_skill']:+.1f}% between the first and second half "
                    f"(p={st['skill_decay_p_value']:.3g})",
                    "the model is going stale; retrain on recent data or shorten the refit "
                    "cycle",
                    effect=st["late_skill"] - st["early_skill"],
                    p_value=st["skill_decay_p_value"],
                )
            )
        if (
            st["error_growth_p_value"] < a
            and math.isfinite(st["error_growth"])
            and st["error_growth"] > 1
        ):
            out.append(
                ForecastFinding(
                    "error_growth",
                    "info",
                    f"MAE grew {st['error_growth']:.2f}x from the first to the second half "
                    f"(p={st['error_growth_p_value']:.3g})",
                    "if skill vs naive held up, the series just got more volatile; otherwise "
                    "see skill_decay",
                    effect=st["error_growth"],
                    p_value=st["error_growth_p_value"],
                )
            )
        return out


def _two_sample_hac(x: np.ndarray, y: np.ndarray, *, one_sided: bool = False) -> float:
    """p-value for mean(y) != mean(x) (or > if one_sided), HAC variances."""
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if x.size < 3 or y.size < 3:
        return float("nan")
    vx, vy = newey_west_variance(x) / x.size, newey_west_variance(y) / y.size
    diff = float(y.mean() - x.mean())
    se = math.sqrt(vx + vy)
    if not se > 0:
        return 1.0 if diff == 0 else (0.0 if (diff > 0 or not one_sided) else 1.0)
    z = diff / se
    df = min(x.size, y.size) - 1
    if one_sided:
        return float(stats.t.sf(z, df))
    return float(2 * stats.t.sf(abs(z), df))
