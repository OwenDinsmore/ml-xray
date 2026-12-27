"""Item response theory (IRT) audit of a benchmark's models x items correctness matrix.

Typical question: *"I have per-item right/wrong results for k models on a
benchmark. Which items are broken or useless, how many items actually do the
ranking, and is the leaderboard order real?"* :class:`IRTEval` answers it from
the recorded results alone:

* **Fit** -- Rasch (1PL) or 2PL logistic IRT, ``P(correct) = sigmoid(a_j
  (theta_i - b_j))``, by joint MAP with weak Gaussian priors (so perfect
  scores and Guttman patterns stay finite). Discrimination ``a`` is *not*
  forced positive, so items that stronger models miss more often show up with
  ``a < 0``.
* **Items** -- proportion correct, corrected item-rest correlation with a
  t-test and BH q-value, difficulty, discrimination, Fisher information at the
  evaluated models' abilities, infit/outfit mean squares, and a status:
  ``all_correct`` / ``all_wrong`` (cannot separate models; all-wrong items are
  often broken keys), ``negative_discrimination`` (likely mislabeled),
  ``misfit``.
* **Models** -- accuracy and ability ``theta`` with item-bootstrap CIs and
  rank ranges, Fisher SE, infit/outfit (aberrant response patterns, e.g. a
  model that solves hard items while missing easy ones -- a contamination
  hint), and ``P(above next)`` for adjacent leaderboard pairs.
* **Ranking flips** -- pairs whose order by raw accuracy and by IRT ability
  disagree (impossible under Rasch with a complete matrix, where the raw score
  is sufficient; under 2PL they mean one model's score leans on items that
  barely discriminate).
* **Benchmark size** -- test information curve, the effective number of
  items (participation ratio of item information at the models' abilities),
  and :meth:`IRTReport.subset` -- the k most informative items with how well
  accuracy on them reproduces the full ranking vs random subsets.
* **Held-out check** -- a random share of observed cells is masked, and
  Rasch, 2PL, item-mean and model-mean predictors are scored on them (log
  loss / Brier), so you can see whether the IRT structure is real and
  whether 2PL earns its extra parameters.

Like the rest of ml-xray no prediction model is trained here: inputs are
correctness results you already have.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import expit

from ..lint.base import Finding, Severity

__all__ = ["IRTEval", "IRTReport", "fit_irt", "item_rest_correlation", "bh_qvalues"]

_CHECK = "irt"


# --------------------------------------------------------------------------- #
# stand-alone helpers
# --------------------------------------------------------------------------- #
def bh_qvalues(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values (NaN-aware: NaNs stay NaN, not counted)."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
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


def item_rest_correlation(Y: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Corrected item-rest point-biserial correlation per item and its two-sided p-value.

    The rest score of model ``i`` for item ``j`` is its accuracy on the other
    observed items. The p-value uses the t distribution with ``n - 2`` degrees
    of freedom (equivalent to an equal-variance two-sample t-test of rest
    score between models that got the item right and wrong).
    """
    W = mask.astype(float)
    Yw = np.where(mask, Y, 0.0)
    tot = Yw.sum(1)
    cnt = W.sum(1)
    rest_num = tot[:, None] - Yw
    rest_den = cnt[:, None] - W
    with np.errstate(invalid="ignore", divide="ignore"):
        rest = np.where(rest_den > 0, rest_num / rest_den, np.nan)
    J = Y.shape[1]
    r = np.full(J, np.nan)
    p = np.full(J, np.nan)
    for j in range(J):
        m = mask[:, j] & np.isfinite(rest[:, j])
        n = int(m.sum())
        if n < 3:
            continue
        y = Yw[m, j]
        x = rest[m, j]
        if y.std() == 0 or x.std() == 0:
            continue
        rj = float(np.corrcoef(y, x)[0, 1])
        r[j] = rj
        if n > 3 and abs(rj) < 1:
            t = rj * np.sqrt((n - 2) / (1 - rj * rj))
            p[j] = float(2 * stats.t.sf(abs(t), n - 2))
        else:
            p[j] = 0.0 if abs(rj) >= 1 else 1.0
    return r, p


def fit_irt(
    Y: np.ndarray,
    mask: np.ndarray | None = None,
    model: str = "2pl",
    prior_sd_theta: float = 1.0,
    prior_sd_b: float = 3.0,
    prior_sd_a: float = 1.0,
    init: dict[str, np.ndarray] | None = None,
    max_iter: int = 1000,
) -> dict[str, Any]:
    """Joint MAP fit of a Rasch or 2PL model to a binary ``models x items`` matrix.

    Priors: ``theta ~ N(0, prior_sd_theta)``, ``b ~ N(0, prior_sd_b)`` and for
    2PL ``a ~ N(1, prior_sd_a)`` (unconstrained sign). Returns a dict with
    ``theta``, ``b``, ``a``, ``p`` (fitted probabilities), ``theta_se`` (from
    the diagonal of the posterior Hessian), ``loglik`` and ``converged``.
    """
    Y = np.asarray(Y, dtype=float)
    if mask is None:
        mask = np.isfinite(Y)
    mask = np.asarray(mask, dtype=bool)
    if model not in ("rasch", "2pl"):
        raise ValueError("model must be 'rasch' or '2pl'")
    M, J = Y.shape
    W = mask.astype(float)
    Yw = np.where(mask, Y, 0.0)
    two = model == "2pl"
    vt, vb, va = prior_sd_theta**2, prior_sd_b**2, prior_sd_a**2

    def unpack(x):
        theta = x[:M]
        b = x[M : M + J]
        a = x[M + J :] if two else np.ones(J)
        return theta, b, a

    def fun(x):
        theta, b, a = unpack(x)
        d = theta[:, None] - b[None, :]
        z = a[None, :] * d
        ll = W * (Yw * z - np.logaddexp(0.0, z))
        r = W * (expit(z) - Yw)
        loss = -ll.sum() + 0.5 * (theta @ theta) / vt + 0.5 * (b @ b) / vb
        g_t = r @ a + theta / vt
        g_b = -a * r.sum(0) + b / vb
        if two:
            loss += 0.5 * ((a - 1) @ (a - 1)) / va
            g_a = (r * d).sum(0) + (a - 1) / va
            return loss, np.concatenate([g_t, g_b, g_a])
        return loss, np.concatenate([g_t, g_b])

    if init is not None:
        x0 = [np.asarray(init["theta"], float), np.asarray(init["b"], float)]
        if two:
            x0.append(np.asarray(init.get("a", np.ones(J)), float))
        x0 = np.concatenate(x0)
    else:
        acc = np.where(W.sum(1) > 0, Yw.sum(1) / np.maximum(W.sum(1), 1), 0.5)
        pj = np.where(W.sum(0) > 0, (Yw.sum(0) + 0.5) / (W.sum(0) + 1.0), 0.5)
        t0 = stats.norm.ppf(np.clip(acc, 0.02, 0.98))
        t0 = (t0 - t0.mean()) / (t0.std() + 1e-9) * 0.5 if M > 1 else t0 * 0
        b0 = -np.log(pj / (1 - pj))
        x0 = np.concatenate([t0, b0] + ([np.ones(J)] if two else []))
    res = optimize.minimize(
        fun, x0, jac=True, method="L-BFGS-B", options={"maxiter": max_iter, "gtol": 1e-6}
    )
    theta, b, a = unpack(res.x)
    z = a[None, :] * (theta[:, None] - b[None, :])
    p = expit(z)
    info = (W * (a[None, :] ** 2) * p * (1 - p)).sum(1) + 1.0 / vt
    ll = float((W * (Yw * z - np.logaddexp(0.0, z))).sum())
    return {
        "theta": theta.copy(),
        "b": b.copy(),
        "a": a.copy(),
        "p": p,
        "theta_se": 1.0 / np.sqrt(info),
        "loglik": ll,
        "converged": bool(res.success),
        "model": model,
    }


def _info(theta: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Fisher information ``a^2 p q`` of each item (columns) at each ability (rows)."""
    p = expit(a[None, :] * (theta[:, None] - b[None, :]))
    return (a[None, :] ** 2) * p * (1 - p)


def _ranks_desc(x: np.ndarray) -> np.ndarray:
    """1 = highest; ties averaged."""
    return stats.rankdata(-np.asarray(x, float), method="average")


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
@dataclass
class IRTReport:
    """Result of :meth:`IRTEval.fit`.

    Attributes
    ----------
    models : DataFrame
        One row per model, sorted by ability: ``accuracy`` (+ bootstrap CI),
        ``theta``, ``theta_se``, ``theta_lo``/``theta_hi``, ``rank_accuracy``,
        ``rank_theta``, ``rank_lo``/``rank_hi`` (95% bootstrap rank range),
        ``p_above_next``, ``infit``, ``outfit``, ``aberrant``.
    items : DataFrame
        One row per item: ``n_obs``, ``p_correct``, ``item_rest_r``/``_p``/``_q``,
        ``difficulty``, ``discrimination``, ``info_at_models``, ``info_share``,
        ``infit``, ``outfit``, ``status``.
    flips : DataFrame
        Model pairs ordered differently by accuracy and by ability, with the
        bootstrap probability that the ability order holds.
    information : DataFrame
        Test information and ability SE over a theta grid.
    heldout : DataFrame
        Held-out cell log loss / Brier for rasch, 2pl, item_mean, model_mean.
    """

    model: str
    n_models: int
    n_items: int
    n_fitted_items: int
    models: pd.DataFrame
    items: pd.DataFrame
    flips: pd.DataFrame
    information: pd.DataFrame
    heldout: pd.DataFrame
    effective_items: float
    p_order: pd.DataFrame
    findings: list[Finding] = field(default_factory=list)
    _Y: np.ndarray | None = field(default=None, repr=False)
    _mask: np.ndarray | None = field(default=None, repr=False)
    _model_order: list = field(default_factory=list, repr=False)

    # ------------------------------------------------------------------ #
    def subset(self, k: int, n_random: int = 50, random_state: int | None = 0) -> dict[str, Any]:
        """The ``k`` items with the most information at the models' abilities.

        Returns the item ids plus Kendall's tau between accuracy on the subset
        and the full-data ability ranking, next to the same tau for random
        ``k``-item subsets (mean and 5th percentile). Selection uses the full
        fit, so the selected tau is in-sample (optimistic) for these models.
        """
        if self._Y is None or self._mask is None:
            raise RuntimeError("report was built without the response matrix")
        items = self.items
        fitted = items["info_at_models"].fillna(0.0).to_numpy()
        k = int(k)
        if k < 1:
            raise ValueError("k must be >= 1")
        k = min(k, int((fitted > 0).sum()) or len(fitted))
        order = np.argsort(-fitted, kind="stable")[:k]
        theta_full = self.models.loc[self._model_order, "theta"].to_numpy()

        def tau(cols):
            W = self._mask[:, cols]
            Yw = np.where(W, self._Y[:, cols], 0.0)
            acc = Yw.sum(1) / np.maximum(W.sum(1), 1)
            t = stats.kendalltau(acc, theta_full).statistic
            return float(t) if np.isfinite(t) else 0.0

        rng = np.random.default_rng(random_state)
        J = len(fitted)
        rand = np.array([tau(rng.choice(J, size=k, replace=False)) for _ in range(n_random)])
        return {
            "k": k,
            "items": list(items.index[order]),
            "tau_selected": tau(order),
            "tau_random_mean": float(rand.mean()) if rand.size else float("nan"),
            "tau_random_p05": float(np.quantile(rand, 0.05)) if rand.size else float("nan"),
            "info_share": float(fitted[order].sum() / max(fitted.sum(), 1e-12)),
        }

    # ------------------------------------------------------------------ #
    def summary(self) -> str:
        st = self.items["status"].value_counts()
        lines = [
            f"IRT ({self.model}) audit: {self.n_models} models x {self.n_items} items "
            f"({self.n_fitted_items} informative)",
            f"effective items {self.effective_items:.1f}; "
            + ", ".join(f"{k}={v}" for k, v in st.items()),
        ]
        top = self.models.head(5)
        for m, r in top.iterrows():
            lines.append(
                f"  {m}: acc {r['accuracy']:.3f} theta {r['theta']:+.2f} "
                f"[{r['theta_lo']:+.2f}, {r['theta_hi']:+.2f}] rank {r['rank_lo']:.0f}-"
                f"{r['rank_hi']:.0f}"
            )
        if len(self.flips):
            lines.append(f"  {len(self.flips)} accuracy/ability ranking flip(s)")
        for f in self.findings:
            lines.append(f"[{f.severity.name}] {f.message}")
        return "\n".join(lines)

    def to_markdown(self, max_rows: int = 20) -> str:
        def tbl(df: pd.DataFrame) -> str:
            df = df.head(max_rows)
            cols = [str(df.index.name or "")] + [str(c) for c in df.columns]
            out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
            for idx, row in df.iterrows():
                vals = [str(idx)]
                for v in row:
                    vals.append(f"{v:.3g}" if isinstance(v, float) else str(v))
                out.append("| " + " | ".join(vals) + " |")
            return "\n".join(out)

        parts = [f"## IRT audit ({self.model})", "", self.summary().split("\n")[1], ""]
        parts += ["### Findings", ""] + [
            f"- **{f.severity.name}** {f.message}" for f in self.findings
        ]
        mcols = ["accuracy", "theta", "theta_lo", "theta_hi", "rank_lo", "rank_hi", "outfit"]
        parts += ["", "### Models", "", tbl(self.models[mcols])]
        bad = self.items[self.items["status"] != "ok"]
        if len(bad):
            icols = ["p_correct", "item_rest_r", "difficulty", "discrimination", "status"]
            parts += ["", "### Flagged items", "", tbl(bad[icols])]
        parts += ["", "### Held-out cells", "", tbl(self.heldout)]
        return "\n".join(parts) + "\n"

    def to_dict(self) -> dict[str, Any]:
        def clean(df: pd.DataFrame) -> list[dict]:
            d = df.reset_index().astype(object).where(df.reset_index().notna(), None)
            return d.to_dict(orient="records")

        return {
            "model": self.model,
            "n_models": self.n_models,
            "n_items": self.n_items,
            "n_fitted_items": self.n_fitted_items,
            "effective_items": self.effective_items,
            "models": clean(self.models),
            "items": clean(self.items),
            "flips": clean(self.flips),
            "heldout": clean(self.heldout),
            "findings": [f.to_dict() for f in self.findings],
        }


# --------------------------------------------------------------------------- #
# evaluator
# --------------------------------------------------------------------------- #
class IRTEval:
    """Audit a benchmark with item response theory.

    Parameters
    ----------
    model : {"2pl", "rasch"}
        IRT model used for the report (both are scored in the held-out check).
    n_boot : int
        Item-bootstrap replicates for ability/accuracy CIs and rank ranges.
    alpha : float
        Significance level (BH q for negative discrimination; CI level 1-alpha).
    holdout : float
        Share of observed cells masked for the held-out check (0 disables it).
    misfit_threshold : float
        Outfit mean-square above which an item or model is flagged.
    prior_sd_theta, prior_sd_b, prior_sd_a : float
        Prior scales of the joint MAP fit.
    random_state : int, optional
        Seed for bootstrap and held-out masking.
    """

    def __init__(
        self,
        model: str = "2pl",
        n_boot: int = 200,
        alpha: float = 0.05,
        holdout: float = 0.1,
        misfit_threshold: float = 2.0,
        prior_sd_theta: float = 1.0,
        prior_sd_b: float = 3.0,
        prior_sd_a: float = 1.0,
        random_state: int | None = 0,
    ) -> None:
        if model not in ("rasch", "2pl"):
            raise ValueError("model must be 'rasch' or '2pl'")
        if not 0 <= holdout < 0.5:
            raise ValueError("holdout must be in [0, 0.5)")
        self.model = model
        self.n_boot = int(n_boot)
        self.alpha = float(alpha)
        self.holdout = float(holdout)
        self.misfit_threshold = float(misfit_threshold)
        self.priors = dict(
            prior_sd_theta=prior_sd_theta, prior_sd_b=prior_sd_b, prior_sd_a=prior_sd_a
        )
        self.random_state = random_state

    # ------------------------------------------------------------------ #
    @staticmethod
    def _to_matrix(
        data: Any, model_col: str | None, item_col: str | None, correct_col: str | None
    ) -> pd.DataFrame:
        if isinstance(data, pd.DataFrame) and model_col is not None:
            if item_col is None or correct_col is None:
                raise ValueError("long input needs model_col, item_col and correct_col")
            for c in (model_col, item_col, correct_col):
                if c not in data.columns:
                    raise KeyError(f"column {c!r} not found")
            if data.duplicated([model_col, item_col]).any():
                raise ValueError("duplicate (model, item) rows in long input")
            wide = data.pivot(index=model_col, columns=item_col, values=correct_col)
        elif isinstance(data, pd.DataFrame):
            wide = data.copy()
        else:
            arr = np.asarray(data)
            if arr.ndim != 2:
                raise ValueError("expected a 2-D models x items matrix")
            wide = pd.DataFrame(arr)
            wide.index = [f"model_{i}" for i in range(arr.shape[0])]
        wide = wide.apply(pd.to_numeric, errors="coerce").astype(float)
        vals = wide.to_numpy()
        ok = np.isfinite(vals)
        if not np.isin(vals[ok], (0.0, 1.0)).all():
            raise ValueError("correctness values must be 0/1 (or bool); use NaN for missing")
        if wide.index.has_duplicates or wide.columns.has_duplicates:
            raise ValueError("duplicate model or item labels")
        return wide

    def fit(
        self,
        data: Any,
        model_col: str | None = None,
        item_col: str | None = None,
        correct_col: str | None = None,
    ) -> IRTReport:
        """Fit and audit.

        Parameters
        ----------
        data : DataFrame or array
            Wide ``models x items`` 0/1 matrix (NaN = not evaluated), or a long
            DataFrame with ``model_col``, ``item_col`` and ``correct_col``.
        """
        wide = self._to_matrix(data, model_col, item_col, correct_col)
        Y = wide.to_numpy()
        mask = np.isfinite(Y)
        Y = np.where(mask, Y, 0.0)
        M, J = Y.shape
        if M < 2 or J < 2:
            raise ValueError("need at least 2 models and 2 items")
        rng = np.random.default_rng(self.random_state)

        n_obs = mask.sum(0)
        n_cor = (Y * mask).sum(0)
        all_c = (n_obs > 0) & (n_cor == n_obs)
        all_w = (n_obs > 0) & (n_cor == 0)
        live = (n_obs >= 2) & ~all_c & ~all_w
        if live.sum() < 2:
            raise ValueError("fewer than 2 items separate the models (all correct/all wrong)")
        Yl, Ml = Y[:, live], mask[:, live]

        fit = fit_irt(Yl, Ml, model=self.model, **self.priors)
        theta, b, a, p = fit["theta"], fit["b"], fit["a"], fit["p"]

        # ---- item statistics ------------------------------------------ #
        r_all, p_all = item_rest_correlation(Y, mask)
        q_all = bh_qvalues(np.where(live, p_all, np.nan))
        Wl = Ml.astype(float)
        resid2 = Wl * (Yl - p) ** 2
        var = np.clip(p * (1 - p), 1e-9, None)
        with np.errstate(invalid="ignore", divide="ignore"):
            item_out = (resid2 / var).sum(0) / Wl.sum(0)
            item_in = resid2.sum(0) / (Wl * var).sum(0)
            model_out = (resid2 / var).sum(1) / Wl.sum(1)
            model_in = resid2.sum(1) / (Wl * var).sum(1)
        info_m = _info(theta, b, a).mean(0)

        def full(v, fill=np.nan):
            out = np.full(J, fill, dtype=float)
            out[live] = v
            return out

        info_full = full(info_m, 0.0)
        items = pd.DataFrame(
            {
                "n_obs": n_obs.astype(int),
                "p_correct": np.where(n_obs > 0, n_cor / np.maximum(n_obs, 1), np.nan),
                "item_rest_r": r_all,
                "item_rest_p": p_all,
                "item_rest_q": q_all,
                "difficulty": full(b),
                "discrimination": full(a),
                "info_at_models": info_full,
                "info_share": info_full / max(info_full.sum(), 1e-12),
                "infit": full(item_in),
                "outfit": full(item_out),
            },
            index=pd.Index(wide.columns, name="item"),
        )
        neg = live & (np.nan_to_num(r_all) < 0) & (np.nan_to_num(q_all, nan=1.0) < self.alpha)
        if self.model == "2pl":
            neg &= full(a, 0.0) < 0
        status = np.full(J, "ok", dtype=object)
        status[np.nan_to_num(items["outfit"].to_numpy()) > self.misfit_threshold] = "misfit"
        status[neg] = "negative_discrimination"
        status[all_c] = "all_correct"
        status[all_w] = "all_wrong"
        status[n_obs < 2] = "too_few_obs"
        items["status"] = status

        # ---- bootstrap over items ------------------------------------- #
        acc = (Y * mask).sum(1) / np.maximum(mask.sum(1), 1)
        live_idx = np.flatnonzero(live)
        all_idx = np.arange(J)
        Bt = np.full((self.n_boot, M), np.nan)
        Ba = np.full((self.n_boot, M), np.nan)
        for bi in range(self.n_boot):
            cols = rng.choice(live_idx, size=live_idx.size, replace=True)
            init = {"theta": theta, "b": b[np.searchsorted(live_idx, cols)]}
            init["a"] = a[np.searchsorted(live_idx, cols)]
            fb = fit_irt(Y[:, cols], mask[:, cols], model=self.model, init=init, **self.priors)
            Bt[bi] = fb["theta"]
            ca = rng.choice(all_idx, size=J, replace=True)
            Ba[bi] = (Y[:, ca] * mask[:, ca]).sum(1) / np.maximum(mask[:, ca].sum(1), 1)
        lo, hi = 100 * self.alpha / 2, 100 * (1 - self.alpha / 2)
        if self.n_boot:
            ranks_b = np.vstack([_ranks_desc(t) for t in Bt])
            t_lo, t_hi = np.percentile(Bt, [lo, hi], axis=0)
            a_lo, a_hi = np.percentile(Ba, [lo, hi], axis=0)
            r_lo, r_hi = np.percentile(ranks_b, [lo, hi], axis=0)
            p_order = (Bt[:, :, None] > Bt[:, None, :]).mean(0)
        else:
            t_lo = t_hi = a_lo = a_hi = r_lo = r_hi = np.full(M, np.nan)
            p_order = np.full((M, M), np.nan)

        names = list(wide.index)
        models = pd.DataFrame(
            {
                "n_items": mask.sum(1).astype(int),
                "accuracy": acc,
                "accuracy_lo": a_lo,
                "accuracy_hi": a_hi,
                "theta": theta,
                "theta_se": fit["theta_se"],
                "theta_lo": t_lo,
                "theta_hi": t_hi,
                "rank_accuracy": _ranks_desc(acc),
                "rank_theta": _ranks_desc(theta),
                "rank_lo": np.floor(r_lo),
                "rank_hi": np.ceil(r_hi),
                "infit": model_in,
                "outfit": model_out,
            },
            index=pd.Index(names, name="model"),
        )
        models["aberrant"] = models["outfit"] > self.misfit_threshold
        order = np.argsort(-theta, kind="stable")
        p_next = np.full(M, np.nan)
        for k in range(M - 1):
            p_next[order[k]] = p_order[order[k], order[k + 1]]
        models["p_above_next"] = p_next
        p_order_df = pd.DataFrame(p_order, index=names, columns=names)
        models = models.iloc[order]

        # ---- ranking flips -------------------------------------------- #
        rows = []
        for i in range(M):
            for k in range(M):
                if acc[i] > acc[k] + 1e-12 and theta[i] < theta[k] - 1e-9:
                    rows.append(
                        {
                            "higher_accuracy": names[i],
                            "higher_theta": names[k],
                            "accuracy_diff": acc[i] - acc[k],
                            "theta_diff": theta[k] - theta[i],
                            "p_theta_order": p_order[k, i],
                        }
                    )
        flips = pd.DataFrame(
            rows,
            columns=[
                "higher_accuracy",
                "higher_theta",
                "accuracy_diff",
                "theta_diff",
                "p_theta_order",
            ],
        )

        # ---- information ---------------------------------------------- #
        grid = np.linspace(theta.min() - 1.5, theta.max() + 1.5, 61)
        tinfo = _info(grid, b, a).sum(1)
        information = pd.DataFrame(
            {"theta": grid, "information": tinfo, "se": 1 / np.sqrt(tinfo + 1e-12)}
        )
        eff = float(info_m.sum() ** 2 / max((info_m**2).sum(), 1e-12))

        heldout = self._heldout(Yl, Ml, rng)

        report = IRTReport(
            model=self.model,
            n_models=M,
            n_items=J,
            n_fitted_items=int(live.sum()),
            models=models,
            items=items,
            flips=flips,
            information=information,
            heldout=heldout,
            effective_items=eff,
            p_order=p_order_df,
            _Y=Y,
            _mask=mask,
            _model_order=names,
        )
        report.findings = self._findings(report)
        return report

    # ------------------------------------------------------------------ #
    def _heldout(self, Y: np.ndarray, mask: np.ndarray, rng) -> pd.DataFrame:
        cols = ["log_loss", "brier", "n_cells"]
        if self.holdout <= 0:
            return pd.DataFrame(columns=cols)
        obs = np.argwhere(mask)
        n_out = int(round(self.holdout * len(obs)))
        if n_out < 10:
            return pd.DataFrame(columns=cols)
        pick = obs[rng.choice(len(obs), size=n_out, replace=False)]
        train = mask.copy()
        train[pick[:, 0], pick[:, 1]] = False
        y = Y[pick[:, 0], pick[:, 1]]
        W = train.astype(float)
        Yw = np.where(train, Y, 0.0)
        preds = {}
        for m in ("rasch", "2pl"):
            f = fit_irt(Y, train, model=m, **self.priors)
            preds[m] = f["p"][pick[:, 0], pick[:, 1]]
        pj = (Yw.sum(0) + 0.5) / (W.sum(0) + 1.0)
        pi = (Yw.sum(1) + 0.5) / (W.sum(1) + 1.0)
        preds["item_mean"] = pj[pick[:, 1]]
        preds["model_mean"] = pi[pick[:, 0]]
        out = pd.DataFrame(
            {
                k: {
                    "log_loss": _logloss(y, v),
                    "brier": float(np.mean((v - y) ** 2)),
                    "n_cells": int(n_out),
                }
                for k, v in preds.items()
            }
        ).T
        out.index.name = "predictor"
        return out.astype({"log_loss": float, "brier": float, "n_cells": int})

    # ------------------------------------------------------------------ #
    def _findings(self, r: IRTReport) -> list[Finding]:
        out: list[Finding] = []
        it = r.items
        st = it["status"]
        if r.n_models < 5:
            out.append(
                Finding(
                    _CHECK,
                    Severity.WARN,
                    f"only {r.n_models} models: item difficulty/discrimination are barely "
                    "identified; treat item flags as leads, not verdicts",
                    detail={"n_models": r.n_models},
                )
            )
        n_ac = int((st == "all_correct").sum())
        if n_ac:
            out.append(
                Finding(
                    _CHECK,
                    Severity.WARN if n_ac / r.n_items >= 0.2 else Severity.INFO,
                    f"{n_ac} of {r.n_items} items ({n_ac / r.n_items:.0%}) are answered "
                    "correctly by every model and cannot separate them",
                    detail={"items": [str(x) for x in it.index[st == "all_correct"][:50]]},
                )
            )
        n_aw = int((st == "all_wrong").sum())
        if n_aw:
            out.append(
                Finding(
                    _CHECK,
                    Severity.WARN,
                    f"{n_aw} item(s) no model gets right -- check for broken answer keys or "
                    "impossible items",
                    detail={"items": [str(x) for x in it.index[st == "all_wrong"][:50]]},
                )
            )
        negs = it[st == "negative_discrimination"].sort_values("item_rest_r")
        if len(negs):
            out.append(
                Finding(
                    _CHECK,
                    Severity.WARN,
                    f"{len(negs)} item(s) are answered correctly more often by weaker models "
                    f"(item-rest r < 0, BH q < {self.alpha:g}) -- likely mislabeled",
                    detail={
                        "items": [str(x) for x in negs.index[:50]],
                        "item_rest_r": negs["item_rest_r"].round(3).tolist()[:50],
                    },
                )
            )
        mis = it[st == "misfit"]
        if len(mis):
            out.append(
                Finding(
                    _CHECK,
                    Severity.INFO,
                    f"{len(mis)} item(s) misfit the {r.model} model (outfit > "
                    f"{self.misfit_threshold:g}): surprising right/wrong patterns",
                    detail={"items": [str(x) for x in mis.index[:50]]},
                )
            )
        ab = r.models[r.models["aberrant"]]
        if len(ab):
            out.append(
                Finding(
                    _CHECK,
                    Severity.WARN,
                    f"aberrant response pattern for {', '.join(map(str, ab.index[:8]))} "
                    f"(outfit > {self.misfit_threshold:g}): solves hard items while missing easy "
                    "ones -- check for contamination or a broken harness",
                    detail={"models": [str(x) for x in ab.index], "outfit": ab["outfit"].tolist()},
                )
            )
        if r.n_fitted_items and r.effective_items < 0.25 * r.n_fitted_items:
            out.append(
                Finding(
                    _CHECK,
                    Severity.INFO,
                    f"effective benchmark size is {r.effective_items:.0f} of "
                    f"{r.n_fitted_items} informative items: most items sit far from the "
                    "models' abilities",
                    detail={"effective_items": r.effective_items},
                )
            )
        if len(r.flips):
            f0 = r.flips.iloc[0]
            out.append(
                Finding(
                    _CHECK,
                    Severity.INFO,
                    f"{len(r.flips)} pair(s) ranked differently by accuracy and by ability, e.g. "
                    f"{f0['higher_accuracy']} has higher accuracy but {f0['higher_theta']} "
                    "higher ability",
                    detail={"pairs": r.flips.head(20).to_dict(orient="records")},
                )
            )
        m = r.models
        if len(m) >= 2 and np.isfinite(m["p_above_next"].iloc[0]):
            p0 = float(m["p_above_next"].iloc[0])
            if p0 < 1 - self.alpha:
                out.append(
                    Finding(
                        _CHECK,
                        Severity.INFO,
                        f"top model {m.index[0]} is ahead of {m.index[1]} in only {p0:.0%} of "
                        "item bootstraps -- the lead is not established",
                        detail={"p_above_next": p0},
                    )
                )
        h = r.heldout
        if len(h) and {"rasch", "2pl", "item_mean"} <= set(h.index):
            best_irt = min(h.at["rasch", "log_loss"], h.at["2pl", "log_loss"])
            if best_irt >= h.at["item_mean", "log_loss"]:
                out.append(
                    Finding(
                        _CHECK,
                        Severity.WARN,
                        "IRT does not predict held-out cells better than item difficulty "
                        "alone: model abilities carry little signal on this benchmark",
                        detail=h["log_loss"].to_dict(),
                    )
                )
            elif r.model == "2pl" and h.at["2pl", "log_loss"] > h.at["rasch", "log_loss"]:
                out.append(
                    Finding(
                        _CHECK,
                        Severity.INFO,
                        "2PL predicts held-out cells worse than Rasch; prefer model='rasch'",
                        detail=h["log_loss"].to_dict(),
                    )
                )
        return out
