"""``ml_xray.offpolicy`` -- off-policy evaluation of a new decision policy.

A recommender, ranker or pricing model that *chooses actions* is usually
evaluated on logs collected under the policy it is meant to replace. Those logs
only show the reward of the action that was actually taken, so the new policy's
value has to be estimated by reweighting -- and the estimate is only as good as
the logged propensities and the overlap between the two policies.
:class:`OffPolicyEval` takes the logs you already have (logged action, reward,
logging propensity) plus the new policy's action probabilities, and optionally
a reward model's predictions for every action, and reports:

* **Value estimates** -- the logging policy's observed mean reward, the direct
  method (DM, reward model only), IPS, self-normalised IPS (SNIPS), clipped IPS,
  doubly robust (DR) and self-normalised DR. Every estimate gets a percentile
  **bootstrap CI** (row resampling), and its **lift over the logging policy**
  gets a paired bootstrap CI and two-sided p-value.
* **Importance-weight diagnostics** -- mean weight with a CI (it must be ~1 when
  the propensities are right and the new policy stays inside the logging
  policy's support), effective sample size (Kish ESS) and its share of rows,
  max weight, the share of total weight carried by the top 1% of rows, and the
  **Pareto k-hat** tail index of the weights (Zhang-Stephens fit as in PSIS:
  above 0.7 the IPS variance is effectively infinite and its CI can't be
  trusted).
* **Support** (with ``logging_proba``) -- per row, the target probability mass
  on actions the logging policy never takes; IPS silently drops that mass.
* **Reward model** (with ``reward_hat``) -- mean residual on the logged actions
  with a CI, and whether DM and DR disagree (the DM is biased when they do).
* **Per action** -- logged count, logging vs target probability mass, mean
  weight, logged mean reward and the action's share of the IPS estimate.
* **Per group** (with ``groups``) -- logged value, recommended estimate, lift,
  CI and ESS per segment, so a policy that wins on average but loses for one
  segment is visible.
* **Findings** -- low ESS, heavy-tailed weights, weights not averaging one,
  support gaps, tiny propensities, a biased reward model, estimator
  disagreement, and a significant win or loss vs the logging policy (overall
  and per group).

The *recommended* estimator is DR when ``reward_hat`` is given and SNIPS
otherwise. The module only *evaluates* logged decisions; it never fits a
reward model or a policy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["OffPolicyEval", "OffPolicyReport", "pareto_khat", "effective_sample_size"]

_ESTIMATORS = ("logged", "dm", "ips", "snips", "clipped_ips", "dr", "sndr")


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish effective sample size ``(sum w)^2 / sum w^2``."""
    w = np.asarray(weights, dtype=float)
    s2 = float((w * w).sum())
    return float(w.sum() ** 2 / s2) if s2 > 0 else 0.0


def pareto_khat(weights: np.ndarray) -> float:
    """Generalised-Pareto shape of the largest weights (PSIS diagnostic).

    Fits a GPD to the exceedances of the ``M = min(n/5, 3*sqrt(n))`` largest
    weights over the next-largest one using the Zhang & Stephens (2009)
    estimator with the weak prior used by PSIS (Vehtari et al.). ``k < 0.5``:
    finite variance; ``0.5-0.7``: slow convergence; ``> 0.7``: the importance
    sampling estimate is unreliable. Returns ``nan`` when fewer than 5 distinct
    exceedances are available (e.g. constant weights).
    """
    w = np.sort(np.asarray(weights, dtype=float))
    w = w[np.isfinite(w)]
    n = w.size
    if n < 10:
        return float("nan")
    m = int(min(0.2 * n, 3 * np.sqrt(n)))
    if m < 5:
        return float("nan")
    x = w[-m:] - w[-m - 1]
    x = x[x > 0]
    if x.size < 5 or np.unique(x).size < 5:
        return float("nan")
    return _gpd_shape(np.sort(x))


def _gpd_shape(x: np.ndarray) -> float:
    n = x.size
    prior_bs, prior_k = 3.0, 10.0
    m_est = 30 + int(np.sqrt(n))
    b = 1.0 - np.sqrt(m_est / (np.arange(1, m_est + 1, dtype=float) - 0.5))
    b /= prior_bs * x[int(n / 4 + 0.5) - 1]
    b += 1.0 / x[-1]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        k = np.log1p(-b[:, None] * x).mean(axis=1)
        len_scale = n * (np.log(-(b / k)) - k - 1.0)
        weights = 1.0 / np.exp(len_scale - len_scale[:, None]).sum(axis=1)
    ok = np.isfinite(weights) & (weights >= 10 * np.finfo(float).eps)
    if not ok.any():
        return float("nan")
    weights = weights[ok] / weights[ok].sum()
    b_post = float((b[ok] * weights).sum())
    k_post = float(np.log1p(-b_post * x).mean())
    return float((n * k_post + prior_k * 0.5) / (n + prior_k))


@dataclass
class OffPolicyReport:
    """Result of :meth:`OffPolicyEval.report`."""

    summary: dict[str, Any]
    estimates: pd.DataFrame
    weights: dict[str, Any]
    by_action: pd.DataFrame
    by_group: pd.DataFrame | None
    findings: list[dict[str, Any]] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        """Findings as a DataFrame (one row per finding)."""
        cols = ["kind", "severity", "subject", "value", "message"]
        return pd.DataFrame([{c: f.get(c) for c in cols} for f in self.findings], columns=cols)

    def to_markdown(self) -> str:
        s, w = self.summary, self.weights
        lines = [
            "## Off-policy evaluation",
            "",
            f"- rows: {s['n']}, actions: {s['n_actions']}, "
            f"recommended estimator: {s['recommended']}",
            f"- weights: mean {_f(w['mean'])} ({_f(w['mean_lo'])}–{_f(w['mean_hi'])}), "
            f"ESS {_f(w['ess'])} ({_f(w['ess_share'])} of rows), max {_f(w['max'])}, "
            f"top-1% share {_f(w['top1_share'])}, Pareto k-hat {_f(w['khat'])}",
        ]
        if s.get("unsupported_mass") is not None:
            lines.append(f"- target mass outside logging support: {_f(s['unsupported_mass'])}")
        lines += [
            "",
            "| estimator | value | CI | lift | lift CI | p (lift) |",
            "|---|---|---|---|---|---|",
        ]
        for name, r in self.estimates.iterrows():
            lines.append(
                f"| {name} | {_f(r['value'])} | {_f(r['lo'])}–{_f(r['hi'])} | "
                f"{_f(r['lift'])} | {_f(r['lift_lo'])}–{_f(r['lift_hi'])} | {_f(r['p_value'])} |"
            )
        cols = [
            c
            for c in ("n_logged", "logging_mass", "target_mass", "mean_weight", "ips_share")
            if c in self.by_action.columns
        ]
        lines += ["", "| action | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for name, r in self.by_action.head(20).to_dict("index").items():
            lines.append(f"| {name} | " + " | ".join(_f(r[c]) for c in cols) + " |")
        if self.by_group is not None:
            lines += [
                "",
                "| group | n | logged | estimate | lift | lift CI | ESS |",
                "|---|---|---|---|---|---|---|",
            ]
            for name, r in self.by_group.head(20).to_dict("index").items():
                lines.append(
                    f"| {name} | {r['n']} | {_f(r['logged'])} | {_f(r['estimate'])} | "
                    f"{_f(r['lift'])} | {_f(r['lift_lo'])}–{_f(r['lift_hi'])} | {_f(r['ess'])} |"
                )
        if self.findings:
            lines += ["", "### Findings", ""]
            lines += [
                f"- **{x['kind']}** ({x['severity']}) — {x['message']}" for x in self.findings
            ]
        return "\n".join(lines) + "\n"


def _f(x: Any) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, (bool, np.bool_, str)):
        return str(x)
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(x):
        return "n/a"
    return str(int(x)) if x.is_integer() and abs(x) >= 2 else f"{x:.4g}"


class OffPolicyEval:
    """Estimate a target policy's value from logs of another policy.

    Parameters
    ----------
    n_bootstrap:
        Bootstrap replicates for CIs and lift p-values (0 disables them).
    alpha:
        CI level is ``1 - alpha``; also the significance level of findings.
    clip:
        Weight cap for clipped IPS. ``"auto"`` (default) uses the 99th
        percentile of the non-zero weights (at least 1); a number caps there.
    support_eps:
        A logging probability at or below this counts as *no support*
        (only used with ``logging_proba``).
    min_propensity:
        Propensities below this are flagged as tiny.
    random_state:
        Seed for the bootstrap.
    """

    def __init__(
        self,
        n_bootstrap: int = 1000,
        alpha: float = 0.05,
        clip: float | str = "auto",
        support_eps: float = 0.0,
        min_propensity: float = 0.01,
        random_state: int | None = 0,
    ) -> None:
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if n_bootstrap < 0:
            raise ValueError("n_bootstrap must be >= 0")
        if not (clip == "auto" or (isinstance(clip, (int, float)) and clip > 0)):
            raise ValueError("clip must be 'auto' or a positive number")
        self.n_bootstrap = int(n_bootstrap)
        self.alpha = float(alpha)
        self.clip = clip
        self.support_eps = float(support_eps)
        self.min_propensity = float(min_propensity)
        self.random_state = random_state
        self._fitted = False

    # ------------------------------------------------------------------ inputs
    def fit(
        self,
        actions: Any,
        rewards: Any,
        propensities: Any = None,
        target_proba: Any = None,
        *,
        target_actions: Any = None,
        logging_proba: Any = None,
        reward_hat: Any = None,
        groups: Any = None,
        action_names: Any = None,
    ) -> OffPolicyEval:
        """Store the logs.

        ``actions`` are the logged actions, ``rewards`` the observed rewards,
        ``propensities`` the logging policy's probability of each logged action
        (or pass the full ``logging_proba`` matrix instead). The target policy
        is either ``target_proba`` (``n x K`` action probabilities) or
        deterministic ``target_actions``. ``reward_hat`` (``n x K``) are a
        reward model's predictions for every action and enable DM/DR.

        Action columns are named by ``action_names``, else by the columns of a
        DataFrame ``target_proba``/``logging_proba``/``reward_hat``, else by
        the sorted logged actions (and target actions); with a matrix input the
        logged actions must then be integers ``0..K-1``.
        """
        a = np.asarray(actions).ravel()
        r = np.asarray(rewards, dtype=float).ravel()
        n = a.size
        if n == 0:
            raise ValueError("no rows")
        if r.size != n:
            raise ValueError("actions and rewards differ in length")
        if not np.isfinite(r).all():
            raise ValueError("rewards must be finite")

        names = None
        if action_names is not None:
            names = list(action_names)
        else:
            for m in (target_proba, logging_proba, reward_hat):
                if isinstance(m, pd.DataFrame):
                    names = list(m.columns)
                    break
        mats = [m for m in (target_proba, logging_proba, reward_hat) if m is not None]
        if names is None:
            if mats:
                k = np.asarray(mats[0]).shape[1] if np.asarray(mats[0]).ndim == 2 else 0
                names = list(range(k))
            else:
                pool = (
                    a
                    if target_actions is None
                    else np.concatenate([a, np.asarray(target_actions).ravel()])
                )
                names = list(pd.unique(np.sort(pool)))
        if len(set(names)) != len(names):
            raise ValueError("action names must be unique")
        index = {v: i for i, v in enumerate(names)}
        k = len(names)
        try:
            codes = np.array([index[v] for v in a.tolist()], dtype=int)
        except KeyError as e:
            raise ValueError(f"logged action {e.args[0]!r} is not a known action") from None

        def mat(x: Any, what: str) -> np.ndarray | None:
            if x is None:
                return None
            if isinstance(x, pd.DataFrame):
                missing = [c for c in names if c not in x.columns]
                if missing:
                    raise ValueError(f"{what} is missing action columns {missing}")
                x = x[names]
            m = np.asarray(x, dtype=float)
            if m.shape != (n, k):
                raise ValueError(f"{what} must have shape ({n}, {k}), got {m.shape}")
            if not np.isfinite(m).all():
                raise ValueError(f"{what} must be finite")
            return m

        pi = mat(target_proba, "target_proba")
        if target_actions is not None:
            if pi is not None:
                raise ValueError("pass target_proba or target_actions, not both")
            ta = np.asarray(target_actions).ravel()
            if ta.size != n:
                raise ValueError("target_actions length differs from actions")
            try:
                tcodes = np.array([index[v] for v in ta.tolist()], dtype=int)
            except KeyError as e:
                raise ValueError(f"target action {e.args[0]!r} is not a known action") from None
            pi = np.zeros((n, k))
            pi[np.arange(n), tcodes] = 1.0
        if pi is None:
            raise ValueError("a target policy is required (target_proba or target_actions)")
        _check_proba(pi, "target_proba")

        mu_full = mat(logging_proba, "logging_proba")
        if mu_full is not None:
            _check_proba(mu_full, "logging_proba")
        if propensities is not None:
            p = np.asarray(propensities, dtype=float).ravel()
            if p.size != n:
                raise ValueError("propensities length differs from actions")
        elif mu_full is not None:
            p = mu_full[np.arange(n), codes]
        else:
            raise ValueError("logging propensities are required (propensities or logging_proba)")
        if not np.isfinite(p).all() or (p <= 0).any() or (p > 1 + 1e-9).any():
            raise ValueError("propensities must be in (0, 1]")

        q = mat(reward_hat, "reward_hat")
        g = None
        if groups is not None:
            g = np.asarray(groups).ravel()
            if g.size != n:
                raise ValueError("groups length differs from actions")

        self.names_, self.codes_, self.rewards_, self.p_ = names, codes, r, p
        self.pi_, self.mu_, self.q_, self.groups_ = pi, mu_full, q, g
        self._fitted = True
        return self

    # ------------------------------------------------------------------ report
    def report(self) -> OffPolicyReport:
        if not self._fitted:
            raise RuntimeError("call fit() first")
        n, k = self.pi_.shape
        rows = np.arange(n)
        r, p, codes = self.rewards_, self.p_, self.codes_
        w = self.pi_[rows, codes] / p
        nz = w[w > 0]
        if self.clip == "auto":
            cap = max(1.0, float(np.quantile(nz, 0.99))) if nz.size else 1.0
        else:
            cap = float(self.clip)
        wc = np.minimum(w, cap)

        cols = {"r": r, "w": w, "wr": w * r, "wcr": wc * r, "w2": w * w}
        if self.q_ is not None:
            q_logged = self.q_[rows, codes]
            cols["dm"] = (self.pi_ * self.q_).sum(axis=1)
            cols["wres"] = w * (r - q_logged)
            cols["res"] = r - q_logged
        names = list(cols)
        M = np.column_stack([cols[c] for c in names])
        pos = {c: i for i, c in enumerate(names)}

        point = _estimates(M.sum(axis=0)[None, :], np.array([n]), pos)
        boot = None
        rng = np.random.default_rng(self.random_state)
        gcodes = glabels = None
        if self.groups_ is not None:
            glabels, gcodes = np.unique(self.groups_.astype(str), return_inverse=True)
        gboot = None
        if self.n_bootstrap:
            sums = np.empty((self.n_bootstrap, M.shape[1]))
            if gcodes is not None:
                ng = glabels.size
                gsums = np.empty((self.n_bootstrap, ng, M.shape[1]))
                gcount = np.empty((self.n_bootstrap, ng))
            for b in range(self.n_bootstrap):
                cnt = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
                sums[b] = cnt @ M
                if gcodes is not None:
                    for j in range(M.shape[1]):
                        gsums[b, :, j] = np.bincount(gcodes, weights=cnt * M[:, j], minlength=ng)
                    gcount[b] = np.bincount(gcodes, weights=cnt, minlength=ng)
            boot = _estimates(sums, np.full(self.n_bootstrap, float(n)), pos)
            if gcodes is not None:
                gboot = (gsums, gcount)

        recommended = "dr" if self.q_ is not None else "snips"
        estimates = self._estimate_table(point, boot)

        # weights
        lo_q, hi_q = self.alpha / 2, 1 - self.alpha / 2
        ess = effective_sample_size(w)
        top = max(1, int(np.ceil(0.01 * n)))
        wsum = w.sum()
        weights = {
            "mean": float(w.mean()),
            "mean_lo": float(np.quantile(boot["w_mean"], lo_q)) if boot else float("nan"),
            "mean_hi": float(np.quantile(boot["w_mean"], hi_q)) if boot else float("nan"),
            "ess": ess,
            "ess_share": ess / n,
            "max": float(w.max()),
            "top1_share": float(np.sort(w)[-top:].sum() / wsum) if wsum > 0 else float("nan"),
            "khat": pareto_khat(w),
            "zero_share": float((w == 0).mean()),
            "clip": cap,
            "clipped_share": float((w > cap).mean()),
            "min_propensity": float(p.min()),
            "tiny_propensity_share": float((p < self.min_propensity).mean()),
        }

        unsupported = None
        if self.mu_ is not None:
            unsup_row = (self.pi_ * (self.mu_ <= self.support_eps)).sum(axis=1)
            unsupported = float(unsup_row.mean())

        reward_model = None
        if self.q_ is not None:
            res = cols["res"]
            reward_model = {
                "mean_residual": float(res.mean()),
                "lo": float(np.quantile(boot["res_mean"], lo_q)) if boot else float("nan"),
                "hi": float(np.quantile(boot["res_mean"], hi_q)) if boot else float("nan"),
                "rmse": float(np.sqrt((res * res).mean())),
            }
            if boot:
                d = boot["dr"] - boot["dm"]
                reward_model["dr_minus_dm"] = float(point["dr"][0] - point["dm"][0])
                reward_model["dr_minus_dm_lo"] = float(np.quantile(d, lo_q))
                reward_model["dr_minus_dm_hi"] = float(np.quantile(d, hi_q))

        by_action = self._by_action(w, cols)
        by_group = None
        if gcodes is not None:
            by_group = self._by_group(M, pos, gcodes, glabels, gboot, recommended, w)

        summary = {
            "n": int(n),
            "n_actions": int(k),
            "recommended": recommended,
            "value": float(estimates.loc[recommended, "value"]),
            "lift": float(estimates.loc[recommended, "lift"]),
            "lift_lo": float(estimates.loc[recommended, "lift_lo"]),
            "lift_hi": float(estimates.loc[recommended, "lift_hi"]),
            "p_value": float(estimates.loc[recommended, "p_value"]),
            "match_rate": float(self.pi_[rows, codes].mean()),
            "unsupported_mass": unsupported,
            "reward_model": reward_model,
        }
        findings = self._findings(summary, estimates, weights, by_group)
        return OffPolicyReport(summary, estimates, weights, by_action, by_group, findings)

    def _estimate_table(
        self, point: dict[str, np.ndarray], boot: dict[str, np.ndarray] | None
    ) -> pd.DataFrame:
        lo_q, hi_q = self.alpha / 2, 1 - self.alpha / 2
        out = []
        for name in _ESTIMATORS:
            if name not in point:
                continue
            v = float(point[name][0])
            row = {"estimator": name, "value": v, "lift": v - float(point["logged"][0])}
            if boot is not None:
                b = boot[name]
                d = b - boot["logged"]
                row.update(
                    se=float(b.std(ddof=1)) if b.size > 1 else float("nan"),
                    lo=float(np.quantile(b, lo_q)),
                    hi=float(np.quantile(b, hi_q)),
                    lift_lo=float(np.quantile(d, lo_q)),
                    lift_hi=float(np.quantile(d, hi_q)),
                    p_value=(float("nan") if name == "logged" else _two_sided_p(d)),
                )
            else:
                row.update(
                    se=float("nan"),
                    lo=float("nan"),
                    hi=float("nan"),
                    lift_lo=float("nan"),
                    lift_hi=float("nan"),
                    p_value=float("nan"),
                )
            out.append(row)
        return pd.DataFrame(out).set_index("estimator")

    def _by_action(self, w: np.ndarray, cols: dict[str, np.ndarray]) -> pd.DataFrame:
        n, k = self.pi_.shape
        codes = self.codes_
        cnt = np.bincount(codes, minlength=k)
        wr = cols["wr"]
        ips_total = wr.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            df = pd.DataFrame(
                {
                    "n_logged": cnt,
                    "logged_share": cnt / n,
                    "logging_mass": (self.mu_.mean(axis=0) if self.mu_ is not None else cnt / n),
                    "target_mass": self.pi_.mean(axis=0),
                    "mean_weight": np.bincount(codes, weights=w, minlength=k) / np.maximum(cnt, 1),
                    "logged_reward": np.where(
                        cnt > 0,
                        np.bincount(codes, weights=self.rewards_, minlength=k) / np.maximum(cnt, 1),
                        np.nan,
                    ),
                    "ips_share": (
                        np.bincount(codes, weights=wr, minlength=k) / ips_total
                        if ips_total != 0
                        else np.full(k, np.nan)
                    ),
                },
                index=pd.Index(self.names_, name="action"),
            )
        df.loc[df["n_logged"] == 0, "mean_weight"] = np.nan
        if self.q_ is not None:
            df["predicted_reward"] = self.q_.mean(axis=0)
        return df.sort_values("target_mass", ascending=False)

    def _by_group(
        self,
        M: np.ndarray,
        pos: dict[str, int],
        gcodes: np.ndarray,
        glabels: np.ndarray,
        gboot: tuple[np.ndarray, np.ndarray] | None,
        rec: str,
        w: np.ndarray,
    ) -> pd.DataFrame:
        ng = glabels.size
        sums = np.stack(
            [np.bincount(gcodes, weights=M[:, j], minlength=ng) for j in range(M.shape[1])],
            axis=1,
        )
        cnt = np.bincount(gcodes, minlength=ng).astype(float)
        pt = _estimates(sums, cnt, pos)
        df = pd.DataFrame(
            {
                "n": cnt.astype(int),
                "logged": pt["logged"],
                "estimate": pt[rec],
                "lift": pt[rec] - pt["logged"],
            },
            index=pd.Index(glabels, name="group"),
        )
        df["ess"] = [effective_sample_size(w[gcodes == j]) for j in range(ng)]
        df["ess_share"] = df["ess"] / df["n"]
        lo_q, hi_q = self.alpha / 2, 1 - self.alpha / 2
        if gboot is not None:
            gs, gc = gboot
            B = gs.shape[0]
            bt = _estimates(gs.reshape(B * ng, -1), gc.reshape(-1), pos)
            d = (bt[rec] - bt["logged"]).reshape(B, ng)
            with np.errstate(invalid="ignore"):
                df["lift_lo"] = np.nanquantile(d, lo_q, axis=0)
                df["lift_hi"] = np.nanquantile(d, hi_q, axis=0)
            df["p_value"] = [_two_sided_p(d[:, j]) for j in range(ng)]
        else:
            df["lift_lo"] = df["lift_hi"] = df["p_value"] = np.nan
        return df.sort_values("lift")

    # ---------------------------------------------------------------- findings
    def _findings(
        self,
        summary: dict[str, Any],
        est: pd.DataFrame,
        wd: dict[str, Any],
        by_group: pd.DataFrame | None,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []

        def add(kind: str, severity: str, subject: Any, value: float, message: str) -> None:
            out.append(
                {
                    "kind": kind,
                    "severity": severity,
                    "subject": subject,
                    "value": float(value),
                    "message": message,
                }
            )

        n = summary["n"]
        if wd["ess_share"] < 0.01:
            add(
                "low_ess",
                "error",
                None,
                wd["ess_share"],
                f"effective sample size is {wd['ess']:.0f} of {n} rows "
                f"({wd['ess_share']:.2%}); the target policy is far from the logging policy",
            )
        elif wd["ess_share"] < 0.1:
            add(
                "low_ess",
                "warn",
                None,
                wd["ess_share"],
                f"effective sample size is {wd['ess']:.0f} of {n} rows ({wd['ess_share']:.1%})",
            )
        kh = wd["khat"]
        if np.isfinite(kh) and kh > 0.5:
            add(
                "heavy_tailed_weights",
                "error" if kh > 0.7 else "warn",
                None,
                kh,
                f"importance weights have Pareto k-hat {kh:.2f}"
                + (
                    " (> 0.7: IPS variance is effectively infinite; trust DR/SNIPS or clip)"
                    if kh > 0.7
                    else " (0.5-0.7: IPS converges slowly)"
                ),
            )
        lo, hi = wd["mean_lo"], wd["mean_hi"]
        if np.isfinite(lo) and (lo > 1 or hi < 1):
            add(
                "weights_not_unit_mean",
                "warn",
                None,
                wd["mean"],
                f"importance weights average {wd['mean']:.3f} (CI {lo:.3f}–{hi:.3f}), not 1: "
                "logged propensities are miscalibrated or the target policy leaves the "
                "logging support; IPS is biased, SNIPS rescales",
            )
        um = summary["unsupported_mass"]
        if um is not None and um > 0.01:
            add(
                "support_gap",
                "error" if um > 0.1 else "warn",
                None,
                um,
                f"{um:.1%} of the target policy's probability mass is on actions the logging "
                "policy never takes; no estimator except DM can see their reward",
            )
        if wd["tiny_propensity_share"] > 0:
            add(
                "tiny_propensities",
                "warn",
                None,
                wd["tiny_propensity_share"],
                f"{wd['tiny_propensity_share']:.2%} of logged propensities are below "
                f"{self.min_propensity:g} (min {wd['min_propensity']:.2g}); "
                "check for unlogged or floored propensities",
            )
        rm = summary["reward_model"]
        if rm is not None and np.isfinite(rm.get("lo", np.nan)):
            if rm["lo"] > 0 or rm["hi"] < 0:
                add(
                    "reward_model_bias",
                    "warn",
                    None,
                    rm["mean_residual"],
                    f"reward model is biased on logged actions: mean residual "
                    f"{rm['mean_residual']:.4g} (CI {rm['lo']:.4g}–{rm['hi']:.4g})",
                )
            if "dr_minus_dm_lo" in rm and (rm["dr_minus_dm_lo"] > 0 or rm["dr_minus_dm_hi"] < 0):
                add(
                    "dm_dr_disagree",
                    "warn",
                    "dm",
                    rm["dr_minus_dm"],
                    f"DR and DM differ by {rm['dr_minus_dm']:.4g} (CI {rm['dr_minus_dm_lo']:.4g}"
                    f"–{rm['dr_minus_dm_hi']:.4g}); the direct method inherits the reward "
                    "model's bias",
                )
        rec = summary["recommended"]
        if np.isfinite(summary["p_value"]):
            lift = summary["lift"]
            if summary["p_value"] <= self.alpha:
                add(
                    "policy_wins" if lift > 0 else "policy_loses",
                    "info" if lift > 0 else "warn",
                    rec,
                    lift,
                    f"{rec.upper()} estimates the target policy at {summary['value']:.4g}, "
                    f"{'+' if lift > 0 else ''}{lift:.4g} vs logged (CI "
                    f"{summary['lift_lo']:.4g}–{summary['lift_hi']:.4g}, "
                    f"p={summary['p_value']:.3g})",
                )
            else:
                add(
                    "no_detectable_lift",
                    "info",
                    rec,
                    lift,
                    f"lift vs logging policy {lift:.4g} is not significant (CI "
                    f"{summary['lift_lo']:.4g}–{summary['lift_hi']:.4g})",
                )
        if by_group is not None and np.isfinite(summary["p_value"]):
            for name, r in by_group.iterrows():
                if (
                    np.isfinite(r["p_value"])
                    and r["p_value"] <= self.alpha
                    and r["lift"] < 0
                    and not (summary["lift"] < 0 and summary["p_value"] <= self.alpha)
                ):
                    add(
                        "group_loses",
                        "warn",
                        name,
                        r["lift"],
                        f"group {name} (n={r['n']}) loses {r['lift']:.4g} under the target "
                        f"policy (CI {r['lift_lo']:.4g}–{r['lift_hi']:.4g})",
                    )
        rank = {"error": 0, "warn": 1, "info": 2}
        out.sort(key=lambda x: rank[x["severity"]])
        return out


def _check_proba(m: np.ndarray, what: str) -> None:
    if (m < -1e-12).any():
        raise ValueError(f"{what} must be non-negative")
    if not np.allclose(m.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError(f"{what} rows must sum to 1")


def _two_sided_p(d: np.ndarray) -> float:
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan")
    b = d.size
    lo = ((d <= 0).sum() + 1) / (b + 1)
    hi = ((d >= 0).sum() + 1) / (b + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def _estimates(sums: np.ndarray, n: np.ndarray, pos: dict[str, int]) -> dict[str, np.ndarray]:
    """All estimators from column sums (rows = replicates or groups)."""

    def s(c: str) -> np.ndarray:
        return sums[:, pos[c]]

    with np.errstate(invalid="ignore", divide="ignore"):
        nn = np.where(n > 0, n, np.nan)
        sw = s("w")
        out = {
            "logged": s("r") / nn,
            "ips": s("wr") / nn,
            "snips": np.where(sw > 0, s("wr") / np.where(sw > 0, sw, 1.0), np.nan),
            "clipped_ips": s("wcr") / nn,
            "w_mean": sw / nn,
        }
        if "dm" in pos:
            out["dm"] = s("dm") / nn
            out["dr"] = (s("dm") + s("wres")) / nn
            out["sndr"] = s("dm") / nn + np.where(
                sw > 0, s("wres") / np.where(sw > 0, sw, 1.0), np.nan
            )
            out["res_mean"] = s("res") / nn
    return out
