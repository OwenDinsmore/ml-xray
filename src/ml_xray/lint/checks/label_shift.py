"""Target (label) shift across splits.

The ``drift`` check compares *feature* distributions between splits; it never
looks at the target. Yet a change in the target distribution itself -- prior
probability shift -- is one of the most common reasons a model that looked
good offline mis-behaves on the evaluation or production split:

- a classifier trained at a 2% positive rate and evaluated at 6% is
  systematically mis-calibrated, and any decision threshold tuned on train is
  wrong for the new prior;
- a class that appears in the test split but never in train cannot be predicted
  at all;
- a regression target whose test values fall outside the training range forces
  the model to extrapolate.

For every non-reference split (reference = ``"train"`` if present, else the
largest split), this check reports:

- ``unseen_class`` (ERROR) -- target classes present in the split but absent from
  the reference split, with the offending row indices;
- ``missing_class`` (INFO) -- reference classes that never occur in the split, so
  the split cannot evaluate them;
- ``prior_shift`` (classification) -- class proportions differ, tested with a
  chi-square test of homogeneity. Reported only when the difference is both
  statistically significant *and* practically large (total variation distance
  or a per-class prevalence ratio), so large splits don't flag trivial
  wobbles. ``detail["log_prior_ratio"]`` gives the per-class
  ``log(p_split / p_reference)`` -- the offset to add to a model's logits to
  correct for the new priors;
- ``target_shift`` (regression) -- two-sample Kolmogorov-Smirnov test plus the
  standardized mean difference, the standard-deviation ratio, and the fraction
  of split targets outside the reference range (extrapolation).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from .._util import infer_task, is_numeric
from ..base import Check, Finding, LintContext, Severity, register_check
from .drift import DriftCheck

__all__ = ["LabelShiftCheck"]

_MAX_ROWS = 1000  # cap on row indices attached to a finding


def _py(v: object) -> object:
    """Convert numpy scalars to plain Python so findings stay JSON-serializable."""
    return v.item() if isinstance(v, np.generic) else v


def _fmt(v: object) -> str:
    return repr(v) if isinstance(v, str) else str(v)


@register_check
class LabelShiftCheck(Check):
    """Flag target distributions that differ between splits.

    Parameters
    ----------
    alpha : float
        Significance level a shift must reach before it is reported. Strict by
        default because large splits make tiny shifts significant.
    tvd_warn, tvd_error : float
        Total variation distance between class distributions
        (``0.5 * sum |p - q|``, the share of rows that would have to change
        class) at which a significant prior shift is a WARN / ERROR.
    ratio_warn : float
        A class whose prevalence changes by at least this factor (either way)
        is a WARN even when the TVD is small -- e.g. a 1% -> 3% positive rate.
        Only classes with at least ``min_share`` prevalence in one of the two
        splits count.
    min_share : float
        Minimum prevalence for a class to participate in the ratio rule.
    smd_warn, smd_error : float
        Absolute standardized mean difference (Cohen's d) of a regression
        target at which a significant shift is a WARN / ERROR.
    ks_warn, ks_error : float
        Kolmogorov-Smirnov statistic of a regression target at which a
        significant shift is a WARN / ERROR.
    std_ratio_warn : float
        Split / reference standard-deviation ratio (either way) that is a WARN.
    extrapolation_warn : float
        Fraction of split targets outside the reference ``[min, max]`` that is a
        WARN.
    min_rows : int
        Splits with fewer non-missing target values are skipped (no reliable
        test is possible).
    """

    name = "label_shift"
    description = (
        "Target distribution shift across splits: class-prior shift, unseen classes, "
        "regression target shift and extrapolation."
    )

    def __init__(
        self,
        *,
        alpha: float = 0.01,
        tvd_warn: float = 0.05,
        tvd_error: float = 0.15,
        ratio_warn: float = 2.0,
        min_share: float = 0.01,
        smd_warn: float = 0.2,
        smd_error: float = 0.5,
        ks_warn: float = 0.1,
        ks_error: float = 0.3,
        std_ratio_warn: float = 1.5,
        extrapolation_warn: float = 0.05,
        min_rows: int = 20,
    ) -> None:
        self.alpha = alpha
        self.tvd_warn = tvd_warn
        self.tvd_error = tvd_error
        self.ratio_warn = ratio_warn
        self.min_share = min_share
        self.smd_warn = smd_warn
        self.smd_error = smd_error
        self.ks_warn = ks_warn
        self.ks_error = ks_error
        self.std_ratio_warn = std_ratio_warn
        self.extrapolation_warn = extrapolation_warn
        self.min_rows = min_rows

    def run(self, ctx: LintContext) -> list[Finding]:
        y = ctx.target_series
        split = ctx.split
        if y is None or split is None or split.nunique(dropna=True) < 2:
            return []

        y = y.reset_index(drop=True)
        split = split.reset_index(drop=True)
        task = ctx.task or infer_task(y)
        if task == "regression" and not is_numeric(y):
            task = "classification"

        ref_value = DriftCheck._reference_split(split)
        ref_mask = (split == ref_value).to_numpy() & y.notna().to_numpy()

        findings: list[Finding] = []
        for other in sorted((v for v in split.dropna().unique() if v != ref_value), key=str):
            cur_mask = (split == other).to_numpy() & y.notna().to_numpy()
            if task == "classification":
                findings.extend(self._classification(ctx, y, ref_mask, cur_mask, ref_value, other))
            else:
                finding = self._regression(ctx, y, ref_mask, cur_mask, ref_value, other)
                if finding is not None:
                    findings.append(finding)
        return findings

    # -- classification -------------------------------------------------------

    def _classification(
        self,
        ctx: LintContext,
        y: pd.Series,
        ref_mask: np.ndarray,
        cur_mask: np.ndarray,
        ref_value: object,
        other: object,
    ) -> list[Finding]:
        findings: list[Finding] = []
        ref_counts = y[ref_mask].value_counts()
        cur_counts = y[cur_mask].value_counts()
        ref_counts.index = [_py(c) for c in ref_counts.index]
        cur_counts.index = [_py(c) for c in cur_counts.index]
        if ref_counts.empty or cur_counts.empty:
            return findings
        pair = f"{_fmt(ref_value)} vs {_fmt(other)}"

        unseen = [c for c in cur_counts.index if c not in ref_counts.index]
        if unseen:
            rows = np.flatnonzero(cur_mask & y.isin(unseen).to_numpy())
            findings.append(
                Finding(
                    check=self.name,
                    severity=Severity.ERROR,
                    message=(
                        f"target class(es) {', '.join(_fmt(c) for c in unseen)} occur in split "
                        f"{_fmt(other)} ({len(rows)} rows) but never in {_fmt(ref_value)}; "
                        "a model trained on it cannot predict them"
                    ),
                    column=ctx.target,
                    detail={
                        "kind": "unseen_class",
                        "reference": _py(ref_value),
                        "split": _py(other),
                        "classes": unseen,
                        "counts": {c: int(cur_counts[c]) for c in unseen},
                    },
                    rows=[int(r) for r in rows[:_MAX_ROWS]],
                )
            )

        missing = [c for c in ref_counts.index if c not in cur_counts.index]
        if missing:
            findings.append(
                Finding(
                    check=self.name,
                    severity=Severity.INFO,
                    message=(
                        f"target class(es) {', '.join(_fmt(c) for c in missing)} from "
                        f"{_fmt(ref_value)} never occur in split {_fmt(other)}, so it cannot "
                        "evaluate them"
                    ),
                    column=ctx.target,
                    detail={
                        "kind": "missing_class",
                        "reference": _py(ref_value),
                        "split": _py(other),
                        "classes": missing,
                    },
                )
            )

        # Prior shift over the classes both splits share (unseen/missing classes
        # are reported above and would otherwise dominate the test).
        shared = [c for c in ref_counts.index if c in cur_counts.index]
        n_ref, n_cur = int(ref_counts[shared].sum()), int(cur_counts[shared].sum())
        if len(shared) < 2 or min(n_ref, n_cur) < self.min_rows:
            return findings
        table = np.array([[ref_counts[c] for c in shared], [cur_counts[c] for c in shared]])
        chi2, p_value, _dof, _exp = chi2_contingency(table, correction=False)
        p_ref = table[0] / n_ref
        p_cur = table[1] / n_cur
        tvd = float(0.5 * np.abs(p_cur - p_ref).sum())
        eligible = np.maximum(p_ref, p_cur) >= self.min_share
        ratios = np.maximum(p_cur, p_ref) / np.minimum(p_cur, p_ref)
        max_ratio = float(ratios[eligible].max()) if eligible.any() else 1.0
        worst = int(np.argmax(np.where(eligible, ratios, 0.0)))

        if not p_value < self.alpha:
            return findings
        if tvd >= self.tvd_error:
            severity = Severity.ERROR
        elif tvd >= self.tvd_warn or max_ratio >= self.ratio_warn:
            severity = Severity.WARN
        else:
            return findings

        worst_cls = shared[worst]
        findings.append(
            Finding(
                check=self.name,
                severity=severity,
                message=(
                    f"target class priors shift ({pair}): TVD {tvd:.3f}, class "
                    f"{_fmt(worst_cls)} {p_ref[worst]:.1%} -> {p_cur[worst]:.1%} "
                    f"(x{max_ratio:.2f}), chi2 p={p_value:.2g}; probabilities and "
                    "thresholds tuned on the reference split will be mis-calibrated"
                ),
                column=ctx.target,
                detail={
                    "kind": "prior_shift",
                    "reference": _py(ref_value),
                    "split": _py(other),
                    "classes": shared,
                    "reference_share": {c: float(v) for c, v in zip(shared, p_ref)},
                    "split_share": {c: float(v) for c, v in zip(shared, p_cur)},
                    "log_prior_ratio": {
                        c: float(np.log(q / p)) for c, p, q in zip(shared, p_ref, p_cur)
                    },
                    "tvd": tvd,
                    "max_ratio": max_ratio,
                    "chi2": float(chi2),
                    "p_value": float(p_value),
                    "n_reference": n_ref,
                    "n_split": n_cur,
                },
            )
        )
        return findings

    # -- regression -----------------------------------------------------------

    def _regression(
        self,
        ctx: LintContext,
        y: pd.Series,
        ref_mask: np.ndarray,
        cur_mask: np.ndarray,
        ref_value: object,
        other: object,
    ) -> Finding | None:
        ref = y[ref_mask].to_numpy(dtype=float)
        cur = y[cur_mask].to_numpy(dtype=float)
        ref = ref[np.isfinite(ref)]
        cur = cur[np.isfinite(cur)]
        if min(ref.size, cur.size) < self.min_rows:
            return None

        ks = ks_2samp(ref, cur)
        ks_stat, p_value = float(ks.statistic), float(ks.pvalue)
        sd_ref, sd_cur = float(np.std(ref, ddof=1)), float(np.std(cur, ddof=1))
        pooled = float(
            np.sqrt(
                ((ref.size - 1) * sd_ref**2 + (cur.size - 1) * sd_cur**2)
                / (ref.size + cur.size - 2)
            )
        )
        mean_diff = float(cur.mean() - ref.mean())
        smd = mean_diff / pooled if pooled > 0 else (0.0 if mean_diff == 0 else np.inf)
        if sd_ref > 0 and sd_cur > 0:
            std_ratio = sd_cur / sd_ref
        else:
            std_ratio = 1.0 if sd_ref == sd_cur else np.inf
        lo, hi = float(ref.min()), float(ref.max())
        outside = float(np.mean((cur < lo) | (cur > hi)))

        if not p_value < self.alpha:
            return None
        spread = max(std_ratio, 1.0 / std_ratio) if std_ratio > 0 else np.inf
        if abs(smd) >= self.smd_error or ks_stat >= self.ks_error:
            severity = Severity.ERROR
        elif (
            abs(smd) >= self.smd_warn
            or ks_stat >= self.ks_warn
            or spread >= self.std_ratio_warn
            or outside >= self.extrapolation_warn
        ):
            severity = Severity.WARN
        else:
            return None

        return Finding(
            check=self.name,
            severity=severity,
            message=(
                f"target distribution shifts ({_fmt(ref_value)} vs {_fmt(other)}): "
                f"mean {ref.mean():.4g} -> {cur.mean():.4g} (d={smd:+.2f}), "
                f"sd x{std_ratio:.2f}, KS {ks_stat:.3f} (p={p_value:.2g}), "
                f"{outside:.1%} of {_fmt(other)} targets outside the reference range"
            ),
            column=ctx.target,
            detail={
                "kind": "target_shift",
                "reference": _py(ref_value),
                "split": _py(other),
                "ks_stat": ks_stat,
                "p_value": p_value,
                "mean_reference": float(ref.mean()),
                "mean_split": float(cur.mean()),
                "smd": float(smd),
                "std_ratio": float(std_ratio),
                "reference_range": [lo, hi],
                "frac_outside_range": outside,
                "n_reference": int(ref.size),
                "n_split": int(cur.size),
            },
        )
