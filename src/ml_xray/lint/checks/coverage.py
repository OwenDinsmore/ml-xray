"""Evaluation rows the training split never covered.

Drift statistics (PSI / KS / JSD) measure *how much* a distribution moved; they
do not answer the question a deployed model actually fails on: *does the
evaluation data contain values the model never saw while training?* This check
compares the reference split (``"train"`` if present, else the largest split)
against every other split and reports two coverage gaps per feature column:

- **unseen_levels** (categorical / boolean columns) — levels that occur in the
  comparison split but never in the reference split. One-hot / ordinal encoders
  either raise on them (``handle_unknown="error"``) or silently map them to an
  all-zero vector, and target encoders fall back to the prior. Severity follows
  the share of comparison rows carrying an unseen level.
- **out_of_range** (numeric columns) — comparison rows outside the reference
  ``[min, max]``, where tree models predict a constant and linear / neural
  models extrapolate. Some overshoot is expected by chance: for exchangeable
  samples a new value falls outside the range of ``n`` reference values with
  probability ``2 / (n + 1)``, and the uncovered probability mass is
  ``Beta(2, n - 1)``-distributed, so the out-of-range count is exactly
  beta-binomial under "same distribution". It is only reported when that
  one-sided test is significant and the share of the split is non-trivial.

Identifier-like categorical columns (almost every value unique in the reference
split), datetime columns (see the ``temporal`` concerns) and a column that simply
repeats the ``split`` labels are skipped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import betabinom

from .._util import is_numeric
from ..base import Check, Finding, LintContext, Severity, register_check

__all__ = ["CoverageCheck"]

_MAX_LISTED_LEVELS = 10


@register_check
class CoverageCheck(Check):
    """Flag evaluation-split values the reference (training) split never contains.

    Parameters
    ----------
    unseen_warn, unseen_error : float
        Share of comparison-split rows carrying an unseen categorical level at
        which an ``unseen_levels`` finding becomes ``WARN`` / ``ERROR``. Any
        unseen level below ``unseen_warn`` is reported as ``INFO``.
    range_warn, range_error : float
        Share of comparison-split rows outside the reference numeric range at
        which an ``out_of_range`` finding becomes ``WARN`` / ``ERROR``.
    range_min_share : float
        Out-of-range shares below this are never reported (tiny overshoots are
        normal for continuous features).
    alpha : float
        Significance level of the one-sided beta-binomial test of the
        out-of-range count against exchangeable (same-distribution) splits,
        whose expected overshoot rate is ``2 / (n_ref + 1)``.
    id_unique_ratio : float
        Categorical columns whose reference split has at least this share of
        distinct values (and more than 50 levels) are treated as identifiers and
        skipped.
    max_rows : int
        Maximum number of affected row indices attached to a finding.
    """

    name = "coverage"
    description = (
        "Evaluation rows outside training coverage: unseen categorical levels and "
        "numeric values beyond the training range."
    )

    def __init__(
        self,
        *,
        unseen_warn: float = 0.01,
        unseen_error: float = 0.10,
        range_warn: float = 0.05,
        range_error: float = 0.20,
        range_min_share: float = 0.01,
        alpha: float = 1e-3,
        id_unique_ratio: float = 0.5,
        max_rows: int = 1000,
    ) -> None:
        if not 0 <= unseen_warn <= unseen_error:
            raise ValueError("expected 0 <= unseen_warn <= unseen_error")
        if not 0 <= range_min_share <= range_warn <= range_error:
            raise ValueError("expected 0 <= range_min_share <= range_warn <= range_error")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.unseen_warn = unseen_warn
        self.unseen_error = unseen_error
        self.range_warn = range_warn
        self.range_error = range_error
        self.range_min_share = range_min_share
        self.alpha = alpha
        self.id_unique_ratio = id_unique_ratio
        self.max_rows = int(max_rows)

    def run(self, ctx: LintContext) -> list[Finding]:
        split = ctx.split
        if split is None or split.nunique(dropna=True) < 2:
            return []

        split = split.reset_index(drop=True)
        df = ctx.df.reset_index(drop=True)
        ref_value = _reference_split(split)
        ref_mask = (split == ref_value).to_numpy()
        split_obj = split.astype("object")

        findings: list[Finding] = []
        for other in _sorted_values(v for v in split.dropna().unique() if v != ref_value):
            cmp_mask = (split == other).to_numpy()
            for col in ctx.feature_columns:
                series = df[col]
                if pd.api.types.is_datetime64_any_dtype(series):
                    continue
                if series.astype("object").equals(split_obj):
                    continue
                if is_numeric(series):
                    finding = self._out_of_range(col, series, ref_mask, cmp_mask, ref_value, other)
                else:
                    finding = self._unseen_levels(col, series, ref_mask, cmp_mask, ref_value, other)
                if finding is not None:
                    findings.append(finding)
        return findings

    # ------------------------------------------------------------------ helpers
    def _unseen_levels(
        self,
        col: str,
        series: pd.Series,
        ref_mask: np.ndarray,
        cmp_mask: np.ndarray,
        ref_value: object,
        other: object,
    ) -> Finding | None:
        values = series.astype("object")
        ref = values[ref_mask].dropna()
        if ref.empty:
            return None
        n_ref_levels = int(ref.nunique())
        if n_ref_levels > 50 and n_ref_levels >= self.id_unique_ratio * len(ref):
            return None  # identifier / free text: every new row is "unseen"

        cmp = values[cmp_mask]
        n_cmp = int(len(cmp))
        if n_cmp == 0:
            return None
        known = set(ref.unique())
        unseen_mask = cmp.notna().to_numpy() & ~cmp.isin(known).to_numpy()
        n_unseen_rows = int(unseen_mask.sum())
        if n_unseen_rows == 0:
            return None

        level_counts = cmp[unseen_mask].value_counts()
        share = n_unseen_rows / n_cmp
        if share >= self.unseen_error:
            sev = Severity.ERROR
        elif share >= self.unseen_warn:
            sev = Severity.WARN
        else:
            sev = Severity.INFO

        listed = [
            {"level": _jsonable(level), "rows": int(count)}
            for level, count in level_counts.head(_MAX_LISTED_LEVELS).items()
        ]
        shown = ", ".join(repr(d["level"]) for d in listed[:3])
        more = len(level_counts) - min(3, len(level_counts))
        if more > 0:
            shown += f" (+{more} more)"
        positions = np.flatnonzero(cmp_mask)[unseen_mask]
        return Finding(
            check=self.name,
            severity=sev,
            message=(
                f"Column '{col}': {n_unseen_rows} of {n_cmp} '{other}' rows ({share:.1%}) "
                f"have {len(level_counts)} level(s) never seen in '{ref_value}': {shown}."
            ),
            column=col,
            detail={
                "kind": "unseen_levels",
                "reference_split": _jsonable(ref_value),
                "comparison_split": _jsonable(other),
                "n_unseen_levels": int(len(level_counts)),
                "n_reference_levels": n_ref_levels,
                "n_rows": n_unseen_rows,
                "n_comparison_rows": n_cmp,
                "share": float(share),
                "unseen_levels": listed,
            },
            rows=[int(i) for i in positions[: self.max_rows]],
        )

    def _out_of_range(
        self,
        col: str,
        series: pd.Series,
        ref_mask: np.ndarray,
        cmp_mask: np.ndarray,
        ref_value: object,
        other: object,
    ) -> Finding | None:
        values = series.to_numpy(dtype=float, na_value=np.nan)
        ref = values[ref_mask]
        ref = ref[np.isfinite(ref)]
        cmp_all = values[cmp_mask]
        finite = np.isfinite(cmp_all)
        n_cmp = int(finite.sum())
        if ref.size < 5 or n_cmp == 0:
            return None

        lo, hi = float(ref.min()), float(ref.max())
        if lo == hi:
            return None  # constant in reference: the outliers check owns this
        below = finite & (cmp_all < lo)
        above = finite & (cmp_all > hi)
        n_below, n_above = int(below.sum()), int(above.sum())
        n_out = n_below + n_above
        if n_out == 0:
            return None

        share = n_out / n_cmp
        expected = 2.0 / (ref.size + 1)
        # Exact under exchangeability: the probability mass outside the range of
        # n_ref draws is Beta(2, n_ref - 1), so the count is beta-binomial.
        p_value = float(betabinom.sf(n_out - 1, n_cmp, 2, ref.size - 1))
        if share < self.range_min_share or p_value >= self.alpha:
            return None
        if share >= self.range_error:
            sev = Severity.ERROR
        elif share >= self.range_warn:
            sev = Severity.WARN
        else:
            sev = Severity.INFO

        scale = float(np.std(ref))
        out_vals = cmp_all[below | above]
        excess = np.maximum(lo - out_vals, out_vals - hi)
        max_excess = float(excess.max())
        positions = np.flatnonzero(cmp_mask)[below | above]
        return Finding(
            check=self.name,
            severity=sev,
            message=(
                f"Numeric column '{col}': {n_out} of {n_cmp} '{other}' rows ({share:.1%}) "
                f"fall outside the '{ref_value}' range [{lo:.4g}, {hi:.4g}] "
                f"({n_below} below, {n_above} above; ~{expected:.2%} expected by chance)."
            ),
            column=col,
            detail={
                "kind": "out_of_range",
                "reference_split": _jsonable(ref_value),
                "comparison_split": _jsonable(other),
                "reference_min": lo,
                "reference_max": hi,
                "n_below": n_below,
                "n_above": n_above,
                "n_rows": n_out,
                "n_comparison_rows": n_cmp,
                "share": float(share),
                "expected_share": float(expected),
                "p_value": p_value,
                "max_excess": max_excess,
                "max_excess_sd": float(max_excess / scale) if scale > 0 else None,
            },
            rows=[int(i) for i in positions[: self.max_rows]],
        )


def _reference_split(split: pd.Series) -> object:
    values = set(split.dropna().unique())
    for candidate in ("train", "TRAIN", "Train"):
        if candidate in values:
            return candidate
    return split.value_counts().idxmax()


def _sorted_values(values) -> list:
    values = list(values)
    try:
        return sorted(values)
    except TypeError:
        return sorted(values, key=str)


def _jsonable(value: object) -> object:
    """Convert numpy scalars to plain Python for ``Finding.to_dict``/JSON."""
    if isinstance(value, np.generic):
        return value.item()
    return value
