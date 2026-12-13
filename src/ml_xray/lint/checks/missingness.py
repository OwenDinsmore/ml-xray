"""Missing-value *pattern* checks.

The outliers check reports *how much* of a column is missing; this check asks
whether the missingness itself carries information a model will (wrongly or
rightly) exploit, or that a pipeline will mishandle:

- **informative missingness** (``kind="informative_missingness"``): whether a
  feature is missing is associated with the target (missing-not-at-random).
  Median/mean imputation silently erases that signal, and when missingness
  almost determines the target it is usually a leak (e.g. a field that is only
  filled in *after* the outcome happened). Classification targets are tested with
  a chi-square test of independence on the missing-vs-present x class table, with
  the total-variation distance between the two class distributions as the effect
  size; regression targets with a Mann-Whitney U test, with the rank-biserial
  correlation as the effect size. P-values are Bonferroni-corrected across the
  columns tested.
- **missingness shift across splits** (``kind="split_missingness"``): a column's
  missing rate differs between the reference split and another split. The drift
  check compares only the *non-missing* values, so this shift is invisible to it.
  A column that is entirely missing in one split but mostly present in another is
  an ERROR: the model will be scored on a feature it never sees.
- **co-missing columns** (``kind="co_missing"``): groups of columns that are
  missing on exactly the same rows, which usually point at one failed upstream
  join or source and are better handled with a single missing indicator.
- **missing target** (``kind="missing_target"``): rows whose label is missing are
  unusable for supervised training and crash many estimators. Splits whose
  target is (almost) entirely missing are treated as intentionally unlabeled and
  reported as INFO.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu

from .._util import infer_task
from ..base import Check, Finding, LintContext, Severity, register_check

__all__ = ["MissingnessCheck"]

# A column must have at least this many missing *and* present rows to be tested.
_MIN_GROUP = 10
# Family-wise significance level (Bonferroni-corrected across tested columns).
_ALPHA = 0.01
# Informative-missingness effect sizes (TVD for classification, |rank-biserial|
# for regression).
_EFFECT_WARN = 0.1
_EFFECT_ERROR = 0.5
_EFFECT_ERROR_REGRESSION = 0.8
# Split-missingness: absolute difference in missing rate.
_SPLIT_RATE_WARN = 0.1
_SPLIT_ALL_MISSING = 0.99
_SPLIT_MOSTLY_PRESENT = 0.5
# Co-missing groups need at least this many shared missing rows.
_CO_MISSING_MIN_ROWS = 5
# A split whose target is at least this missing is treated as unlabeled.
_UNLABELED_SPLIT = 0.99


@register_check
class MissingnessCheck(Check):
    """Flag informative (target-predictive) missingness, missing-rate shift across
    splits, columns missing together, and missing target values.

    Parameters
    ----------
    alpha : float
        Family-wise significance level for the statistical tests; p-values are
        Bonferroni-corrected across the columns tested.
    min_group : int
        Minimum number of missing and of present rows a column needs before its
        missingness is tested against the target or across splits.
    """

    name = "missingness"
    description = (
        "Missingness that predicts the target, missing-rate shift across splits, "
        "co-missing column groups, and missing target values."
    )

    def __init__(self, alpha: float = _ALPHA, min_group: int = _MIN_GROUP) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
        if min_group < 1:
            raise ValueError(f"min_group must be >= 1, got {min_group!r}")
        self.alpha = float(alpha)
        self.min_group = int(min_group)

    def run(self, ctx: LintContext) -> list[Finding]:
        df = ctx.df.reset_index(drop=True)
        findings: list[Finding] = []
        findings.extend(self._missing_target(ctx, df))
        findings.extend(self._informative(ctx, df))
        findings.extend(self._split_shift(ctx, df))
        findings.extend(self._co_missing(ctx, df))
        return findings

    # ------------------------------------------------------------------ target
    def _missing_target(self, ctx: LintContext, df: pd.DataFrame) -> list[Finding]:
        if ctx.target is None or ctx.target not in df.columns:
            return []
        missing = df[ctx.target].isna().to_numpy()
        n_missing = int(missing.sum())
        if n_missing == 0:
            return []
        rows = np.flatnonzero(missing).tolist()
        detail: dict = {
            "kind": "missing_target",
            "n_missing": n_missing,
            "missing_fraction": n_missing / len(df),
        }
        severity = Severity.WARN
        unlabeled: list[str] = []
        if ctx.split is not None:
            split = ctx.split.reset_index(drop=True)
            by_split = {}
            for value in split.dropna().unique():
                mask = (split == value).to_numpy()
                by_split[str(value)] = float(missing[mask].mean()) if mask.any() else 0.0
            detail["missing_fraction_by_split"] = by_split
            unlabeled = sorted(k for k, v in by_split.items() if v >= _UNLABELED_SPLIT)
            unlabeled_mask = split.astype(str).isin(unlabeled).to_numpy() & split.notna().to_numpy()
            if unlabeled and not (missing & ~unlabeled_mask).any():
                severity = Severity.INFO
            detail["unlabeled_splits"] = unlabeled
        if severity is Severity.INFO:
            message = (
                f"Target '{ctx.target}' is missing for {n_missing} rows, all in unlabeled "
                f"split(s) {unlabeled}."
            )
        else:
            message = (
                f"Target '{ctx.target}' is missing for {n_missing} rows "
                f"({n_missing / len(df):.1%}); drop or label them before training."
            )
        return [
            Finding(
                check=self.name,
                severity=severity,
                message=message,
                column=ctx.target,
                detail=detail,
                rows=rows,
            )
        ]

    # ------------------------------------------------------------- informative
    def _candidate_columns(self, df: pd.DataFrame, cols: list[str]) -> list[str]:
        out = []
        for col in cols:
            n_missing = int(df[col].isna().sum())
            if n_missing >= self.min_group and len(df) - n_missing >= self.min_group:
                out.append(col)
        return out

    def _informative(self, ctx: LintContext, df: pd.DataFrame) -> list[Finding]:
        if ctx.target is None or ctx.target not in df.columns:
            return []
        labelled = df[df[ctx.target].notna()]
        y = labelled[ctx.target]
        if y.nunique() < 2:
            return []
        task = ctx.task or infer_task(y)
        cols = self._candidate_columns(labelled, ctx.feature_columns)
        if not cols:
            return []
        n_tests = len(cols)

        findings: list[Finding] = []
        for col in cols:
            miss = labelled[col].isna().to_numpy()
            if task == "classification":
                result = self._test_classification(y, miss)
            else:
                result = self._test_regression(y, miss)
            if result is None:
                continue
            effect, p_raw, extra = result
            p_adj = min(1.0, p_raw * n_tests)
            if p_adj >= self.alpha or effect < _EFFECT_WARN:
                continue
            error_at = _EFFECT_ERROR if task == "classification" else _EFFECT_ERROR_REGRESSION
            severity = Severity.ERROR if effect >= error_at else Severity.WARN
            if task == "classification":
                summary = (
                    f"class '{extra['top_class']}' is {extra['top_rate_missing']:.0%} of rows "
                    f"where it is missing vs {extra['top_rate_present']:.0%} where present"
                )
                effect_txt = f"TVD={effect:.2f}"
            else:
                summary = (
                    f"median target {extra['median_missing']:.4g} where missing vs "
                    f"{extra['median_present']:.4g} where present"
                )
                effect_txt = f"|rank-biserial|={effect:.2f}"
            advice = (
                "missingness nearly determines the target - check for leakage "
                "(a value recorded only after the outcome)"
                if severity is Severity.ERROR
                else "add an is-missing indicator rather than imputing silently"
            )
            findings.append(
                Finding(
                    check=self.name,
                    severity=severity,
                    message=(
                        f"Missingness of '{col}' predicts target '{ctx.target}' "
                        f"({summary}; {effect_txt}, p={p_adj:.2g}): {advice}."
                    ),
                    column=col,
                    detail={
                        "kind": "informative_missingness",
                        "task": task,
                        "effect_size": effect,
                        "effect_measure": (
                            "total_variation_distance"
                            if task == "classification"
                            else "rank_biserial"
                        ),
                        "pvalue": p_adj,
                        "pvalue_raw": p_raw,
                        "n_tests": n_tests,
                        "n_missing": int(miss.sum()),
                        "n_present": int((~miss).sum()),
                        **extra,
                    },
                )
            )
        return findings

    @staticmethod
    def _test_classification(y: pd.Series, miss: np.ndarray) -> tuple[float, float, dict] | None:
        labels = y.astype("object").to_numpy()
        table = pd.crosstab(pd.Series(miss, name="missing"), pd.Series(labels, name="y"))
        table = table.loc[:, table.sum(axis=0) > 0]
        if table.shape[0] < 2 or table.shape[1] < 2:
            return None
        _, p, _, _ = chi2_contingency(table.to_numpy(), correction=False)
        dist_missing = table.loc[True] / table.loc[True].sum()
        dist_present = table.loc[False] / table.loc[False].sum()
        diff = dist_missing - dist_present
        tvd = float(0.5 * diff.abs().sum())
        top = diff.idxmax()
        extra = {
            "top_class": str(top),
            "top_rate_missing": float(dist_missing[top]),
            "top_rate_present": float(dist_present[top]),
            "class_rates_missing": {str(k): float(v) for k, v in dist_missing.items()},
            "class_rates_present": {str(k): float(v) for k, v in dist_present.items()},
        }
        return tvd, float(p), extra

    @staticmethod
    def _test_regression(y: pd.Series, miss: np.ndarray) -> tuple[float, float, dict] | None:
        values = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(values)
        a, b = values[miss & ok], values[~miss & ok]
        if a.size < 2 or b.size < 2:
            return None
        res = mannwhitneyu(a, b, alternative="two-sided")
        auc = float(res.statistic) / (a.size * b.size)
        rank_biserial = 2.0 * auc - 1.0
        extra = {
            "rank_biserial": rank_biserial,
            "median_missing": float(np.median(a)),
            "median_present": float(np.median(b)),
        }
        return abs(rank_biserial), float(res.pvalue), extra

    # ------------------------------------------------------------------ splits
    @staticmethod
    def _reference_split(split: pd.Series) -> object:
        values = set(split.dropna().unique())
        for candidate in ("train", "TRAIN", "Train"):
            if candidate in values:
                return candidate
        return split.value_counts().idxmax()

    def _split_shift(self, ctx: LintContext, df: pd.DataFrame) -> list[Finding]:
        split = ctx.split
        if split is None or split.nunique(dropna=True) < 2:
            return []
        split = split.reset_index(drop=True)
        ref_value = self._reference_split(split)
        ref_mask = (split == ref_value).to_numpy()
        others = sorted((v for v in split.dropna().unique() if v != ref_value), key=str)

        # Columns with any missingness are candidates; Bonferroni over all
        # (column, split-pair) tests actually run.
        cols = [c for c in ctx.feature_columns if df[c].isna().any()]
        pairs: list[tuple[str, object, np.ndarray]] = []
        for other in others:
            other_mask = (split == other).to_numpy()
            if ref_mask.sum() < self.min_group or other_mask.sum() < self.min_group:
                continue
            for col in cols:
                pairs.append((col, other, other_mask))
        n_tests = len(pairs)

        findings: list[Finding] = []
        for col, other, other_mask in pairs:
            miss = df[col].isna().to_numpy()
            ref_missing, other_missing = int(miss[ref_mask].sum()), int(miss[other_mask].sum())
            n_ref, n_other = int(ref_mask.sum()), int(other_mask.sum())
            rate_ref, rate_other = ref_missing / n_ref, other_missing / n_other
            diff = abs(rate_other - rate_ref)
            if diff < _SPLIT_RATE_WARN:
                continue
            table = np.array(
                [[ref_missing, n_ref - ref_missing], [other_missing, n_other - other_missing]]
            )
            if (table.sum(axis=0) == 0).any():
                continue
            _, p, _, _ = chi2_contingency(table, correction=False)
            p_adj = min(1.0, float(p) * n_tests)
            if p_adj >= self.alpha:
                continue
            hi, lo = max(rate_ref, rate_other), min(rate_ref, rate_other)
            severity = (
                Severity.ERROR
                if hi >= _SPLIT_ALL_MISSING and lo < _SPLIT_MOSTLY_PRESENT
                else Severity.WARN
            )
            findings.append(
                Finding(
                    check=self.name,
                    severity=severity,
                    message=(
                        f"Column '{col}' is {rate_ref:.0%} missing in split '{ref_value}' but "
                        f"{rate_other:.0%} in '{other}' (p={p_adj:.2g}); the drift check "
                        f"ignores missing values, so this shift is otherwise invisible."
                    ),
                    column=col,
                    detail={
                        "kind": "split_missingness",
                        "reference_split": ref_value,
                        "comparison_split": other,
                        "missing_rate_reference": rate_ref,
                        "missing_rate_comparison": rate_other,
                        "rate_difference": rate_other - rate_ref,
                        "pvalue": p_adj,
                        "n_tests": n_tests,
                    },
                )
            )
        return findings

    # -------------------------------------------------------------- co-missing
    def _co_missing(self, ctx: LintContext, df: pd.DataFrame) -> list[Finding]:
        n = len(df)
        groups: dict[bytes, list[str]] = defaultdict(list)
        masks: dict[bytes, np.ndarray] = {}
        for col in ctx.feature_columns:
            mask = df[col].isna().to_numpy()
            n_missing = int(mask.sum())
            if n_missing < _CO_MISSING_MIN_ROWS or n_missing == n:
                continue
            key = np.packbits(mask).tobytes()
            groups[key].append(col)
            masks[key] = mask

        findings: list[Finding] = []
        for key, cols in groups.items():
            if len(cols) < 2:
                continue
            rows = np.flatnonzero(masks[key]).tolist()
            shown = ", ".join(f"'{c}'" for c in cols[:6]) + (" ..." if len(cols) > 6 else "")
            findings.append(
                Finding(
                    check=self.name,
                    severity=Severity.INFO,
                    message=(
                        f"{len(cols)} columns ({shown}) are missing on exactly the same "
                        f"{len(rows)} rows - likely one upstream source/join; a single "
                        f"missing indicator covers them."
                    ),
                    column=cols[0],
                    detail={
                        "kind": "co_missing",
                        "columns": list(cols),
                        "n_missing": len(rows),
                        "missing_fraction": len(rows) / n,
                    },
                    rows=rows,
                )
            )
        findings.sort(key=lambda f: (-len(f.detail["columns"]), f.detail["columns"][0]))
        return findings
