"""Class imbalance and rare-category checks.

Covers these related issues:

- **class imbalance** of a classification target (majority-to-minority ratio),
  listing *every* under-represented class, not just the smallest;
- **tiny classes** with too few rows for stratified k-fold CV (fewer than
  ``_MIN_CLASS_ROWS``), flagged even when the overall ratio looks harmless -
  a class with one row makes ``StratifiedKFold`` / stratified splits fail;
- **rare categorical levels** that appear in too few rows to learn from;
- **single-value columns**, which carry no signal, and **all-missing columns**
  (reported separately - "single value" is misleading for a column with none).
"""

from __future__ import annotations

from .._util import categorical_columns, infer_task
from ..base import Check, Finding, LintContext, Severity, register_check

__all__ = ["ImbalanceCheck"]

_RATIO_WARN = 10.0
_RATIO_ERROR = 100.0
_RARE_FRACTION = 0.01
_RARE_MIN_COUNT = 10
# Rows a class needs so every fold of a default 5-fold stratified CV sees it.
_MIN_CLASS_ROWS = 5


@register_check
class ImbalanceCheck(Check):
    """Flag class imbalance, rare categorical levels, and single-value columns."""

    name = "imbalance"
    description = "Class imbalance ratio, rare categorical levels, and single-value columns."

    def run(self, ctx: LintContext) -> list[Finding]:
        findings: list[Finding] = []
        findings.extend(self._class_imbalance(ctx))
        findings.extend(self._tiny_classes(ctx))
        findings.extend(self._rare_levels(ctx))
        findings.extend(self._single_value_columns(ctx))
        return findings

    def _class_imbalance(self, ctx: LintContext) -> list[Finding]:
        y = ctx.target_series
        if y is None:
            return []
        if (ctx.task or infer_task(y)) != "classification":
            return []
        counts = y.dropna().value_counts()
        if len(counts) < 2:
            return []
        majority, minority = int(counts.iloc[0]), int(counts.iloc[-1])
        ratio = majority / max(minority, 1)
        under = {
            str(k): int(v) for k, v in counts.items() if majority / max(int(v), 1) >= _RATIO_WARN
        }
        if ratio >= _RATIO_ERROR:
            sev = Severity.ERROR
        elif ratio >= _RATIO_WARN:
            sev = Severity.WARN
        else:
            return []
        return [
            Finding(
                check=self.name,
                severity=sev,
                message=(
                    f"Target '{y.name}' is imbalanced: majority/minority ratio "
                    f"{ratio:.1f} (min class '{counts.index[-1]}' has {minority} rows"
                    + (f"; {len(under)} classes under-represented)." if len(under) > 1 else ").")
                ),
                column=y.name,
                detail={
                    "ratio": ratio,
                    "majority_count": majority,
                    "minority_count": minority,
                    "class_counts": {str(k): int(v) for k, v in counts.items()},
                    "underrepresented_classes": under,
                    "kind": "class_imbalance",
                },
            )
        ]

    def _tiny_classes(self, ctx: LintContext) -> list[Finding]:
        y = ctx.target_series
        if y is None:
            return []
        if (ctx.task or infer_task(y)) != "classification":
            return []
        counts = y.dropna().value_counts()
        if len(counts) < 2:
            return []
        tiny = counts[counts < _MIN_CLASS_ROWS]
        if len(tiny) == 0:
            return []
        smallest = int(tiny.min())
        # One row cannot be stratified at all; otherwise only k <= smallest folds work.
        sev = Severity.ERROR if smallest < 2 else Severity.WARN
        names = ", ".join(f"'{k}' ({int(v)})" for k, v in tiny.head(10).items())
        return [
            Finding(
                check=self.name,
                severity=sev,
                message=(
                    f"Target '{y.name}' has {len(tiny)} class(es) with fewer than "
                    f"{_MIN_CLASS_ROWS} rows: {names}. Stratified {_MIN_CLASS_ROWS}-fold "
                    f"CV is impossible (max folds: {smallest}); merge, drop, or collect more."
                ),
                column=y.name,
                detail={
                    "tiny_classes": {str(k): int(v) for k, v in tiny.items()},
                    "min_class_rows": _MIN_CLASS_ROWS,
                    "max_stratified_folds": smallest,
                    "kind": "tiny_class",
                },
            )
        ]

    def _rare_levels(self, ctx: LintContext) -> list[Finding]:
        findings: list[Finding] = []
        n = len(ctx.df)
        threshold = max(_RARE_MIN_COUNT, int(_RARE_FRACTION * n))
        for col in categorical_columns(ctx.df, exclude=ctx.target):
            counts = ctx.df[col].value_counts(dropna=True)
            rare = counts[counts < threshold]
            if len(rare) == 0 or len(counts) < 2:
                continue
            findings.append(
                Finding(
                    check=self.name,
                    severity=Severity.INFO,
                    message=(
                        f"Column '{col}' has {len(rare)} rare level(s) "
                        f"(< {threshold} rows each)."
                    ),
                    column=col,
                    detail={
                        "n_rare_levels": int(len(rare)),
                        "threshold": threshold,
                        "rare_levels": {str(k): int(v) for k, v in rare.head(25).items()},
                        "kind": "rare_levels",
                    },
                )
            )
        return findings

    def _single_value_columns(self, ctx: LintContext) -> list[Finding]:
        findings: list[Finding] = []
        n = len(ctx.df)
        for col in ctx.feature_columns:
            s = ctx.df[col]
            n_missing = int(s.isna().sum())
            if n > 0 and n_missing == n:
                findings.append(
                    Finding(
                        check=self.name,
                        severity=Severity.WARN,
                        message=f"Column '{col}' is entirely missing - no signal.",
                        column=col,
                        detail={"n_missing": n_missing, "kind": "all_missing"},
                    )
                )
                continue
            if s.nunique(dropna=True) <= 1:
                note = (
                    f" apart from {n_missing} missing row(s) - only missingness varies"
                    if n_missing
                    else " - no signal"
                )
                findings.append(
                    Finding(
                        check=self.name,
                        severity=Severity.WARN,
                        message=f"Column '{col}' has a single value{note}.",
                        column=col,
                        detail={
                            "n_unique": int(s.nunique(dropna=True)),
                            "n_missing": n_missing,
                            "kind": "single_value",
                        },
                    )
                )
        return findings
