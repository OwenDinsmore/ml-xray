"""Numeric outlier, missingness, and constant-column checks.

- **numeric outliers** via a robust z-score (median / MAD) with an IQR fallback;
- **high-null-fraction columns** whose missing rate exceeds a threshold;
- **constant columns** with a single non-null value;
- **non-finite values** (``inf`` / ``-inf``) in numeric columns, which the
  outlier statistics otherwise skip silently and most models reject;
- **disguised missing values**: placeholder strings (``""``, ``"N/A"``,
  ``"null"``, ``"?"``, ...) in text columns and repeated numeric sentinels
  (``-999``, ``9999``, ...) lying outside the range of the real values;
- **out-of-declared-range** values, when per-column ``(low, high)`` bounds are
  supplied.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .._util import numeric_columns
from ..base import Check, Finding, LintContext, Severity, register_check

__all__ = ["OutliersCheck"]

_ROBUST_Z = 3.5
_NULL_WARN = 0.5
_NULL_ERROR = 0.9
_OUTLIER_WARN_FRACTION = 0.01
# Iglewicz-Hoaglin modified z-score constant: 0.6745 * (x - median) / MAD is
# ~N(0, 1) for normal data, so |z| > 3.5 is the standard outlier rule.
_MAD_SCALE = 0.6745
# Strings that conventionally encode "missing" (compared stripped, casefolded).
_NULL_TOKENS = frozenset(
    {
        "",
        "na",
        "n/a",
        "n.a.",
        "nan",
        "null",
        "none",
        "nil",
        "missing",
        "?",
        "-",
        "--",
        "undefined",
        "#n/a",
        "#na",
        "#null!",
    }
)
# Numeric sentinels commonly used as missing-value codes.
_SENTINELS = (-99999.0, -9999.0, -999.0, -99.0, 99.0, 999.0, 9999.0, 99999.0, 999999.0)
_SENTINEL_MIN_COUNT = 3
_SENTINEL_MIN_FRACTION = 0.005


@register_check
class OutliersCheck(Check):
    """Flag numeric outliers, high-null columns, and constant columns."""

    name = "outliers"
    description = "Numeric outliers (robust z / IQR), high-null columns, and constant columns."

    def __init__(self, ranges: dict[str, tuple[float, float]] | None = None) -> None:
        """
        Parameters
        ----------
        ranges : dict, optional
            Optional ``column -> (low, high)`` inclusive declared bounds. Values
            outside a declared range are reported as ``ERROR``.
        """
        self.ranges = ranges or {}

    def run(self, ctx: LintContext) -> list[Finding]:
        findings: list[Finding] = []
        findings.extend(self._null_and_constant(ctx))
        findings.extend(self._numeric_outliers(ctx))
        findings.extend(self._out_of_range(ctx))
        findings.extend(self._non_finite(ctx))
        findings.extend(self._disguised_nulls(ctx))
        return findings

    def _non_finite(self, ctx: LintContext) -> list[Finding]:
        findings: list[Finding] = []
        for col in numeric_columns(ctx.df, exclude=ctx.target):
            values = ctx.df[col].to_numpy(dtype=float, na_value=np.nan)
            mask = np.isinf(values)
            positions = np.flatnonzero(mask)
            if positions.size == 0:
                continue
            n_pos = int(np.sum(values[mask] > 0))
            n_neg = int(positions.size - n_pos)
            findings.append(
                Finding(
                    check=self.name,
                    severity=Severity.ERROR,
                    message=(
                        f"Column '{col}' has {positions.size} infinite value(s) "
                        f"({n_pos} +inf, {n_neg} -inf)."
                    ),
                    column=col,
                    detail={
                        "n_infinite": int(positions.size),
                        "n_pos_inf": n_pos,
                        "n_neg_inf": n_neg,
                        "kind": "non_finite",
                    },
                    rows=[int(i) for i in positions],
                )
            )
        return findings

    def _disguised_nulls(self, ctx: LintContext) -> list[Finding]:
        findings: list[Finding] = []
        n = len(ctx.df)
        if n == 0:
            return findings
        for col in ctx.feature_columns:
            s = ctx.df[col]
            if pd.api.types.is_bool_dtype(s):
                continue
            if pd.api.types.is_numeric_dtype(s):
                finding = self._numeric_sentinels(col, s, n)
            else:
                finding = self._null_tokens(col, s, n)
            if finding is not None:
                findings.append(finding)
        return findings

    def _null_tokens(self, col: str, s: pd.Series, n: int) -> Finding | None:
        hit = np.fromiter(
            (isinstance(v, str) and v.strip().casefold() in _NULL_TOKENS for v in s),
            dtype=bool,
            count=n,
        )
        positions = np.flatnonzero(hit)
        if positions.size == 0:
            return None
        tokens = pd.Series(s.to_numpy(dtype=object)[hit]).value_counts()
        frac = positions.size / n
        examples = ", ".join(repr(t) for t in tokens.index[:3])
        return Finding(
            check=self.name,
            severity=Severity.WARN,
            message=(
                f"Column '{col}' has {positions.size} placeholder value(s) ({frac:.1%}) "
                f"that look like missing data: {examples}."
            ),
            column=col,
            detail={
                "n_disguised": int(positions.size),
                "fraction": frac,
                "tokens": {str(k): int(v) for k, v in tokens.items()},
                "kind": "disguised_null",
            },
            rows=[int(i) for i in positions],
        )

    def _numeric_sentinels(self, col: str, s: pd.Series, n: int) -> Finding | None:
        values = s.to_numpy(dtype=float, na_value=np.nan)
        finite = np.isfinite(values)
        min_count = max(_SENTINEL_MIN_COUNT, int(np.ceil(_SENTINEL_MIN_FRACTION * n)))
        candidates = {
            code: finite & (values == code)
            for code in _SENTINELS
            if int(np.sum(finite & (values == code))) >= min_count
        }
        if not candidates:
            return None
        any_candidate = np.zeros(n, dtype=bool)
        for mask in candidates.values():
            any_candidate |= mask
        rest = values[finite & ~any_candidate]
        if rest.size == 0:
            return None
        lo, hi = float(rest.min()), float(rest.max())
        sentinel_mask = np.zeros(n, dtype=bool)
        found: dict[str, int] = {}
        for code, mask in candidates.items():
            # A real sentinel sits beyond every genuine value on its side; a value
            # like 99 inside the data's range is just data.
            if (code < 0 and code < lo) or (code > 0 and code > hi):
                sentinel_mask |= mask
                found[f"{code:g}"] = int(mask.sum())
        if not found:
            return None
        positions = np.flatnonzero(sentinel_mask)
        frac = positions.size / n
        return Finding(
            check=self.name,
            severity=Severity.WARN,
            message=(
                f"Column '{col}' has {positions.size} likely missing-value sentinel(s) "
                f"({frac:.1%}): {', '.join(found)}."
            ),
            column=col,
            detail={
                "n_disguised": int(positions.size),
                "fraction": frac,
                "sentinels": found,
                "kind": "disguised_null",
            },
            rows=[int(i) for i in positions],
        )

    def _null_and_constant(self, ctx: LintContext) -> list[Finding]:
        findings: list[Finding] = []
        n = len(ctx.df)
        if n == 0:
            return findings
        for col in ctx.feature_columns:
            s = ctx.df[col]
            null_frac = float(s.isna().mean())
            if null_frac >= _NULL_ERROR:
                sev = Severity.ERROR
            elif null_frac >= _NULL_WARN:
                sev = Severity.WARN
            else:
                sev = None
            if sev is not None:
                findings.append(
                    Finding(
                        check=self.name,
                        severity=sev,
                        message=f"Column '{col}' is {null_frac:.0%} null.",
                        column=col,
                        detail={"null_fraction": null_frac, "kind": "high_null"},
                    )
                )
            if s.nunique(dropna=True) <= 1 and null_frac < 1.0:
                findings.append(
                    Finding(
                        check=self.name,
                        severity=Severity.WARN,
                        message=f"Column '{col}' is constant.",
                        column=col,
                        detail={"kind": "constant"},
                    )
                )
        return findings

    def _numeric_outliers(self, ctx: LintContext) -> list[Finding]:
        findings: list[Finding] = []
        for col in numeric_columns(ctx.df, exclude=ctx.target):
            s = ctx.df[col]
            values = s.to_numpy(dtype=float)
            finite = np.isfinite(values)
            v = values[finite]
            if v.size < 10 or np.unique(v).size < 3:
                continue
            outlier_finite_mask = self._robust_outlier_mask(v)
            if not outlier_finite_mask.any():
                continue
            positions = np.flatnonzero(finite)[outlier_finite_mask]
            frac = positions.size / len(s)
            sev = Severity.WARN if frac >= _OUTLIER_WARN_FRACTION else Severity.INFO
            findings.append(
                Finding(
                    check=self.name,
                    severity=sev,
                    message=(
                        f"Column '{col}' has {positions.size} numeric outlier(s) "
                        f"({frac:.1%}) by robust z-score."
                    ),
                    column=col,
                    detail={
                        "n_outliers": int(positions.size),
                        "fraction": frac,
                        "threshold_z": _ROBUST_Z,
                        "kind": "numeric_outlier",
                    },
                    rows=[int(i) for i in positions],
                )
            )
        return findings

    @staticmethod
    def _robust_outlier_mask(v: np.ndarray) -> np.ndarray:
        median = np.median(v)
        mad = np.median(np.abs(v - median))
        if mad > 0:
            z = _MAD_SCALE * (v - median) / mad
            return np.abs(z) > _ROBUST_Z
        # Degenerate MAD (heavy ties): fall back to the IQR rule.
        q1, q3 = np.percentile(v, [25, 75])
        iqr = q3 - q1
        if iqr <= 0:
            return np.zeros_like(v, dtype=bool)
        return (v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)

    def _out_of_range(self, ctx: LintContext) -> list[Finding]:
        findings: list[Finding] = []
        for col, (low, high) in self.ranges.items():
            if col not in ctx.df.columns:
                continue
            s = ctx.df[col]
            values = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
            oob = np.isfinite(values) & ((values < low) | (values > high))
            positions = np.flatnonzero(oob)
            if positions.size == 0:
                continue
            findings.append(
                Finding(
                    check=self.name,
                    severity=Severity.ERROR,
                    message=(
                        f"Column '{col}' has {positions.size} value(s) outside the "
                        f"declared range [{low}, {high}]."
                    ),
                    column=col,
                    detail={
                        "n_out_of_range": int(positions.size),
                        "low": low,
                        "high": high,
                        "kind": "out_of_range",
                    },
                    rows=[int(i) for i in positions],
                )
            )
        return findings
