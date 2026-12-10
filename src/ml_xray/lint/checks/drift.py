"""Train-vs-test distribution drift.

Given a ``split`` label, this check compares the reference split (``"train"`` if
present, else the largest split) against every other split value, column by
column:

- numeric columns: Population Stability Index (PSI) plus a two-sample
  Kolmogorov-Smirnov test;
- categorical columns: PSI over category frequencies plus the Jensen-Shannon
  divergence between the two distributions.

PSI and JSD are biased upward on small samples: with no drift at all, the
expected PSI over ``B`` bins is roughly ``(B - 1) * (1/n_ref + 1/n_cur)``, which
is ~0.24 for 150 train rows vs 50 test rows and 10 bins, right at the "large
shift" threshold. So the PSI / JSD thresholds only fire when the shift is also
statistically significant: a chi-square test of homogeneity over the same bins
(or categories) must reject at ``alpha = 0.05``. On large samples any shift big
enough to cross a threshold is significant, so behaviour there is unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, ks_2samp

from .._util import is_numeric
from ..base import Check, Finding, LintContext, Severity, register_check

__all__ = ["DriftCheck", "psi", "psi_test"]

# Standard PSI thresholds: <0.1 stable, 0.1-0.25 moderate shift, >0.25 large.
_PSI_WARN = 0.1
_PSI_ERROR = 0.25
_KS_ALPHA = 0.05
# Significance level for the chi-square homogeneity test that gates PSI / JSD.
_CHI2_ALPHA = 0.05
_JS_WARN = 0.1
_JS_ERROR = 0.2
_EPS = 1e-6


def psi(expected: np.ndarray, actual: np.ndarray, *, bins: int = 10) -> float:
    """Population Stability Index between a reference and a comparison sample.

    Parameters
    ----------
    expected : numpy.ndarray
        Reference (e.g. train) numeric values.
    actual : numpy.ndarray
        Comparison (e.g. test) numeric values.
    bins : int
        Number of quantile bins built from ``expected``.

    Returns
    -------
    float
        The PSI. ``0`` means identical distributions; larger is more shifted.
    """
    return psi_test(expected, actual, bins=bins)[0]


def psi_test(expected: np.ndarray, actual: np.ndarray, *, bins: int = 10) -> tuple[float, float]:
    """PSI plus the p-value of a chi-square homogeneity test on the same bins.

    The p-value answers "could two samples from one distribution produce bin
    counts this different?". Use it to tell a real shift from small-sample
    noise, since PSI alone is inflated when either sample is small.

    Parameters
    ----------
    expected, actual, bins
        As for :func:`psi`.

    Returns
    -------
    (float, float)
        ``(psi, p_value)``. Degenerate inputs (empty, or a single bin) return
        ``(0.0, 1.0)``.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if expected.size == 0 or actual.size == 0:
        return 0.0, 1.0
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:
        return 0.0, 1.0
    edges[0], edges[-1] = -np.inf, np.inf
    e_counts, _ = np.histogram(expected, bins=edges)
    a_counts, _ = np.histogram(actual, bins=edges)
    return _psi_from_counts(e_counts, a_counts), _homogeneity_pvalue(e_counts, a_counts)


def _psi_from_counts(e_counts: np.ndarray, a_counts: np.ndarray) -> float:
    e_frac = e_counts / max(e_counts.sum(), 1)
    a_frac = a_counts / max(a_counts.sum(), 1)
    e_frac = np.clip(e_frac, _EPS, None)
    a_frac = np.clip(a_frac, _EPS, None)
    return float(np.sum((a_frac - e_frac) * np.log(a_frac / e_frac)))


def _homogeneity_pvalue(e_counts: np.ndarray, a_counts: np.ndarray) -> float:
    """Chi-square test that two count vectors come from the same distribution."""
    table = np.vstack([np.asarray(e_counts, float), np.asarray(a_counts, float)])
    table = table[:, table.sum(axis=0) > 0]
    if table.shape[1] < 2 or (table.sum(axis=1) == 0).any():
        return 1.0
    p = float(chi2_contingency(table, correction=False).pvalue)
    return p if np.isfinite(p) else 1.0


def _categorical_psi(expected: pd.Series, actual: pd.Series) -> tuple[float, float, float]:
    """Return (PSI, Jensen-Shannon divergence, homogeneity p-value) over categories."""
    e_counts = expected.value_counts()
    a_counts = actual.value_counts()
    levels = e_counts.index.union(a_counts.index)
    e_n = e_counts.reindex(levels).fillna(0).to_numpy(dtype=float)
    a_n = a_counts.reindex(levels).fillna(0).to_numpy(dtype=float)
    e_frac = np.clip(e_n / max(len(expected), 1), _EPS, None)
    a_frac = np.clip(a_n / max(len(actual), 1), _EPS, None)
    psi_val = float(np.sum((a_frac - e_frac) * np.log(a_frac / e_frac)))
    js = float(jensenshannon(e_frac, a_frac, base=2) ** 2)
    if not np.isfinite(js):
        js = 0.0
    return psi_val, js, _homogeneity_pvalue(e_n, a_n)


@register_check
class DriftCheck(Check):
    """Flag feature columns whose distribution shifts across splits."""

    name = "drift"
    description = (
        "Train-vs-test distribution drift via PSI, KS test, and Jensen-Shannon divergence."
    )

    def run(self, ctx: LintContext) -> list[Finding]:
        split = ctx.split
        if split is None or split.nunique(dropna=True) < 2:
            return []

        split = split.reset_index(drop=True)
        df = ctx.df.reset_index(drop=True)
        ref_value = self._reference_split(split)
        ref_mask = (split == ref_value).to_numpy()

        findings: list[Finding] = []
        for other in sorted(v for v in split.dropna().unique() if v != ref_value):
            other_mask = (split == other).to_numpy()
            for col in ctx.feature_columns:
                series = df[col]
                ref = series[ref_mask]
                cur = series[other_mask]
                if is_numeric(series):
                    finding = self._numeric_drift(col, ref, cur, ref_value, other)
                else:
                    finding = self._categorical_drift(col, ref, cur, ref_value, other)
                if finding is not None:
                    findings.append(finding)
        return findings

    @staticmethod
    def _reference_split(split: pd.Series) -> object:
        values = set(split.dropna().unique())
        for candidate in ("train", "TRAIN", "Train"):
            if candidate in values:
                return candidate
        return split.value_counts().idxmax()

    def _numeric_drift(
        self, col: str, ref: pd.Series, cur: pd.Series, ref_value: object, other: object
    ) -> Finding | None:
        ref_v = ref.dropna().astype(float).to_numpy()
        cur_v = cur.dropna().astype(float).to_numpy()
        if ref_v.size < 5 or cur_v.size < 5:
            return None
        psi_val, psi_p = psi_test(ref_v, cur_v)
        ks = ks_2samp(ref_v, cur_v)
        ks_stat, ks_p = float(ks.statistic), float(ks.pvalue)
        sev = self._severity_from_psi(psi_val, ks_p, psi_p)
        if sev is None:
            return None
        return Finding(
            check=self.name,
            severity=sev,
            message=(
                f"Numeric column '{col}' drifts between split '{ref_value}' and "
                f"'{other}' (PSI={psi_val:.3f}, KS p={ks_p:.3g})."
            ),
            column=col,
            detail={
                "psi": psi_val,
                "psi_pvalue": psi_p,
                "ks_statistic": ks_stat,
                "ks_pvalue": ks_p,
                "reference_split": ref_value,
                "comparison_split": other,
                "kind": "numeric",
            },
        )

    def _categorical_drift(
        self, col: str, ref: pd.Series, cur: pd.Series, ref_value: object, other: object
    ) -> Finding | None:
        ref_v = ref.dropna().astype("object")
        cur_v = cur.dropna().astype("object")
        if len(ref_v) < 5 or len(cur_v) < 5:
            return None
        psi_val, js, chi2_p = _categorical_psi(ref_v, cur_v)
        sev = self._severity_from_js(psi_val, js, chi2_p)
        if sev is None:
            return None
        return Finding(
            check=self.name,
            severity=sev,
            message=(
                f"Categorical column '{col}' drifts between split '{ref_value}' and "
                f"'{other}' (JSD={js:.3f}, PSI={psi_val:.3f})."
            ),
            column=col,
            detail={
                "psi": psi_val,
                "jensen_shannon": js,
                "chi2_pvalue": chi2_p,
                "reference_split": ref_value,
                "comparison_split": other,
                "kind": "categorical",
            },
        )

    @staticmethod
    def _severity_from_psi(psi_val: float, ks_p: float, psi_p: float = 0.0) -> Severity | None:
        # PSI thresholds count only when the binned shift is significant; the KS
        # test is already a significance test and can raise a WARN on its own.
        significant = psi_p < _CHI2_ALPHA
        if significant and psi_val >= _PSI_ERROR:
            return Severity.ERROR
        if (significant and psi_val >= _PSI_WARN) or ks_p < _KS_ALPHA:
            return Severity.WARN
        return None

    @staticmethod
    def _severity_from_js(psi_val: float, js: float, chi2_p: float = 0.0) -> Severity | None:
        if chi2_p >= _CHI2_ALPHA:
            return None
        if psi_val >= _PSI_ERROR or js >= _JS_ERROR:
            return Severity.ERROR
        if psi_val >= _PSI_WARN or js >= _JS_WARN:
            return Severity.WARN
        return None
