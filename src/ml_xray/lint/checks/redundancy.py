"""Redundant-feature checks: duplicated columns, relabelled encodings, and
(multi)collinearity.

Redundant features rarely break training outright, but they inflate the feature
count, destabilise linear-model coefficients and their interpretation, split
feature importance between copies, and often betray a pipeline bug (a column
joined twice, an ID and its lookup name both kept, a unit conversion left in).
The check reports four related problems, from most to least specific, and never
reports the same pair twice:

- **duplicate_columns** - feature columns with identical values (missing values
  compared as equal), e.g. the same field joined in twice under two names.
- **one_to_one** - columns that are an exact relabelling of one another (a
  bijection between their values), e.g. ``country`` and ``country_code`` or a
  category and its integer code.
- **high_correlation** - numeric pairs whose absolute Pearson *or* Spearman
  correlation is at least ``corr_threshold`` (Spearman catches monotone
  transforms such as ``x`` and ``log(x)``).
- **multicollinearity** - numeric columns that are (close to) a linear
  combination of *several* other columns, measured by the variance inflation
  factor ``VIF = 1 / (1 - R^2)``. These are invisible pairwise, e.g.
  ``total = a + b + c``. Columns are eliminated one at a time (highest VIF
  first) so one dependency yields one finding, not one per member.

The target column is excluded throughout; feature/target redundancy is the
leakage check's job. Constant columns are skipped (the imbalance and outliers
checks already report them).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .._util import is_numeric
from ..base import Check, Finding, LintContext, Severity, register_check

__all__ = ["RedundancyCheck"]


@register_check
class RedundancyCheck(Check):
    """Flag duplicated, relabelled, highly correlated, and collinear features.

    Parameters
    ----------
    corr_threshold : float
        Minimum absolute Pearson/Spearman correlation for a numeric pair to be
        reported (INFO).
    corr_warn : float
        Absolute correlation at or above which a pair is a WARN (effectively the
        same feature).
    vif_threshold : float
        Minimum variance inflation factor for a multicollinearity finding (INFO).
        10 is the conventional rule of thumb.
    vif_warn : float
        VIF at or above which a column is a WARN (``R^2 >= 0.999``: an
        essentially exact linear combination of other columns).
    max_cardinality : int
        Columns with more distinct values than this are not tested for
        one-to-one relabelling (ID-like columns biject with anything unique).
    min_rows : int
        Minimum number of jointly non-missing rows for correlation and VIF.
    max_vif_columns : int
        VIF is skipped when more numeric columns than this remain after pairwise
        de-duplication (cost grows with the fourth power of the column count).
    """

    name = "redundancy"
    description = (
        "Duplicate columns, one-to-one relabelled columns, highly correlated "
        "numeric pairs, and multicollinearity (VIF)."
    )

    def __init__(
        self,
        *,
        corr_threshold: float = 0.95,
        corr_warn: float = 0.99,
        vif_threshold: float = 10.0,
        vif_warn: float = 1000.0,
        max_cardinality: int = 100,
        min_rows: int = 20,
        max_vif_columns: int = 200,
    ) -> None:
        if not 0.0 < corr_threshold <= corr_warn <= 1.0:
            raise ValueError("need 0 < corr_threshold <= corr_warn <= 1")
        if not 1.0 < vif_threshold <= vif_warn:
            raise ValueError("need 1 < vif_threshold <= vif_warn")
        self.corr_threshold = corr_threshold
        self.corr_warn = corr_warn
        self.vif_threshold = vif_threshold
        self.vif_warn = vif_warn
        self.max_cardinality = max_cardinality
        self.min_rows = min_rows
        self.max_vif_columns = max_vif_columns

    def run(self, ctx: LintContext) -> list[Finding]:
        df = ctx.df
        cols = [c for c in ctx.feature_columns if _nunique(df[c]) > 1]
        if len(cols) < 2:
            return []

        findings: list[Finding] = []
        # Columns already explained as a copy/relabelling of a kept column are
        # dropped from every later (weaker) test so each problem is reported once.
        dup_findings, redundant = self._duplicate_columns(df, cols)
        findings.extend(dup_findings)
        cols = [c for c in cols if c not in redundant]

        bij_findings, relabelled = self._one_to_one(df, cols)
        findings.extend(bij_findings)
        cols = [c for c in cols if c not in relabelled]

        numeric = [c for c in cols if is_numeric(df[c])]
        corr_findings, correlated = self._high_correlation(df, numeric)
        findings.extend(corr_findings)

        findings.extend(self._multicollinearity(df, numeric, correlated))
        return findings

    # -- duplicate columns ---------------------------------------------------

    def _duplicate_columns(
        self, df: pd.DataFrame, cols: list[str]
    ) -> tuple[list[Finding], set[str]]:
        # Bucket by a content hash first, then confirm with an exact comparison
        # so hash collisions can never produce a false finding.
        buckets: dict[int, list[str]] = {}
        for c in cols:
            try:
                hashed = pd.util.hash_pandas_object(df[c], index=False)
            except TypeError:  # unhashable cells (lists, dicts): compare as text
                hashed = pd.util.hash_pandas_object(df[c].astype(str), index=False)
            h = int(hashed.sum())
            buckets.setdefault(h, []).append(c)

        findings: list[Finding] = []
        redundant: set[str] = set()
        for members in buckets.values():
            remaining = list(members)
            while len(remaining) > 1:
                keep = remaining[0]
                group = [keep] + [c for c in remaining[1:] if df[keep].equals(df[c])]
                remaining = [c for c in remaining[1:] if c not in group]
                if len(group) < 2:
                    continue
                copies = group[1:]
                redundant.update(copies)
                findings.append(
                    Finding(
                        check=self.name,
                        severity=Severity.WARN,
                        message=(
                            f"Column '{keep}' is duplicated by "
                            f"{_quote_list(copies)} (identical values)."
                        ),
                        column=keep,
                        detail={"kind": "duplicate_columns", "columns": group},
                    )
                )
        return findings, redundant

    # -- one-to-one relabelling ----------------------------------------------

    def _one_to_one(self, df: pd.DataFrame, cols: list[str]) -> tuple[list[Finding], set[str]]:
        n = len(df)
        codes: dict[str, np.ndarray] = {}
        card: dict[str, int] = {}
        for c in cols:
            try:
                k = int(df[c].nunique(dropna=False))
            except TypeError:  # unhashable cells
                continue
            # ID-like columns (all or mostly unique) trivially biject with any
            # other unique column; that is not a meaningful redundancy.
            if k > self.max_cardinality or k > n // 2:
                continue
            # Missing values get their own code so "missing in A iff missing in
            # B" is part of the mapping being tested.
            try:
                arr, _ = pd.factorize(df[c], use_na_sentinel=True)
            except TypeError:  # unhashable cells
                continue
            codes[c] = arr.astype(np.int64) + 1
            card[c] = k

        findings: list[Finding] = []
        relabelled: set[str] = set()
        names = list(codes)
        for i, a in enumerate(names):
            if a in relabelled:
                continue
            group: list[str] = []
            for b in names[i + 1 :]:
                if b in relabelled or card[a] != card[b]:
                    continue
                pairs = codes[a] * (card[b] + 1) + codes[b]
                if len(np.unique(pairs)) == card[a]:
                    group.append(b)
            if not group:
                continue
            relabelled.update(group)
            mapping = (
                df[[a, group[0]]]
                .drop_duplicates()
                .head(10)
                .astype(object)
                .where(lambda d: d.notna(), None)
            )
            findings.append(
                Finding(
                    check=self.name,
                    severity=Severity.WARN,
                    message=(
                        f"Column '{a}' is a one-to-one relabelling of {_quote_list(group)} "
                        f"({card[a]} levels map 1:1) - keep only one."
                    ),
                    column=a,
                    detail={
                        "kind": "one_to_one",
                        "columns": [a, *group],
                        "n_levels": card[a],
                        "example_mapping": [
                            [_jsonable(x), _jsonable(y)] for x, y in mapping.itertuples(index=False)
                        ],
                    },
                )
            )
        return findings, relabelled

    # -- pairwise correlation -------------------------------------------------

    def _high_correlation(
        self, df: pd.DataFrame, numeric: list[str]
    ) -> tuple[list[Finding], set[frozenset[str]]]:
        if len(numeric) < 2:
            return [], set()
        x = df[numeric].astype(float).replace([np.inf, -np.inf], np.nan)
        x = x.loc[:, x.nunique(dropna=True) > 1]
        if x.shape[1] < 2:
            return [], set()
        pearson, spearman = _correlations(x, self.min_rows)

        findings: list[Finding] = []
        pairs: set[frozenset[str]] = set()
        names = list(x.columns)
        # A column already reported as a WARN-level near-copy of an earlier one
        # is not paired again: with ``a``, ``2*a`` and ``exp(a)`` that gives two
        # findings (a~2a, a~exp(a)) rather than three.
        absorbed: set[str] = set()
        for i, a in enumerate(names):
            if a in absorbed:
                continue
            for b in names[i + 1 :]:
                if b in absorbed:
                    continue
                r = pearson.at[a, b]
                rho = spearman.at[a, b]
                vals = [abs(v) for v in (r, rho) if pd.notna(v)]
                if not vals:
                    continue
                strength = max(vals)
                if strength < self.corr_threshold:
                    continue
                pairs.add(frozenset((a, b)))
                sev = Severity.WARN if strength >= self.corr_warn else Severity.INFO
                if sev is Severity.WARN:
                    absorbed.add(b)
                n_pair = int(x[[a, b]].notna().all(axis=1).sum())
                linear = pd.notna(r) and abs(r) >= self.corr_threshold
                kind_text = "linearly" if linear else "monotonically"
                findings.append(
                    Finding(
                        check=self.name,
                        severity=sev,
                        message=(
                            f"Columns '{a}' and '{b}' are {kind_text} near-redundant "
                            f"(pearson={_fmt(r)}, spearman={_fmt(rho)}, n={n_pair})."
                        ),
                        column=a,
                        detail={
                            "kind": "high_correlation",
                            "columns": [a, b],
                            "pearson": _float_or_none(r),
                            "spearman": _float_or_none(rho),
                            "n": n_pair,
                            "threshold": self.corr_threshold,
                        },
                    )
                )
        return findings, pairs

    # -- multicollinearity (VIF) ------------------------------------------------

    def _multicollinearity(
        self,
        df: pd.DataFrame,
        numeric: list[str],
        correlated: set[frozenset[str]],
    ) -> list[Finding]:
        # Keep one representative of each highly correlated pair: the partner is
        # already reported, and leaving both in would give both an infinite VIF
        # that says nothing new.
        dropped: set[str] = set()
        for pair in sorted(correlated, key=sorted):
            a, b = sorted(pair)
            if a not in dropped and b not in dropped:
                dropped.add(b)
        cols = [c for c in numeric if c not in dropped]
        if len(cols) < 3 or len(cols) > self.max_vif_columns:
            return []

        x = df[cols].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        x = x.loc[:, x.std(ddof=0) > 0]
        if x.shape[1] < 3 or len(x) < max(self.min_rows, 2 * x.shape[1] + 1):
            return []
        z = ((x - x.mean()) / x.std(ddof=0)).to_numpy()
        names = list(x.columns)
        n = z.shape[0]
        # All regressions run on the k x k correlation matrix (standardized
        # columns, so no intercept is needed): cost is independent of n.
        corr = (z.T @ z) / n

        # Iterative elimination: report the most collinear column, drop it, and
        # recompute. For ``total = a + b + c`` all four columns start with an
        # infinite VIF, but removing one resolves the others, so the single
        # real dependency is reported once instead of four times.
        findings: list[Finding] = []
        active = list(range(len(names)))
        while len(active) >= 3:
            best: tuple[float, int, np.ndarray, np.ndarray] | None = None
            for j in active:
                others = np.array([i for i in active if i != j])
                rhs = corr[others, j]
                coef, *_ = np.linalg.lstsq(corr[np.ix_(others, others)], rhs, rcond=None)
                # Column j has unit variance, so R^2 = explained variance.
                r2 = float(min(max(rhs @ coef, 0.0), 1.0))
                if best is None or r2 > best[0]:
                    best = (r2, j, others, coef)
            assert best is not None
            r2, j, others, weights = best
            vif = math.inf if r2 >= 1.0 - 1e-10 else 1.0 / (1.0 - r2)
            if vif < self.vif_threshold:
                break
            active.remove(j)
            col = names[j]
            order = np.argsort(-np.abs(weights))[:5]
            top = [
                {"column": names[others[i]], "std_coef": float(weights[i])}
                for i in order
                if abs(weights[i]) > 1e-6
            ]
            sev = Severity.WARN if vif >= self.vif_warn else Severity.INFO
            vif_text = "inf" if math.isinf(vif) else f"{vif:.1f}"
            exact = "almost exactly " if sev is Severity.WARN else ""
            findings.append(
                Finding(
                    check=self.name,
                    severity=sev,
                    message=(
                        f"Column '{col}' is {exact}a linear combination of other features "
                        f"(VIF={vif_text}, R^2={r2:.4f}; mainly "
                        f"{_quote_list([t['column'] for t in top[:3]])})."
                    ),
                    column=col,
                    detail={
                        "kind": "multicollinearity",
                        "vif": None if math.isinf(vif) else vif,
                        "r2": r2,
                        "n": int(n),
                        "threshold": self.vif_threshold,
                        "top_contributors": top,
                    },
                )
            )
        return findings


def _correlations(x: pd.DataFrame, min_rows: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pearson and Spearman matrices; a fast dense path when nothing is missing."""
    if x.notna().all().all():
        if len(x) < min_rows:
            empty = pd.DataFrame(np.nan, index=x.columns, columns=x.columns)
            return empty, empty.copy()
        cols = x.columns
        with np.errstate(invalid="ignore", divide="ignore"):
            p = np.corrcoef(x.to_numpy(), rowvar=False)
            r = np.corrcoef(x.rank().to_numpy(), rowvar=False)
        return pd.DataFrame(p, index=cols, columns=cols), pd.DataFrame(r, index=cols, columns=cols)
    return (
        x.corr(method="pearson", min_periods=min_rows),
        x.corr(method="spearman", min_periods=min_rows),
    )


def _nunique(s: pd.Series) -> int:
    try:
        return int(s.nunique(dropna=False))
    except TypeError:  # unhashable cells (lists, dicts)
        return int(s.astype(str).nunique(dropna=False))


def _quote_list(cols: list[str]) -> str:
    return ", ".join(f"'{c}'" for c in cols) if cols else "(none)"


def _fmt(v: float) -> str:
    return "n/a" if v is None or pd.isna(v) else f"{v:+.3f}"


def _float_or_none(v: float) -> float | None:
    return None if v is None or pd.isna(v) else float(v)


def _jsonable(v: object) -> object:
    if v is None:
        return None
    if isinstance(v, (np.generic,)):
        return v.item()
    if isinstance(v, (str, int, float, bool)):
        return v
    return str(v)
