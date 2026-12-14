"""Time-ordering checks for datasets with date/time columns.

A random train/test split of time-ordered data is one of the most common ways
offline metrics overstate production performance: the model is trained on rows
that happened *after* the rows it is evaluated on, so it gets to "see the
future" (look-ahead leakage). Nothing else in the linter notices this, because
every individual row and column looks fine.

For every date/time feature column (``datetime64`` columns, plus string columns
that consistently parse as dates) this check reports:

- **interleaved_split** -- with a ``split``, the evaluation rows are scattered
  across the training period instead of following it. Measured by the
  *look-ahead fraction*: the probability that a random training row is later
  than a random evaluation row (ties count half; ``0`` = clean forward split,
  ``0.5`` = random split, ``1`` = evaluated entirely on the past). ``WARN`` when
  the target also trends over time (the leak then inflates metrics directly),
  ``INFO`` otherwise.
- **eval_before_train** -- the evaluation split is (almost) entirely *earlier*
  than the training split (look-ahead fraction >= 0.9): the split is backwards.
- **split_overlap** -- a mostly time-based split whose boundary leaks: a few
  training rows are dated after the evaluation period begins (or evaluation
  rows before training ends). The smaller set of offending rows is listed.
- **out_of_range_time** -- a clean time-based split where every evaluation row
  lies after the training range, so a model that uses the raw timestamp as a
  feature can only extrapolate (trees treat every eval row as "latest train").
- **target_time_trend** -- without a split: the target's distribution changes
  over time (Spearman for regression, Cramér's V over time quintiles for
  classification), so a random split will overstate performance.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from .._util import infer_task
from ..base import Check, Finding, LintContext, Severity, register_check

__all__ = ["TemporalCheck", "as_datetime", "is_timeline", "lookahead_fraction"]

#: Columns with fewer distinct timestamps are not treated as a timeline.
_MIN_UNIQUE = 5
#: String columns must parse as dates for at least this share of non-null values.
_PARSE_FRACTION = 0.9
#: Look-ahead fraction bands.
_BACKWARD = 0.9
_INTERLEAVED = 0.2
#: Target-trend test.
_TREND_ALPHA = 1e-3
_TREND_MIN_ROWS = 50
_TREND_MIN_RHO = 0.2
_TREND_MIN_CRAMERS_V = 0.1
_TREND_BINS = 5
#: Cap on row indices attached to a finding.
_MAX_ROWS = 1000

_DATE_LIKE = re.compile(
    r"^\s*(\d{4}[-/.]\d{1,2}([-/.]\d{1,2})?|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|\d{1,2}\s+[A-Za-z]{3,9}\.?\s+\d{2,4}|[A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{2,4})"
)


def as_datetime(s: pd.Series) -> pd.Series | None:
    """Return ``s`` as a UTC ``datetime64`` Series, or ``None`` if it is not a date column.

    ``datetime64`` columns (naive or tz-aware) are accepted directly. Object /
    string columns are accepted when at least 90% of a sample of their non-null
    values look like dates (``2024-01-31``, ``31/01/2024``, ``Jan 31, 2024``, ...)
    *and* at least 90% of all non-null values parse. Numeric columns are never
    treated as dates (an integer year or epoch is indistinguishable from a count).

    Parameters
    ----------
    s : pandas.Series
        Candidate column.

    Returns
    -------
    pandas.Series or None
        Parsed timestamps aligned to ``s`` (unparseable values are ``NaT``), or
        ``None`` when ``s`` is not a date/time column.
    """
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s, utc=True)
    if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
        return None
    values = s.dropna()
    if len(values) == 0:
        return None
    sample = values.head(200).astype(str)
    if sample.map(lambda v: bool(_DATE_LIKE.match(v))).mean() < _PARSE_FRACTION:
        return None
    parsed = _parse(s)
    if parsed is None or parsed[s.notna()].notna().mean() < _PARSE_FRACTION:
        return None
    return parsed


def is_timeline(s: pd.Series) -> bool:
    """``True`` if ``s`` is a date/time column with enough distinct values to order rows.

    These are the columns :class:`TemporalCheck` analyses. Other checks use this
    to avoid treating timestamps as categories (where every value is a rare level
    and any split "drifts").
    """
    t = as_datetime(s)
    return t is not None and t.nunique(dropna=True) >= _MIN_UNIQUE


def _parse(s: pd.Series) -> pd.Series | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            parsed = pd.to_datetime(s, errors="coerce", utc=True)
        except (TypeError, ValueError, OverflowError):
            parsed = None
        if parsed is None or parsed[s.notna()].notna().mean() < _PARSE_FRACTION:
            try:  # pandas >= 2: per-element format inference
                parsed = pd.to_datetime(s, errors="coerce", utc=True, format="mixed")
            except (TypeError, ValueError, OverflowError):
                return parsed
    return parsed


def _ordinal(t: pd.Series) -> np.ndarray:
    """Timestamps as float nanoseconds (NaT -> NaN), for ranking."""
    out = np.full(len(t), np.nan)
    mask = t.notna().to_numpy()
    if mask.any():
        naive = t[mask].dt.tz_convert("UTC").dt.tz_localize(None)
        out[mask] = naive.to_numpy(dtype="datetime64[ns]").astype("int64").astype(float)
    return out


def lookahead_fraction(train: np.ndarray, other: np.ndarray) -> float:
    """Probability that a random ``train`` value exceeds a random ``other`` value.

    Ties count half, so this is the Mann-Whitney ``U`` statistic of ``train``
    divided by ``len(train) * len(other)``. For timestamps: ``0`` means every
    training row precedes every evaluation row (a clean forward split), ``0.5``
    a random split, ``1`` an evaluation set entirely in the past.

    Parameters
    ----------
    train, other : numpy.ndarray
        1-D arrays of comparable values without NaNs.

    Returns
    -------
    float
        The look-ahead fraction in ``[0, 1]`` (``nan`` if either side is empty).
    """
    train = np.asarray(train, dtype=float)
    other = np.asarray(other, dtype=float)
    n1, n2 = len(train), len(other)
    if n1 == 0 or n2 == 0:
        return float("nan")
    ranks = stats.rankdata(np.concatenate([train, other]))
    u_train = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
    return float(u_train / (n1 * n2))


def _iso(value: float) -> str:
    return pd.Timestamp(int(value), tz="UTC").isoformat()


@register_check
class TemporalCheck(Check):
    """Flag look-ahead leakage from splits that ignore time order, and time trends.

    Parameters
    ----------
    columns : list of str, optional
        Date/time columns to analyse. By default every feature column that is a
        ``datetime64`` dtype or a string column that consistently parses as dates.
    """

    name = "temporal"
    description = (
        "Look-ahead leakage from splits that interleave in time, backwards splits, "
        "and targets that trend over time."
    )

    def __init__(self, columns: list[str] | None = None) -> None:
        self.columns = list(columns) if columns is not None else None

    def run(self, ctx: LintContext) -> list[Finding]:
        df = ctx.df.reset_index(drop=True)
        candidates = self.columns if self.columns is not None else ctx.feature_columns
        findings: list[Finding] = []
        for col in candidates:
            if col not in df.columns or col == ctx.target:
                continue
            t = as_datetime(df[col])
            if t is None or t.nunique(dropna=True) < _MIN_UNIQUE:
                continue
            ordinal = _ordinal(t)
            trend = self._target_trend(ctx, df, ordinal)
            if ctx.split is not None and ctx.split.nunique(dropna=True) >= 2:
                findings.extend(self._split_findings(ctx, col, ordinal, trend))
            elif trend is not None:
                findings.append(self._trend_finding(col, trend))
        return findings

    # ------------------------------------------------------------------ split
    @staticmethod
    def _reference_split(split: pd.Series) -> object:
        values = set(split.dropna().unique())
        for candidate in ("train", "TRAIN", "Train"):
            if candidate in values:
                return candidate
        return split.value_counts().idxmax()

    def _split_findings(
        self, ctx: LintContext, col: str, ordinal: np.ndarray, trend: dict | None
    ) -> list[Finding]:
        split = ctx.split.reset_index(drop=True)
        ref = self._reference_split(split)
        valid = ~np.isnan(ordinal)
        train_mask = (split == ref).to_numpy() & valid
        train = ordinal[train_mask]
        findings: list[Finding] = []
        others = [v for v in split.dropna().unique() if v != ref]
        for other in sorted(others, key=str):
            other_mask = (split == other).to_numpy() & valid
            ev = ordinal[other_mask]
            if len(train) == 0 or len(ev) == 0:
                continue
            la = lookahead_fraction(train, ev)
            detail = {
                "lookahead_fraction": la,
                "reference_split": ref,
                "comparison_split": other,
                "n_reference": int(len(train)),
                "n_comparison": int(len(ev)),
                "reference_range": [_iso(train.min()), _iso(train.max())],
                "comparison_range": [_iso(ev.min()), _iso(ev.max())],
            }
            if trend is not None:
                detail["target_trend"] = trend
            if la >= _BACKWARD:
                findings.append(
                    Finding(
                        check=self.name,
                        severity=Severity.WARN,
                        message=(
                            f"Split '{other}' is earlier than split '{ref}' on '{col}' "
                            f"(look-ahead fraction {la:.2f}): the model is trained on the "
                            "future and evaluated on the past."
                        ),
                        column=col,
                        detail={**detail, "kind": "eval_before_train"},
                    )
                )
            elif la >= _INTERLEAVED:
                severity = Severity.WARN if trend is not None else Severity.INFO
                why = (
                    " and the target trends over time, so evaluation metrics are inflated"
                    if trend is not None
                    else ""
                )
                findings.append(
                    Finding(
                        check=self.name,
                        severity=severity,
                        message=(
                            f"Split '{ref}' vs '{other}' interleaves in time on '{col}' "
                            f"(look-ahead fraction {la:.2f}; 0 = forward split, 0.5 = random)"
                            f"{why}. If rows are time-ordered, split by '{col}' instead."
                        ),
                        column=col,
                        detail={**detail, "kind": "interleaved_split"},
                    )
                )
            elif la > 0 and (boundary := self._boundary_rows(train_mask, other_mask, ordinal)):
                rows, which = boundary
                culprit = ref if which == "reference" else other
                findings.append(
                    Finding(
                        check=self.name,
                        severity=Severity.INFO,
                        message=(
                            f"Split '{ref}' vs '{other}' is time-ordered on '{col}' except for "
                            f"{len(rows)} row(s) of '{culprit}' on the wrong side of the "
                            f"boundary (look-ahead fraction {la:.3f}); move or drop them for a "
                            "clean forward split."
                        ),
                        column=col,
                        detail={
                            **detail,
                            "n_boundary_rows": int(len(rows)),
                            "boundary_rows_split": culprit,
                            "kind": "split_overlap",
                        },
                        rows=[int(i) for i in rows[:_MAX_ROWS]],
                    )
                )
            elif ev.min() > train.max():
                findings.append(
                    Finding(
                        check=self.name,
                        severity=Severity.INFO,
                        message=(
                            f"Every row of split '{other}' lies after the '{ref}' range on "
                            f"'{col}'; used as a raw feature, '{col}' can only be "
                            "extrapolated - prefer relative or calendar features."
                        ),
                        column=col,
                        detail={**detail, "kind": "out_of_range_time"},
                    )
                )
        return findings

    @staticmethod
    def _boundary_rows(train_mask, other_mask, ordinal):
        """Smallest set of rows breaking an otherwise forward split, or ``None``.

        Either the reference rows dated after the comparison split starts, or the
        comparison rows dated before the reference split ends - whichever is
        fewer (one stray early test row should not implicate the whole train set).
        """
        train, ev = ordinal[train_mask], ordinal[other_mask]
        late = np.flatnonzero(train_mask & (ordinal > ev.min()))
        early = np.flatnonzero(other_mask & (ordinal < train.max()))
        if len(late) == 0 and len(early) == 0:
            return None  # only ties on the boundary timestamp
        if len(early) and (len(late) == 0 or len(early) < len(late)):
            return early, "comparison"
        return late, "reference"

    # ------------------------------------------------------------------ trend
    def _target_trend(self, ctx: LintContext, df: pd.DataFrame, ordinal: np.ndarray):
        if ctx.target is None or ctx.target not in df.columns:
            return None
        y = df[ctx.target]
        mask = ~np.isnan(ordinal) & y.notna().to_numpy()
        if mask.sum() < _TREND_MIN_ROWS:
            return None
        t = ordinal[mask]
        yv = y[mask]
        task = ctx.task or infer_task(y)
        if task == "regression":
            yv = pd.to_numeric(yv, errors="coerce")
            ok = yv.notna().to_numpy()
            if ok.sum() < _TREND_MIN_ROWS or yv[ok].nunique() < 2:
                return None
            rho, p = stats.spearmanr(t[ok], yv[ok].to_numpy())
            if not np.isfinite(rho) or abs(rho) < _TREND_MIN_RHO or p >= _TREND_ALPHA:
                return None
            return {"method": "spearman", "effect": float(rho), "p_value": float(p)}

        if yv.nunique() < 2:
            return None
        try:
            bins = pd.qcut(pd.Series(t).rank(method="first"), _TREND_BINS, labels=False)
        except ValueError:
            return None
        table = pd.crosstab(bins.to_numpy(), yv.astype(str).to_numpy())
        if table.shape[0] < 2 or table.shape[1] < 2:
            return None
        chi2, p, _, _ = stats.chi2_contingency(table.to_numpy())
        n = table.to_numpy().sum()
        v = float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))
        if v < _TREND_MIN_CRAMERS_V or p >= _TREND_ALPHA:
            return None
        rates = table.div(table.sum(axis=1), axis=0)
        change = (rates.iloc[-1] - rates.iloc[0]).abs()
        cls = change.idxmax()
        return {
            "method": "cramers_v",
            "effect": v,
            "p_value": float(p),
            "class": cls,
            "first_period_rate": float(rates[cls].iloc[0]),
            "last_period_rate": float(rates[cls].iloc[-1]),
        }

    def _trend_finding(self, col: str, trend: dict) -> Finding:
        if trend["method"] == "spearman":
            what = f"Spearman rho {trend['effect']:+.2f}"
        else:
            what = (
                f"class '{trend['class']}' rate {trend['first_period_rate']:.1%} in the "
                f"earliest fifth vs {trend['last_period_rate']:.1%} in the latest; "
                f"Cramér's V {trend['effect']:.2f}"
            )
        return Finding(
            check=self.name,
            severity=Severity.INFO,
            message=(
                f"Target trends over '{col}' ({what}, p={trend['p_value']:.1g}); a random "
                f"split will overstate performance - validate on a split by '{col}'."
            ),
            column=col,
            detail={**trend, "kind": "target_time_trend"},
        )
