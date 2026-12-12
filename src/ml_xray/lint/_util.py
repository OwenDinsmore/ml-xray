"""Shared helpers for lint checks: task inference, column typing, and building a
numeric design matrix from a mixed DataFrame.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "infer_task",
    "numeric_columns",
    "categorical_columns",
    "is_numeric",
    "design_matrix",
]


def is_numeric(s: pd.Series) -> bool:
    """Return ``True`` if ``s`` has a numeric (non-boolean-object) dtype."""
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def numeric_columns(df: pd.DataFrame, exclude: str | None = None) -> list[str]:
    """List numeric column names, optionally excluding one column."""
    cols = [c for c in df.columns if is_numeric(df[c])]
    if exclude is not None and exclude in cols:
        cols.remove(exclude)
    return cols


def categorical_columns(df: pd.DataFrame, exclude: str | None = None) -> list[str]:
    """List non-numeric (categorical/object/boolean) column names."""
    cols = [c for c in df.columns if not is_numeric(df[c])]
    if exclude is not None and exclude in cols:
        cols.remove(exclude)
    return cols


#: Most distinct integer values a target may take and still be read as class labels.
MAX_INFERRED_CLASSES = 20
#: Minimum average rows per distinct value for an integer target to be read as labels.
MIN_ROWS_PER_CLASS = 5


def _is_integral(y: pd.Series) -> bool:
    """Return ``True`` if every (non-null) value of numeric ``y`` is a whole number."""
    if pd.api.types.is_integer_dtype(y):
        return True
    values = y.to_numpy(dtype=float)
    return bool(np.all(np.isfinite(values)) and np.all(values == np.round(values)))


def infer_task(y: pd.Series) -> str:
    """Infer the learning task from a target column.

    Heuristic:

    * non-numeric targets (strings, booleans, categoricals) are classification;
    * integer-valued targets -- integer dtypes, and floats whose values are all
      whole numbers (e.g. integer labels upcast to float by a missing value) --
      are classification when they take at most ``MAX_INFERRED_CLASSES`` (20)
      distinct values with, on average, at least ``MIN_ROWS_PER_CLASS`` (5)
      rows per value (two distinct values are always classification);
    * floats with fractional values are regression unless they take very few
      distinct values (at most ``max(2, min(20, 5% of rows))``).

    The per-class threshold scales with the number of distinct values rather
    than with a fixed fraction of the rows, so small labelled datasets (e.g. a
    10-class problem with 100 rows) are not mistaken for regression. Pass
    ``task=`` explicitly to override the guess.

    Parameters
    ----------
    y : pandas.Series
        The target column.

    Returns
    -------
    {"classification", "regression"}
        The inferred task.
    """
    y = y.dropna()
    n = len(y)
    if n == 0:
        return "classification"
    if not is_numeric(y):
        return "classification"
    n_unique = y.nunique()
    if n_unique <= 2:
        return "classification"
    if _is_integral(y):
        if n_unique <= MAX_INFERRED_CLASSES and n >= MIN_ROWS_PER_CLASS * n_unique:
            return "classification"
        return "regression"
    # Fractional floats that only take a handful of values are really labels.
    if n_unique <= max(2, min(MAX_INFERRED_CLASSES, int(0.05 * n))):
        return "classification"
    return "regression"


def design_matrix(
    df: pd.DataFrame,
    *,
    exclude: str | None = None,
    max_cardinality: int = 50,
) -> tuple[np.ndarray, list[str]]:
    """Build a dense numeric matrix from mixed feature columns.

    Numeric columns are median-imputed; low-cardinality categoricals are
    one-hot encoded; high-cardinality categoricals are dropped. This is a
    deliberately small, dependency-light encoder used by model-based checks
    (e.g. label noise), not a general preprocessing pipeline.

    Parameters
    ----------
    df : pandas.DataFrame
        Feature frame (the caller should exclude the target).
    exclude : str, optional
        A column to leave out (e.g. the target if still present).
    max_cardinality : int
        Categoricals with more distinct levels than this are dropped rather than
        one-hot encoded, to avoid exploding the feature space.

    Returns
    -------
    (numpy.ndarray, list of str)
        The ``(n_rows, n_features)`` matrix and the generated feature names.
    """
    frames: list[pd.DataFrame] = []
    names: list[str] = []

    for col in df.columns:
        if exclude is not None and col == exclude:
            continue
        s = df[col]
        if is_numeric(s):
            filled = s.astype(float)
            median = filled.median()
            filled = filled.fillna(median if pd.notna(median) else 0.0)
            frames.append(filled.to_frame(col))
            names.append(col)
        else:
            if s.nunique(dropna=True) > max_cardinality:
                continue
            dummies = pd.get_dummies(s.astype("object"), prefix=col, dummy_na=False)
            if dummies.shape[1] == 0:
                continue
            frames.append(dummies.astype(float))
            names.extend(dummies.columns.tolist())

    if not frames:
        return np.zeros((len(df), 0), dtype=float), []

    matrix = pd.concat(frames, axis=1)
    return matrix.to_numpy(dtype=float), names
