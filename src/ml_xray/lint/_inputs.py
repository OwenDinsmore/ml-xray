"""Input validation and normalisation applied by :class:`~ml_xray.lint.Linter`
before any check runs, plus a helper that turns numpy values into plain Python
so findings stay JSON-serializable.

Checks assume every column label is unique and every cell is hashable (they
call ``nunique``, ``duplicated``, ``groupby`` and ``hash_pandas_object``). Real
datasets break both assumptions: ``pd.concat(axis=1)`` easily produces
duplicate column names, and columns of token lists, tags, embeddings or parsed
JSON hold ``list`` / ``dict`` / ``ndarray`` cells. Without this module those
inputs crash the run with unrelated-looking pandas errors from deep inside
individual checks.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["check_unique_columns", "hashable_frame", "canonical_value", "to_builtin"]


def check_unique_columns(df: pd.DataFrame) -> None:
    """Raise ``ValueError`` if ``df`` has duplicate column labels.

    Parameters
    ----------
    df : pandas.DataFrame
        The frame about to be linted.

    Raises
    ------
    ValueError
        Naming every duplicated label, so the caller can rename or drop them.
    """
    if df.columns.is_unique:
        return
    dupes = list(dict.fromkeys(df.columns[df.columns.duplicated()]))
    shown = ", ".join(repr(to_builtin(c)) for c in dupes[:10])
    more = f" (and {len(dupes) - 10} more)" if len(dupes) > 10 else ""
    raise ValueError(
        f"DataFrame has duplicate column names: {shown}{more}. "
        "Rename or drop them before linting (e.g. df.loc[:, ~df.columns.duplicated()])."
    )


def _is_unhashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return True
    return False


def _plain(value: Any) -> Any:
    """Recursively convert containers/numpy values into JSON-friendly builtins."""
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted((_plain(v) for v in value), key=repr)
    return value


def canonical_value(value: Any) -> Any:
    """Return ``value`` unchanged if hashable, else a canonical string for it.

    The string is deterministic and order-insensitive where the container is
    (dict keys are sorted, set members are sorted), so two cells holding equal
    lists/dicts/arrays map to the same string and still count as duplicates.

    Parameters
    ----------
    value : object
        A single cell value.

    Returns
    -------
    object
        ``value`` itself, or a JSON-like string such as ``'[1, 2]'``.
    """
    if not _is_unhashable(value):
        return value
    try:
        return json.dumps(_plain(value), sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):  # pragma: no cover - exotic, e.g. circular containers
        return repr(value)


def hashable_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[Any]]:
    """Replace unhashable cells (lists, dicts, sets, arrays) with canonical strings.

    Only ``object`` columns can hold such cells; other columns are untouched
    and the input frame is never modified (a shallow copy is returned when
    anything changes).

    Parameters
    ----------
    df : pandas.DataFrame
        The frame about to be linted.

    Returns
    -------
    (pandas.DataFrame, list)
        The frame to lint and the labels of the columns that were converted.
    """
    converted: list[Any] = []
    out = df
    for col in df.columns:
        s = df[col]
        if s.dtype != object:
            continue
        mask = s.map(_is_unhashable)
        if not mask.any():
            continue
        if out is df:
            out = df.copy(deep=False)
        out[col] = s.map(canonical_value)
        converted.append(col)
    return out, converted


def to_builtin(value: Any) -> Any:
    """Convert numpy scalars/arrays (also inside lists, tuples and dicts) to builtins.

    Used to keep :class:`~ml_xray.lint.base.Finding` contents JSON-serializable:
    ``json.dumps`` rejects ``np.int64`` / ``np.bool_`` / ``ndarray``, and a
    column label taken from an integer-labelled frame is often ``np.int64``.
    Lists and tuples keep their type; dict keys that are numpy scalars become
    builtins.
    """
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [to_builtin(v) for v in value.tolist()]
    if isinstance(value, list):
        return [to_builtin(v) for v in value]
    if isinstance(value, tuple):
        return tuple(to_builtin(v) for v in value)
    if isinstance(value, dict):
        return {to_builtin(k): to_builtin(v) for k, v in value.items()}
    return value
