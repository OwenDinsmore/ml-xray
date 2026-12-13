"""Column type-hygiene checks.

Type problems are silent: the model trains, but on the wrong representation of
the data. This check covers four common ones:

- **numeric_as_text** -- a text column whose values are almost all numbers
  (``"1,234"``, ``"$5.00"``, ``"12%"``). Every other check treats it as
  categorical, and a regression target stored this way is inferred as a
  classification task with one class per distinct value.
- **mixed_types** -- an ``object`` column holding a mix of Python types (e.g.
  ``1``, ``"2"`` and ``3.0``), typically from a spreadsheet or a concatenation.
  Encoders treat ``1`` and ``"1"`` as different levels.
- **inconsistent_levels** -- categorical levels that differ only in case or
  whitespace (``"EU"``, ``"eu"``, ``" EU"``). They split one category into
  several; on a classification target they split one *class* into several.
- **identifier** -- a feature that is unique per row and looks like a row id
  (a consecutive integer range, an ``id`` / ``Unnamed: 0`` column, or an
  all-unique string). A model can only memorize it.

Work is done on distinct values (weighted by their counts), so cost scales with
cardinality rather than row count.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from numbers import Number

import numpy as np
import pandas as pd

from .._util import infer_task, is_numeric
from ..base import Check, Finding, LintContext, Severity, register_check

__all__ = ["TypesCheck", "parse_number", "normalize_level"]

# Share of non-null rows that must parse as numbers to call a column numeric.
_NUMERIC_FRACTION = 0.95
# At or below this many distinct values a numeric-text column may be a code.
_LOW_CARDINALITY = 10
# Minimum non-null rows before a column is judged at all.
_MIN_ROWS = 5
# Minimum rows before an all-unique column is called an identifier.
_ID_MIN_ROWS = 20
# Cap on the examples / groups stored in a finding's detail.
_MAX_EXAMPLES = 10
_MAX_GROUPS = 20

_NUMBER_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_THOUSANDS_RE = re.compile(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d*)?")
_CURRENCY = "$€£¥"
_LEADING_ZERO_RE = re.compile(r"[+-]?0\d")
_ID_NAME_RE = re.compile(r"^(?:unnamed:\s*\d+|index|idx|row_?id|.*[_\s-]id|id)$", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def parse_number(text: str) -> float | None:
    """Parse a human-formatted number, or return ``None``.

    Accepts surrounding whitespace, a leading sign, a currency symbol
    (``$ € £ ¥``), ``,`` thousands separators (only in valid 3-digit groups), a
    trailing ``%`` (value kept as written, not divided by 100), accounting
    negatives ``(1,234)`` and scientific notation. ``"nan"``, ``"inf"`` and
    empty strings are *not* numbers.

    Parameters
    ----------
    text : str
        The string to parse.

    Returns
    -------
    float or None
        The parsed value, or ``None`` if ``text`` is not a number.
    """
    t = text.strip()
    negative = False
    if len(t) > 2 and t[0] == "(" and t[-1] == ")":
        negative, t = True, t[1:-1].strip()
    if t.endswith("%"):
        t = t[:-1].rstrip()
    sign = ""
    if t[:1] in "+-" and t:
        sign, t = t[0], t[1:].lstrip()
    if t[:1] and t[0] in _CURRENCY:
        t = t[1:].lstrip()
    if t[:1] in "+-" and t and not sign:
        sign, t = t[0], t[1:].lstrip()
    t = sign + t
    if _THOUSANDS_RE.fullmatch(t):
        t = t.replace(",", "")
    if not _NUMBER_RE.fullmatch(t):
        return None
    value = float(t)
    return -value if negative else value


def normalize_level(text: str) -> str:
    """Canonical spelling used to group category levels: trimmed, inner
    whitespace collapsed to one space, and case-folded."""
    return _WS_RE.sub(" ", text.strip()).casefold()


def _type_family(v: object) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "bool"
    if isinstance(v, Number):
        return "number"
    if isinstance(v, str):
        return "str"
    if isinstance(v, (pd.Timestamp, np.datetime64)) or hasattr(v, "isoformat"):
        return "datetime"
    return type(v).__name__


def _is_text_like(s: pd.Series) -> bool:
    return (
        pd.api.types.is_object_dtype(s)
        or pd.api.types.is_string_dtype(s)
        or isinstance(s.dtype, pd.CategoricalDtype)
    ) and not is_numeric(s)


@register_check
class TypesCheck(Check):
    """Flag numbers stored as text, mixed-type columns, case/whitespace variant
    category levels, and row-identifier features."""

    name = "types"
    description = (
        "Column type hygiene: numbers stored as text, mixed Python types, "
        "case/whitespace variant categories, and row-identifier features."
    )

    def run(self, ctx: LintContext) -> list[Finding]:
        findings: list[Finding] = []
        columns = list(ctx.feature_columns)
        if ctx.target_series is not None:
            columns.append(ctx.target)
        for col in columns:
            s = ctx.df[col]
            is_target = col == ctx.target
            counts = s.value_counts(dropna=True)
            if int(counts.sum()) < _MIN_ROWS:
                continue
            if _is_text_like(s):
                mixed = self._mixed_types(col, s, counts)
                if mixed is not None:
                    findings.append(mixed)
                else:
                    findings.extend(self._numeric_as_text(col, counts, is_target, ctx))
                findings.extend(self._inconsistent_levels(col, counts, is_target, ctx))
            if not is_target:
                findings.extend(self._identifier(col, s, counts))
        return findings

    # -- numeric_as_text ----------------------------------------------------

    def _numeric_as_text(
        self, col: str, counts: pd.Series, is_target: bool, ctx: LintContext
    ) -> list[Finding]:
        if not all(isinstance(v, str) for v in counts.index):
            return []
        total = int(counts.sum())
        parsed_rows = 0
        n_levels_parsed = 0
        bad: list[tuple[str, int]] = []
        leading_zero = False
        for value, count in counts.items():
            if parse_number(value) is None:
                bad.append((value, int(count)))
                continue
            parsed_rows += int(count)
            n_levels_parsed += 1
            if _LEADING_ZERO_RE.match(value.strip()):
                leading_zero = True
        fraction = parsed_rows / total
        if fraction < _NUMERIC_FRACTION or n_levels_parsed < 2:
            return []

        n_unique = int(len(counts))
        code_like = leading_zero or n_unique <= _LOW_CARDINALITY
        if code_like:
            sev = Severity.INFO
        elif is_target:
            sev = Severity.ERROR
        else:
            sev = Severity.WARN

        role = "Target" if is_target else "Column"
        msg = (
            f"{role} '{col}' is stored as text but {fraction:.1%} of its non-null "
            f"values are numbers"
        )
        if leading_zero:
            msg += " (leading zeros: may be a code such as a ZIP or account number)"
        elif n_unique <= _LOW_CARDINALITY:
            msg += f" (only {n_unique} distinct values: may be an intentional code)"
        elif is_target:
            task = ctx.task or infer_task(ctx.df[col])
            msg += f"; it will be treated as {task} with {n_unique} classes"
        msg += "."
        return [
            Finding(
                check=self.name,
                severity=sev,
                message=msg,
                column=col,
                detail={
                    "kind": "numeric_as_text",
                    "parse_fraction": fraction,
                    "n_unique": n_unique,
                    "n_unparseable_rows": total - parsed_rows,
                    "unparseable_examples": dict(bad[:_MAX_EXAMPLES]),
                    "leading_zeros": leading_zero,
                    "is_target": is_target,
                },
            )
        ]

    # -- mixed_types ----------------------------------------------------------

    def _mixed_types(self, col: str, s: pd.Series, counts: pd.Series) -> Finding | None:
        if not pd.api.types.is_object_dtype(s):
            return None
        # Iterate raw values, not value_counts(): hashing merges True with 1.
        family_rows: Counter[str] = Counter()
        examples: dict[str, list] = defaultdict(list)
        for value in s.dropna():
            fam = _type_family(value)
            family_rows[fam] += 1
            shown = value if fam in ("str", "number", "bool") else str(value)
            if len(examples[fam]) < 5 and shown not in examples[fam]:
                examples[fam].append(shown)
        if len(family_rows) < 2:
            return None
        total = sum(family_rows.values())
        summary = ", ".join(f"{fam} {n / total:.0%}" for fam, n in family_rows.most_common())
        detail = {
            "kind": "mixed_types",
            "type_counts": dict(family_rows.most_common()),
            "examples": {k: [_jsonable(v) for v in vs] for k, vs in examples.items()},
        }
        hint = ""
        if set(family_rows) == {"number", "str"}:
            strs = [v for v in counts.index if isinstance(v, str)]
            if strs and all(parse_number(v) is not None for v in strs):
                hint = "; every string is a number, so convert with pd.to_numeric"
                detail["strings_all_numeric"] = True
        return Finding(
            check=self.name,
            severity=Severity.WARN,
            message=(
                f"Column '{col}' mixes Python types ({summary}){hint}; "
                f"encoders treat 1 and '1' as different values."
            ),
            column=col,
            detail=detail,
        )

    # -- inconsistent_levels -----------------------------------------------------

    def _inconsistent_levels(
        self, col: str, counts: pd.Series, is_target: bool, ctx: LintContext
    ) -> list[Finding]:
        groups: dict[str, dict[str, int]] = defaultdict(dict)
        for value, count in counts.items():
            if isinstance(value, str):
                groups[normalize_level(value)][value] = int(count)
        variants = {k: v for k, v in groups.items() if len(v) > 1}
        if not variants:
            return []
        # Rows not using their group's dominant spelling.
        n_rows = sum(sum(v.values()) - max(v.values()) for v in variants.values())
        ordered = sorted(variants.items(), key=lambda kv: -sum(kv[1].values()))
        detail_groups = {
            k: dict(sorted(v.items(), key=lambda kv: -kv[1])) for k, v in ordered[:_MAX_GROUPS]
        }
        first = list(detail_groups.values())[0]
        example = " / ".join(repr(s) for s in first)

        classification_target = is_target and (
            (ctx.task or infer_task(ctx.df[col])) == "classification"
        )
        sev = Severity.ERROR if classification_target else Severity.WARN
        what = "class(es)" if classification_target else "level(s)"
        return [
            Finding(
                check=self.name,
                severity=sev,
                message=(
                    f"{'Target' if is_target else 'Column'} '{col}' has {len(variants)} "
                    f"{what} spelled several ways (case/whitespace), e.g. {example}; "
                    f"{n_rows} row(s) use a minority spelling."
                ),
                column=col,
                detail={
                    "kind": "inconsistent_levels",
                    "n_groups": len(variants),
                    "n_rows_minority_spelling": int(n_rows),
                    "groups": detail_groups,
                    "is_target": is_target,
                },
            )
        ]

    # -- identifier -------------------------------------------------------------

    def _identifier(self, col: str, s: pd.Series, counts: pd.Series) -> list[Finding]:
        n = len(s)
        non_null = int(counts.sum())
        if n < _ID_MIN_ROWS or non_null < 0.95 * n:
            return []
        if len(counts) != non_null:  # some value repeats
            return []

        reason = None
        if pd.api.types.is_integer_dtype(s) or (
            pd.api.types.is_float_dtype(s)
            and np.all(np.mod(s.dropna().to_numpy(dtype=float), 1) == 0)
        ):
            values = np.sort(s.dropna().to_numpy(dtype=float))
            if np.all(np.diff(values) == 1):
                reason = (
                    f"a consecutive integer range {int(values[0])}..{int(values[-1])} "
                    f"(a row index)"
                )
            elif _ID_NAME_RE.match(str(col)):
                reason = "unique integers in an id-named column"
        elif _is_text_like(s) and all(isinstance(v, str) for v in counts.index):
            if _ID_NAME_RE.match(str(col)):
                reason = "unique strings in an id-named column"
            else:
                reason = "a unique string per row (an id or free text)"
        if reason is None:
            return []
        return [
            Finding(
                check=self.name,
                severity=Severity.WARN,
                message=(
                    f"Column '{col}' looks like a row identifier: {reason}. A model can "
                    f"only memorize it; drop it or keep it out of the features."
                ),
                column=col,
                detail={"kind": "identifier", "n_unique": int(len(counts)), "reason": reason},
            )
        ]


def _jsonable(v: object) -> object:
    if isinstance(v, np.generic):
        return v.item()
    return v
