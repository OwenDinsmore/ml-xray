"""Group (entity) leakage check.

Many datasets hold several rows per real-world entity: visits per patient,
sessions per user, frames per video, transactions per customer. When rows are
split at random, the same entity lands in both train and test, and a model can
score well simply by recognising the entity instead of generalising to new
ones. The row-level ``cross_split_overlap`` in the leakage check cannot see
this, because the rows themselves differ -- only the entity is shared.

This check finds such *group* columns (either passed explicitly or
auto-detected from entity-like names such as ``patient_id`` / ``userId`` /
``customer``) and reports:

- ``group_overlap`` -- groups whose rows span more than one split value, with
  how many evaluation rows share an entity with another split;
- ``grouped_rows`` -- with no split given, a reminder that repeated entities
  need a group-aware split (``GroupKFold`` / ``GroupShuffleSplit``), raised when
  the groups were passed explicitly or the entity strongly predicts the target.

Both findings carry ``target_association``: how much of the target the group
identity alone explains, chance-corrected by permutation (0 = no more than
random groups of the same sizes, 1 = the target is constant within every
group). A high value means a model can memorise ``entity -> label``, which is
what turns an overlapping split into inflated test scores.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .._util import infer_task
from ..base import Check, Finding, LintContext, Severity, register_check

__all__ = ["GroupLeakageCheck", "target_association"]

#: Column-name tokens that suggest a column identifies a recurring entity.
ENTITY_TOKENS = frozenset(
    {
        "id",
        "uid",
        "uuid",
        "guid",
        "user",
        "patient",
        "customer",
        "client",
        "subject",
        "session",
        "account",
        "member",
        "household",
        "family",
        "person",
        "author",
        "speaker",
        "participant",
        "visitor",
        "entity",
        "group",
        "cluster",
        "device",
    }
)

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def _name_tokens(name: object) -> list[str]:
    text = _CAMEL.sub("_", str(name))
    return [t for t in re.split(r"[^0-9A-Za-z]+", text.lower()) if t]


def _looks_like_entity(name: object) -> bool:
    return any(t in ENTITY_TOKENS for t in _name_tokens(name))


def _codes(values: pd.Series) -> np.ndarray:
    """Integer codes for ``values`` (nulls -> -1), hash-safe for mixed objects."""
    codes, _ = pd.factorize(values, use_na_sentinel=True)
    return codes


def _purity(group_codes: np.ndarray, labels: np.ndarray, n_labels: int) -> float:
    n_groups = int(group_codes.max()) + 1
    joint = np.bincount(group_codes * n_labels + labels, minlength=n_groups * n_labels)
    return float(joint.reshape(-1, n_labels).max(axis=1).sum() / len(labels))


def _eta_squared(group_codes: np.ndarray, y: np.ndarray) -> float:
    total = float(((y - y.mean()) ** 2).sum())
    if total <= 0:
        return 0.0
    counts = np.bincount(group_codes).astype(float)
    sums = np.bincount(group_codes, weights=y)
    keep = counts > 0
    means = sums[keep] / counts[keep]
    between = float((counts[keep] * (means - y.mean()) ** 2).sum())
    return between / total


def target_association(
    groups: pd.Series,
    target: pd.Series,
    *,
    task: str | None = None,
    n_permutations: int = 5,
    seed: int = 0,
) -> float | None:
    """Chance-corrected share of the target explained by group identity alone.

    Only rows in groups with at least two non-null rows are used (a singleton
    group trivially "explains" its own label). For classification the raw score
    is group purity (the fraction of rows matching their group's majority
    label); for regression it is the between-group variance share (eta squared).
    Either is then corrected against the same score with the target randomly
    permuted, which removes the inflation small groups get by chance::

        association = (observed - permuted) / (1 - permuted)

    Parameters
    ----------
    groups : pandas.Series
        Group/entity identifier per row.
    target : pandas.Series
        Target per row, aligned positionally with ``groups``.
    task : {"classification", "regression"}, optional
        How to treat the target. Inferred with
        :func:`~ml_xray.lint._util.infer_task` when ``None``; non-numeric
        targets are always classification.
    n_permutations : int
        Number of seeded permutations averaged for the chance baseline.
    seed : int
        Seed for the permutations.

    Returns
    -------
    float or None
        A value clipped to ``[0, 1]``, or ``None`` when fewer than two repeated
        groups (or no target variation) are available.
    """
    g = pd.Series(np.asarray(groups, dtype=object))
    t = pd.Series(target).reset_index(drop=True)
    if len(g) != len(t):
        raise ValueError(f"groups length {len(g)} does not match target length {len(t)}")
    if task is None:
        task = infer_task(t)
    mask = g.notna().to_numpy() & t.notna().to_numpy()
    g, t = g[mask], t[mask]
    sizes = g.map(g.value_counts())
    repeated = (sizes >= 2).to_numpy()
    g, t = g[repeated], t[repeated]
    if len(g) < 4:
        return None
    group_codes = _codes(g)
    if group_codes.max() + 1 < 2:
        return None

    regression = task == "regression" and pd.api.types.is_numeric_dtype(t)
    if regression:
        y = t.to_numpy(dtype=float)
        if np.ptp(y) == 0:
            return None

        def score(values: np.ndarray) -> float:
            return _eta_squared(group_codes, values)

    else:
        y = _codes(t)
        n_labels = int(y.max()) + 1
        if n_labels < 2:
            return None

        def score(values: np.ndarray) -> float:
            return _purity(group_codes, values, n_labels)

    observed = score(y)
    rng = np.random.default_rng(seed)
    permuted = float(np.mean([score(rng.permutation(y)) for _ in range(max(1, n_permutations))]))
    if permuted >= 1.0:
        return None
    value = (observed - permuted) / (1.0 - permuted)
    return float(min(1.0, max(0.0, value)))


@register_check
class GroupLeakageCheck(Check):
    """Flag entities (patients, users, sessions, ...) shared across splits.

    Parameters
    ----------
    groups : str or sequence of str, optional
        Column(s) identifying the entity each row belongs to. When given, any
        group spanning more than one split is an ``ERROR`` (you declared the
        split must be group-disjoint). When ``None`` (default), columns are
        auto-detected by entity-like names (see :data:`ENTITY_TOKENS`) and must
        look like real groups: non-float, at least ``min_groups`` distinct
        values, and at least ``min_repeated_fraction`` of rows in a group of
        two or more rows.
    min_groups : int
        Minimum distinct values for an auto-detected group column, so small
        categorical columns such as ``device`` = phone/tablet/desktop are not
        mistaken for entities.
    min_repeated_fraction : float
        Minimum fraction of rows that must share their group with another row
        for an auto-detected column (an all-unique row identifier cannot leak
        across splits).
    association_threshold : float
        ``target_association`` at or above which an auto-detected overlap is
        escalated from ``WARN`` to ``ERROR`` (the model can memorise the entity's
        label), and at or above which ``grouped_rows`` is raised for an
        auto-detected column when no split is given.
    n_permutations : int
        Permutations for the chance baseline of ``target_association``.
    """

    name = "group_leakage"
    description = "Entities (patients, users, sessions...) shared across train/test splits."

    def __init__(
        self,
        groups: str | Sequence[str] | None = None,
        *,
        min_groups: int = 10,
        min_repeated_fraction: float = 0.1,
        association_threshold: float = 0.5,
        n_permutations: int = 5,
    ) -> None:
        if isinstance(groups, str):
            groups = [groups]
        self.groups: list[str] | None = list(groups) if groups is not None else None
        self.min_groups = min_groups
        self.min_repeated_fraction = min_repeated_fraction
        self.association_threshold = association_threshold
        self.n_permutations = n_permutations

    # ------------------------------------------------------------------
    def run(self, ctx: LintContext) -> list[Finding]:
        findings: list[Finding] = []
        for col, explicit in self._group_columns(ctx):
            groups = ctx.df[col].reset_index(drop=True)
            association = None
            if ctx.target_series is not None:
                association = target_association(
                    groups,
                    ctx.target_series.reset_index(drop=True),
                    task=ctx.task,
                    n_permutations=self.n_permutations,
                    seed=ctx.seed,
                )
            if ctx.split is not None and ctx.split.nunique(dropna=True) >= 2:
                finding = self._overlap(ctx, col, groups, explicit, association)
            else:
                finding = self._grouped_rows(col, groups, explicit, association)
            if finding is not None:
                findings.append(finding)
        return findings

    # ------------------------------------------------------------------
    def _group_columns(self, ctx: LintContext) -> list[tuple[str, bool]]:
        if self.groups is not None:
            missing = [c for c in self.groups if c not in ctx.df.columns]
            if missing:
                raise ValueError(f"group column(s) not in the DataFrame: {missing}")
            if ctx.target is not None and ctx.target in self.groups:
                raise ValueError(f"group column {ctx.target!r} is the target column")
            return [(c, True) for c in self.groups]

        out = []
        n = len(ctx.df)
        for col in ctx.feature_columns:
            if not _looks_like_entity(col):
                continue
            s = ctx.df[col]
            if pd.api.types.is_bool_dtype(s):
                continue
            if pd.api.types.is_float_dtype(s):
                vals = s.dropna().to_numpy()
                if len(vals) == 0 or not np.all(np.isfinite(vals) & (vals == np.round(vals))):
                    continue
            nonnull = s.dropna()
            n_groups = nonnull.nunique()
            if n == 0 or n_groups < self.min_groups:
                continue
            sizes = nonnull.map(nonnull.value_counts())
            if (sizes >= 2).sum() / n < self.min_repeated_fraction:
                continue
            out.append((col, False))
        return out

    # ------------------------------------------------------------------
    def _overlap(
        self,
        ctx: LintContext,
        col: str,
        groups: pd.Series,
        explicit: bool,
        association: float | None,
    ) -> Finding | None:
        split = ctx.split.reset_index(drop=True)
        frame = pd.DataFrame({"g": groups.to_numpy(), "s": split.to_numpy()})
        frame = frame[frame["g"].notna() & frame["s"].notna()]
        if frame.empty:
            return None
        n_splits_per_group = frame.groupby("g", sort=False)["s"].nunique()
        shared = n_splits_per_group[n_splits_per_group > 1].index
        if len(shared) == 0:
            return None

        reference = _reference_split(frame["s"])
        in_shared = frame["g"].isin(shared)
        is_eval = frame["s"] != reference
        n_eval = int(is_eval.sum())
        n_eval_leaked = int((in_shared & is_eval).sum())
        eval_fraction = n_eval_leaked / n_eval if n_eval else 0.0

        per_split = {}
        for value, part in frame[is_eval].groupby("s", sort=True):
            leaked = int(part["g"].isin(shared).sum())
            per_split[str(value)] = {
                "n_rows": int(len(part)),
                "n_rows_shared": leaked,
                "fraction_shared": round(leaked / len(part), 4),
            }

        strong = association is not None and association >= self.association_threshold
        if explicit or strong:
            severity = Severity.ERROR
        else:
            severity = Severity.WARN

        msg = (
            f"{len(shared)} of {int(frame['g'].nunique())} '{col}' groups appear in more "
            f"than one split; {n_eval_leaked}/{n_eval} ({eval_fraction:.0%}) evaluation rows "
            f"share a group with another split"
        )
        if strong:
            msg += f", and '{col}' alone explains {association:.0%} of the target"
        msg += " - split by group (GroupKFold / GroupShuffleSplit)."

        rows = frame.index[in_shared].tolist()
        detail = {
            "kind": "group_overlap",
            "n_groups": int(frame["g"].nunique()),
            "n_shared_groups": int(len(shared)),
            "reference_split": str(reference),
            "n_eval_rows": n_eval,
            "n_eval_rows_shared": n_eval_leaked,
            "eval_fraction_shared": round(eval_fraction, 4),
            "per_split": per_split,
            "target_association": None if association is None else round(association, 4),
            "explicit": explicit,
            "examples": [_scalar(g) for g in list(shared[:5])],
        }
        return Finding(
            check=self.name,
            severity=severity,
            message=msg,
            column=col,
            detail=detail,
            rows=[int(i) for i in rows],
        )

    def _grouped_rows(
        self,
        col: str,
        groups: pd.Series,
        explicit: bool,
        association: float | None,
    ) -> Finding | None:
        strong = association is not None and association >= self.association_threshold
        if not (explicit or strong):
            return None
        nonnull = groups.dropna()
        sizes = nonnull.value_counts()
        n_repeated_groups = int((sizes >= 2).sum())
        if n_repeated_groups == 0:
            return None
        n_rows_repeated = int(sizes[sizes >= 2].sum())
        msg = f"{n_rows_repeated} rows belong to {n_repeated_groups} repeated '{col}' groups"
        if association is not None:
            msg += f" ('{col}' alone explains {association:.0%} of the target)"
        msg += "; random or K-fold splits will leak entities - split by group."
        return Finding(
            check=self.name,
            severity=Severity.WARN if strong else Severity.INFO,
            message=msg,
            column=col,
            detail={
                "kind": "grouped_rows",
                "n_groups": int(len(sizes)),
                "n_repeated_groups": n_repeated_groups,
                "n_rows_in_repeated_groups": n_rows_repeated,
                "max_group_size": int(sizes.max()),
                "target_association": None if association is None else round(association, 4),
                "explicit": explicit,
            },
        )


def _reference_split(split: pd.Series):
    """The training split: a value named ``train`` if present, else the largest."""
    for value in split.unique():
        if str(value).strip().lower() in {"train", "training", "trn"}:
            return value
    return split.value_counts().index[0]


def _scalar(value):
    return value.item() if isinstance(value, np.generic) else value
