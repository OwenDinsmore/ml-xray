"""Target-leakage and train/test-overlap checks.

Four failure modes are covered:

- a feature whose values are almost perfectly correlated with a numeric target;
- a feature that *deterministically* predicts a categorical target (each feature
  value maps to a single label) -- the classic "leaked id / post-outcome"
  column. Purity is chance-corrected against the majority-class baseline, so an
  imbalanced target does not make every low-cardinality column look "pure", and
  singleton feature values (trivially pure) are ignored;
- a numeric feature that *perfectly separates* a binary target at a single
  threshold (single-feature ROC AUC ~ 1), e.g. a post-outcome timestamp or a
  score computed from the label -- including integer-coded 0/1 targets, where a
  linear correlation can miss a non-linear but exact split;
- rows duplicated *across* a train/test split, which silently leaks test labels
  into training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .._util import infer_task, is_numeric
from ..base import Check, Finding, LintContext, Severity, register_check

__all__ = ["LeakageCheck"]

# Above this |corr| a numeric feature is treated as a near-copy of the target.
_CORR_ERROR = 0.999
_CORR_WARN = 0.95
# A deterministic categorical predictor must cover at least this many rows to be
# worth flagging, and must not simply be a per-row identifier.
_MIN_GROUP_ROWS = 20
# Purity is only meaningful relative to always predicting the majority class.
# The feature must remove at least this share of the baseline errors
# (Goodman-Kruskal lambda) to be flagged.
_MIN_ERROR_REDUCTION = 0.9
# Numeric features with more distinct values than this are judged by threshold
# separability (AUC) instead of per-value purity.
_MAX_NUMERIC_LEVELS = 50
# Single-feature AUC thresholds for a binary target, and the minimum size of the
# smaller class for an AUC of ~1 to be meaningful rather than luck.
_AUC_ERROR = 0.999
_AUC_WARN = 0.99
_MIN_CLASS_ROWS = 10


@register_check
class LeakageCheck(Check):
    """Detect target leakage and train/test row overlap."""

    name = "leakage"
    description = "Target leakage: near-perfect feature/target relationships and cross-split rows."

    def run(self, ctx: LintContext) -> list[Finding]:
        findings: list[Finding] = []
        findings.extend(self._cross_split_overlap(ctx))

        y = ctx.target_series
        if y is None:
            return findings

        task = ctx.task or infer_task(y)
        for col in ctx.feature_columns:
            findings.extend(self._check_column(col, ctx.df[col], y, task))
        return findings

    def _check_column(self, col: str, feat: pd.Series, y: pd.Series, task: str) -> list[Finding]:
        """Run the applicable leakage tests on one column, reporting at most one."""
        numeric_feat = is_numeric(feat)
        if numeric_feat and (task == "regression" or is_numeric(y)):
            corr = self._numeric_corr(col, feat, y)
            # Regression targets only get the correlation test; for an
            # integer-coded classification target, fall through to the label
            # tests below when the linear correlation misses.
            if corr or task == "regression":
                return corr
        if not numeric_feat or feat.nunique(dropna=True) <= _MAX_NUMERIC_LEVELS:
            det = self._deterministic_predictor(col, feat, y)
            if det:
                return det
        if numeric_feat and task == "classification":
            return self._threshold_separability(col, feat, y)
        return []

    def _numeric_corr(self, col: str, feat: pd.Series, y: pd.Series) -> list[Finding]:
        mask = feat.notna() & y.notna()
        if mask.sum() < 3:
            return []
        x = feat[mask].astype(float)
        t = y[mask].astype(float)
        if x.nunique() < 2 or t.nunique() < 2:
            return []
        corr = float(np.corrcoef(x, t)[0, 1])
        if not np.isfinite(corr):
            return []
        acorr = abs(corr)
        if acorr >= _CORR_ERROR:
            sev = Severity.ERROR
        elif acorr >= _CORR_WARN:
            sev = Severity.WARN
        else:
            return []
        return [
            Finding(
                check=self.name,
                severity=sev,
                message=(
                    f"Feature '{col}' is {acorr:.4f}-correlated with target "
                    f"'{y.name}' - likely leakage."
                ),
                column=col,
                detail={"correlation": corr, "abs_correlation": acorr, "kind": "numeric_corr"},
            )
        ]

    def _deterministic_predictor(self, col: str, feat: pd.Series, y: pd.Series) -> list[Finding]:
        mask = feat.notna() & y.notna()
        if mask.sum() < _MIN_GROUP_ROWS:
            return []
        x = feat[mask].astype("object")
        t = y[mask].astype("object")
        n_unique_x = x.nunique()
        # A near-per-row identifier trivially "predicts" anything; not leakage.
        if n_unique_x >= 0.9 * len(x):
            return []
        # Count (feature value, label) pairs. Feature values seen only once are
        # pure by construction and say nothing about leakage, so drop them.
        pairs = pd.DataFrame({"x": x.to_numpy(), "t": t.to_numpy()})
        counts = pairs.groupby(["x", "t"], sort=False).size()
        group_sizes = counts.groupby(level="x", sort=False).sum()
        repeated = group_sizes[group_sizes >= 2]
        n_eval = int(repeated.sum())
        if n_eval < _MIN_GROUP_ROWS:
            return []
        counts = counts[counts.index.get_level_values("x").isin(repeated.index)]
        # Purity: does each feature value map to a single target label?
        n_correct = int(counts.groupby(level="x", sort=False).max().sum())
        weighted_purity = n_correct / n_eval
        # Chance correction: compare against always predicting the majority label.
        baseline = int(counts.groupby(level="t", sort=False).sum().max()) / n_eval
        if baseline >= 1.0:
            return []
        error_reduction = 1.0 - (1.0 - weighted_purity) / (1.0 - baseline)
        if error_reduction < _MIN_ERROR_REDUCTION:
            return []
        if weighted_purity >= 0.999:
            sev = Severity.ERROR
        elif weighted_purity >= 0.98:
            sev = Severity.WARN
        else:
            return []
        return [
            Finding(
                check=self.name,
                severity=sev,
                message=(
                    f"Feature '{col}' deterministically predicts target '{y.name}' "
                    f"(purity {weighted_purity:.4f} vs. {baseline:.4f} majority-class "
                    f"baseline) - likely leakage."
                ),
                column=col,
                detail={
                    "weighted_purity": weighted_purity,
                    "baseline_purity": baseline,
                    "error_reduction": error_reduction,
                    "n_unique_values": int(n_unique_x),
                    "n_rows_evaluated": n_eval,
                    "kind": "deterministic_predictor",
                },
            )
        ]

    def _threshold_separability(self, col: str, feat: pd.Series, y: pd.Series) -> list[Finding]:
        """Flag a numeric feature that splits a binary target at one threshold.

        Uses the single-feature ROC AUC (Mann-Whitney U with average ranks for
        ties); ``max(AUC, 1 - AUC)`` of ~1 means one cut-point on the feature
        classifies every row correctly.
        """
        mask = feat.notna() & y.notna()
        x = pd.to_numeric(feat[mask], errors="coerce").astype(float)
        finite = np.isfinite(x.to_numpy())
        x = x[finite]
        t = y[mask][finite]
        if len(x) < _MIN_GROUP_ROWS or t.nunique() != 2 or x.nunique() < 2:
            return []
        labels = t.astype("object")
        # The "positive" label only fixes the direction of the reported AUC:
        # the larger label when sortable (1, "yes", True), else the minority one.
        try:
            positive = sorted(labels.unique())[-1]
        except TypeError:
            positive = labels.value_counts().index[-1]
        is_pos = (labels == positive).to_numpy()
        n_pos = int(is_pos.sum())
        n_neg = len(is_pos) - n_pos
        if min(n_pos, n_neg) < _MIN_CLASS_ROWS:
            return []
        ranks = x.rank(method="average").to_numpy()
        auc = (ranks[is_pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
        separation = max(auc, 1.0 - auc)
        if separation >= _AUC_ERROR:
            sev = Severity.ERROR
        elif separation >= _AUC_WARN:
            sev = Severity.WARN
        else:
            return []
        return [
            Finding(
                check=self.name,
                severity=sev,
                message=(
                    f"Feature '{col}' separates target '{y.name}' at a single threshold "
                    f"(AUC {separation:.4f}) - likely leakage."
                ),
                column=col,
                detail={
                    "auc": float(auc),
                    "separation": float(separation),
                    "positive_label": positive.item() if hasattr(positive, "item") else positive,
                    "kind": "threshold_separability",
                },
            )
        ]

    def _cross_split_overlap(self, ctx: LintContext) -> list[Finding]:
        split = ctx.split
        if split is None or split.nunique(dropna=True) < 2:
            return []
        # Compare feature rows only (ignoring the split column itself).
        feat_cols = [c for c in ctx.feature_columns]
        if not feat_cols:
            feat_cols = list(ctx.df.columns)
        sub = ctx.df[feat_cols].reset_index(drop=True)
        split_reset = split.reset_index(drop=True)

        key = pd.util.hash_pandas_object(sub, index=False)
        # Rows sharing an identical feature signature but living in >1 split value.
        groups = pd.DataFrame({"key": key.to_numpy(), "split": split_reset.to_numpy()})
        n_splits_per_key = groups.groupby("key")["split"].nunique()
        leaked_keys = set(n_splits_per_key[n_splits_per_key > 1].index)
        if not leaked_keys:
            return []
        offending = groups.index[groups["key"].isin(leaked_keys)].tolist()
        return [
            Finding(
                check=self.name,
                severity=Severity.ERROR,
                message=(
                    f"{len(offending)} rows appear in more than one split value - "
                    f"train/test overlap leaks labels."
                ),
                column=None,
                detail={
                    "n_overlapping_rows": len(offending),
                    "n_shared_signatures": len(leaked_keys),
                    "kind": "cross_split_overlap",
                },
                rows=[int(i) for i in offending],
            )
        ]
