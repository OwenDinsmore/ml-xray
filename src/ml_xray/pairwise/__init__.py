"""``ml_xray.pairwise`` -- which model wins head-to-head, and can the verdicts be trusted?

Public API: :class:`PairwiseEval` and its :class:`PairwiseReport`, plus the
helpers :func:`bradley_terry` and :func:`normalize_outcomes`.
"""

from __future__ import annotations

from .evaluator import (
    ELO_SCALE,
    PairwiseEval,
    PairwiseReport,
    bradley_terry,
    normalize_outcomes,
)

__all__ = [
    "PairwiseEval",
    "PairwiseReport",
    "bradley_terry",
    "normalize_outcomes",
    "ELO_SCALE",
]
