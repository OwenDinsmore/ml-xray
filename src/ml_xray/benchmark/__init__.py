"""``ml_xray.benchmark`` -- compare several models across many datasets or folds.

Public API: :class:`BenchmarkEval` / :class:`BenchmarkReport`, plus the
stand-alone test helpers (:func:`friedman_test`, :func:`nemenyi_cd`,
:func:`holm`, :func:`corrected_ttest`, :func:`bayesian_correlated_ttest`,
:func:`bayesian_signed_rank`).
"""

from __future__ import annotations

from .evaluator import (
    BenchmarkEval,
    BenchmarkReport,
    bayesian_correlated_ttest,
    bayesian_signed_rank,
    corrected_ttest,
    friedman_test,
    holm,
    nemenyi_cd,
)

__all__ = [
    "BenchmarkEval",
    "BenchmarkReport",
    "bayesian_correlated_ttest",
    "bayesian_signed_rank",
    "corrected_ttest",
    "friedman_test",
    "holm",
    "nemenyi_cd",
]
