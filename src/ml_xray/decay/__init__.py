"""``ml_xray.decay`` -- has the model got worse over time, when, and why?

Public API: :class:`DecayEval` and its :class:`DecayReport`, plus the helpers
:func:`mann_kendall` and :func:`window_changepoints`.
"""

from __future__ import annotations

from .evaluator import (
    HIGHER_IS_BETTER,
    METRICS,
    DecayEval,
    DecayReport,
    mann_kendall,
    window_changepoints,
)

__all__ = [
    "DecayEval",
    "DecayReport",
    "mann_kendall",
    "window_changepoints",
    "METRICS",
    "HIGHER_IS_BETTER",
]
