"""``ml_xray.embed`` -- post-training embedding diff.

Public API: :class:`EmbeddingDiff`, :class:`EmbedDiffReport`, :func:`chance_overlap`.
"""

from __future__ import annotations

from .diff import EmbedDiffReport, EmbeddingDiff, chance_overlap

__all__ = ["EmbeddingDiff", "EmbedDiffReport", "chance_overlap"]
