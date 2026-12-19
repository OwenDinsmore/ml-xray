"""``ml_xray.embed`` -- post-training embedding diff.

Phase 3 (scaffolded). Public API: :class:`EmbeddingDiff`, :class:`EmbedDiffReport` (compare two
spaces) and :class:`EmbeddingHealth`, :class:`EmbedHealthReport` (QA one space).
"""

from __future__ import annotations

from .diff import EmbedDiffReport, EmbeddingDiff
from .health import EmbeddingHealth, EmbedHealthReport

__all__ = ["EmbeddingDiff", "EmbedDiffReport", "EmbeddingHealth", "EmbedHealthReport"]
