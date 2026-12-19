"""``ml_xray.slices`` -- post-training error analysis / slice discovery.

Public API: :class:`SliceFinder`, :class:`SliceReport`, :class:`Slice`, and
:class:`ModelComparison` (slices where a candidate model regressed vs a
baseline, see :mod:`~ml_xray.slices.compare`). Helper
modules :mod:`~ml_xray.slices.binning` and :mod:`~ml_xray.slices.metrics` expose
the discretization strategies and the metric / significance machinery.
"""

from __future__ import annotations

from .binning import bin_feature, discretize
from .compare import ComparisonReport, ModelComparison, SliceDelta, paired_pvalue
from .finder import Slice, SliceFinder, SliceReport
from .metrics import Metric, benjamini_hochberg, resolve_metric, slice_pvalue

__all__ = [
    "SliceFinder",
    "SliceReport",
    "Slice",
    "ModelComparison",
    "ComparisonReport",
    "SliceDelta",
    "paired_pvalue",
    "bin_feature",
    "discretize",
    "Metric",
    "resolve_metric",
    "slice_pvalue",
    "benjamini_hochberg",
]
