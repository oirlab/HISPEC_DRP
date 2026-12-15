"""
Stellar radial-velocity and cross-correlation helpers.

Most symbols come from :mod:`hispecdrp.primitives.utils.ccf`; robust chunk-RV combination helpers live in
``hispecdrp.primitives.stellar_rv.rv_combine_utils`` and are re-exported here for a
stable ``hispecdrp.primitives.utils`` surface.

This package surface is the **public API** for mask-line CCF and chunk combination.
Velocities are **m s\\ :sup:`−1`** unless a function states otherwise.

**Exports**

``LineMask`` (from :mod:`hispecdrp.primitives.utils.ccf.line_masks`)
    Line mask: line centers in microns and weights. Use :meth:`~LineMask.load` for
    ``.mask.fits`` files.

``combine_rvs_median_mad``, ``weighted_mean_rv``
    Median/MAD outlier mask and inverse-variance weighted mean on chunk RVs
    (implemented in :mod:`hispecdrp.primitives.stellar_rv.rv_combine_utils`).

``restrict_mask_to_chunk``
    Chunk restriction (from :mod:`hispecdrp.primitives.utils.ccf.line_masks`).

``run_ccf_line_mask_for_fiber``
    Line-mask CCF driver for one fiber (``StellarRVCCFPrimitive(algorithm="line_mask")``).

See :mod:`hispecdrp.primitives.utils.ccf` for full docstrings and references.
"""

from .ccf import (
    CCFBisectorConfig,
    fit_ccf_rv_bisector,
    run_ccf_line_mask_for_fiber,
)
from .ccf.line_masks import LineMask, restrict_mask_to_chunk

from ..stellar_rv.rv_combine_utils import combine_rvs_median_mad, weighted_mean_rv

from .gaia_query import *

__all__ = [
    "CCFBisectorConfig",
    "LineMask",
    "combine_rvs_median_mad",
    "fit_ccf_rv_bisector",
    "restrict_mask_to_chunk",
    "run_ccf_line_mask_for_fiber",
    "weighted_mean_rv",
]
