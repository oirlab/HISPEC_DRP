"""
Stellar radial-velocity and cross-correlation helpers.

Most symbols come from :mod:`hispecdrp.primitives.utils.ccf`; robust chunk-RV combination helpers live in
``hispecdrp.primitives.stellar_rv.rv_combine_utils`` and are re-exported here for a
stable ``hispecdrp.primitives.utils`` surface.

This package surface is the **public API** for template CCF, mask-line CCF, chunk
combination, and RVCCF preview helpers. Velocities are **m s\\ :sup:`−1`** unless a
function states otherwise.

**Exports**

``CCFFitConfig``
    Gaussian CCF fit configuration.

``LineMask`` (from :mod:`hispecdrp.primitives.utils.ccf.line_masks`)
    Line mask: line centers in microns and weights. Use :meth:`~LineMask.load` for
    ``.mask.fits`` files.

``fit_ccf_rv``, ``delta_vel_per_pixel``, ``continuum_normalize``
    Gaussian fit to a CCF, rough per-pixel Δv, optional continuum division before CCF.

``masked_ccf_rv``, ``rv_per_chunks``, ``process_one_order_rvs``, ``process_orders_rvs_numba_parallel``, ``flat_chunk_echelle_orders``
    Log-λ weighted-covariance CCF paths (single spectrum, chunked, one order, many orders).

``combine_rvs_median_mad``, ``weighted_mean_rv``
    Median/MAD outlier mask and inverse-variance weighted mean on chunk RVs
    (implemented in :mod:`hispecdrp.primitives.stellar_rv.rv_combine_utils`).

``restrict_mask_to_chunk``
    Chunk restriction (from :mod:`hispecdrp.primitives.utils.ccf.line_masks`).

``run_ccf_line_mask_for_fiber``, ``build_ccf_preview_dict``
    Line-mask CCF driver for one fiber (``StellarRVCCFPrimitive(algorithm="line_mask")``) and
    Plotly preview payload builder.

See :mod:`hispecdrp.primitives.utils.ccf` for full docstrings and references.
"""

from .ccf import (
    CCFBisectorConfig,
    CCFFitConfig,
    build_ccf_preview_dict,
    continuum_normalize,
    delta_vel_per_pixel,
    fit_ccf_rv,
    fit_ccf_rv_bisector,
    flat_chunk_echelle_orders,
    masked_ccf_rv,
    process_one_order_rvs,
    process_orders_rvs_numba_parallel,
    run_ccf_line_mask_for_fiber,
    rv_per_chunks,
)
from .ccf.line_masks import LineMask, restrict_mask_to_chunk

from ..stellar_rv.rv_combine_utils import combine_rvs_median_mad, weighted_mean_rv

from .gaia_query import *

__all__ = [
    "CCFBisectorConfig",
    "CCFFitConfig",
    "LineMask",
    "combine_rvs_median_mad",
    "continuum_normalize",
    "delta_vel_per_pixel",
    "fit_ccf_rv",
    "fit_ccf_rv_bisector",
    "flat_chunk_echelle_orders",
    "build_ccf_preview_dict",
    "masked_ccf_rv",
    "process_one_order_rvs",
    "process_orders_rvs_numba_parallel",
    "restrict_mask_to_chunk",
    "run_ccf_line_mask_for_fiber",
    "rv_per_chunks",
    "weighted_mean_rv",
]
