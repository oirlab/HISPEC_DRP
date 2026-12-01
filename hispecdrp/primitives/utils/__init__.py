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

``LineMask`` (from :mod:`hispecdrp.primitives.utils.line_masks`)
    Line mask: line centers in microns and weights. Use :meth:`~LineMask.load` for
    ``.mask.fits`` files.

``fit_ccf_rv``, ``dv_per_pixel_m_s``, ``continuum_normalize``
    Gaussian fit to a CCF, rough per-pixel Δv, optional continuum division before CCF.

``masked_ccf_rv``, ``rv_per_chunks``, ``process_one_order_rvs``, ``process_orders_rvs_numba_parallel``, ``flat_chunk_echelle_orders``
    Log-λ weighted-covariance CCF paths (single spectrum, chunked, one order, many orders).

``combine_rvs_median_mad``, ``weighted_mean_rv``
    Median/MAD outlier mask and inverse-variance weighted mean on chunk RVs
    (implemented in :mod:`hispecdrp.primitives.stellar_rv.rv_combine_utils`).

``restrict_mask_to_chunk``, ``pixel_edges_from_wavelength``
    Chunk restriction and pixel edges (from :mod:`hispecdrp.utils.line_mask_utils`).

``DEFAULT_PACKAGED_LINE_MASK_BASENAME``, ``packaged_default_line_mask_path``
    The packaged lte049 BT-Settl line mask (see ``hispecdrp/data/ccf_masks/``).

``run_ccf_line_mask_for_fiber``, ``build_ccf_preview_dict``, ``doppler_paint_lanczos``
    Line-mask CCF driver for one fiber (``StellarRVCCFPrimitive(algorithm="line_mask")``),
    Plotly preview payload builder, and science-matching Lanczos Doppler paint (from
    :mod:`hispecdrp.primitives.utils.lanczos`).

See :mod:`hispecdrp.primitives.utils.ccf` for full docstrings and references.
"""

from hispecdrp.utils.line_mask_utils import (
    DEFAULT_PACKAGED_LINE_MASK_BASENAME,
    packaged_default_line_mask_path,
    pixel_edges_from_wavelength,
    restrict_mask_to_chunk,
)

from .ccf import (
    CCFBisectorConfig,
    CCFFitConfig,
    build_ccf_preview_dict,
    continuum_normalize,
    dv_per_pixel_m_s,
    fit_ccf_rv,
    fit_ccf_rv_bisector,
    flat_chunk_echelle_orders,
    masked_ccf_rv,
    process_one_order_rvs,
    process_orders_rvs_numba_parallel,
    run_ccf_line_mask_for_fiber,
    rv_per_chunks,
)
from .line_masks import LineMask
from .lanczos import (
    doppler_paint_lagrange,
    doppler_paint_lanczos,
    prepare_template_for_doppler_paint,
    template_min_resolution_for_doppler_paint,
)

from ..stellar_rv.rv_combine_utils import combine_rvs_median_mad, weighted_mean_rv

from .gaia_query import *

__all__ = [
    "CCFBisectorConfig",
    "CCFFitConfig",
    "DEFAULT_PACKAGED_LINE_MASK_BASENAME",
    "LineMask",
    "combine_rvs_median_mad",
    "continuum_normalize",
    "doppler_paint_lanczos",
    "doppler_paint_lagrange",
    "prepare_template_for_doppler_paint",
    "template_min_resolution_for_doppler_paint",
    "dv_per_pixel_m_s",
    "fit_ccf_rv",
    "fit_ccf_rv_bisector",
    "flat_chunk_echelle_orders",
    "build_ccf_preview_dict",
    "masked_ccf_rv",
    "packaged_default_line_mask_path",
    "pixel_edges_from_wavelength",
    "process_one_order_rvs",
    "process_orders_rvs_numba_parallel",
    "restrict_mask_to_chunk",
    "run_ccf_line_mask_for_fiber",
    "rv_per_chunks",
    "weighted_mean_rv",
]
