"""
Cross-correlation (CCF) and radial-velocity utilities.

Package layout (implementation modules under :mod:`hispecdrp.primitives.utils.ccf`):

* :mod:`~hispecdrp.primitives.utils.ccf.ccf_common` - velocity grids, ``z_b``, shared stats
* :mod:`~hispecdrp.primitives.utils.ccf.ccf_rv_content` - photon-limited RV content, Doppler lambda map
* :mod:`~hispecdrp.primitives.utils.cubic_spline` - Numba not-a-knot cubic spline on spectra
* :mod:`~hispecdrp.primitives.utils.ccf.ccf_spline` - mask CCF via a cubic spline of the spectrum (delta lines sampled, tophat lines integrated)
* :mod:`~hispecdrp.primitives.utils.ccf.ccf_bisector` - Queloz BIS + NEID weighted-percentile bisector RV
* :mod:`~hispecdrp.primitives.utils.ccf.ccf_peak` - sub-pixel raw CCF peak location (seeds / scouts)
* :mod:`~hispecdrp.primitives.utils.ccf.ccf_fitting` - Gaussian line metrics on a CCF (:class:`CCFMetrics`)
* :mod:`~hispecdrp.primitives.utils.ccf.ccf_line_mask_spline` - alternate spline + :func:`calc_ccf_metrics` line-mask path
* :mod:`~hispecdrp.primitives.utils.ccf.ccf_gauss_fit_numba` - Numba ``prange`` Gaussian+fixed-baseline CCF centroids (line-mask hot path)
* :mod:`~hispecdrp.primitives.utils.ccf.ccf_utils` - template/mask CCF orchestration (Numba Lanczos ``line_mask``), Gaussian CCF fit, previews

The Lanczos interpolation and Doppler paint live in :mod:`hispecdrp.primitives.utils.lanczos`.

See :mod:`hispecdrp.primitives.utils` for the stable re-export surface.
"""

from .ccf_rv_content import (
    compute_rv_content,
    doppler_shift_from_barycenter,
)
from .ccf_spline import compute_ccf_spline
from ..cubic_spline import (
    cubic_spline_build,
    cubic_spline_eval,
    cubic_spline_eval_scalar,
)
from .ccf_utils import (
    CCFBisectorConfig,
    CCFFitConfig,
    TOPHAT_MASK_CCF_SEGMENT_SAMPLES,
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

__all__ = [
    "CCFBisectorConfig",
    "CCFFitConfig",
    "build_ccf_preview_dict",
    "compute_ccf_spline",
    "compute_rv_content",
    "continuum_normalize",
    "cubic_spline_build",
    "cubic_spline_eval",
    "cubic_spline_eval_scalar",
    "doppler_shift_from_barycenter",
    "dv_per_pixel_m_s",
    "fit_ccf_rv",
    "fit_ccf_rv_bisector",
    "flat_chunk_echelle_orders",
    "masked_ccf_rv",
    "process_one_order_rvs",
    "process_orders_rvs_numba_parallel",
    "run_ccf_line_mask_for_fiber",
    "rv_per_chunks",
    "TOPHAT_MASK_CCF_SEGMENT_SAMPLES",
]
