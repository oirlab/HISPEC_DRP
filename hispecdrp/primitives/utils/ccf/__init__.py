"""
Cross-correlation (CCF) and radial-velocity utilities.

Package layout (implementation modules under :mod:`hispecdrp.primitives.utils.ccf`):

* :mod:`~hispecdrp.primitives.utils.ccf.ccf_rv_content` - photon-limited RV content, Doppler lambda map
* :mod:`~hispecdrp.primitives.utils.cubic_spline` - Numba not-a-knot cubic spline on spectra
* :mod:`~hispecdrp.primitives.utils.ccf.ccf_spline` - mask CCF via a cubic spline of the spectrum (delta lines sampled, tophat lines integrated)
* :mod:`~hispecdrp.primitives.utils.ccf.ccf_bisector` - Queloz BIS + NEID weighted-percentile bisector RV
* :mod:`~hispecdrp.primitives.utils.ccf.ccf_fitting` - Gaussian line metrics on a CCF (:class:`CCFMetrics`)
* :mod:`~hispecdrp.primitives.utils.ccf.ccf_utils` - line-mask CCF per chunk and per fiber

The Lanczos interpolation and Doppler paint live in :mod:`hispecdrp.primitives.utils.lanczos`.

See :mod:`hispecdrp.primitives.utils` for the stable re-export surface.
"""

from .ccf_rv_content import compute_rv_content
from .ccf_spline import compute_ccf_spline
from .ccf_bisector import CCFBisectorConfig, fit_ccf_rv_bisector
from ..cubic_spline import (
    cubic_spline_build,
    cubic_spline_eval,
    cubic_spline_eval_scalar,
)
from .ccf_utils import (
    TOPHAT_MASK_CCF_SEGMENT_SAMPLES,
    run_ccf_line_mask_for_fiber,
)

__all__ = [
    "CCFBisectorConfig",
    "compute_ccf_spline",
    "compute_rv_content",
    "cubic_spline_build",
    "cubic_spline_eval",
    "cubic_spline_eval_scalar",
    "fit_ccf_rv_bisector",
    "run_ccf_line_mask_for_fiber",
    "TOPHAT_MASK_CCF_SEGMENT_SAMPLES",
]
