"""
Cross-correlation (CCF) and radial-velocity utilities.

Package layout (implementation modules under :mod:`hispecdrp.primitives.utils.ccf`):

* :mod:`~hispecdrp.primitives.utils.ccf.rv_content` - photon-limited RV content of a spectrum
* :mod:`~hispecdrp.primitives.utils.cubic_spline` - Numba not-a-knot cubic spline on spectra
* :mod:`~hispecdrp.primitives.utils.ccf.ccf_spline` - mask CCF via a cubic spline of the spectrum (delta lines sampled, tophat lines integrated)
* :mod:`~hispecdrp.primitives.utils.ccf.ccf_bisector` - line bisector and Queloz BIS of a CCF
* :mod:`~hispecdrp.primitives.utils.ccf.ccf_fitting` - Gaussian line metrics on a CCF (:class:`CCFMetrics`)
* :mod:`~hispecdrp.primitives.utils.ccf.ccf_utils` - line-mask CCF per chunk and per fiber
* :mod:`~hispecdrp.primitives.utils.ccf.rv_combine_utils` - median/MAD outlier rejection of chunk RVs

The Lanczos interpolation and Doppler paint live in :mod:`hispecdrp.primitives.utils.lanczos`.

See :mod:`hispecdrp.primitives.utils` for the stable re-export surface.
"""
