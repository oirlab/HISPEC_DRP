===================
Spectral Extraction
===================

There are three methods of spectral extraction currently implemented.

1. **box**: Sum all pixels within a fixed aperture around the trace position.
2. **optimal**: Fit a 1D profile to the data.
3. **cross_talk**: Simultaneously fit 1D profiles for all fibers to account for cross-talk between fibers. Only applicable when multiple fibers are illuminated.

All methods rely on the trace positions defined in the calibration file `tracepos` (:py:class:`~hispecdrp.datamodels.tracepos.TracePosModel`).

For optimal and cross-talk extraction, the required trace profiles are provided by the calibration file `traceprof` (:py:class:`~hispecdrp.datamodels.traceprof.TraceProfModel`).

The orders run along the detector rows (y), as in HISPEC data (see :doc:`../data_products/data_format`), so each row of an order is extracted separately and :math:`x` below is the cross-dispersion pixel within that row.

In all three methods, the vector :math:`M_x` is a mask that is 1 where the data is included in the extraction, and 0 where it is not (e.g. bad pixels).
The vector :math:`W_x` is a weight vector that defines the fraction of a pixel that overlaps with the extraction aperture. In this scheme, the location of a pixel is defined at its center, so a given pixel at location `x` spans from `x - 0.5` to `x + 0.5`. This weight is important when it is difficult to define a common normalization factor for the profile at different rows, as is the case with a non-analytic profile or no profile at all. This correction is especially important when the profile is not symmetric.


Boxcar Extraction
-----------------

This method sums the flux within a defined aperture around the central trace positions.

.. math::

   \begin{aligned}
    N &= \frac{\sum_x M_x W_x}{\sum_x W_x} \\[2mm]
    f &= \frac{\sum_x M_x W_x D_x}{N} \\[2mm]
    \sigma &= \frac{\sqrt{\sum_x M_x \sigma_x^2}}{N} \\[2mm]
    \sigma^2_{\text{RN}} &= \frac{\sum_x M_x W_x \sigma_{\text{RN},x}^2}{N^2} \\[2mm]
    \sigma^2_{\text{phot}} &= \frac{\sum_x M_x W_x \sigma_{\text{phot},x}^2}{N^2}
    \end{aligned}

Optimal Extraction
------------------

This method attempts to find the best fit scale factor for the expected spatial profile of the spectrum. Here, :math:`P_x` is the expected profile at pixel `x`, normalized such that :math:`\sum_x W_x P_x = 1` within the extraction aperture.

.. math::

    \begin{aligned}
    \tilde{P}_x &= \frac{P_x}{\sum_x P_x W_x} \\[2mm]
    f &= \frac{\sum_x M_x \tilde{P}_x D_x W_x / \sigma_x^2}{\sum_x M_x \tilde{P}_x^2 W_x / \sigma_x^2} \\[2mm]
    \sigma &= \sqrt{\frac{\sum_x M_x \tilde{P}_x W_x}{\sum_x M_x \tilde{P}_x^2 W_x / \sigma_x^2}} \\[2mm]
    \sigma_{\rm RN}^2 &= \frac{\sum_x M_x \tilde{P}_x W_x}{\sum_x M_x \tilde{P}_x^2 W_x / \sigma_{\rm RN,x}^2} \\[2mm]
    \sigma_{\rm phot}^2 &= \frac{\sum_x M_x \tilde{P}_x W_x}{\sum_x M_x \tilde{P}_x^2 W_x / \sigma_{\rm phot,x}^2}
    \end{aligned}


Cross Talk
----------

This method attempts to simultaneously extract spectral values from all fibers within a given order simultaneously to account for the cross-talk between fibers. The math is effectively identical to optimal extraction.


Documentation
-------------

The spectra are extracted by :class:`~hispecdrp.primitives.spectral_extraction.spectral_extraction_primitive.SpectralExtractionPrimitive`.
