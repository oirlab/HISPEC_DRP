=====================
Emission Line Fitting
=====================

The laser frequency comb (LFC), hollow cathode lamp (HCL) and Fabry-Pérot etalon lines are fit one at a time in each order of the extracted spectrum, each with a single Gaussian plus a background. The fitted centers are the line positions used by the :doc:`wavelength solution <wavesol>`.

Model
-----

In a window of pixels :math:`x` around a line, the model is

.. math::

   M(x) = A \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right) + b, \qquad \sigma = \frac{\mathrm{FWHM}}{2\sqrt{2 \ln 2}},

with amplitude :math:`A \geq 0`, center :math:`\mu`, width FWHM and a constant background :math:`b`. The fitting function (:func:`~hispecdrp.primitives.line_fitting.fit_lines.fit_line_gauss`) supports a polynomial background of any degree. The LFC, HCL and etalon fit a constant background by default, and for the LFC and HCL ``background_poly_deg`` sets a higher degree. Only background degree 0 or 1 should be considered for individual emission lines.

A least-squares optimization minimizes :math:`\chi^2 = \sum_x \left( (y_x - M(x)) / \sigma_x \right)^2` over the good pixels in the window (zero DQ, finite flux), with the flux uncertainties :math:`\sigma_x`. Noiseless spectra are fit with equal weights, and their errors are zero. The parameter errors come from the covariance :math:`(J^T J)^{-1}`, with :math:`J` the Jacobian of the weighted residuals at the best fit.


Starting Positions and Windows
------------------------------

Each LFC and HCL fit starts at the line position predicted by the input wavelength solution, and the center may move only within ``mu_bounds`` of it. Both sources are unresolved, so they use the same bounds: ``mu_bounds`` is :math:`(-1, 1)` px and ``fwhm_bounds`` is :math:`(1, 6)` px.

The etalon has no line list, so its lines are found in each order instead. The line spacing in pixels is the free spectral range in wavelength, :math:`\lambda^2\, \mathrm{FSR} / c`, divided by the dispersion of the input wavelength solution, with the FSR in GHz given by ``fsr_estimate``, which must be set. `scipy.signal.find_peaks <https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html>`_ finds the peaks that are at least the smallest spacing in the order apart and at least 1.5 px wide at half their height, and drops a first or last peak within 15 px of the ends of the order. Each peak is refined to the flux-weighted centroid of the 3 pixels around it, and the fit starts there. ``mu_bounds`` is :math:`(-1, 1)` px. ``fwhm_bounds`` is not set by default, and then it is 0.2 to 5 times the starting FWHM, which comes from the second moment of the flux in the fit window.

.. list-table::
   :header-rows: 1

   * - Source
     - Lines fit
     - Fit window
   * - LFC
     - Every comb mode in the order, except the first and last
     - Half the mean distance to the neighboring modes on each side, at most 20 px wide
   * - HCL
     - Only isolated lines from the line list (no line at least 1% as bright within 2.5 FWHM)
     - Stops 1.5 FWHM short of the nearest such neighbor, at most 15 px wide
   * - Etalon
     - Every peak found in the order
     - Half the mean distance to the neighboring peaks on each side, at most ``max_fit_window`` px wide when it is set

LFC lines whose fit failed, or whose FWHM stopped at a bound, are left out of the fit table. HCL lines whose fit failed or looks suspect stay in the table, but they are flagged in its ``LINE_DQ`` column, and the wavelength solution skips them. Etalon lines whose fit failed stay in the table with NaN values.

Documentation
-------------

The lines are fit by :class:`~hispecdrp.primitives.line_fitting.fit_lfc_lines_primitive.FitLFCLinesPrimitive` and :class:`~hispecdrp.primitives.line_fitting.fit_hcl_lines_primitive.FitHCLLinesPrimitive`. The etalon lines are fit by :class:`~hispecdrp.primitives.line_fitting.fit_etalon_lines_primitive.FitEtalonLinesPrimitive`, which no pipeline runs yet.
